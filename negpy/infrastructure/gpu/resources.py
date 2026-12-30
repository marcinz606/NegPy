import threading
from typing import Optional

import numpy as np
from negpy.kernel.image.logic import rgb_to_rgba_into, rgba_to_rgb_into
import wgpu  # type: ignore
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)


class GPUTexture:
    """
    Hardware-backed texture wrapper.
    Defaults to rgba32float for high-dynamic-range processing.
    """

    # A later render may write into it. False for a texture made for one frame.
    pooled = True

    def __init__(self, width: int, height: int, format: str = "rgba32float", usage: int = 0) -> None:
        self.width, self.height, self.format = width, height, format
        gpu = GPUDevice.get()
        if not gpu.device:
            raise RuntimeError("Hardware device required")

        if usage == 0:
            usage = (
                wgpu.TextureUsage.TEXTURE_BINDING
                | wgpu.TextureUsage.STORAGE_BINDING
                | wgpu.TextureUsage.COPY_DST
                | wgpu.TextureUsage.COPY_SRC
            )

        self.texture = gpu.device.create_texture(size=(width, height, 1), format=format, usage=usage)
        self.view = self.texture.create_view()

        # Persistent staging buffers, allocated lazily and reused across calls
        self._readback_staging = None  # full-texture readback
        self._region_staging = None  # sub-region readback
        self._region_staging_size: int = 0  # allocated size of _region_staging
        self._rgba_scratch: Optional[np.ndarray] = None  # RGB -> RGBA padding buffer
        # Serializes readback against destroy: the UI thread probes textures (densitometer, pixel
        # readout) while the render worker may destroy them on file switch. Destroying a mapped
        # staging buffer panics in wgpu-native, and that panic is uncatchable.
        self._lock = threading.Lock()
        # Held by a canvas draw from bind to submit: wgpu-native aborts on a submit that names a destroyed
        # texture. Apart from _lock, so a draw never waits for a readback.
        self.draw_lock = threading.Lock()

    def upload(self, data: np.ndarray) -> None:
        """Transfers ndarray to VRAM."""
        gpu = GPUDevice.get()
        if not gpu.device:
            return

        if data.dtype != np.float32:
            data = data.astype(np.float32)
        if data.shape[2] == 3:
            data = self._pad_to_rgba(data)

        gpu.device.queue.write_texture(
            {"texture": self.texture},
            data,
            {"bytes_per_row": data.shape[1] * 16, "rows_per_image": data.shape[0]},
            (data.shape[1], data.shape[0], 1),
        )

    def _pad_to_rgba(self, data: np.ndarray) -> np.ndarray:
        """RGB -> RGBA in a buffer kept across uploads of one shape."""
        shape = (data.shape[0], data.shape[1], 4)
        if self._rgba_scratch is None or self._rgba_scratch.shape != shape:
            self._rgba_scratch = np.empty(shape, dtype=np.float32)
        rgb_to_rgba_into(data, self._rgba_scratch)
        return self._rgba_scratch

    def readback_region(self, x: int, y: int, rw: int, rh: int) -> np.ndarray:
        """Downloads a sub-region from VRAM. Significantly faster than a full readback."""
        gpu = GPUDevice.get()
        with self._lock:
            if not gpu.device or not self.texture:
                return np.zeros((rh, rw, 4), dtype=np.float32)

            rw = min(rw, max(1, self.width - x))
            rh = min(rh, max(1, self.height - y))

            bytes_per_row = (rw * 16 + 255) & ~255
            required_size = bytes_per_row * rh

            if self._region_staging is None or self._region_staging_size < required_size:
                if self._region_staging is not None:
                    try:
                        self._region_staging.destroy()
                    except Exception as e:
                        logger.warning("Failed to destroy region staging buffer", exc_info=e)
                    try:
                        gpu.poll()
                    except Exception as e:
                        logger.warning("Failed to poll GPU device", exc_info=e)
                self._region_staging = None
                self._region_staging_size = 0
                try:
                    self._region_staging = gpu.device.create_buffer(
                        size=required_size, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ
                    )
                    self._region_staging_size = required_size
                except Exception as e:
                    logger.warning("Failed to create region staging buffer", exc_info=e)
                    self._region_staging = None
                    self._region_staging_size = 0
                    raise
            staging = self._region_staging

            enc = gpu.device.create_command_encoder()
            enc.copy_texture_to_buffer(
                {"texture": self.texture, "origin": (x, y, 0)},
                {"buffer": staging, "bytes_per_row": bytes_per_row},
                (rw, rh, 1),
            )
            gpu.device.queue.submit([enc.finish()])

            try:
                staging.map_sync(mode=wgpu.MapMode.READ)
                view = staging.read_mapped()
                arr = np.frombuffer(view, dtype=np.float32).reshape((rh, bytes_per_row // 4))
                result = arr[:, : rw * 4].reshape((rh, rw, 4)).copy()
                staging.unmap()
                return result
            except Exception:
                self._region_staging = None
                self._region_staging_size = 0
                raise

    def readback(self) -> np.ndarray:
        """Downloads pixels from VRAM to CPU ndarray (float32)."""
        gpu = GPUDevice.get()
        with self._lock:
            if not gpu.device or not self.texture:
                return np.zeros((self.height, self.width, 4), dtype=np.float32)

            bytes_per_row = (self.width * 16 + 255) & ~255
            size = bytes_per_row * self.height

            if self._readback_staging is None:
                self._readback_staging = gpu.device.create_buffer(size=size, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
            staging = self._readback_staging

            enc = gpu.device.create_command_encoder()
            enc.copy_texture_to_buffer(
                {"texture": self.texture},
                {"buffer": staging, "bytes_per_row": bytes_per_row},
                (self.width, self.height, 1),
            )
            gpu.device.queue.submit([enc.finish()])

            try:
                staging.map_sync(mode=wgpu.MapMode.READ)
                view = staging.read_mapped()
                arr = np.frombuffer(view, dtype=np.float32).reshape((self.height, bytes_per_row // 4))
                result = arr[:, : self.width * 4].reshape((self.height, self.width, 4)).copy()
                staging.unmap()
                return result
            except Exception:
                self._readback_staging = None
                raise

    def clone_gpu(self) -> "GPUTexture":
        """Copies this texture to a new unpooled GPU texture in VRAM (no host round-trip)."""
        gpu = GPUDevice.get()
        with self._lock:
            if not gpu.device or not self.texture:
                raise RuntimeError("GPU texture unavailable for clone")
            dst = GPUTexture(
                self.width,
                self.height,
                format=self.format,
                usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST | wgpu.TextureUsage.COPY_SRC,
            )
            dst.pooled = False
            try:
                enc = gpu.device.create_command_encoder()
                enc.copy_texture_to_texture(
                    {"texture": self.texture},
                    {"texture": dst.texture},
                    (self.width, self.height, 1),
                )
                # No wait: the queue runs in order, so a later write or draw sees the finished copy.
                gpu.device.queue.submit([enc.finish()])
                return dst
            except Exception:
                dst.destroy()
                raise

    def read_rgb(self) -> np.ndarray:
        """The pixels as float32 RGB. Faster than ``readback`` for a large frame, and keeps no staging buffer."""
        gpu = GPUDevice.get()
        out = np.empty((self.height, self.width, 3), dtype=np.float32)
        with self._lock:
            if not gpu.device or not self.texture:
                out.fill(0.0)
                return out
            bytes_per_row = (self.width * 16 + 255) & ~255
            staging = gpu.device.create_buffer(
                size=bytes_per_row * self.height, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ
            )
            enc = gpu.device.create_command_encoder()
            enc.copy_texture_to_buffer(
                {"texture": self.texture},
                {"buffer": staging, "bytes_per_row": bytes_per_row},
                (self.width, self.height, 1),
            )
            gpu.device.queue.submit([enc.finish()])
            staging.map_sync(mode=wgpu.MapMode.READ)
            try:
                rows = np.frombuffer(staging.read_mapped(copy=False), dtype=np.float32).reshape((self.height, bytes_per_row // 16, 4))
                rgba_to_rgb_into(rows, out, 0, 0)
            finally:
                staging.unmap()
                staging.destroy()
        return out

    def destroy(self) -> None:
        """Forces hardware resource release."""
        with self._lock, self.draw_lock:
            try:
                self.view = None
                if self.texture:
                    self.texture.destroy()
                    self.texture = None
            except Exception as e:
                logger.warning("Failed to destroy GPU texture", exc_info=e)
            for attr in ("_readback_staging", "_region_staging"):
                buf = getattr(self, attr, None)
                if buf is not None:
                    try:
                        buf.destroy()
                    except Exception as e:
                        logger.warning(f"Failed to destroy GPU buffer ({attr})", exc_info=e)
                    setattr(self, attr, None)
            self._region_staging_size = 0
            self._rgba_scratch = None


class UploadedPicture(GPUTexture):
    """A picture that the CPU drew, for the canvas alone: no render writes into it, and no pool frees it."""

    pooled = False

    def __init__(self, pixels: np.ndarray) -> None:
        h, w = pixels.shape[:2]
        super().__init__(w, h, usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST | wgpu.TextureUsage.COPY_SRC)
        self.upload(np.ascontiguousarray(pixels))
        self._rgba_scratch = None  # it is uploaded once


class RgbFrame(GPUTexture):
    """A finished picture as float32 RGB in a buffer, rows and pixels without gaps. No texture format
    holds RGB alone, and an unused alpha takes a third more memory.

    Never pooled. ``view`` is the buffer, which a shader binds as ``array<f32>``, and the readbacks
    have three channels."""

    pooled = False

    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height
        gpu = GPUDevice.get()
        if not gpu.device:
            raise RuntimeError("Hardware device required")
        self.texture = None
        self.view = gpu.device.create_buffer(
            size=width * height * 12, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
        )
        self._lock = threading.Lock()
        self.draw_lock = threading.Lock()

    def _read(self, x: int, y: int, rw: int, rh: int) -> np.ndarray:
        gpu = GPUDevice.get()
        out = np.empty((rh, rw, 3), dtype=np.float32)
        with self._lock:
            if not gpu.device or self.view is None:
                out.fill(0.0)
                return out
            row = rw * 12
            staging = gpu.device.create_buffer(size=row * rh, usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ)
            enc = gpu.device.create_command_encoder()
            if rw == self.width:
                enc.copy_buffer_to_buffer(self.view, y * row, staging, 0, row * rh)
            else:
                for i in range(rh):
                    enc.copy_buffer_to_buffer(self.view, ((y + i) * self.width + x) * 12, staging, i * row, row)
            gpu.device.queue.submit([enc.finish()])
            staging.map_sync(mode=wgpu.MapMode.READ)
            try:
                rgba_to_rgb_into(np.frombuffer(staging.read_mapped(copy=False), dtype=np.float32).reshape((rh, rw, 3)), out, 0, 0)
            finally:
                staging.unmap()
                staging.destroy()
        return out

    def readback_region(self, x: int, y: int, rw: int, rh: int) -> np.ndarray:
        return self._read(x, y, min(rw, max(1, self.width - x)), min(rh, max(1, self.height - y)))

    def read_rgb(self) -> np.ndarray:
        return self._read(0, 0, self.width, self.height)

    readback = read_rgb

    def destroy(self) -> None:
        with self._lock, self.draw_lock:
            buffer, self.view = self.view, None
            if buffer is not None:
                buffer.destroy()


class GPUBuffer:
    """Uniform or storage buffer wrapper."""

    def __init__(self, size: int, usage: int) -> None:
        gpu = GPUDevice.get()
        if not gpu.device:
            raise RuntimeError("Hardware device required")
        self.buffer = gpu.device.create_buffer(size=size, usage=usage)

    def upload(self, data: np.ndarray) -> None:
        gpu = GPUDevice.get()
        if not gpu.device:
            return
        gpu.device.queue.write_buffer(self.buffer, 0, data)

    def destroy(self) -> None:
        try:
            if self.buffer:
                self.buffer.destroy()
                self.buffer = None
        except Exception as e:
            logger.warning("Failed to destroy GPU buffer", exc_info=e)
