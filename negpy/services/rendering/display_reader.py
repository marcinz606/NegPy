"""Prints read back from the GPU as the screen shows them."""

import struct
from collections import deque
from contextlib import contextmanager
from typing import Any, Deque, Iterator, List, Optional, Tuple

import numpy as np
import wgpu  # type: ignore

from negpy.infrastructure.gpu.display_lut import display_lut_texture
from negpy.infrastructure.gpu.resources import GPUTexture
from negpy.services.rendering.gpu_engine import GPUEngine


class DisplayReader:
    """Converts prints to the display's 8-bit colors on the GPU, each with a copy of half its size.

    A started print is safe from the next render, because the GPU runs its queue in order. That render
    can start before this print is taken, so the GPU never waits for the copy out."""

    def __init__(self, engine: GPUEngine, lut: Optional[np.ndarray]) -> None:
        device = engine.gpu.device
        if device is None:
            raise RuntimeError("Hardware device required")
        self._engine, self._device = engine, device
        self._lut, self._lut_size = display_lut_texture(device, lut)
        self._sampler = device.create_sampler(mag_filter=wgpu.FilterMode.linear, min_filter=wgpu.FilterMode.linear)
        self._started: Deque[Tuple[Tuple[int, int], Any, Any]] = deque()
        self._spare: List[Tuple[Any, Any]] = []

    def _buffers(self, size: int) -> Tuple[Any, Any]:
        while self._spare:
            buffers = self._spare.pop()
            if buffers[0].size >= size:
                return buffers
            for buffer in buffers:
                buffer.destroy()
        usage = wgpu.BufferUsage
        return (
            self._device.create_buffer(size=size, usage=usage.STORAGE | usage.COPY_SRC),
            self._device.create_buffer(size=size, usage=usage.MAP_READ | usage.COPY_DST),
        )

    @staticmethod
    def _small(w: int, h: int) -> Tuple[int, int]:
        return max(1, w // 2), max(1, h // 2)

    def start(self, tex: GPUTexture, rect: Tuple[int, int, int, int]) -> None:
        """Queue the picture at `rect` (x, y, width, height) on the print."""
        x, y, w, h = rect
        small = self._small(w, h)
        size = 4 * (w * h + small[0] * small[1])
        pixels, staging = self._buffers(size)
        encoder = self._device.create_command_encoder()
        with tex.draw_lock:
            self._engine.run_uncached(
                encoder,
                "display",
                [tex.view, self._lut.create_view(), self._sampler, pixels],
                struct.pack("6if4x", x, y, w, h, *small, float(self._lut_size)),
                ((w + 1) // 2, (h + 1) // 2),
            )
            encoder.copy_buffer_to_buffer(pixels, 0, staging, 0, size)
            self._device.queue.submit([encoder.finish()])
        self._started.append(((w, h), pixels, staging))

    @contextmanager
    def take(self) -> Iterator[List[np.ndarray]]:
        """The oldest started picture and its half, as rows of 0xffRRGGBB. The memory is the GPU's and ends with the block."""
        (w, h), pixels, staging = self._started.popleft()
        small_w, small_h = self._small(w, h)
        staging.map_sync(wgpu.MapMode.READ)
        try:
            mapped = np.frombuffer(staging.read_mapped(copy=False), np.uint32)
            yield [mapped[: w * h].reshape(h, w), mapped[w * h : w * h + small_w * small_h].reshape(small_h, small_w)]
        finally:
            staging.unmap()
            self._spare.append((pixels, staging))

    def close(self) -> None:
        """Free the memory. Prints still on their way are dropped."""
        for pixels, staging in [*self._spare, *(entry[1:] for entry in self._started)]:
            pixels.destroy()
            staging.destroy()
        self._spare.clear()
        self._started.clear()
        self._lut.destroy()
