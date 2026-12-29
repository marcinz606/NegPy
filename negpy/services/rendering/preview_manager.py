import os
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any, Optional, Sequence, Tuple

import negpy_core
import numpy as np

import rawpy

from negpy.domain.types import Dimensions, ImageBuffer
from negpy.infrastructure.capture.raw_demosaic import _user_sat
from negpy.infrastructure.display.color_spaces import WORKING_COLOR_SPACE
from negpy.infrastructure.loaders.ahd import postprocess
from negpy.infrastructure.loaders.constants import camera_ir_path
from negpy.infrastructure.loaders.factory import loader_factory
from negpy.infrastructure.loaders.helpers import (
    NonStandardFileWrapper,
    camera_wb_multipliers,
    decodes_camera_wb,
    camera_xyz_matrix,
    embedded_preview,
    fast_neutral_samples,
    fast_postprocess,
    get_best_demosaic_algorithm,
)
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.kernel.image.logic import apply_exif_orientation, ensure_rgb, uint16_to_float32
from negpy.kernel.image.validation import ensure_image
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.override import effective_max_texture_size
from negpy.features.flatfield.logic import apply_flatfield, flatfield_token
from negpy.features.flatfield.models import FlatFieldConfig
from negpy.features.lens.models import LensCorrections
from negpy.features.lens.logic import apply_lens, corrected_rows
from negpy.services.rendering.camera_ir import camera_ir_token, load_camera_ir, warp_camera_ir
from negpy.features.retouch.ice import ice_mark
from negpy.features.retouch.models import IceSettings
from negpy.services.rendering.ice import ice_token
from negpy.services.rendering.lens import embedded_lens, lens_decode_token
from negpy.features.retouch.logic import downsample_ir, preview_planes, preview_planes_of_rows
from negpy.features.hdr.logic import apply_render_exposure, merge_providers, resolve_anchor
from negpy.features.hdr.models import HdrConfig, hdr_merge_token
from negpy.features.rgbscan.logic import assemble_rgb, rgbscan_token
from negpy.features.rgbscan.models import RgbScanConfig
from negpy.features.stitch.logic import stitch_composite
from negpy.features.stitch.models import StitchConfig, stitch_token
from negpy.kernel.system.logging import get_logger
from negpy.kernel.system.memory import available_system_memory_bytes
from negpy.features.process.logic import (
    FilmReading,
    classify_film,
    detection_window,
    highlight_reconstruction_bright_gain,
    triplet_demosaic,
)
from negpy.features.process.models import DemosaicMode
from negpy.services.rendering.preview_cache import PreviewBufferCache, PreviewCacheKey, PreviewCacheUsage
from negpy.services.rendering.prefetch_policy import PrefetchDecision, decide_prefetch
from negpy.infrastructure.loaders.memory import PreviewMemoryEstimate

logger = get_logger(__name__)


def _film_of_open_raw(raw: Any, file_path: str, user_sat: Optional[int]) -> Optional[FilmReading]:
    """`detect_process_and_source(decode_for_detection(file_path))` without a second read of the file, or None where
    that needs a decode of its own."""
    try:
        samples = fast_neutral_samples(raw, file_path, detection_window, user_sat)
        return None if samples is None else classify_film(uint16_to_float32(samples))
    except Exception:
        logger.exception("film detection failed: %s", file_path)
        return None


def _file_revision(path: str) -> str:
    """Cheap cache identity for companion exposures that do not have their own asset hash."""
    try:
        stat = os.stat(path)
    except OSError:
        return f"{path}|missing"
    return f"{path}|{stat.st_size}|{stat.st_mtime_ns}"


def _output_dimensions_from_raw(raw: Any, postprocessed_h: int, postprocessed_w: int) -> Tuple[int, int]:
    """
    Returns (height, width) of the full-resolution image in image space, not the half_size postprocess output.
    """
    try:
        s = raw.sizes
        for pair in (("iheight", "iwidth"), ("raw_height", "raw_width"), ("height", "width")):
            h_attr, w_attr = pair
            if hasattr(s, h_attr) and hasattr(s, w_attr):
                h = int(getattr(s, h_attr))
                w = int(getattr(s, w_attr))
                if h > 0 and w > 0:
                    return (h, w)
    except Exception:
        pass
    return (postprocessed_h, postprocessed_w)


def _preview_dims(h: int, w: int, full_resolution: bool, whole: bool = False) -> tuple[Optional[tuple[int, int]], Optional[int]]:
    """``((width, height) to shrink an h x w decode to, or None to keep it; the GPU cap that
    asked for it, if one did)``."""
    if whole:
        return None, None
    if not full_resolution:
        long_edge, cap = APP_CONFIG.preview_render_size, None
    else:
        # An HQ load must still fit a GPU texture: past the driver's limit wgpu-native aborts
        # the process, which Python cannot catch.
        long_edge = cap = effective_max_texture_size(APP_CONFIG, GPUDevice.get())
    if long_edge is None or max(h, w) <= long_edge:
        return None, None
    scale = long_edge / max(h, w)
    return (int(w * scale), int(h * scale)), cap


def _linear_preview_key(
    file_hash: str,
    file_path: str,
    *,
    color_space: str,
    use_camera_wb: bool,
    full_resolution: bool,
    half_slice: tuple[int, float, tuple[float, float, float, float] | None, float, str] | None,
    demosaic: str,
    positive_decode: str,
    highlight_mode: int,
    bake_camera_wb: bool,
    lens_corrections: LensCorrections,
    lens_flatfield: FlatFieldConfig,
    ice: Optional[IceSettings],
) -> PreviewCacheKey:
    """The cache key of one plain-frame linear decode; every put and lookup builds it here."""
    return PreviewCacheKey(
        file_hash=file_hash,
        use_camera_wb=use_camera_wb,
        workspace_color_space=color_space,
        full_resolution=full_resolution,
        demosaic=demosaic,
        lens_token=lens_decode_token(lens_corrections, lens_flatfield),
        ice_token=ice_token(ice),
        half=half_slice[0] if half_slice else 0,
        split_x=half_slice[1] if half_slice else 0.5,
        crop_rect=half_slice[2] if half_slice else None,
        gutter_thickness=half_slice[3] if half_slice else 0.0,
        split_axis=half_slice[4] if half_slice else "x",
        positive_decode=positive_decode,
        highlight_mode=highlight_mode,
        bake_camera_wb=bake_camera_wb,
        ir_token=camera_ir_token(file_path),
    )


def _safe_hq_vram_cap() -> Optional[int]:
    try:
        return effective_max_texture_size(APP_CONFIG, GPUDevice.get())
    except Exception:
        cap = int(getattr(APP_CONFIG, "max_texture_size", 0) or 0)
        return cap if cap > 0 else None


def auto_decode_temporary_bytes(path: str, estimate: PreviewMemoryEstimate) -> int:
    """Transient bytes of an Auto preview decode, which bins a camera raw to half size and so holds far less than
    the full decode *estimate* counts."""
    if loader_factory._select_loader(path) is not loader_factory._rawpy:
        return estimate.temporary_bytes
    try:
        fsize = os.path.getsize(path)
    except OSError:
        fsize = 0
    dims = estimate.source_dimensions
    if dims is not None and dims[0] > 0 and dims[1] > 0:
        binned = max(dims[0] * dims[1] * 7, fsize * 2, 64 * 1024 * 1024)
    elif fsize > 0:
        binned = max(fsize * 4, 128 * 1024 * 1024)
    else:
        return estimate.temporary_bytes
    return min(estimate.temporary_bytes, binned)


def estimate_rgb_triplet_preview_memory(
    red_path: str,
    green_path: str,
    blue_path: str,
    max_edge: int,
    *,
    demosaic: str = DemosaicMode.AUTO,
    full_resolution: bool = False,
) -> PreviewMemoryEstimate:
    """Estimate merged `(RGB)` preview cache bytes and transient decode memory.

    `load_linear_preview_rgb` caches only the merged float32 preview (`12` B/px) plus an
    optional 3-channel `detect_preview` (`12` B/px when downsampled, never a full-sensor
    `ir` plane) and decodes each exposure without caching individual channels. It decodes
    them one after another, so the transient peak is one decode's workspace on top of the
    exposures already decoded, not three workspaces at once."""
    cap_edge = max_edge
    if full_resolution:
        vram_cap = _safe_hq_vram_cap()
        cap_edge = vram_cap if vram_cap is not None else 65536
    est_r = loader_factory.estimate_linear_preview_prefetch_memory(red_path, cap_edge)
    est_g = loader_factory.estimate_linear_preview_prefetch_memory(green_path, cap_edge)
    est_b = loader_factory.estimate_linear_preview_prefetch_memory(blue_path, cap_edge)
    dims = est_r.source_dimensions
    if dims is not None and dims[0] > 0 and dims[1] > 0:
        w, h = dims
        scale = min(1.0, cap_edge / max(w, h))
        cw, ch = max(1, round(w * scale)), max(1, round(h * scale))
        merged_cached = cw * ch * (24 if scale < 1.0 else 12)
        cached_bytes = min(est_r.cached_bytes, merged_cached)
    elif full_resolution:
        try:
            r_size = os.path.getsize(red_path)
        except OSError:
            r_size = 0
        hq_fallback = max(r_size * 10, 288 * 1024 * 1024)
        cached_bytes = min(est_r.cached_bytes, hq_fallback)
    else:
        cached_bytes = min(est_r.cached_bytes, max_edge * max_edge * 24)

    fast_auto = not full_resolution and demosaic == DemosaicMode.AUTO

    def _channel_temp(path: str, est: PreviewMemoryEstimate) -> int:
        return auto_decode_temporary_bytes(path, est) if fast_auto else est.temporary_bytes

    # Red, green, blue in turn, each one's preview-sized output held until the merge.
    held = peak = 0
    for temp in (_channel_temp(red_path, est_r), _channel_temp(green_path, est_g), _channel_temp(blue_path, est_b)):
        peak = max(peak, held + temp)
        held += cached_bytes
    temporary_bytes = max(peak, held)
    ir_path = camera_ir_path(red_path)
    if ir_path is not None:
        # The infrared exposure decodes last, beside the assembled frame, and leaves one plane.
        ir_estimate = loader_factory.estimate_linear_preview_prefetch_memory(ir_path, cap_edge)
        temporary_bytes = max(temporary_bytes, held + _channel_temp(ir_path, ir_estimate))
        cached_bytes += cached_bytes // 3
    return PreviewMemoryEstimate(
        cached_bytes=cached_bytes,
        temporary_bytes=temporary_bytes,
        source_dimensions=dims,
    )


class PreviewManager:
    """
    Loads RAW (and other) files for UI preview, with in-memory LRU and fast decode.
    """

    def __init__(self, whole: bool = False) -> None:
        """``whole``: a full resolution load keeps every pixel, for a caller that never makes one texture of it."""
        self._whole = whole
        self._cache = PreviewBufferCache(APP_CONFIG)
        self._prefetch_lock = threading.Lock()
        self._inflight_ram_bytes = 0
        self._inflight_cache_bytes = 0
        self._inflight_cache_entries = 0

    @contextmanager
    def _reserve_prefetch_budget(
        self,
        key: PreviewCacheKey,
        estimate: PreviewMemoryEstimate,
        protected_hashes: frozenset[str],
        integrated_gpu: bool,
    ) -> Iterator[tuple[bool, Optional[PrefetchDecision]]]:
        """Atomically check and reserve RAM + cache headroom across concurrent prefetch workers."""
        reserved = False
        ram_hold = estimate.temporary_bytes + estimate.cached_bytes
        cache_hold = estimate.cached_bytes
        with self._prefetch_lock:
            if self._cache.contains(key):
                already_warm = True
                decision: Optional[PrefetchDecision] = None
            else:
                already_warm = False
                usage = self._cache.usage(
                    protected_file_hashes=protected_hashes,
                    preserve_full_resolution=not key.full_resolution,
                    for_full_resolution=key.full_resolution,
                )
                used_free_n = min(usage.entries_remaining, self._inflight_cache_entries)
                rem_n = self._inflight_cache_entries - used_free_n
                used_free_b = min(usage.bytes_remaining, self._inflight_cache_bytes)
                rem_b = self._inflight_cache_bytes - used_free_b
                adj_usage = PreviewCacheUsage(
                    entries=usage.entries + self._inflight_cache_entries,
                    bytes_used=usage.bytes_used + self._inflight_cache_bytes,
                    entries_remaining=usage.entries_remaining - used_free_n,
                    bytes_remaining=usage.bytes_remaining - used_free_b,
                    reclaimable_entries=max(0, usage.reclaimable_entries - rem_n),
                    reclaimable_bytes=max(0, usage.reclaimable_bytes - rem_b),
                )
                avail = available_system_memory_bytes()
                adj_avail = None if avail is None else max(0, avail - self._inflight_ram_bytes)
                decision = decide_prefetch(
                    estimate,
                    adj_usage,
                    adj_avail,
                    integrated_gpu=integrated_gpu,
                )
                if decision.allowed:
                    self._inflight_ram_bytes += ram_hold
                    self._inflight_cache_bytes += cache_hold
                    self._inflight_cache_entries += 1
                    reserved = True
        try:
            yield already_warm, decision
        finally:
            if reserved:
                with self._prefetch_lock:
                    self._inflight_ram_bytes = max(0, self._inflight_ram_bytes - ram_hold)
                    self._inflight_cache_bytes = max(0, self._inflight_cache_bytes - cache_hold)
                    self._inflight_cache_entries = max(0, self._inflight_cache_entries - 1)

    def prefetch_linear_preview(
        self,
        file_path: str,
        color_space: str,
        *,
        use_camera_wb: bool,
        file_hash: str | None,
        full_resolution: bool = False,
        half_slice: tuple[int, float, tuple[float, float, float, float] | None, float, str] | None = None,
        demosaic: str = DemosaicMode.AUTO,
        positive_decode: str = "",
        integrated_gpu: bool = False,
        protected_file_hashes: tuple[str, ...] = (),
        should_cancel: Optional[Callable[[], bool]] = None,
        highlight_mode: int = 0,
        bake_camera_wb: bool = False,
        lens_corrections: LensCorrections = LensCorrections(),
        lens_flatfield: FlatFieldConfig = FlatFieldConfig(),
        ice: Optional[IceSettings] = None,
    ) -> bool:
        """Warm one preview when its cache and system-memory budgets both admit it."""
        if not file_hash:
            return False
        key = _linear_preview_key(
            file_hash,
            file_path,
            color_space=color_space,
            use_camera_wb=use_camera_wb,
            full_resolution=full_resolution,
            half_slice=half_slice,
            demosaic=demosaic,
            positive_decode=positive_decode,
            highlight_mode=highlight_mode,
            bake_camera_wb=bake_camera_wb,
            lens_corrections=lens_corrections,
            lens_flatfield=lens_flatfield,
            ice=ice,
        )
        if self._cache.contains(key):
            return True
        if should_cancel is not None and should_cancel():
            raise InterruptedError("preview load cancelled")

        cap_edge = APP_CONFIG.preview_render_size
        if full_resolution:
            vram_cap = _safe_hq_vram_cap()
            cap_edge = vram_cap if vram_cap is not None else 65536
        estimate = loader_factory.estimate_linear_preview_prefetch_memory(file_path, cap_edge)
        if full_resolution and estimate.source_dimensions is None:
            try:
                fsize = os.path.getsize(file_path)
            except OSError:
                fsize = 0
            hq_fallback = max(fsize * 12, 320 * 1024 * 1024)
            estimate = PreviewMemoryEstimate(
                cached_bytes=min(estimate.cached_bytes, hq_fallback),
                temporary_bytes=estimate.temporary_bytes,
                source_dimensions=None,
            )

        ir_path = camera_ir_path(file_path)
        if ir_path is not None:
            ir_estimate = loader_factory.estimate_linear_preview_prefetch_memory(ir_path, cap_edge)
            estimate = replace(estimate, temporary_bytes=estimate.temporary_bytes + ir_estimate.temporary_bytes)

        protected_hashes = frozenset(protected_file_hashes)
        with self._reserve_prefetch_budget(key, estimate, protected_hashes, integrated_gpu) as (already_warm, decision):
            if already_warm:
                return True
            assert decision is not None
            if not decision.allowed:
                logger.debug(
                    "preview prefetch skip: %s (cache=%d B temporary=%d B required_ram=%d B) %s",
                    decision.reason,
                    estimate.cached_bytes,
                    estimate.temporary_bytes,
                    decision.required_ram_bytes,
                    file_path,
                )
                return False
            if should_cancel is not None and should_cancel():
                raise InterruptedError("preview load cancelled")

            self.load_linear_preview(
                file_path,
                color_space,
                use_camera_wb=use_camera_wb,
                full_resolution=full_resolution,
                file_hash=file_hash,
                half_slice=half_slice,
                demosaic=demosaic,
                positive_decode=positive_decode,
                cache_protected_file_hashes=protected_hashes,
                cache_preserve_full_resolution=not full_resolution,
                should_cancel=should_cancel,
                highlight_mode=highlight_mode,
                bake_camera_wb=bake_camera_wb,
                lens_corrections=lens_corrections,
                lens_flatfield=lens_flatfield,
                ice=ice,
            )
            return True

    def prefetch_linear_preview_rgb(
        self,
        red_path: str,
        rgbscan: RgbScanConfig,
        color_space: str,
        *,
        use_camera_wb: bool,
        file_hash: str | None,
        full_resolution: bool = False,
        demosaic: str = DemosaicMode.AUTO,
        integrated_gpu: bool = False,
        protected_file_hashes: tuple[str, ...] = (),
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> bool:
        """Warm one merged trichrome preview when cache and RAM budgets admit all three exposures."""
        token = rgbscan_token(rgbscan)
        if not file_hash or not token:
            return False
        key = PreviewCacheKey(
            file_hash=f"rgb|{file_hash}|{token}",
            use_camera_wb=use_camera_wb,
            workspace_color_space=color_space,
            full_resolution=full_resolution,
            demosaic=demosaic,
            ir_token=camera_ir_token(red_path),
        )
        if self._cache.contains(key):
            return True
        if should_cancel is not None and should_cancel():
            raise InterruptedError("preview load cancelled")

        estimate = estimate_rgb_triplet_preview_memory(
            red_path,
            rgbscan.green_path,
            rgbscan.blue_path,
            APP_CONFIG.preview_render_size,
            demosaic=demosaic,
            full_resolution=full_resolution,
        )
        protected_hashes = frozenset(protected_file_hashes)
        with self._reserve_prefetch_budget(key, estimate, protected_hashes, integrated_gpu) as (already_warm, decision):
            if already_warm:
                return True
            assert decision is not None
            if not decision.allowed:
                return False
            if should_cancel is not None and should_cancel():
                raise InterruptedError("preview load cancelled")

            self.load_linear_preview_rgb(
                red_path,
                rgbscan,
                color_space,
                use_camera_wb=use_camera_wb,
                full_resolution=full_resolution,
                file_hash=file_hash,
                demosaic=demosaic,
                should_cancel=should_cancel,
                cache_protected_file_hashes=protected_hashes,
                cache_preserve_full_resolution=not full_resolution,
            )
            return True

    def peek_linear_preview_rgb(
        self,
        red_path: str,
        rgbscan: RgbScanConfig,
        color_space: str,
        *,
        use_camera_wb: bool,
        file_hash: str | None,
        full_resolution: bool = False,
        demosaic: str = DemosaicMode.AUTO,
    ) -> Optional[Tuple[ImageBuffer, Dimensions, dict]]:
        """Cached ``load_linear_preview_rgb`` result, or None; never decodes or reorders the LRU."""
        token = rgbscan_token(rgbscan)
        if not file_hash or not token:
            return None
        key = PreviewCacheKey(
            file_hash=f"rgb|{file_hash}|{token}",
            use_camera_wb=use_camera_wb,
            workspace_color_space=color_space,
            full_resolution=full_resolution,
            demosaic=demosaic,
            ir_token=camera_ir_token(red_path),
        )
        return self._cache.peek(key)

    def peek_linear_preview(
        self,
        file_path: str,
        color_space: str,
        *,
        use_camera_wb: bool,
        file_hash: str | None,
        full_resolution: bool = False,
        half_slice: tuple[int, float, tuple[float, float, float, float] | None, float, str] | None = None,
        demosaic: str = DemosaicMode.AUTO,
        positive_decode: str = "",
        highlight_mode: int = 0,
        bake_camera_wb: bool = False,
        lens_corrections: LensCorrections = LensCorrections(),
        lens_flatfield: FlatFieldConfig = FlatFieldConfig(),
        ice: Optional[IceSettings] = None,
    ) -> Optional[Tuple[ImageBuffer, Dimensions, dict]]:
        """Cached ``load_linear_preview`` result, or None; never decodes or reorders the LRU. The buffer is shared."""
        if not file_hash:
            return None
        key = _linear_preview_key(
            file_hash,
            file_path,
            color_space=color_space,
            use_camera_wb=use_camera_wb,
            full_resolution=full_resolution,
            half_slice=half_slice,
            demosaic=demosaic,
            positive_decode=positive_decode,
            highlight_mode=highlight_mode,
            bake_camera_wb=bake_camera_wb,
            lens_corrections=lens_corrections,
            lens_flatfield=lens_flatfield,
            ice=ice,
        )
        return self._cache.peek(key)

    # Internal helpers. They operate on an already-open raw object, so a caller that needs
    # both splash and linear shares one file open.

    @staticmethod
    def _try_splash_from_open_raw(
        raw: Any,
        file_path: str,
        half_slice: tuple[int, float, tuple[float, float, float, float] | None, float, str] | None = None,
    ) -> Optional[Tuple[ImageBuffer, Dimensions]]:
        """
        Extract a splash preview from an already-open raw object.
        Returns None if a thumb cannot be extracted or converted.
        """
        t0 = time.perf_counter()
        img = embedded_preview(raw, file_path)
        if img is None:
            return None
        try:
            img = img.convert("RGB")
        except Exception:
            return None
        arr = np.ascontiguousarray(np.array(img, dtype=np.float32) / 255.0)
        full_dims = _output_dimensions_from_raw(raw, *arr.shape[:2])
        # Half-frame slice before the splash downsample, so the splash shows the active half
        # rather than the whole scan, at the same pixels the linear load slices.
        if half_slice is not None:
            half, split_x, crop_rect, gutter_thickness, split_axis = half_slice
            from negpy.services.assets.half_frame import slice_half, slice_half_dimensions

            full_dims = slice_half_dimensions(
                full_dims, half, split_x, crop_rect=crop_rect, gutter_thickness=gutter_thickness, split_axis=split_axis
            )
            arr = np.ascontiguousarray(
                slice_half(arr, half, split_x, crop_rect=crop_rect, gutter_thickness=gutter_thickness, split_axis=split_axis)
            )
        h, w = arr.shape[:2]
        if max(h, w) > APP_CONFIG.preview_render_size:
            scale = APP_CONFIG.preview_render_size / max(h, w)
            tw, th = int(w * scale), int(h * scale)
            arr = ensure_image(negpy_core.resize_area(np.ascontiguousarray(arr, dtype=np.float32), (tw, th)))
        logger.debug("preview _try_splash_from_open_raw ok %.3fs for %s", time.perf_counter() - t0, file_path)
        return ensure_image(arr), full_dims

    def _load_from_open_raw(
        self,
        raw: Any,
        metadata: dict,
        file_path: str,
        color_space: str,
        use_camera_wb: bool,
        full_resolution: bool,
        file_hash: str | None,
        log_timings: bool = False,
        half_slice: tuple[int, float, tuple[float, float, float, float] | None, float, str] | None = None,
        demosaic: str = DemosaicMode.AUTO,
        positive_decode: str = "",
        cache_protected_file_hashes: frozenset[str] = frozenset(),
        cache_preserve_full_resolution: bool = False,
        should_cancel: Optional[Callable[[], bool]] = None,
        highlight_mode: int = 0,
        bake_camera_wb: bool = False,
        wb_override: Optional[Sequence[float]] = None,
        lens_corrections: LensCorrections = LensCorrections(),
        lens_flatfield: FlatFieldConfig = FlatFieldConfig(),
        load_ir: bool = True,
        ice: Optional[IceSettings] = None,
    ) -> Tuple[ImageBuffer, Dimensions, dict]:
        """
        Decode and resize a linear preview from an already-open raw object.
        Handles cache write on completion.

        ``bake_camera_wb`` applies this file's own white balance even on a path that
        otherwise decodes neutral — resolved by the caller via
        ``highlight_reconstruction_bakes_wb``, this method never re-derives the gate.

        ``wb_override`` decodes on someone else's white balance instead of this file's
        own, the preview-loader counterpart of ``_decode_sensor_rgb``'s parameter of the
        same name — a bracket preview's siblings pin to the reference frame's multipliers
        this way. Wins over ``bake_camera_wb`` when both are set.
        """
        t_decode = time.perf_counter()
        log = logger.info if log_timings else logger.debug
        # Kept distinct from the `use_camera_wb` parameter: the cache key below must match
        # what callers compute for their own lookup key, which does not fold bake in.
        decode_camera_wb = use_camera_wb or bake_camera_wb or wb_override is not None

        if should_cancel is not None and should_cancel():
            raise InterruptedError("preview load cancelled")

        if isinstance(raw, rawpy.RawPy):
            # Touching raw_pattern runs LibRaw's unpack (the file read), so it gets its own timing and cancel point.
            t_unpack = time.perf_counter()
            try:
                _ = raw.raw_pattern
            except Exception:
                pass
            log("load-timing decode.unpack %.0fms (file read + unpack) %s", (time.perf_counter() - t_unpack) * 1000, file_path)
            if should_cancel is not None and should_cancel():
                raw.close()
                raise InterruptedError("preview load cancelled")

        # An explicit algorithm decodes full-size: the fast path bins the CFA and never reaches the
        # interpolator, so it would ignore the choice.
        # Through the enum: an unrecognised persisted value resolves to AUTO and must take the
        # fast path, not a full-size decode ending on the same algorithm.
        use_fast = (not full_resolution) and (not isinstance(raw, NonStandardFileWrapper)) and DemosaicMode(demosaic) == DemosaicMode.AUTO
        demosaic_algo = rawpy.DemosaicAlgorithm.LINEAR if use_fast else get_best_demosaic_algorithm(raw, demosaic)
        decode = fast_postprocess if use_fast else postprocess

        # Read the full-resolution dims before postprocess: libraw mutates
        # raw.sizes.iheight/iwidth when half_size=True, so reading after gives wrong dims.
        full_dims_pre = _output_dimensions_from_raw(raw, 0, 0)

        if wb_override is not None:
            # rawpy's user_wb is [R, G, B, G2]; camera_wb_multipliers only ever supplies
            # [R, G, B], so pad with G2=G rather than pass rawpy a length it rejects.
            user_wb: Optional[list] = list(wb_override)
            if len(user_wb) == 3:
                user_wb.append(user_wb[1])
            use_camera_wb_flag = False
            wb_for_gain: Optional[Sequence[float]] = user_wb
        elif decodes_camera_wb(raw, decode_camera_wb, file_path):
            user_wb = None
            use_camera_wb_flag = True
            # Read before postprocess: camera_whitebalance is sensor metadata, unaffected
            # by it, and highlight_reconstruction_bright_gain needs it ahead of the call.
            wb_for_gain = camera_wb_multipliers(raw, file_path)
        else:
            user_wb = [1, 1, 1, 1]
            use_camera_wb_flag = False
            wb_for_gain = None
        # NonStandardFileWrapper has no camera calibration to read; its postprocess ignores user_sat anyway.
        user_sat = None if isinstance(raw, NonStandardFileWrapper) else _user_sat(raw)
        # The white balance hides the C41 mask from detection. Before postprocess, which changes `raw`.
        metadata["film"] = _film_of_open_raw(raw, file_path, user_sat) if use_camera_wb else None

        t_pp = time.perf_counter()
        rgb = decode(
            raw,
            file_path,
            gamma=(1, 1),
            no_auto_bright=True,
            adjust_maximum_thr=0.0,
            user_sat=user_sat,  # calibrated linearity limit, not the format's generic max
            use_camera_wb=use_camera_wb_flag,
            user_wb=user_wb,
            output_bps=16,
            output_color=rawpy.ColorSpace.raw,
            demosaic_algorithm=demosaic_algo,
            user_flip=0,
            highlight_mode=highlight_mode,
            bright=highlight_reconstruction_bright_gain(wb_for_gain, highlight_mode),
        )
        log("load-timing decode.postprocess %.0fms (fast=%s) %s", (time.perf_counter() - t_pp) * 1000, use_fast, file_path)
        if should_cancel is not None and should_cancel():
            if isinstance(raw, rawpy.RawPy):
                raw.close()
            raise InterruptedError("preview load cancelled")
        rgb = ensure_rgb(rgb)

        # A sensor-native decode (output_color=raw) leaves the buffer in camera primaries, and
        # the transparency transfer needs the camera matrix to reach the working space. Absent
        # (scanner TIFF, JPEG) means the source is already profiled. See
        # features.process.capture_color.
        metadata["cam_xyz"] = camera_xyz_matrix(raw)
        # Only needed when use_camera_wb is False; harmless otherwise.
        metadata["camera_wb"] = camera_wb_multipliers(raw, file_path)
        if isinstance(raw, rawpy.RawPy):
            raw.close()
        if should_cancel is not None and should_cancel():
            raise InterruptedError("preview load cancelled")

        # Bake EXIF orientation into the buffer (postprocess runs with user_flip=0).
        orientation = metadata.get("orientation", 1)
        # A uint16 decode holds no NaN, and becomes float32 only where a step needs the whole frame
        # that way.
        from_uint16 = rgb.dtype == np.uint16
        full_linear = apply_exif_orientation(np.ascontiguousarray(rgb) if from_uint16 else uint16_to_float32(rgb), orientation)
        ir_full = metadata.get("ir")
        # Read before the file is, so a RAW that lands during the decode misses the cache next time.
        ir_token = camera_ir_token(file_path)
        if ir_full is not None:
            ir_full = apply_exif_orientation(ir_full, orientation)
        elif load_ir:
            # Before the lens warp and the half cut: the two shots match as the camera took them.
            ir_full = load_camera_ir(file_path, full_linear, orientation)
            if ir_full is not None:
                ir_full = warp_camera_ir(ir_full, metadata, lens_corrections)
        lens = None
        if lens_corrections:
            full_linear = apply_flatfield(full_linear, lens_flatfield, orientation=orientation)
            lens = embedded_lens(metadata, full_linear.shape, lens_corrections)
            if lens is not None and (orientation != 1 or not from_uint16):
                # The warp's rows are the sensor's, which are not this frame's.
                full_linear, lens = apply_lens(full_linear, lens, orientation, lens_corrections), None
        del rgb  # release the decode buffer before the resize/copy peak
        if should_cancel is not None and should_cancel():
            raise InterruptedError("preview load cancelled")
        ice_change = metadata.pop("ice_change", None)
        if ice_change is not None:
            ice_change = apply_exif_orientation(ice_change, orientation)

        h_p, w_p = full_linear.shape[:2]
        # Use the pre-postprocess dims when valid, else fall back to the buffer shape.
        if full_dims_pre[0] > 0:
            h_orig, w_orig = full_dims_pre
            # Sensor dims are pre-orientation; swap to match the oriented buffer for 90° rotations.
            if orientation in (5, 6, 7, 8):
                h_orig, w_orig = w_orig, h_orig
        else:
            h_orig, w_orig = _output_dimensions_from_raw(raw, h_p, w_p)
        # Half-frame slice before the downsample, so the analysis stage sees the same pixels
        # the export analyses. The other order averages whole-scan pixels across the gutter.
        window = (0, h_p, 0, w_p)
        if half_slice is not None:
            half, split_x, crop_rect, gutter_thickness, split_axis = half_slice
            from negpy.services.assets.half_frame import slice_half, slice_half_dimensions, slice_half_window

            h_orig, w_orig = slice_half_dimensions(
                (h_orig, w_orig), half, split_x, crop_rect=crop_rect, gutter_thickness=gutter_thickness, split_axis=split_axis
            )
            window = slice_half_window((h_p, w_p), half, split_x, crop_rect, gutter_thickness, split_axis)
            if lens is None:
                full_linear = np.ascontiguousarray(full_linear[window[0] : window[1], window[2] : window[3]])
            if ir_full is not None:
                ir_full = np.ascontiguousarray(
                    slice_half(ir_full, half, split_x, crop_rect=crop_rect, gutter_thickness=gutter_thickness, split_axis=split_axis)
                )
            if ice_change is not None:
                ice_change = np.ascontiguousarray(ice_change[window[0] : window[1], window[2] : window[3]])
            h_p, w_p = window[1] - window[0], window[3] - window[2]
        t_resize0 = time.perf_counter()
        small_dims, vram_cap = _preview_dims(h_p, w_p, full_resolution, self._whole and full_resolution)
        if vram_cap is not None:
            metadata["vram_capped_long_edge"] = vram_cap
            log("preview vram_cap applied: %dx%d -> %dx%d", w_p, h_p, *small_dims)
        # Both planes from the decode's rows, through the lens correction if there is one, or else
        # from the whole frame in float32.
        planes = None
        if small_dims is not None and lens is not None:
            planes = preview_planes_of_rows(corrected_rows(full_linear, lens, lens_corrections, window), (h_p, w_p), small_dims)
        elif small_dims is not None and from_uint16 and full_linear.dtype == np.float32:
            planes = preview_planes_of_rows([np.ascontiguousarray(full_linear)], (h_p, w_p), small_dims)
        elif small_dims is not None:
            planes = preview_planes(full_linear, small_dims)
        if planes is None and lens is not None:
            full_linear = apply_lens(full_linear, lens, orientation, lens_corrections)
            full_linear = np.ascontiguousarray(full_linear[window[0] : window[1], window[2] : window[3]])
        if planes is not None:
            preview_raw = planes[0]
        else:
            full_linear = uint16_to_float32(full_linear)
            # Full-res, or already preview-sized: hand the decoded buffer through as it is. A
            # defensive copy doubles peak RSS on HQ loads of large scans for no benefit, since
            # preview buffers are read-only downstream.
            preview_raw = full_linear if small_dims is None else ensure_image(negpy_core.resize_area(full_linear, small_dims))
        log("load-timing decode.resize %.0fms", (time.perf_counter() - t_resize0) * 1000)

        # The IR channel travels with the preview, so resize it to the final preview dims.
        # Min-preserving, not INTER_AREA: this is the only place the full-res IR exists, so a
        # sub-pixel hair's dip must survive *here* or dust detection never sees it. The dims
        # equality holds for every IR source, because libraw ignores half_size on stacked
        # LinearRaw and the other IR carriers are excluded from fast decode. A plane that does
        # mismatch belongs to another frame and is dropped, not scaled.
        if ir_full is not None and ir_full.shape[:2] == (h_p, w_p):
            ph, pw = preview_raw.shape[:2]
            if (ph, pw) != ir_full.shape[:2]:
                metadata["ir_preview"] = downsample_ir(ir_full, APP_CONFIG.preview_render_size, dims=(pw, ph))
            else:
                # copy=False: at most one conversion copy, and the buffer is read-only downstream.
                metadata["ir_preview"] = ir_full.astype(np.float32, copy=False)
        else:
            metadata["ir_preview"] = None
        metadata["ice_preview"] = None if ice_change is None else ice_mark(ice_change, APP_CONFIG.preview_render_size)
        # Optical dust detection reads a min-pooled plane for the same reason the IR does;
        # only here does the full-res visible exist to pool from. None when the preview is
        # the decoded buffer itself: the pipeline pools that on its own.
        ph, pw = preview_raw.shape[:2]
        if planes is not None:
            metadata["detect_preview"] = planes[1]
        else:
            metadata["detect_preview"] = (
                downsample_ir(full_linear, APP_CONFIG.preview_render_size, dims=(pw, ph)) if (ph, pw) != (h_p, w_p) else None
            )
        del full_linear  # in the resize branch this frees the full-res buffer early

        out = ensure_image(preview_raw)
        log(
            "load-timing decode.total %.0fms (demosaic+orient+resize)",
            (time.perf_counter() - t_decode) * 1000,
        )
        if should_cancel is not None and should_cancel():
            raise InterruptedError("preview load cancelled")
        if file_hash:
            ck = _linear_preview_key(
                file_hash,
                file_path,
                color_space=color_space,
                use_camera_wb=use_camera_wb,
                full_resolution=full_resolution,
                half_slice=half_slice,
                demosaic=demosaic,
                positive_decode=positive_decode,
                highlight_mode=highlight_mode,
                bake_camera_wb=bake_camera_wb,
                lens_corrections=lens_corrections,
                lens_flatfield=lens_flatfield,
                ice=ice,
            )
            ck = replace(ck, ir_token=ir_token)
            # The cache entry aliases the returned buffer, under the same read-only contract as
            # a cache hit, so there is no defensive copy. On HQ loads that copy was a large part
            # of steady RSS.
            self._cache.put(
                ck,
                out,
                (h_orig, w_orig),
                dict(metadata),
                protected_file_hashes=cache_protected_file_hashes,
                preserve_full_resolution=cache_preserve_full_resolution,
            )
        return out, (h_orig, w_orig), metadata

    # Public API: thin wrappers, kept for all existing callers.

    @staticmethod
    def try_splash_preview(
        file_path: str,
        half_slice: tuple[int, float, tuple[float, float, float, float] | None, float, str] | None = None,
    ) -> Optional[Tuple[ImageBuffer, Dimensions]]:
        """
        Quick embedded-JPEG (or half-size) RGB for first paint. Returns None if not available.
        """
        try:
            ctx_mgr, _metadata = loader_factory.get_loader(file_path, preview_max_edge=APP_CONFIG.preview_render_size)
        except Exception:
            return None
        try:
            with ctx_mgr as raw:
                return PreviewManager._try_splash_from_open_raw(raw, file_path, half_slice=half_slice)
        except Exception as e:
            logger.debug("preview splash skip: %s", e)
        return None

    def load_linear_preview(
        self,
        file_path: str,
        color_space: str | None = None,
        use_camera_wb: bool = False,
        full_resolution: bool = False,
        file_hash: str | None = None,
        log_timings: bool = False,
        half_slice: tuple[int, float, tuple[float, float, float, float] | None, float, str] | None = None,
        demosaic: str = DemosaicMode.AUTO,
        positive_decode: str = "",
        cache_protected_file_hashes: frozenset[str] = frozenset(),
        cache_preserve_full_resolution: bool = False,
        should_cancel: Optional[Callable[[], bool]] = None,
        highlight_mode: int = 0,
        bake_camera_wb: bool = False,
        wb_override: Optional[Sequence[float]] = None,
        lens_corrections: LensCorrections = LensCorrections(),
        lens_flatfield: FlatFieldConfig = FlatFieldConfig(),
        load_ir: bool = True,
        ice: Optional[IceSettings] = None,
    ) -> Tuple[ImageBuffer, Dimensions, dict]:
        """
        Loads linear RGB, downsamples for display.
        If color_space is None, uses the source's declared space (metadata).

        ``wb_override`` is not part of the cache key: a caller that passes it must also
        pass ``file_hash=None``, the way a bracket sibling already does, or a decode on
        one white balance can serve a cache hit meant for another.
        """
        t_all = time.perf_counter()
        log = logger.info if log_timings else logger.debug

        # Fast path: skip file open entirely when all cache-key params are known upfront.
        if file_hash and color_space is not None:
            ck = _linear_preview_key(
                file_hash,
                file_path,
                color_space=color_space,
                use_camera_wb=use_camera_wb,
                full_resolution=full_resolution,
                half_slice=half_slice,
                demosaic=demosaic,
                positive_decode=positive_decode,
                highlight_mode=highlight_mode,
                bake_camera_wb=bake_camera_wb,
                lens_corrections=lens_corrections,
                lens_flatfield=lens_flatfield,
                ice=ice,
            )
            hit = self._cache.get(ck)
            if hit is not None:
                logger.debug("preview cache hit %.3fs for %s", time.perf_counter() - t_all, file_path)
                return hit  # cache hit — caller must not mutate this buffer

        ctx_mgr, metadata = loader_factory.get_loader(
            file_path,
            linear_raw=not use_camera_wb,
            positive_decode=positive_decode,
            preview_max_edge=None if full_resolution else APP_CONFIG.preview_render_size,
            ice=ice,
            should_cancel=should_cancel,
        )

        if color_space is None:
            color_space = metadata.get("color_space") or WORKING_COLOR_SPACE
            # Re-check now that color_space is resolved from metadata.
            if file_hash:
                ck = _linear_preview_key(
                    file_hash,
                    file_path,
                    color_space=color_space,
                    use_camera_wb=use_camera_wb,
                    full_resolution=full_resolution,
                    half_slice=half_slice,
                    demosaic=demosaic,
                    positive_decode=positive_decode,
                    highlight_mode=highlight_mode,
                    bake_camera_wb=bake_camera_wb,
                    lens_corrections=lens_corrections,
                    lens_flatfield=lens_flatfield,
                    ice=ice,
                )
                hit = self._cache.get(ck)
                if hit is not None:
                    logger.debug("preview cache hit %.3fs for %s", time.perf_counter() - t_all, file_path)
                    return hit  # cache hit — caller must not mutate this buffer

        t_decode = time.perf_counter()
        with ctx_mgr as raw:
            out, dims, meta = self._load_from_open_raw(
                raw,
                metadata,
                file_path,
                color_space,
                use_camera_wb,
                full_resolution,
                file_hash,
                log_timings,
                half_slice=half_slice,
                demosaic=demosaic,
                positive_decode=positive_decode,
                cache_protected_file_hashes=cache_protected_file_hashes,
                cache_preserve_full_resolution=cache_preserve_full_resolution,
                should_cancel=should_cancel,
                highlight_mode=highlight_mode,
                bake_camera_wb=bake_camera_wb,
                wb_override=wb_override,
                lens_corrections=lens_corrections,
                lens_flatfield=lens_flatfield,
                load_ir=load_ir,
                ice=ice,
            )
        log(
            "load-timing load_linear_preview %.0fms (decode %.0fms + open)",
            (time.perf_counter() - t_all) * 1000,
            (time.perf_counter() - t_decode) * 1000,
        )
        return out, dims, meta

    def decode_for_detection(self, file_path: str, turned: bool = False) -> Optional[ImageBuffer]:
        """No-WB linear decode for autodetect outside the preview cache. *turned* bakes in the EXIF orientation, as
        the preview and export decodes do; film detection reads the file as it stands."""
        try:
            ctx_mgr, metadata = loader_factory.get_loader(
                file_path,
                linear_raw=True,
                preview_max_edge=APP_CONFIG.preview_render_size,
            )
            with ctx_mgr as raw:
                # NonStandardFileWrapper has no camera calibration to read; its postprocess ignores user_sat anyway.
                user_sat = None if isinstance(raw, NonStandardFileWrapper) else _user_sat(raw)
                rgb = fast_postprocess(
                    raw,
                    file_path,
                    gamma=(1, 1),
                    no_auto_bright=True,
                    adjust_maximum_thr=0.0,
                    user_sat=user_sat,  # calibrated linearity limit, not the format's generic max
                    use_camera_wb=False,
                    user_wb=[1, 1, 1, 1],
                    output_bps=16,
                    output_color=rawpy.ColorSpace.raw,
                    demosaic_algorithm=rawpy.DemosaicAlgorithm.LINEAR,
                    user_flip=0,
                )
            image = uint16_to_float32(ensure_rgb(rgb))
            return apply_exif_orientation(image, metadata.get("orientation", 1)) if turned else image
        except Exception:
            logger.exception("detection decode failed: %s", file_path)
            return None

    def load_linear_preview_rgb(
        self,
        red_path: str,
        rgbscan: RgbScanConfig,
        color_space: str | None = None,
        use_camera_wb: bool = False,
        full_resolution: bool = False,
        file_hash: str | None = None,
        demosaic: str = DemosaicMode.AUTO,
        should_cancel: Optional[Callable[[], bool]] = None,
        parallel_channels: bool = True,
        cache_protected_file_hashes: frozenset[str] = frozenset(),
        cache_preserve_full_resolution: bool = False,
    ) -> Tuple[ImageBuffer, Dimensions, dict]:
        """Merge a narrowband R/G/B triplet into one linear preview: red channel from the
        red shot, green from green, blue from blue. The merged result is cached, so re-visiting
        a triplet skips the green/blue decode and the phase-correlate align.

        Each exposure decodes neutral regardless of ``use_camera_wb``: only one raw channel
        of a narrowband exposure carries real signal, so a WB gain applied to it corrects
        nothing, there being no full-spectrum scene for it to describe. That is a sharper
        claim than the bracket merge's own pin: a bracket's frames share one real scene white
        balance to agree on, so pinning them to one frame's gain is the fix; a triplet has no
        such value to agree on even if every exposure's own gain happened to match.
        ``use_camera_wb`` still scopes the cache key, since callers pass it through
        unconditionally alongside the other preview paths."""
        green_path, blue_path, align = rgbscan.green_path, rgbscan.blue_path, rgbscan.align
        merged_key = None
        token = rgbscan_token(rgbscan)
        merged_hash, file_hash = file_hash, None
        if merged_hash and color_space is not None and token:
            merged_key = PreviewCacheKey(
                file_hash=f"rgb|{merged_hash}|{token}",
                use_camera_wb=use_camera_wb,
                workspace_color_space=color_space,
                full_resolution=full_resolution,
                demosaic=demosaic,
                ir_token=camera_ir_token(red_path),
            )
            hit = self._cache.get(merged_key)
            if hit is not None:
                return hit  # cache hit — caller must not mutate this buffer

        from concurrent.futures import ThreadPoolExecutor
        import threading

        # AUTO bins the CFA on the fast path, which triplet_demosaic's explicit method would skip.
        fast = not full_resolution and DemosaicMode(demosaic) == DemosaicMode.AUTO
        channel_demosaic = demosaic if fast else triplet_demosaic(demosaic)

        def _decode_channel(path: str) -> Tuple[ImageBuffer, Dimensions, dict]:
            return self.load_linear_preview(
                path, color_space, False, full_resolution, None, demosaic=channel_demosaic, should_cancel=should_cancel, load_ir=False
            )

        if parallel_channels and not getattr(threading.current_thread(), "_negpy_background", False):
            with ThreadPoolExecutor(max_workers=3) as pool:
                futs = [pool.submit(_decode_channel, p) for p in (red_path, green_path, blue_path)]
                (red_out, dims, meta), (green_out, _, _), (blue_out, _, _) = (f.result() for f in futs)
        else:
            red_out, dims, meta = _decode_channel(red_path)
            green_out, _, _ = _decode_channel(green_path)
            blue_out, _, _ = _decode_channel(blue_path)

        red = np.asarray(red_out, dtype=np.float32)

        def _match(buf: ImageBuffer) -> np.ndarray:
            arr = np.asarray(buf, dtype=np.float32)
            if arr.shape[:2] != red.shape[:2]:
                arr = negpy_core.resize_area(np.ascontiguousarray(arr, dtype=np.float32), (red.shape[1], red.shape[0]))
            return arr

        merged = assemble_rgb(red, _match(green_out), _match(blue_out), align=align)
        out = ensure_image(merged)
        # None, not the red exposure's own as-shot camera_wb: that gain describes one
        # narrowband exposure, not a scene white balance the assembled triplet has, so it
        # must never reach the capture-matrix fold downstream — not even the primary's alone.
        meta = dict(meta)
        meta["camera_wb"] = None
        # Aligned to the assembled frame, whose place is the green exposure's.
        if meta.get("ir_preview") is None:
            meta["ir_preview"] = load_camera_ir(red_path, out, meta.get("orientation", 1))
        if merged_key is not None:
            # A freshly assembled buffer: the cache and the caller alias it, read-only.
            self._cache.put(
                merged_key,
                out,
                dims,
                dict(meta),
                protected_file_hashes=cache_protected_file_hashes,
                preserve_full_resolution=cache_preserve_full_resolution,
            )
        return out, dims, meta

    def load_linear_preview_hdr(
        self,
        reference_path: str,
        hdr: HdrConfig,
        color_space: str | None = None,
        use_camera_wb: bool = False,
        full_resolution: bool = False,
        file_hash: str | None = None,
        demosaic: str = DemosaicMode.AUTO,
        should_cancel: Optional[Callable[[], bool]] = None,
        highlight_mode: int = 0,
        bake_camera_wb: bool = False,
    ) -> Tuple[ImageBuffer, Dimensions, dict]:
        """Merge a bracket into one linear preview, in the reference frame's exposure units.

        The merged result is cached, so re-visiting a bracket skips every sibling decode
        and the phase-correlate align — the same contract as the triplet merge above.

        ``bake_camera_wb`` pins every sibling to the reference frame's own white balance,
        the same pin the export merge and the HDR solve apply (`HdrWorker.run`,
        `ImageProcessor._load_source_f32`): the frames of one bracket share one real scene
        white balance to agree on, and `should_fold_camera_wb` skips the downstream matrix
        fold whenever reconstruction bakes it in, so an unpinned sibling here would render
        with no white balance applied at all rather than a merely different one.
        """
        other_paths, ratios, align = hdr.hdr_paths, hdr.hdr_ratios, hdr.hdr_align
        anchor = resolve_anchor([reference_path, *other_paths], ratios, hdr)
        merged_key = None
        token = hdr_merge_token(hdr)
        if file_hash and color_space is not None and token:
            merged_key = PreviewCacheKey(
                # The token covers every field of HdrConfig, so a field added later cannot
                # be left out of the key and serve the previous buffer for a changed setting.
                file_hash=f"hdr|{file_hash}|{token}",
                use_camera_wb=use_camera_wb,
                workspace_color_space=color_space,
                full_resolution=full_resolution,
                demosaic=demosaic,
                highlight_mode=highlight_mode,
                bake_camera_wb=bake_camera_wb,
                ir_token=camera_ir_token(reference_path),
            )
            hit = self._cache.get(merged_key)
            if hit is not None:
                # The cached buffer is the *unscaled* merge, so the exposure is applied on the
                # way out. That is the point of the split: changing it costs this multiply
                # instead of another decode of the bracket.
                raw_c, dims_c, meta_c = hit
                scaled = apply_render_exposure(np.asarray(raw_c, dtype=np.float32), list(ratios), anchor)
                return ensure_image(scaled), dims_c, meta_c

        ref_out, dims, meta = self.load_linear_preview(
            reference_path,
            color_space,
            use_camera_wb,
            full_resolution,
            file_hash,
            demosaic=demosaic,
            should_cancel=should_cancel,
            highlight_mode=highlight_mode,
            bake_camera_wb=bake_camera_wb,
        )
        ref = np.asarray(ref_out, dtype=np.float32)
        # camera_wb is read from sensor metadata regardless of how the reference itself
        # decoded, so this is available whether or not bake_camera_wb baked it into ref's
        # own pixels.
        bracket_wb = meta.get("camera_wb") if bake_camera_wb else None

        def _load(path: str) -> np.ndarray:
            arr = np.asarray(
                self.load_linear_preview(
                    path,
                    color_space,
                    use_camera_wb,
                    full_resolution,
                    None,
                    demosaic=demosaic,
                    should_cancel=should_cancel,
                    highlight_mode=highlight_mode,
                    bake_camera_wb=bake_camera_wb,
                    wb_override=bracket_wb,
                    load_ir=False,
                )[0],
                dtype=np.float32,
            )
            if arr.shape[:2] != ref.shape[:2]:
                # Preview sizing rounds per file, so a pixel or two between frames of one
                # bracket is ordinary and resampling is right. A different *aspect* is not: a
                # frame rotated or cropped differently would be squashed onto the reference and
                # merged as if it lined up. The full-res path raises on any mismatch, so the
                # preview must not disagree with it. Aspects are cross-multiplied at a relative
                # tolerance; an orientation difference is a third off, so nothing borderline is
                # at stake.
                if abs(arr.shape[1] * ref.shape[0] - arr.shape[0] * ref.shape[1]) > 0.02 * ref.shape[1] * arr.shape[0]:
                    raise ValueError(f"bracket frames differ in shape: {arr.shape}, {ref.shape}")
                arr = negpy_core.resize_area(np.ascontiguousarray(arr, dtype=np.float32), (ref.shape[1], ref.shape[0]))
            return arr

        providers = [lambda: ref, *[lambda p=p: _load(p) for p in other_paths]]
        merged = merge_providers(providers, list(ratios), reference=0, align=align)
        if merged_key is not None:
            # Cache it unscaled: the exposure is applied below and can change without costing
            # another merge.
            self._cache.put(merged_key, ensure_image(merged), dims, dict(meta))
        return ensure_image(apply_render_exposure(merged, list(ratios), anchor)), dims, meta

    def load_linear_preview_stitch(
        self,
        primary_path: str,
        stitch: StitchConfig,
        color_space: str | None = None,
        use_camera_wb: bool = False,
        full_resolution: bool = False,
        file_hash: str | None = None,
        flatfield_profile_id: str = "",
        demosaic: str = DemosaicMode.AUTO,
        should_cancel: Optional[Callable[[], bool]] = None,
        highlight_mode: int = 0,
        bake_camera_wb: bool = False,
    ) -> Tuple[ImageBuffer, Dimensions, dict]:
        """Assemble a stitch composite at preview scale by replaying the stored
        registration. Flat-field is applied per part here (a composite canvas must
        never be flat-fielded as one frame), so the pipeline skips its own step.

        Returned dims are the full-resolution canvas, matching the single-file
        convention of (original height, width) alongside a downsampled buffer.
        """
        flatfield = FlatFieldConfig(apply=bool(flatfield_profile_id), profile_id=flatfield_profile_id)
        key = None
        if file_hash and color_space is not None:
            token = stitch_token(stitch)
            if token:
                ir_token = camera_ir_token(primary_path, *stitch.stitch_paths)
                key = PreviewCacheKey(
                    file_hash=f"stitch|{file_hash}|{token}{flatfield_token(flatfield)}",
                    use_camera_wb=use_camera_wb,
                    workspace_color_space=color_space,
                    full_resolution=full_resolution,
                    demosaic=demosaic,
                    highlight_mode=highlight_mode,
                    bake_camera_wb=bake_camera_wb,
                    ir_token=ir_token,
                )
                hit = self._cache.get(key)
                if hit is not None:
                    return hit  # cache hit — caller must not mutate this buffer

        parts, irs = [], []
        meta: dict = {}
        for i, path in enumerate((primary_path, *stitch.stitch_paths)):
            green, blue = stitch.stitch_triplets[i] if i < len(stitch.stitch_triplets) else ("", "")
            # file_hash=None: the composite hash is not the parts' content hash.
            if green and blue:
                part_rgb = RgbScanConfig(enabled=True, green_path=green, blue_path=blue, align=stitch.stitch_align)
                out, _, part_meta = self.load_linear_preview_rgb(
                    path,
                    part_rgb,
                    color_space,
                    use_camera_wb,
                    full_resolution,
                    None,
                    demosaic=demosaic,
                    should_cancel=should_cancel,
                )
            else:
                out, _, part_meta = self.load_linear_preview(
                    path,
                    color_space,
                    use_camera_wb,
                    full_resolution,
                    None,
                    demosaic=demosaic,
                    should_cancel=should_cancel,
                    highlight_mode=highlight_mode,
                    bake_camera_wb=bake_camera_wb,
                )
            parts.append(apply_flatfield(np.asarray(out, dtype=np.float32), flatfield, orientation=part_meta.get("orientation", 1)))
            irs.append(part_meta.get("ir_preview"))
            if i == 0:
                meta = dict(part_meta)

        rgb, ir = stitch_composite(parts, irs, stitch)
        meta["ir_preview"] = ir
        out_buf = ensure_image(rgb)
        dims = (stitch.stitch_canvas[1], stitch.stitch_canvas[0])
        if key is not None:
            self._cache.put(key, out_buf, dims, meta)
        return out_buf, dims, meta

    def load_splash_and_linear(
        self,
        file_path: str,
        color_space: str | None = None,
        use_camera_wb: bool = False,
        full_resolution: bool = False,
        file_hash: str | None = None,
        log_timings: bool = False,
        half_slice: tuple[int, float, tuple[float, float, float, float] | None, float, str] | None = None,
        demosaic: str = DemosaicMode.AUTO,
        positive_decode: str = "",
        should_cancel: Optional[Callable[[], bool]] = None,
        highlight_mode: int = 0,
        bake_camera_wb: bool = False,
        lens_corrections: LensCorrections = LensCorrections(),
        lens_flatfield: FlatFieldConfig = FlatFieldConfig(),
        ice: Optional[IceSettings] = None,
    ) -> Tuple[Optional[Tuple[ImageBuffer, Dimensions]], Tuple[ImageBuffer, Dimensions, dict]]:
        """
        Open the RAW file once and return both the splash preview and the linear
        preview in a single call.  This avoids the double file-open cost that
        occurs when ``try_splash_preview`` and ``load_linear_preview`` are called
        back-to-back.

        Returns ``(splash_result, linear_result)`` where *splash_result* is the
        same type as ``try_splash_preview`` (may be ``None``) and *linear_result*
        is the same type as ``load_linear_preview``.
        """
        t_all = time.perf_counter()

        # Fast path: skip file open entirely when all cache-key params are known upfront.
        if file_hash and color_space is not None:
            ck = _linear_preview_key(
                file_hash,
                file_path,
                color_space=color_space,
                use_camera_wb=use_camera_wb,
                full_resolution=full_resolution,
                half_slice=half_slice,
                demosaic=demosaic,
                positive_decode=positive_decode,
                highlight_mode=highlight_mode,
                bake_camera_wb=bake_camera_wb,
                lens_corrections=lens_corrections,
                lens_flatfield=lens_flatfield,
                ice=ice,
            )
            hit = self._cache.get(ck)
            if hit is not None:
                logger.debug("preview cache hit %.3fs for %s", time.perf_counter() - t_all, file_path)
                return None, hit  # no splash on cache hit — linear is already fast

        try:
            ctx_mgr, metadata = loader_factory.get_loader(
                file_path,
                linear_raw=not use_camera_wb,
                positive_decode=positive_decode,
                preview_max_edge=None if full_resolution else APP_CONFIG.preview_render_size,
                ice=ice,
                should_cancel=should_cancel,
            )
        except Exception as e:
            logger.debug("preview load_splash_and_linear open failed: %s", e)
            raise

        if color_space is None:
            color_space = metadata.get("color_space") or WORKING_COLOR_SPACE
            # Re-check now that color_space is resolved from metadata.
            if file_hash:
                ck = _linear_preview_key(
                    file_hash,
                    file_path,
                    color_space=color_space,
                    use_camera_wb=use_camera_wb,
                    full_resolution=full_resolution,
                    half_slice=half_slice,
                    demosaic=demosaic,
                    positive_decode=positive_decode,
                    highlight_mode=highlight_mode,
                    bake_camera_wb=bake_camera_wb,
                    lens_corrections=lens_corrections,
                    lens_flatfield=lens_flatfield,
                    ice=ice,
                )
                hit = self._cache.get(ck)
                if hit is not None:
                    logger.debug("preview cache hit %.3fs for %s", time.perf_counter() - t_all, file_path)
                    return None, hit  # no splash on cache hit — linear is already fast

        t_decode = time.perf_counter()
        log = logger.info if log_timings else logger.debug
        splash_result: Optional[Tuple[ImageBuffer, Dimensions]] = None
        with ctx_mgr as raw:
            if not full_resolution and not lens_corrections:
                splash_result = self._try_splash_from_open_raw(raw, file_path, half_slice=half_slice)
            linear_result = self._load_from_open_raw(
                raw,
                metadata,
                file_path,
                color_space,
                use_camera_wb,
                full_resolution,
                file_hash,
                log_timings,
                half_slice=half_slice,
                demosaic=demosaic,
                positive_decode=positive_decode,
                should_cancel=should_cancel,
                highlight_mode=highlight_mode,
                bake_camera_wb=bake_camera_wb,
                lens_corrections=lens_corrections,
                lens_flatfield=lens_flatfield,
                ice=ice,
            )
        log(
            "load-timing load_splash_and_linear %.0fms (decode %.0fms + open)",
            (time.perf_counter() - t_all) * 1000,
            (time.perf_counter() - t_decode) * 1000,
        )
        return splash_result, linear_result
