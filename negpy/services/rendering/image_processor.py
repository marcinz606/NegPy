from negpy.kernel.system.i18n import tr
import hashlib
import os
import ctypes
import threading
import rawpy
import imagecodecs
import negpy_core
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace as dc_replace
from functools import lru_cache
from PIL import Image, ImageCms
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple
from negpy.kernel.system.logging import get_logger
from negpy.kernel.system.config import APP_CONFIG, render_scale_factor
from negpy.domain.types import ImageBuffer
from negpy.domain.models import (
    WorkspaceConfig,
    ExportConfig,
    ExportFormat,
    ExportResolutionMode,
    ColorSpace,
    ProofIntent,
)
from negpy.features.altprocess.models import AltProcess
from negpy.features.process.capture_color import is_source_profile, wb_only_cam_xyz
from negpy.features.process.models import THIN_FIELDS, DemosaicMode, ProcessMode, invalidate_local_bounds
from negpy.features.process.path import RenderPath, is_mono, positive_decode, render_path
from negpy.features.process.logic import (
    demosaic_token,
    triplet_demosaic,
    effective_highlight_reconstruction,
    effective_linear_raw,
    highlight_reconstruction_bakes_wb,
    highlight_reconstruction_bakes_wb_token,
    highlight_reconstruction_bright_gain,
    highlight_reconstruction_token,
    linear_raw_token,
)
from negpy.features.process import thin
from negpy.features.process.sensor import apply_sensor_correction, effective_sensor_matrix, sensor_token
from negpy.features.exposure.analysis import COLOR_HIST_BINS
from negpy.features.exposure.models import RenderIntent
from negpy.features.exposure.normalization import prefilter_log_grid, resolve_analysis_region
from negpy.features.flatfield.logic import apply_flatfield, flatfield_token
from negpy.features.lab.logic import apply_resize_sharpening
from negpy.services.rendering.camera_ir import camera_ir_token, load_camera_ir, warp_camera_ir
from negpy.services.rendering.ice import ice_settings, ice_token
from negpy.services.rendering.lens import flatfield_source, lens_decode_token, metadata_lens_corrections, prepare_lens_source
from negpy.features.geometry.logic import (
    crop_roi,
    autocrop_detection_key,
    fit_crop_to_photo,
    meter_detection_key,
    resolve_autocrop_rect,
    resolve_meter_rect,
    rotate_geometry_and_analysis,
)
from negpy.features.geometry.models import crops_frame, orients_on_arm, squares_on_arm
from negpy.features.geometry.orient import orient_turns_for_linear
from negpy.features.geometry.processor import GeometryProcessor
from negpy.features.geometry.skew import squared_geometry
from negpy.features.retouch.logic import (
    apply_hair_inpaint,
    apply_ir_attenuation,
    apply_score_repair,
    compute_dust_stats,
    detect_luma_score,
    drop_exclusions,
    exclusion_token,
    film_scale,
    downsample_ir,
    hair_bake_token,
    ir_bake_token,
    luma_bake_token,
    ir_defect_score,
    ir_detect_cutoff,
    ir_detect_target,
    ir_attenuation_onset,
    ir_gain,
    ir_ratio,
    is_search_stroke,
    lines_to_score,
    manual_bake_token,
    paint_to_score,
    repair_components,
    repair_coverage,
    route_wide_defects,
)
from negpy.features.retouch.clone import apply_clone_strokes, clone_token
from negpy.features.lab.grain import apply_grain_reduction, grain_token
from negpy.features.retouch.heal import apply_heal_strokes
from negpy.features.retouch.models import IceSettings, RetouchConfig
from negpy.features.rgbscan.logic import merge_rgb_triplet, rgbscan_token
from negpy.features.rgbscan.models import RgbScanConfig, is_rgb_triplet
from negpy.features.stitch.logic import stitch_composite
from negpy.features.hdr.logic import merge_bracket
from negpy.features.hdr.models import hdr_active, hdr_token
from negpy.features.stitch.models import stitch_has_triplets, stitch_token
from negpy.domain.interfaces import PipelineContext
from negpy.services.rendering.base_read import NOT_READ, base_log_at_other_size, base_log_for, cached_base_log
from negpy.services.rendering.engine import DarkroomEngine
from negpy.services.rendering.gpu_engine import CropWindow, GPUEngine, crop_window, held_meter_key
from negpy.services.rendering.source_identity import size_token, without_size
from negpy.infrastructure.capture.raw_demosaic import _user_sat
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture
from negpy.kernel.system import timing
from negpy.kernel.image.logic import (
    apply_exif_orientation,
    float_to_uint8,
    float_to_uint16,
    ensure_rgb,
    uint8_to_float32,
    uint16_to_float32,
    float_to_uint_luma,
    working_oetf_decode,
)
from negpy.infrastructure.loaders.ahd import postprocess, postprocess_f32
from negpy.infrastructure.loaders.factory import loader_factory
from negpy.infrastructure.loaders.helpers import (
    NonStandardFileWrapper,
    camera_wb_multipliers,
    decodes_camera_wb,
    camera_xyz_matrix,
    fast_postprocess,
    get_best_demosaic_algorithm,
)
from negpy.features.metadata.resolution import Resolution
from negpy.services.export.print import PrintService
from negpy.services.export.encoders import encode_jpeg, encode_jxl, encode_png, encode_tiff, encode_webp
from negpy.infrastructure.display.color_spaces import ColorSpaceRegistry, WORKING_COLOR_SPACE
from negpy.infrastructure.display.icc_lut import DEFAULT_LUT_SIZE, apply_icc_u16_rgb, apply_matrix_trc_u16, apply_matrix_trc_u8

# Preview soft-proof LUT grid. Finer than the display LUT because the proof clips at the
# output gamut boundary, and interpolating across that kink is where the error is.
PROOF_LUT_SIZE = 65
# 8-bit round-trip displacement below which a color counts as printable. A v4 LUT
# profile's own interpolation moves an in-gamut color: against a destination that cannot
# clip anything the noise reaches 14 levels, while genuinely clipped colors move much
# further. Sitting on the noise ceiling misses colors just barely outside and raises no
# false alarms, which is the right bias for a warning.
GAMUT_ROUND_TRIP_TOLERANCE = 14

# Mid grey for the gamut warning: neutral, so it reads as "no color here" against any
# picture, and mid, so it stays visible in both a shadow and a highlight.
GAMUT_WARNING_COLOR = np.float32(0.5)

# ProofIntent -> the lcms intent it names.
_PROOF_INTENTS = {
    ProofIntent.PERCEPTUAL.value: ImageCms.Intent.PERCEPTUAL,
    ProofIntent.RELATIVE_COLORIMETRIC.value: ImageCms.Intent.RELATIVE_COLORIMETRIC,
    ProofIntent.SATURATION.value: ImageCms.Intent.SATURATION,
}

logger = get_logger(__name__)


_CMS_STRIPS = 16

# Busy-toast labels for the dust bakes. With an exclusion in play the pass is re-deciding
# what to repair, so the plain "repairing dust" would contradict the click that started it.
_DUST_STEP = "repairing dust"
_DUST_STEP_EXCLUDED = "updating dust removal"


def _dust_step_label(retouch) -> str:
    return _DUST_STEP_EXCLUDED if retouch.dust_exclusion_strokes else _DUST_STEP


def _cms_transform_strips(img_u16: np.ndarray, src_bytes: bytes, dst_bytes: bytes) -> np.ndarray:
    """lcms2 relative-colorimetric transform on row strips in parallel. lcms is per-pixel and
    imagecodecs releases the GIL, so the strips are exact and scale with cores."""
    kwargs = dict(colorspace="RGB", outcolorspace="RGB", intent=1, flags=0x2000)  # BLACKPOINTCOMPENSATION
    h = img_u16.shape[0]
    n = min(_CMS_STRIPS, os.cpu_count() or 1, h)
    if n <= 1:
        return imagecodecs.cms_transform(img_u16, src_bytes, dst_bytes, **kwargs)
    out = np.empty_like(img_u16)

    def run(i: int) -> None:
        a, b = i * h // n, (i + 1) * h // n
        out[a:b] = imagecodecs.cms_transform(img_u16[a:b], src_bytes, dst_bytes, **kwargs)

    with ThreadPoolExecutor(max_workers=n) as ex:
        list(ex.map(run, range(n)))
    return out


@lru_cache(maxsize=8)
def _grey_reencode_lut(working_color_space: Optional[str], bits: int) -> np.ndarray:
    """The greyscale export re-encode as a table over every uint16 luma code: working TRC
    decode, sRGB OETF, 16-bit, then 8-bit for ``bits`` 8. None keeps the working TRC."""
    codes = np.arange(65536, dtype=np.uint16)
    out = codes
    if working_color_space is not None:
        lin = np.clip(np.asarray(working_oetf_decode(codes.astype(np.float32) / 65535.0)), 0.0, 1.0)
        gray = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)
        out = np.clip(gray * 65535.0 + 0.5, 0.0, 65535.0).astype(np.uint16)
    if bits == 8:
        out = _u16_to_u8_lut()[out]
    out = np.ascontiguousarray(out)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=1)
def _u16_to_u8_lut() -> np.ndarray:
    """Round every uint16 code to the nearest uint8 code, as a table for negpy_core.lut_u16."""
    out = np.clip(np.round(np.arange(65536, dtype=np.float32) / 257.0), 0.0, 255.0).astype(np.uint8)
    out.setflags(write=False)
    return out


@lru_cache(maxsize=16)
def _read_icc_bytes(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


# (photometric, primaries, transfer) for JXL's enumerated color encoding (D65 white only,
# no ICC). Other spaces must hard-fail. Transfers verified against the bundled icc/*.icc:
# Rec 2020 uses the BT.2020 OETF, and GrayGamma2.2.icc holds the sRGB TRC despite its name.
_JXL_COLOR = {
    ColorSpace.SRGB.value: ("RGB", "SRGB", "SRGB"),
    ColorSpace.P3_D65.value: ("RGB", "P3", "SRGB"),
    ColorSpace.REC2020.value: ("RGB", "BT2100", "BT709"),
    ColorSpace.GREYSCALE.value: ("GRAY", None, "SRGB"),
}

# Pinned wb_override for a decode with no white-balance gain applied at all.
_NEUTRAL_WB = (1.0, 1.0, 1.0, 1.0)


class ArmedCrop(NamedTuple):
    """What an armed Auto Crop resolved, for the controller to freeze."""

    rect: Optional[Tuple[float, float, float, float]]  # None when no crop was found
    key: str  # autocrop_detection_key of the geometry the rect was found on
    skew: Optional[Tuple[float, float, float]]  # Fine Rotation, Tilt, Swing squared to; None if not measured
    squared: bool  # Square Before Crop ran for this arm
    turn: int = 0  # CCW quarter-turns Orient After Crop applied
    oriented: bool = False  # Orient After Crop ran for this arm


def _resolve_armed_autocrop(img: np.ndarray, settings: WorkspaceConfig) -> Tuple[WorkspaceConfig, Optional[ArmedCrop]]:
    """Turn an armed Auto Crop (no rect yet, or a stale key) into a rect, once, before either
    engine runs: per render, a preview and a full-res export can find different edges. Returns
    this render's settings (marked squared/oriented when those ran) and what to freeze, or None."""
    geom = settings.geometry
    if not geom.crop_from_auto:
        return settings, None
    key = autocrop_detection_key(geom)
    if geom.crop_rect is not None and geom.crop_detect_key == key:
        return settings, None
    skew = None
    tried = squares_on_arm(geom)
    if tried:
        fit = squared_geometry(img, geom, settings.process.process_mode)
        if fit is not None:
            geom = fit[0]
            skew = (geom.fine_rotation, geom.converge_v, geom.converge_h)
            key = autocrop_detection_key(geom)
        # Marked here too, so a later resolver call on these settings (export, then its own
        # pipeline) does not fit again.
        geom = dc_replace(geom, autocrop_squared=True)
    rect = resolve_autocrop_rect(img, geom, APP_CONFIG.preview_render_size)
    turn = 0
    tried_orient = orients_on_arm(geom)
    if tried_orient:
        turn = orient_turns_for_linear(img, geom, settings.process.process_mode, crop_rect=rect)
        geom = dc_replace(geom, autocrop_oriented=True)
    if rect is None and not tried and not tried_orient:
        return settings, None
    if rect is not None:
        rect = fit_crop_to_photo(rect, img.shape, geom)
        geom = dc_replace(geom, crop_rect=rect, crop_detect_key=key)
    proc = settings.process
    if turn:
        geom, new_analysis = rotate_geometry_and_analysis(geom, proc.analysis_rect, turn)
        key = autocrop_detection_key(geom)
        if proc.analysis_rect is not None:
            proc = dc_replace(proc, analysis_rect=new_analysis)
    found = None if rect is None else geom.crop_rect
    return dc_replace(settings, geometry=geom, process=proc), ArmedCrop(found, key, skew, tried, turn, tried_orient)


_METER_MEMO_SIZE = 64


class ProofSource(NamedTuple):
    """What many prints of one large photo start from, in the place of the photo and its edit."""

    pixels: ImageBuffer  # pre-corrected, repaired and as small as the prints
    name: str  # its source hash; a drag's stand-in can have the same size
    settings: WorkspaceConfig
    window: Optional[CropWindow]


class MeterBox(NamedTuple):
    """The meter rect a render resolved, for the controller to freeze."""

    rect: Optional[Tuple[float, float, float, float]]  # None when the film fills the frame
    key: str  # meter_detection_key it was found under
    geometry_key: str  # autocrop_detection_key of that geometry, which the controller can check


def _uses_meter_rect(settings: WorkspaceConfig) -> bool:
    geom = settings.geometry
    return not (crops_frame(geom) or geom.crop_from_auto or settings.process.analysis_rect is not None)


def _resolve_meter_rect(
    img: np.ndarray, settings: WorkspaceConfig, memo: Optional[Dict[Tuple[str, str], Any]] = None, source_key: str = ""
) -> Tuple[WorkspaceConfig, Optional[MeterBox]]:
    """Find the picture box once on a frame with no crop, so its meters skip a holder or bare light. Bounds
    measured without the new box are dropped, so this render meters again. Returns this render's settings and
    what to freeze, or None. `memo` holds detections by (source_key, key) for renders that arrive before
    the freeze, which would otherwise each detect again."""
    geom, proc = settings.geometry, settings.process
    if not _uses_meter_rect(settings):
        return settings, None
    key = meter_detection_key(geom, img.shape)
    if proc.meter_key == key:
        return settings, None
    if memo is not None and (source_key, key) in memo:
        rect = memo[(source_key, key)]
    else:
        rect = resolve_meter_rect(img, geom, APP_CONFIG.preview_render_size)
        if memo is not None:
            if len(memo) >= _METER_MEMO_SIZE:
                memo.pop(next(iter(memo)))
            memo[(source_key, key)] = rect
    stale = invalidate_local_bounds(proc) if rect != proc.meter_rect else {}
    resolved = dc_replace(proc, meter_rect=rect, meter_key=key, **stale)
    return dc_replace(settings, process=resolved), MeterBox(rect, key, autocrop_detection_key(geom))


def _resolve_thin_lift(
    img: np.ndarray, settings: WorkspaceConfig, memo: Optional[Dict[Any, Any]] = None, source_key: str = ""
) -> WorkspaceConfig:
    """This render's settings with the Thin Negatives lift its source takes, or none. A frame with
    measured bounds keeps the lift saved beside them, None included, whatever the control says. Runs after the crop and the
    meter rect are resolved, and measures a preview-size copy, so a preview and an export agree."""
    proc = settings.process
    # A frame on both roll averages saves no bounds: under Lock Bounds its saved lift is the measurement.
    if thin.applies(proc) and (proc.is_local_initialized or (proc.lock_bounds and proc.thin_lift is not None)):
        return settings
    if proc.thin_correction <= 0.0 or not thin.applies(proc):
        return settings if proc.thin_lift is None else dc_replace(settings, process=dc_replace(proc, thin_lift=None))
    key = (source_key, repr((settings.geometry, proc.analysis_buffer, proc.analysis_rect, proc.meter_rect)))
    reading = None if memo is None else memo.get(key)
    if reading is None:
        reading = _thin_reading(img, settings)
        if memo is not None:
            if len(memo) >= _METER_MEMO_SIZE:
                memo.pop(next(iter(memo)))
            memo[key] = reading
    lift = thin.solve_lift(proc, reading)
    return settings if lift == proc.thin_lift else dc_replace(settings, process=dc_replace(proc, thin_lift=lift))


def _lifted(img: np.ndarray, settings: WorkspaceConfig) -> np.ndarray:
    lift = settings.process.thin_lift
    return img if lift is None else thin.lift_source(img, lift)


def _with_thin_metrics(metrics: Dict[str, Any], settings: WorkspaceConfig) -> Dict[str, Any]:
    """*metrics* with the lift the bounds were measured under, for the controller to save beside
    them, and the density readout taken back to the scan's own densities."""
    lift = settings.process.thin_lift
    metrics["thin_lift"] = lift
    readout = metrics.get("density_above_base")
    if lift is not None and readout is not None:
        base = metrics.get("film_base") or metrics.get("base_log") or metrics.get("source_base_log")
        metrics["density_above_base"] = thin.scan_readout(settings.process, readout, base if isinstance(base, tuple) else None)
    return metrics


def _thin_reading(img: np.ndarray, settings: WorkspaceConfig) -> thin.ThinReading:
    small = _downsample_to_long_edge(img, APP_CONFIG.preview_render_size)
    h, w = small.shape[:2]
    ctx = PipelineContext(original_size=(h, w), scale_factor=1.0, process_mode=settings.process.process_mode)
    shown = GeometryProcessor(settings.geometry).process(small, ctx)
    proc = settings.process
    roi, buffer = resolve_analysis_region(shown.shape, ctx.active_roi, proc.analysis_buffer, proc.analysis_rect, proc.meter_rect)
    return thin.read_frame(prefilter_log_grid(shown, roi, buffer))


def _camera_token(cam_xyz: Optional[list], camera_wb: Optional[list]) -> str:
    """The camera matrix and as-shot WB a slide's transfer reads; an Input ICC swaps them."""
    if cam_xyz is None and camera_wb is None:
        return ""
    rows = np.asarray(cam_xyz).tolist() if cam_xyz is not None else None
    return "|cam" + hashlib.md5(repr((rows, is_source_profile(cam_xyz), camera_wb)).encode()).hexdigest()[:12]


_DERIVE_RESOLUTION: Any = object()


def _tiff_resolution(resolution: Optional[Resolution], export_settings) -> Resolution:
    """TIFF cannot say "no resolution". Leaving the tags out makes tifffile write
    XResolution (1, 1) with ResolutionUnit NONE, which readers report as 1 DPI, so a
    file with nothing to preserve states the export's own resolution instead. Being
    unable to stay silent is not a licence to state something false."""
    if resolution is None:
        return Resolution.from_dpi(PrintService.resolution_tag_dpi(export_settings))
    return resolution


def _downsample_to_long_edge(buf: np.ndarray, long_px: int) -> np.ndarray:
    """Shrink so the long edge is at most long_px; never upscales."""
    h, w = buf.shape[:2]
    long_edge = max(h, w)
    if long_px <= 0 or long_edge <= long_px:
        return buf
    s = long_px / long_edge
    return negpy_core.resize_area(np.ascontiguousarray(buf, dtype=np.float32), (max(1, int(round(w * s))), max(1, int(round(h * s)))))


def _detection_downsample(buf: np.ndarray) -> np.ndarray:
    """The plane optical dust detection reads: min-pooled like the IR plane, since a speck
    is a minimum in transmittance that area averaging dilutes below the grain, and at the
    resolution the IR path detects at for a buffer this size (``ir_detect_target``)."""
    return downsample_ir(buf, ir_detect_target(max(buf.shape[:2]), APP_CONFIG.preview_render_size))


def _without_ir(score: Optional[np.ndarray], hairs: List[np.ndarray], ir_mask: np.ndarray) -> Tuple[Optional[np.ndarray], List[np.ndarray]]:
    """Optical detections with the IR-corrected pixels released to clean."""
    out_score = None
    if score is not None:
        covered = _resize_mask(ir_mask, score.shape[:2])
        out_score = np.where(covered, np.float32(1.0), score).astype(np.float32)
        if not (out_score < 1.0).any():
            out_score = None
    out_hairs = []
    for m in hairs:
        kept = np.where(_resize_mask(ir_mask, m.shape[:2]), 0, m).astype(m.dtype)
        if kept.any():
            out_hairs.append(kept)
    return out_score, out_hairs


def _resize_mask(mask: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    if mask.shape[:2] == tuple(shape):
        return mask > 0
    return negpy_core.resize_nearest(mask.astype(np.uint8), (shape[1], shape[0])) > 0


def preview_takes_unmix(params: WorkspaceConfig) -> bool:
    """Whether a preview source gets the sensor unmix. Triplet composites take each channel
    from its own single-band exposure, so unmixing them would inject crosstalk that was never
    captured; that holds for a stitch with a triplet part too."""
    return not is_rgb_triplet(params.rgbscan) and not stitch_has_triplets(params.stitch)


def precorrect_key(
    source_hash: str, shape: tuple, settings: WorkspaceConfig, skip_flatfield: bool, gain_slices: tuple, source_orientation: int
) -> tuple:
    """Identity of a preview source after flat-field and sensor unmix. Shape and the decode
    tokens are in it: HQ, Linear RAW and a demosaic change re-decode under an unchanged source_hash."""
    return (
        source_hash,
        shape,
        linear_raw_token(settings.process),
        demosaic_token(settings.process.demosaic_preview),
        positive_decode(settings.process),
        skip_flatfield,
        gain_slices,
        source_orientation,
        metadata_lens_corrections(settings),
        ice_token(ice_settings(settings)),
        flatfield_token(settings.flatfield),
        sensor_token(settings.process),
        rgbscan_token(settings.rgbscan),
        stitch_token(settings.stitch),
        hdr_token(settings.hdr),
    )


def precorrect_source(img: ImageBuffer, settings: WorkspaceConfig, gain_slices: tuple = (), source_orientation: int = 1) -> ImageBuffer:
    """Flat-field, then the sensor unmix: the source pre-corrections, before geometry and crop."""
    img = flatfield_source(img, settings, gain_slices, orientation=source_orientation)
    if preview_takes_unmix(settings):
        img = apply_sensor_correction(img, effective_sensor_matrix(settings.process), settings.process.sensor_unmix)
    return img


def read_source_base(img: ImageBuffer, settings: WorkspaceConfig, source_hash: str, source_orientation: int = 1) -> Optional[tuple]:
    """The clear-base read `run_pipeline` would take for a whole-frame preview of `img`, for the prefetch."""
    key = precorrect_key(source_hash, img.shape, settings, False, (), source_orientation)
    found = cached_base_log(key)
    return found if found is not NOT_READ else base_log_for(key, precorrect_source(img, settings, (), source_orientation))


def _bake_keys(source_hash: str, settings: WorkspaceConfig, demosaic: str, has_ir: bool) -> Tuple[str, str, str]:
    """(auto, repair, base) source keys, each holding only what runs ahead of its bakes, so a heal or
    clone stroke re-runs only its own pass. A preview and an export at one demosaic share them."""
    pre = (
        source_hash
        + flatfield_token(settings.flatfield)
        + lens_decode_token(metadata_lens_corrections(settings), settings.flatfield)
        + rgbscan_token(settings.rgbscan)
        + stitch_token(settings.stitch)
        + hdr_token(settings.hdr)
        + linear_raw_token(settings.process)
        + highlight_reconstruction_token(settings.process)
        + highlight_reconstruction_bakes_wb_token(settings.process)
        + sensor_token(settings.process)
        + demosaic_token(demosaic)
        + ice_token(ice_settings(settings))
        + ir_bake_token(settings.retouch, has_ir)
    )
    luma = luma_bake_token(settings.retouch)
    repair = pre + manual_bake_token(settings.retouch) + luma
    return pre + luma, repair, repair + clone_token(settings.retouch)


def repairs_source(retouch: RetouchConfig, has_ir: bool) -> bool:
    """Whether a render repairs defects in its source before it meters."""
    return bool(luma_bake_token(retouch) or ir_bake_token(retouch, has_ir) or manual_bake_token(retouch) or clone_token(retouch))


class _TwoSlotCache:
    """The newest value, plus the one before it while only the key field `resolution` tells them
    apart: a frame's proxy and HQ buffers stay warm across a drag, and another frame drops both."""

    def __init__(self, resolution: int = -1) -> None:
        self._resolution = resolution
        self._entries: List[Tuple[tuple, Any]] = []

    def _source(self, key: tuple) -> list:
        fields = list(key)
        del fields[self._resolution]
        return fields

    def get(self, key: tuple) -> Any:
        """The value under *key*, which becomes the newest, or None."""
        for i, (held, value) in enumerate(self._entries):
            if held == key:
                if i:
                    self._entries.reverse()
                return value
        return None

    def put(self, key: tuple, value: Any) -> None:
        kept = [e for e in self._entries[:1] if self._source(e[0]) == self._source(key)]
        self._entries = [(key, value), *kept]

    def drop_older(self) -> None:
        del self._entries[1:]

    def clear(self) -> None:
        self._entries = []


def _unmix_source(f32_buffer: np.ndarray, params: WorkspaceConfig) -> np.ndarray:
    """The unmix `_load_source_f32(unmix=False)` left out, on the whole source or on one half,
    as the preview unmixes a half alone. Triplets are never unmixed; a stitch holding one
    unmixes its other parts alone."""
    if (is_rgb_triplet(params.rgbscan) and not hdr_active(params.hdr)) or stitch_has_triplets(params.stitch):
        return f32_buffer
    return apply_sensor_correction(f32_buffer, effective_sensor_matrix(params.process), params.process.sensor_unmix)


def _part_params(params: WorkspaceConfig, index: int) -> WorkspaceConfig:
    """Params for stitch part ``index``, carrying that part's own R/G/B exposures.

    Empty ``stitch_triplets`` (composites registered before triplet support) falls back
    to ``params.rgbscan``."""
    triplets = params.stitch.stitch_triplets
    if index >= len(triplets):
        return params
    green, blue = triplets[index]
    rgbscan = (
        RgbScanConfig(enabled=True, green_path=green, blue_path=blue, align=params.stitch.stitch_align)
        if (green and blue)
        else RgbScanConfig()
    )
    return dc_replace(params, rgbscan=rgbscan)


def _search_source(img: np.ndarray, retouch: RetouchConfig) -> Optional[np.ndarray]:
    """``img`` when a search stroke reads it after the bakes, else None: an export then frees it early."""
    return img if any(is_search_stroke(s) for s in retouch.manual_heal_strokes) else None


class ImageProcessor:
    """
    Coordinates multi-backend image processing.
    Seamlessly switches between CPU (DarkroomEngine) and GPU (GPUEngine).
    """

    def __init__(self, use_gpu: bool = True) -> None:
        self.engine_cpu = DarkroomEngine()
        self.engine_gpu: Optional[GPUEngine] = None

        # Last decoded full-res source (decode+flatfield), so a repeat export skips the
        # decode. One entry only, since full-res buffers are large. Read-only downstream.
        self._source_cache_key: Optional[tuple] = None
        self._source_cache_value: Optional[Tuple[np.ndarray, Optional[np.ndarray], str]] = None
        # Decoder XYZ->camera matrix per source path, filled during decode. Small and
        # append-only: one 3x3 per file the session has exported.
        self._cam_xyz_by_path: Dict[str, Tuple[Optional[list], Optional[list]]] = {}

        # Flat-field + sensor-unmix corrected source: full-buffer passes that no
        # creative slider moves.
        self._precorrect_cache = _TwoSlotCache(resolution=1)
        self._meter_memo: Dict[Tuple[str, str], Any] = {}
        # (source and geometry without its warps, meter rect) of the last frame that resolved one.
        self._held_meter_rect: Optional[Tuple[Tuple[str, str], Any]] = None
        self._thin_memo: Dict[Any, Any] = {}
        # (source and what the lift reads but its geometry, lift) of the last frame.
        self._held_lift: Optional[Tuple[tuple, Optional[tuple]]] = None
        self._thin_cache = _TwoSlotCache()

        # Source-space dust detection cache. Geometry is out of the key because strokes are
        # source-normalized, and resolution is out so an export reuses the preview regions.
        self._retouch_detect_key: Optional[tuple] = None
        self._retouch_detect_value: Optional[tuple] = None
        # Threshold-independent stat maps: they survive threshold-slider drags.
        self._dust_stats_key: Optional[tuple] = None
        self._dust_stats_value: Optional[tuple] = None
        # Infrared RAW beside the open preview frame (camera_ir_token), in its bake keys as in an export's.
        self.preview_ir_token = ""
        # IR ratio + gain map at detection scale, keyed on source only so it survives
        # threshold drags. Shared by the attenuation bake and IR detection.
        self._ir_ratio_key: Optional[tuple] = None
        self._ir_ratio_value: Optional[tuple] = None
        # Inpainted source for hairs, keyed on (source+detection params, buffer res)
        # so creative-slider drags reuse it instead of re-inpainting every frame.
        self._hair_cache = _TwoSlotCache()
        # IR-baked source (division + score-weighted fill) and its routed mask, keyed
        # like _hair so creative-slider drags reuse the baked buffer.
        self._ir_recon_cache = _TwoSlotCache()
        # Repaired source for detected specks and for painted strokes. Same keying as
        # _hair: a creative-slider drag reuses the buffer, a new stroke invalidates it
        # through the manual token in source_hash.
        self._luma_cache = _TwoSlotCache()
        self._manual_cache = _TwoSlotCache()
        # Baseline for _manual_bake: painting one more stroke costs that stroke alone. Any change
        # that is not a strict append resets it. Keyed on the input buffer's identity, because
        # source_key hashes the stroke list and so changes on every stroke.
        self._manual_inc_img: Optional[np.ndarray] = None
        self._manual_inc_heal_strokes: tuple = ()
        self._manual_inc_lines: tuple = ()
        self._manual_inc_searched: tuple = ()
        self._manual_inc_threshold: Optional[float] = None
        self._manual_inc_masks: List[np.ndarray] = []
        self._manual_inc_lined: Optional[np.ndarray] = None
        self._manual_inc_out: Optional[np.ndarray] = None
        # Clone cache, keyed on input identity like the manual baseline; a strict append extends it.
        self._clone_img: Optional[np.ndarray] = None
        self._clone_strokes: tuple = ()
        self._clone_out: Optional[np.ndarray] = None
        # (input buffer, amount, result) of the last Grain Reduction in a preview.
        self._grain_cache: Optional[Tuple[np.ndarray, float, np.ndarray]] = None

        # Prefetched export source for the batch worker. The gate serializes the
        # prepare compute: the decode/bake caches above are single-slot.
        self._prepare_gate = threading.Lock()
        self._prepare_slot: Optional[Tuple[tuple, Tuple[np.ndarray, str, str]]] = None

        # Called with a label when a slow uncached step starts, for a UI busy cue. Set by
        # RenderWorker. The caller runs on the render thread, so keep it to a signal emit.
        self.on_slow_step: Optional[Callable[[str], None]] = None

        if use_gpu and APP_CONFIG.use_gpu:
            gpu = GPUDevice.get()
            if gpu.is_available:
                self.engine_gpu = GPUEngine()
                logger.info("ImageProcessor: Acceleration backend ready")
            else:
                logger.warning("ImageProcessor: GPU unavailable, using CPU fallback")

    @property
    def backend_name(self) -> str:
        if self.engine_gpu:
            return self.engine_gpu.gpu.backend_name or "WEBGPU"
        return "CPU"

    @staticmethod
    def _is_flat(settings: WorkspaceConfig) -> bool:
        """Flat (digital-intermediate) renders run on the CPU engine only, so the
        master is numerically exact and never subject to the looser GPU parity."""
        return settings.exposure.render_intent == RenderIntent.FLAT

    def _slow_step(self, label: str) -> None:
        if self.on_slow_step is not None:
            self.on_slow_step(label)

    def _ir_ratio_terms(self, ir_buffer: np.ndarray, img: np.ndarray, source_key: str) -> tuple:
        """Cached (ratio_det, img_det, degenerate, gammas) at detection scale."""
        # Detection follows the buffer it will repair (capped). The score is upsampled onto
        # that buffer, so a coarse detection writes a fat mask and averages over a wide
        # support. See _IR_MAX_UPSAMPLE.
        target = ir_detect_target(max(img.shape[:2]), APP_CONFIG.preview_render_size)
        # Key on the source shape: downsample_ir is deterministic in it, so this
        # discriminates like the detection shape but resolves before the downsample runs.
        # Keying on the result made the second caller repay a full-res erode to build a
        # key it then hit.
        key = (source_key, ir_buffer.shape, target)
        if key == self._ir_ratio_key and self._ir_ratio_value is not None:
            return self._ir_ratio_value
        # Min-preserving, not _downsample_to_long_edge: INTER_AREA averages a sub-pixel
        # hair's dip away. A no-op on the preview path, where preview_ir already arrives
        # min-pooled at this scale.
        ir_det = downsample_ir(np.ascontiguousarray(ir_buffer, dtype=np.float32), target)
        val = ir_ratio(ir_det, _downsample_to_long_edge(img, target))
        self._ir_ratio_key = key
        self._ir_ratio_value = val
        return val

    def _ir_bake(
        self,
        img: np.ndarray,
        ir_buffer: Optional[np.ndarray],
        settings: WorkspaceConfig,
        source_key: str,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], bool, Optional[np.ndarray]]:
        """IR correction baked in source transmittance space before the engine (mirrors
        apply_flatfield; the GPU re-uploads source each frame, so the bake reaches it
        parity-free): division attenuation for semi-transparent dust, score-weighted
        fill for opaque cores. Returns (corrected_img, corrected_mask_or_None, degenerate,
        routed_mask_or_None) — the routed mask goes to _hair_inpaint."""
        ret = settings.retouch
        if self._is_flat(settings) or ir_buffer is None or not ret.ir_dust_remove:
            return img, None, False, None
        # The ratio does not depend on the threshold or the attenuation toggle, so its
        # cache is keyed without the IR token and survives a slider drag.
        ratio_det, img_det, degenerate, gammas = self._ir_ratio_terms(ir_buffer, img, source_key.replace(ir_bake_token(ret, True), ""))
        if degenerate:
            return img, None, True, None
        key = (source_key, round(float(ret.ir_threshold), 6), bool(ret.ir_attenuation), img.shape)
        onset = ir_attenuation_onset(ret.ir_threshold)
        cached = self._ir_recon_cache.get(key)
        if cached is not None:
            out, routed = cached
        else:
            self._slow_step("removing IR dust")
            score_det = ir_defect_score(ratio_det, ir_detect_cutoff(ret.ir_threshold, ret.ir_attenuation), onset)
            out = apply_ir_attenuation(img, ir_gain(ratio_det, img_det, gammas, onset)) if ret.ir_attenuation else img
            out = apply_score_repair(out, score_det)
            routed = route_wide_defects(score_det)
            self._ir_recon_cache.put(key, (out, routed))
        return out, (ratio_det < onset), False, routed

    def _hair_inpaint(self, img: np.ndarray, hair_masks: List[np.ndarray], cache_key: str, label: str = _DUST_STEP) -> np.ndarray:
        """Structure-following inpaint of detected hairs, baked into the source before
        the engine (like _ir_bake; the GPU re-uploads source each frame, so it reaches
        both paths parity-free). Cached per (source+params, resolution)."""
        ckey = (cache_key, img.shape)
        cached = self._hair_cache.get(ckey)
        if cached is not None:
            return cached
        self._slow_step(label)
        out = apply_hair_inpaint(img, hair_masks)
        self._hair_cache.put(ckey, out)
        return out

    def _detect_luma(
        self,
        settings: WorkspaceConfig,
        img: np.ndarray,
        source_key: str,
        detect_buffer: Optional[np.ndarray] = None,
    ) -> Tuple[Optional[np.ndarray], List[np.ndarray]]:
        """Source-space luma dust detection → ``(detection-scale score, hair masks)``.
        ``detect_buffer`` is a min-pooled plane prepared at load for a preview buffer that
        arrives area-averaged; a full-resolution buffer min-pools itself."""
        ret = settings.retouch
        if self._is_flat(settings) or not ret.dust_remove:
            return None, []

        small = detect_buffer if detect_buffer is not None else _detection_downsample(img)
        key = (
            source_key,
            round(float(ret.dust_threshold), 6),
            round(float(ret.dust_hair_threshold), 6),
            int(ret.dust_size),
            exclusion_token(ret),
            settings.process.process_mode,
            small.shape,
        )
        if key == self._retouch_detect_key and self._retouch_detect_value is not None:
            return self._retouch_detect_value

        stats_key = (source_key, int(ret.dust_size), small.shape)
        if stats_key == self._dust_stats_key and self._dust_stats_value is not None:
            stats = self._dust_stats_value
        else:
            stats = compute_dust_stats(small, ret.dust_size)
            self._dust_stats_key = stats_key
            self._dust_stats_value = stats
        score, hair_luma = detect_luma_score(small, ret.dust_threshold, ret.dust_size, stats=stats, hair_threshold=ret.dust_hair_threshold)
        score, hair_luma = drop_exclusions(score, hair_luma, ret.dust_exclusion_strokes)
        value = (score, [hair_luma] if hair_luma is not None else [])
        self._retouch_detect_key = key
        self._retouch_detect_value = value
        return value

    def _luma_bake(self, img: np.ndarray, score: Optional[np.ndarray], cache_key: str, label: str = _DUST_STEP) -> np.ndarray:
        """Detected specks repaired into the linear source, ahead of the meters (mirrors
        _ir_bake). Cached per (source+detection params, resolution)."""
        if score is None:
            return img
        ckey = (cache_key, img.shape)
        cached = self._luma_cache.get(ckey)
        if cached is not None:
            return cached
        self._slow_step(label)
        out = np.asarray(repair_components(img, score))
        self._luma_cache.put(ckey, out)
        return out

    def _manual_bake(
        self,
        img: np.ndarray,
        settings: WorkspaceConfig,
        source_key: str,
        unbaked: Optional[np.ndarray] = None,
        detect_buffer: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Traced scratch lines and painted heals repaired into the linear source. Lines and search
        strokes take the score fill and hair inpaint first; heal strokes then take the PatchMatch
        heal. All hold raw-frame coordinates, so this runs before geometry. ``unbaked`` is the source
        before any repair and ``detect_buffer`` its min-pooled plane: search strokes detect there, so
        preview and export find the same marks. Returns the repaired buffer and the inpainted masks
        for hair_bake_token."""
        ret = settings.retouch
        lines = tuple(getattr(ret, "scratch_lines", []))
        heal_strokes = tuple(ret.manual_heal_strokes)
        dust_spots = tuple(ret.manual_dust_spots)
        threshold = getattr(ret, "scratch_threshold", 0.5)
        if self._is_flat(settings) or not (heal_strokes or dust_spots or lines):
            return img, []
        key = (source_key, img.shape)
        cached = self._manual_cache.get(key)
        if cached is not None:
            return cached

        self._slow_step("repairing dust")
        gate = (img if unbaked is None else unbaked, detect_buffer)
        masks, out = self._manual_bake_incremental(img, heal_strokes, dust_spots, lines, threshold, gate)
        value = (out, masks)
        self._manual_cache.put(key, value)
        return value

    def _clone_bake(self, img: np.ndarray, settings: WorkspaceConfig) -> np.ndarray:
        """The last source bake: a clone copies film that is already clean."""
        strokes = tuple(getattr(settings.retouch, "clone_strokes", ()))
        if self._is_flat(settings) or not strokes:
            return img
        done = self._clone_strokes
        if self._clone_img is img and self._clone_out is not None and strokes[: len(done)] == done:
            if len(strokes) == len(done):
                return self._clone_out
            out = apply_clone_strokes(self._clone_out, strokes[len(done) :])
        else:
            self._slow_step("cloning")
            out = apply_clone_strokes(img, strokes)
        self._clone_img, self._clone_strokes, self._clone_out = img, strokes, out
        return out

    def _grain_bake(self, img: np.ndarray, settings: WorkspaceConfig, full_size: bool) -> Tuple[np.ndarray, str]:
        """Grain Reduction for a preview that holds the source's grain, and its token. After the clones, so copied
        and healed grain goes with the rest."""
        amount = settings.lab.grain_reduction
        if not full_size or amount <= 0.0 or self._is_flat(settings):
            self._grain_cache = None
            return img, ""
        cached = self._grain_cache
        if cached is None or cached[0] is not img or cached[1] != amount:
            cached = self._grain_cache = (img, amount, apply_grain_reduction(img, amount))
        timing.lap("grain")
        return cached[2], grain_token(amount)

    def _thin_bake(self, img: np.ndarray, settings: WorkspaceConfig, source_key: str) -> np.ndarray:
        """The Thin Negatives lift, after every repair so they work on the scan itself."""
        lift = settings.process.thin_lift
        if lift is None:
            return img
        ckey = (source_key, lift, img.shape)
        cached = self._thin_cache.get(ckey)
        if cached is None:
            cached = thin.lift_source(img, lift)
            self._thin_cache.put(ckey, cached)
        return cached

    def _manual_bake_incremental(
        self,
        img: np.ndarray,
        heal_strokes: tuple,
        dust_spots: tuple,
        lines: tuple,
        threshold: float,
        gate: Tuple[np.ndarray, Optional[np.ndarray]],
    ) -> Tuple[List[np.ndarray], np.ndarray]:
        """(inpainted_masks, repaired_buffer) for the current lines, legacy spots and heal strokes.

        Two stages, each keyed on input identity like the clone cache. Lines and search strokes fill
        first with the score repair and structure-following hair inpaint on wide cores. Heal strokes
        then run in order on that clean buffer; strict stroke appends run only the new strokes."""
        searched = tuple(s for s in heal_strokes if is_search_stroke(s))
        heal_strokes = tuple(s for s in heal_strokes if not is_search_stroke(s))
        cached_lined = self._manual_inc_lined
        lines_hit = (
            cached_lined is not None
            and self._manual_inc_img is img
            and self._manual_inc_lines == lines
            and self._manual_inc_searched == searched
            and self._manual_inc_threshold == threshold
        )
        if lines_hit and cached_lined is not None:
            masks, lined = self._manual_inc_masks, cached_lined
        else:
            painted, hair = self._search_score(searched, *gate, img.shape[:2]) if searched else (None, None)
            scores = [s for s in (painted, lines_to_score(img, list(lines), threshold)) if s is not None]
            score = np.minimum(*scores) if len(scores) == 2 else (scores[0] if scores else None)
            # floor=False: a scratch has lost emulsion and reads brighter than the film around
            # it, so its repair must be free to darken. Film-footprint supports: a line score
            # arrives at buffer resolution, where the fine rungs sit at grain scale.
            lined = img if score is None else np.asarray(repair_components(img, score, floor=False, factor=film_scale(img.shape[:2])))
            routed = route_wide_defects(score, budget=None) if score is not None else None
            masks = [m for m in (routed, hair) if m is not None]
            if masks:
                lined = np.asarray(apply_hair_inpaint(lined, masks))

        # Legacy (nx, ny, size) spots run as one-point strokes, ahead of the strokes.
        ordered = tuple(([[nx, ny]], size, 0.0, 0.0) for nx, ny, size in dust_spots) + heal_strokes
        done = self._manual_inc_heal_strokes
        if lines_hit and self._manual_inc_out is not None and ordered[: len(done)] == done:
            out = self._manual_inc_out if len(ordered) == len(done) else apply_heal_strokes(self._manual_inc_out, ordered[len(done) :])
        else:
            out = apply_heal_strokes(lined, ordered) if ordered else lined

        self._manual_inc_img = img
        self._manual_inc_lines = lines
        self._manual_inc_searched = searched
        self._manual_inc_threshold = threshold
        self._manual_inc_masks = masks
        self._manual_inc_lined = lined
        self._manual_inc_heal_strokes = ordered
        self._manual_inc_out = out
        return masks, out

    @staticmethod
    def _search_score(
        strokes: tuple, unbaked: np.ndarray, detect_buffer: Optional[np.ndarray], shape: Tuple[int, int]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """(score at ``shape``, hair mask) of the marks under the search strokes."""
        pooled = detect_buffer if detect_buffer is not None else _detection_downsample(unbaked)
        h, w = pooled.shape[:2]
        averaged = (
            unbaked if unbaked.shape[:2] == (h, w) else negpy_core.resize_area(np.ascontiguousarray(unbaked, dtype=np.float32), (w, h))
        )
        score, hair = paint_to_score(pooled, strokes, averaged)
        if score is not None and score.shape[:2] != shape:
            score = negpy_core.resize_linear(score, (shape[1], shape[0]))
        return score, hair

    def _meter_rect(
        self, img: np.ndarray, settings: WorkspaceConfig, source_key: str, hold: bool
    ) -> Tuple[WorkspaceConfig, Optional[MeterBox]]:
        """_resolve_meter_rect. With `hold`, a frame that differs only by its warps keeps the last rect,
        and reports nothing to freeze."""
        if not _uses_meter_rect(settings):
            self._held_meter_rect = None
            return settings, None
        proc = settings.process
        still = dc_replace(settings.geometry, fine_rotation=0.0, converge_v=0.0, converge_h=0.0, distortion_k1=0.0)
        # A drag on a high resolution preview renders its smaller copy.
        still_key = without_size(source_key), meter_detection_key(still, img.shape)
        held = self._held_meter_rect
        if hold and held is not None and held[0] == still_key:
            rect = held[1]
            stale = invalidate_local_bounds(proc) if rect != proc.meter_rect else {}
            return dc_replace(settings, process=dc_replace(proc, meter_rect=rect, **stale)), None
        settings, resolved = _resolve_meter_rect(img, settings, self._meter_memo, source_key)
        self._held_meter_rect = (still_key, settings.process.meter_rect)
        return settings, resolved

    def _thin_lift(self, img: np.ndarray, settings: WorkspaceConfig, source_key: str, hold: bool) -> WorkspaceConfig:
        """_resolve_thin_lift. With `hold`, a frame that differs only by its warps keeps the last lift."""
        proc = settings.process
        controls = tuple(getattr(proc, name) for name in ("film_base", "thin_reference", *THIN_FIELDS))
        key = (*held_meter_key(settings, source_key), *controls)
        held = self._held_lift
        if hold and held is not None and held[0] == key and thin.applies(proc) and not proc.is_local_initialized:
            return settings if held[1] == proc.thin_lift else dc_replace(settings, process=dc_replace(proc, thin_lift=held[1]))
        settings = _resolve_thin_lift(img, settings, self._thin_memo, source_key)
        self._held_lift = (key, settings.process.thin_lift)
        return settings

    def held_readings(self) -> tuple:
        """What a drag of the photo on the canvas holds, for `hold_readings` after other renders."""
        engine = self.engine_gpu
        return (self._held_meter_rect, self._held_lift), engine, None if engine is None else (engine._analysis_cache, engine._clip_cache)

    def hold_readings(self, held: tuple) -> None:
        (self._held_meter_rect, self._held_lift), engine, readings = held
        if engine is not None:
            engine._analysis_cache, engine._clip_cache = readings

    def _precorrected(
        self, img: ImageBuffer, settings: WorkspaceConfig, pre_key: tuple, gain_slices: tuple, source_orientation: int
    ) -> ImageBuffer:
        """`precorrect_source`, cached under its `precorrect_key`."""
        cached = self._precorrect_cache.get(pre_key)
        if cached is not None:
            return cached
        done = precorrect_source(img, settings, gain_slices, source_orientation)
        # Both no-op'd: caching would pin a second reference to the same buffer.
        if done is not img:
            self._precorrect_cache.put(pre_key, done)
        return done

    def _bake_repairs(
        self,
        img: ImageBuffer,
        settings: WorkspaceConfig,
        auto_hash: str,
        repair_hash: str,
        ir_buffer: Optional[np.ndarray],
        detect_buffer: Optional[np.ndarray],
    ) -> Tuple[ImageBuffer, Optional[np.ndarray], bool, Optional[np.ndarray], List[np.ndarray]]:
        """Every defect repair, in order, each from its cache where it can: (repaired buffer, IR mask, IR degenerate,
        dust score, hair masks). The caller holds `_prepare_gate`."""
        orig_ret = settings.retouch
        unbaked = _search_source(img, orig_ret)
        img, ir_corrected_mask, ir_degenerate, ir_routed = self._ir_bake(img, ir_buffer, settings, auto_hash)
        timing.lap("IR repair")

        detected_dust, hair_masks = self._detect_luma(settings, img, auto_hash, detect_buffer)
        if ir_corrected_mask is not None and (detected_dust is not None or hair_masks):
            # What IR already repaired is not repaired again from the visible.
            detected_dust, hair_masks = _without_ir(detected_dust, hair_masks, ir_corrected_mask)
        dust_label = _dust_step_label(orig_ret)
        timing.lap("dust detect")
        auto_hairs = hair_masks + ([] if ir_routed is None else [ir_routed])
        img = self._luma_bake(img, detected_dust, auto_hash + hair_bake_token(orig_ret), dust_label)
        timing.lap("dust repair")
        if auto_hairs:
            img = self._hair_inpaint(img, auto_hairs, auto_hash + hair_bake_token(orig_ret), dust_label)
        timing.lap("hair repair")
        img, manual_routed = self._manual_bake(img, settings, repair_hash, unbaked, detect_buffer)
        timing.lap("heal")
        img = self._clone_bake(img, settings)
        timing.lap("clone")
        if ir_routed is not None or manual_routed:
            hair_masks = auto_hairs + manual_routed  # never mutate the cached list
        return img, ir_corrected_mask, ir_degenerate, detected_dust, hair_masks

    def proof_source(
        self,
        img: ImageBuffer,
        settings: WorkspaceConfig,
        source_hash: str,
        print_edge: float,
        ir_buffer: Optional[np.ndarray] = None,
        detect_buffer: Optional[np.ndarray] = None,
        gain_slices: tuple = (),
        source_orientation: int = 1,
        full_size: bool = False,
    ) -> Optional[ProofSource]:
        """*img* pre-corrected and repaired as `run_pipeline` renders it, averaged down until its print is *print_edge*
        px long, with its `crop_window`, if that saves enough. None for a photo no larger than the print. The repairs
        run at full size, so the frame on the canvas keeps its own in the caches."""
        h, w = img.shape[:2]
        if max(h, w) <= print_edge:
            return None
        pre_key = precorrect_key(source_hash, img.shape, settings, False, gain_slices, source_orientation)
        img = self._precorrected(img, settings, pre_key, gain_slices, source_orientation)
        auto_hash, repair_hash, base_hash = _bake_keys(source_hash, settings, settings.process.demosaic_preview, ir_buffer is not None)
        with self._prepare_gate:
            img = self._bake_repairs(img, settings, auto_hash, repair_hash, ir_buffer, detect_buffer)[0]
            img, grain = self._grain_bake(img, settings, full_size)
        base_hash += grain
        # Before the canvas's first render has frozen them, the small copy would find others.
        settings, _ = _resolve_armed_autocrop(img, settings)
        settings, _ = _resolve_meter_rect(img, settings, self._meter_memo, base_hash)
        geometry = settings.geometry
        turned = (w, h) if geometry.rotation % 4 in (1, 3) else (h, w)
        y1, y2, x1, x2 = crop_roi(geometry, turned, render_scale_factor(img.shape)) or (0, turned[0], 0, turned[1])
        scale = print_edge / max(1, y2 - y1, x2 - x1)
        if scale < 1.0:
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            img = negpy_core.resize_area(np.ascontiguousarray(img, dtype=np.float32), size)
            # Sharpening counts in pixels, and the canvas sharpens the full size.
            settings = dc_replace(settings, lab=dc_replace(settings.lab, sharpen_radius=settings.lab.sharpen_radius * scale))
            if _uses_meter_rect(settings):  # the rounded size can have another aspect
                key = meter_detection_key(geometry, img.shape)
                settings = dc_replace(settings, process=dc_replace(settings.process, meter_key=key))
        return ProofSource(img, base_hash + "\x00proof", settings, crop_window(img, settings))

    def run_pipeline(
        self,
        img: ImageBuffer,
        settings: WorkspaceConfig,
        source_hash: str,
        render_size_ref: float,
        metrics: Optional[Dict[str, Any]] = None,
        prefer_gpu: bool = True,
        readback_metrics: bool = True,
        ir_buffer: Optional[np.ndarray] = None,
        detect_buffer: Optional[np.ndarray] = None,
        crop_preview_full: bool = False,
        rotation_view: bool = False,
        wants_uv_grid: bool = True,
        skip_flatfield: bool = False,
        source_baked: bool = False,
        cam_xyz: Optional[list] = None,
        camera_wb: Optional[list] = None,
        cache_stages: bool = True,
        gain_slices: tuple = (),
        source_orientation: int = 1,
        hold_meter: bool = False,
        film_base: Optional[tuple] = None,
        wants_fade_grid: bool = False,
        interactive_scopes: Optional[frozenset[str]] = None,
        displayed_output: Any = None,
        displayed_moved: bool = False,
        scope_lut: Optional[np.ndarray] = None,
        tiled_to_texture: bool = False,
        full_size: bool = False,
        window: Optional[CropWindow] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Runs the pipeline; returns the result (ndarray or GPUTexture) and metrics. A tiled frame is an
        ndarray unless ``tiled_to_texture``, for a caller that shows it from the GPU. ``source_baked``:
        *img* already holds every source repair. ``full_size``: *img* holds the source's own grain,
        so Grain Reduction applies. ``skip_flatfield``: *img* is already flat-fielded.
        ``hold_meter``: mid-drag, a change of rotation, tilt, swing or distortion keeps the last readings.
        ``gain_slices`` and ``source_orientation``: the ``slice_half`` cuts and the EXIF orientation
        of *img*, for the flat-field gain. ``window``: `crop_window` of *img*, which the GPU then draws alone."""
        # Flat-field is a source pre-correction, before geometry and crop. Folding its token
        # into source_hash invalidates the engine cache when it changes. Stitch buffers arrive
        # per-part flat-fielded, because correcting the composite canvas as one frame would
        # stretch the gain map across the seam. Shape is in the key: HQ re-decodes the same
        # file larger under an unchanged source_hash.
        pre_key = precorrect_key(source_hash, img.shape, settings, skip_flatfield, gain_slices, source_orientation)
        # skip_flatfield buffers come from _load_source_f32 or proof_source, which already applied both.
        if not skip_flatfield:
            img = self._precorrected(img, settings, pre_key, gain_slices, source_orientation)
        timing.lap("flat-field/unmix")
        source_base = NOT_READ
        if film_base is None and render_path(settings.process) is RenderPath.PRINT:
            # A drag on a high resolution preview renders its smaller copy, and the film has one base.
            if interactive_scopes is not None:
                source_base = base_log_at_other_size(pre_key)
            if source_base is NOT_READ:
                source_base = base_log_for(pre_key, img) if readback_metrics and cache_stages else cached_base_log(pre_key)
        timing.lap("base read")
        h_orig, w_cols = img.shape[:2]
        # Fold the buffer resolution into source_hash: toggling HQ re-decodes the same file
        # at full resolution with unchanged settings, so without this the engine cache
        # reports "nothing changed" and returns the stale low-res render.
        auto_hash, repair_hash, base_hash = _bake_keys(
            source_hash + self.preview_ir_token, settings, settings.process.demosaic_preview, ir_buffer is not None
        )

        # Bake the IR correction before detection so meters/stats see the corrected buffer.
        # Gated: the bake caches are single-slot and the export prefetch bakes on a helper thread.
        want_ir = settings.retouch.ir_dust_remove and ir_buffer is not None and not self._is_flat(settings)
        ir_corrected_mask, ir_degenerate = None, False
        detected_dust: Optional[np.ndarray] = None
        hair_masks: List[np.ndarray] = []
        with self._prepare_gate:
            timing.lap("wait for prefetch")
            # The bake caches key on settings, not on the buffer: on a baked source a lookup can hit
            # the export's own entry and return a stage from before the heals, so no bake runs.
            if not source_baked:
                img, ir_corrected_mask, ir_degenerate, detected_dust, hair_masks = self._bake_repairs(
                    img, settings, auto_hash, repair_hash, ir_buffer, detect_buffer
                )
                img, grain = self._grain_bake(img, settings, full_size)
                base_hash += grain
            hair_token = hair_bake_token(settings.retouch) if hair_masks else ""

        source_hash = base_hash + hair_token + size_token(w_cols, h_orig) + _camera_token(cam_xyz, camera_wb)

        scale_factor = render_scale_factor(img.shape)

        settings, resolved_crop = _resolve_armed_autocrop(img, settings)
        settings, resolved_meter = self._meter_rect(img, settings, source_hash, hold_meter)
        if self.engine_gpu and not hold_meter:
            self.engine_gpu.drop_held_meter(settings.geometry)
        timing.lap("auto crop/meter area")
        if source_baked:
            # The source hash leaves out bakes that a baked source holds, so nothing is kept under it.
            settings = _resolve_thin_lift(img, settings)
            img = _lifted(img, settings)
        else:
            settings = self._thin_lift(img, settings, source_hash, hold_meter)
            with self._prepare_gate:
                img = self._thin_bake(img, settings, source_hash)
        source_hash += thin.lift_token(settings.process)
        timing.lap("thin negative")

        context = PipelineContext(
            scale_factor=scale_factor,
            original_size=(h_orig, w_cols),
            process_mode=settings.process.process_mode,
            crop_preview_full=crop_preview_full,
            wants_uv_grid=wants_uv_grid,
            cam_xyz=cam_xyz,
            camera_wb=camera_wb,
            cache_stages=cache_stages,
            readback_metrics=readback_metrics,
            wants_fade_grid=wants_fade_grid,
        )
        if metrics:
            context.metrics.update(metrics)
        if film_base is not None:
            context.metrics["film_base"] = tuple(film_base)
        if source_base is not NOT_READ:
            context.metrics["source_base_log"] = source_base
        # The crop this render detected, for the controller to freeze into the edit. The key
        # rides along so a freeze that lands after the user moved on is discarded.
        if resolved_crop is not None:
            context.metrics["autocrop_resolved"] = resolved_crop
            context.metrics["autocrop_geometry"] = settings.geometry
        if resolved_meter is not None:
            context.metrics["meter_resolved"] = resolved_meter
        # Overlay data, written even when empty: the controller merges metrics into the last
        # frame's, so an absent key keeps the previous frame's marks.
        dust_mask = detected_dust < 1.0 if detected_dust is not None else None
        context.metrics["detected_dust_mask"] = dust_mask
        context.metrics["hair_inpaint_masks"] = hair_masks
        context.metrics["ir_corrected_mask"] = ir_corrected_mask
        # The B&W/Kodachrome guard.
        if want_ir:
            context.metrics["ir_degenerate"] = ir_degenerate
        # Read-out of how much of the scan each route rewrote. Costs a reduction per live
        # mask; a scan with nothing repaired passes None and costs nothing.
        context.metrics["repair_fractions"] = repair_coverage(
            ir_corrected_mask if want_ir else None,
            dust_mask,
            hair_masks,
        )

        if self._is_flat(settings):
            prefer_gpu = False

        if window is not None and window.geometry != settings.geometry:
            window = None  # cut for another crop
        if window is not None and settings.process.thin_lift is not None:
            window = window._replace(pixels=thin.lift_source(window.pixels, settings.process.thin_lift))
        drawn = img if window is None else window.pixels
        needs_tiling = bool(prefer_gpu and self.engine_gpu and self.engine_gpu.requires_tiling(drawn, settings, render_size_ref))
        if needs_tiling and crop_preview_full:
            prefer_gpu = False

        if prefer_gpu and self.engine_gpu:
            try:
                with timing.step("GPU"):
                    if needs_tiling:
                        processed, gpu_metrics = self.engine_gpu.process(
                            img,
                            settings,
                            scale_factor=scale_factor,
                            readback_metrics=readback_metrics,
                            source_hash=source_hash,
                            analysis_source_hash=source_hash,
                            cam_xyz=cam_xyz,
                            camera_wb=camera_wb,
                            film_base=film_base,
                            source_base_log=source_base,
                            memory_bounded=True,
                            render_size_ref=render_size_ref,
                            tiled_to_texture=tiled_to_texture,
                            scope_lut=scope_lut,
                        )
                    else:
                        self.engine_gpu.evict_stale_textures(destroy=False)
                        processed, gpu_metrics = self.engine_gpu.process_to_texture(
                            img,
                            settings,
                            scale_factor=scale_factor,
                            render_size_ref=render_size_ref,
                            readback_metrics=readback_metrics,
                            source_hash=source_hash,
                            analysis_source_hash=source_hash,
                            cam_xyz=cam_xyz,
                            camera_wb=camera_wb,
                            hold_meter=hold_meter,
                            film_base=film_base,
                            source_base_log=source_base,
                            full_frame=crop_preview_full,
                            film_view=rotation_view,
                            interactive_scopes=interactive_scopes,
                            displayed_output=displayed_output,
                            displayed_moved=displayed_moved,
                            scope_lut=scope_lut,
                            window=window,
                        )
                context.metrics.update(gpu_metrics)
                return processed, _with_thin_metrics(context.metrics, settings)
            except Exception:
                logger.exception("Hardware acceleration failed, falling back to CPU")
                self.engine_gpu.cleanup(collect=False)
                context.metrics["gpu_fallback"] = True

        with timing.step("CPU"):
            processed = self.engine_cpu.process(img, settings, source_hash, context)
        return processed, _with_thin_metrics(context.metrics, settings)

    def shrunk_frame(self, frame: GPUTexture) -> np.ndarray:
        """Host pixels of a rendered frame for its thumbnail, no larger than a preview."""
        assert self.engine_gpu is not None
        return self.engine_gpu.read_shrunk(frame, APP_CONFIG.preview_render_size)

    def buffer_to_pil(self, buffer: Any, settings: WorkspaceConfig, bit_depth: int = 8) -> Image.Image:
        """Converts float32 buffer to calibrated PIL Image."""
        if not isinstance(buffer, np.ndarray):
            raise ValueError(tr("Direct GPU textures cannot be converted to PIL without readback."))

        t = settings.toning
        # Any toner or split tint makes a B&W print chromatic, so collapsing to a single
        # luma plane here would discard the toning.
        is_toned = (
            t.selenium_strength != 0.0
            or t.sepia_strength != 0.0
            or t.gold_strength != 0.0
            or t.blue_strength != 0.0
            or t.copper_strength != 0.0
            or t.vanadium_strength != 0.0
            or t.shadow_tint_strength != 0.0
            or t.highlight_tint_strength != 0.0
            # A Sabattier print is plain silver; lith and cyanotype carry their own color.
            or (
                settings.process.process_mode == ProcessMode.BW
                and settings.altproc.alt_process not in (AltProcess.NONE, AltProcess.SABATTIER)
            )
        )
        is_bw = is_mono(settings.process) and not is_toned

        if is_bw:
            img_int = float_to_uint_luma(np.ascontiguousarray(buffer), bit_depth=bit_depth)
            return Image.fromarray(img_int)

        if bit_depth == 8:
            return Image.fromarray(float_to_uint8(buffer))
        elif bit_depth == 16:
            if buffer.ndim == 2 or (buffer.ndim == 3 and buffer.shape[2] == 1):
                return Image.fromarray(float_to_uint16(buffer))
            return Image.fromarray(float_to_uint8(buffer))
        raise ValueError(tr("Unsupported bit depth: {value}", value=bit_depth))

    def _decode_sensor_rgb(
        self,
        file_path: str,
        linear_raw: bool,
        fast: bool = False,
        wb_override: Optional[Sequence[float]] = None,
        demosaic: str = DemosaicMode.AUTO,
        positive_decode: str = "",
        highlight_mode: int = 0,
        bake_camera_wb: bool = False,
        load_ir: bool = True,
        ice: Optional[IceSettings] = None,
        as_float32: bool = False,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Decode one RAW to sensor-native (output_color=raw), linear RGB.

        `fast` decodes at the reduced size of the PreviewManager fast path (`fast_postprocess`).
        `wb_override` decodes on another file's white balance: the frames of one bracket share a scale,
        and the as-shot multipliers differ per frame on a camera in auto white balance.
        `highlight_mode` is libraw's reconstruction level, resolved by the caller
        (`effective_highlight_reconstruction`). A non-Clip mode scales the decode against its widest
        channel multiplier, which `bright` offsets (`highlight_reconstruction_bright_gain`).
        `bake_camera_wb` applies the file's white balance on a `linear_raw` decode
        (`highlight_reconstruction_bakes_wb`), because reconstruction's clip thresholds read the decode's
        multipliers. `wb_override` wins over it.
        `as_float32` writes normalized float32 directly instead of an intermediate uint16 buffer.

        Returns (rgb, loader_metadata): uint16 from a camera RAW or a linear 16-bit source (unless
        `as_float32` is True), float32 in [0, 1] from any other source.
        """
        ctx_mgr, metadata = loader_factory.get_loader(
            file_path, linear_raw=linear_raw, positive_decode=positive_decode, load_ir=load_ir, ice=ice
        )
        with ctx_mgr as raw:
            algo = get_best_demosaic_algorithm(raw, demosaic)
            # Read before postprocess: camera_whitebalance is sensor metadata, unaffected by it,
            # and highlight_reconstruction_bright_gain needs it ahead of the postprocess call.
            camera_wb = camera_wb_multipliers(raw, file_path)
            if wb_override is not None:
                # rawpy's user_wb is [R, G, B, G2]; camera_wb_multipliers only ever supplies
                # [R, G, B], so pad with G2=G rather than pass rawpy a length it rejects.
                user_wb: Optional[list] = list(wb_override)
                if len(user_wb) == 3:
                    user_wb.append(user_wb[1])
                use_camera_wb_flag = False
                wb_for_gain: Optional[Sequence[float]] = user_wb
            elif decodes_camera_wb(raw, bake_camera_wb or not linear_raw, file_path):
                user_wb = None
                use_camera_wb_flag = True
                wb_for_gain = camera_wb
            else:
                user_wb = [1, 1, 1, 1]
                use_camera_wb_flag = False
                wb_for_gain = None
            decode = fast_postprocess if fast else postprocess_f32 if as_float32 else postprocess
            # NonStandardFileWrapper has no camera calibration to read; its postprocess ignores user_sat anyway.
            user_sat = None if isinstance(raw, NonStandardFileWrapper) else _user_sat(raw)
            rgb = decode(
                raw,
                file_path,
                gamma=(1, 1),
                no_auto_bright=True,
                adjust_maximum_thr=0.0,  # fixed white level, never the frame's own max
                user_sat=user_sat,  # calibrated linearity limit, not the format's generic max
                use_camera_wb=use_camera_wb_flag,
                user_wb=user_wb,
                output_bps=16,
                output_color=rawpy.ColorSpace.raw,
                demosaic_algorithm=algo,
                user_flip=0,
                highlight_mode=highlight_mode,
                bright=highlight_reconstruction_bright_gain(wb_for_gain, highlight_mode),
            )
            rgb = ensure_rgb(rgb)
            if as_float32:
                rgb = uint16_to_float32(rgb)
            # Sensor-native decode leaves the buffer in camera primaries, and the
            # transparency transfer needs the matrix to reach the working space.
            metadata["cam_xyz"] = camera_xyz_matrix(raw)
            metadata["camera_wb"] = camera_wb
        return rgb, metadata

    def _load_source_f32(
        self, file_path: str, params: WorkspaceConfig, fast_decode: bool = False, unmix: bool = True
    ) -> Tuple[np.ndarray, Optional[np.ndarray], str]:
        """Decode a source file to a flatfield-corrected, EXIF-oriented float32 buffer → (f32, ir, source color space). A
        stitch replays the registration in ``params.stitch``, each part with its own rgbscan config. ``unmix=False`` leaves
        out the sensor unmix that `_unmix_source` applies to the whole buffer."""
        is_triplet = is_rgb_triplet(params.rgbscan) or stitch_has_triplets(params.stitch)
        # Narrowband triplet channels don't survive half_size CFA binning.
        fast_decode = fast_decode and not is_triplet

        try:
            mtime = os.path.getmtime(file_path)
        except OSError:
            mtime = 0.0
        cache_key = (
            file_path,
            mtime,
            lens_decode_token(metadata_lens_corrections(params), params.flatfield),
            effective_linear_raw(params.process),
            positive_decode(params.process),
            effective_highlight_reconstruction(params.process),
            highlight_reconstruction_bakes_wb(params.process),
            rgbscan_token(params.rgbscan),
            stitch_token(params.stitch),
            hdr_token(params.hdr),
            flatfield_token(params.flatfield),
            sensor_token(params.process),
            demosaic_token(params.process.demosaic_export),
            fast_decode,
            unmix,
            params.retouch.ir_dust_remove,
            camera_ir_token(file_path, *params.stitch.stitch_paths),
            ice_token(ice_settings(params)),
        )
        if cache_key == self._source_cache_key and self._source_cache_value is not None:
            return self._source_cache_value

        if params.stitch.stitch_enabled and params.stitch.stitch_paths:
            # libraw/tifffile release the GIL, so the parts decode concurrently.
            all_paths = (file_path, *params.stitch.stitch_paths)
            # The sensor unmix reads the film base from the frame, so a stitch is unmixed once,
            # assembled, or each part would read its own base.
            whole = not stitch_has_triplets(params.stitch)
            with ThreadPoolExecutor(max_workers=min(3, len(all_paths))) as pool:
                decoded = list(
                    pool.map(
                        lambda ip: self._decode_oriented_f32(ip[1], _part_params(params, ip[0]), fast_decode, unmix=not whole),
                        enumerate(all_paths),
                    )
                )
            parts = [f32 for f32, _ir, _cs in decoded]
            irs = [ir for _f32, ir, _cs in decoded]
            source_cs = decoded[0][2]
            f32_buffer, ir_full = stitch_composite(parts, irs, params.stitch)
            if whole and unmix:
                f32_buffer = _unmix_source(f32_buffer, params)
            result = (f32_buffer, ir_full, source_cs)
        else:
            result = self._decode_oriented_f32(file_path, params, fast_decode, unmix=unmix)

        self._source_cache_key = cache_key
        self._source_cache_value = result
        return result

    def _decode_oriented_f32(
        self,
        file_path: str,
        params: WorkspaceConfig,
        fast_decode: bool = False,
        wb_override: Optional[Sequence[float]] = None,
        unmix: bool = True,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], str]:
        """Single-file decode tail: sensor RGB -> float32 -> EXIF orientation -> flatfield.

        Stitch registration is estimated on buffers produced here, so any decode
        the transforms are replayed against must come through here too.

        `wb_override` decodes on another file's white balance. The bracket merge below
        pins its own frames, but the *solve* reaches this method one frame at a time with
        `hdr` cleared, so it cannot: it passes the pin in from outside.
        """
        linear_raw = effective_linear_raw(params.process)
        highlight_mode = effective_highlight_reconstruction(params.process)
        bake_wb = highlight_reconstruction_bakes_wb(params.process)
        demosaic = params.process.demosaic_export
        rgbcfg = params.rgbscan
        ice = ice_settings(params)
        # A bracket wins over a triplet. The UI refuses the two together, and the export
        # decode branches in this order, so an asset carrying both must not assemble
        # differently on the two paths.
        is_triplet = is_rgb_triplet(rgbcfg) and not hdr_active(params.hdr)

        decoded: Dict[str, np.ndarray] = {}
        if is_triplet:
            demosaic = triplet_demosaic(demosaic)
            # Each exposure is a single narrowband channel: only one raw channel carries real
            # signal, and a WB gain applied to it corrects nothing, since there is no scene
            # spanning the spectrum for it to describe. Unlike the bracket merge below, which
            # pins every frame to one WB because they share one real scene white balance to
            # agree on, a triplet has none to agree on even if every frame's gains matched.
            for label, path in (("green", rgbcfg.green_path), ("blue", rgbcfg.blue_path)):
                if not os.path.exists(path):
                    raise FileNotFoundError(tr("RGB-scan {value} exposure not found: {value1}", value=label, value1=path))
            siblings = [p for p in dict.fromkeys((rgbcfg.green_path, rgbcfg.blue_path)) if p != file_path]
            with ThreadPoolExecutor(max_workers=1 + len(siblings)) as pool:
                primary_future = pool.submit(
                    self._decode_sensor_rgb,
                    file_path,
                    linear_raw,
                    fast=fast_decode,
                    wb_override=_NEUTRAL_WB,
                    demosaic=demosaic,
                    positive_decode=positive_decode(params.process),
                    highlight_mode=highlight_mode,
                )
                decoded = dict(
                    zip(
                        siblings,
                        pool.map(
                            lambda p: self._decode_sensor_rgb(
                                p,
                                linear_raw,
                                wb_override=_NEUTRAL_WB,
                                demosaic=demosaic,
                                positive_decode=positive_decode(params.process),
                                highlight_mode=highlight_mode,
                            )[0],
                            siblings,
                        ),
                    )
                )
                rgb, metadata = primary_future.result()
        else:
            rgb, metadata = self._decode_sensor_rgb(
                file_path,
                linear_raw,
                fast=fast_decode,
                wb_override=wb_override,
                demosaic=demosaic,
                positive_decode=positive_decode(params.process),
                highlight_mode=highlight_mode,
                bake_camera_wb=bake_wb,
                load_ir=params.retouch.ir_dust_remove,
                ice=ice,
                as_float32=not hdr_active(params.hdr),
            )
        # No embedded profile (scanner-raw linear, sensor-native RAW) means the buffer is
        # already in the working space, so "Same as Source" exports without converting.
        source_cs = str(metadata.get("color_space") or WORKING_COLOR_SPACE)
        # Memoized rather than returned: several callers unpack the 3-tuple positionally,
        # and only the export render and the bracket solve need this. None for a triplet:
        # its as-shot camera_wb is one narrowband exposure's gain, not a scene white balance
        # the assembled frame has, so it must never reach the capture-matrix fold downstream
        # (see camera_to_working_matrix) — not even the primary's alone, and not a value all
        # three exposures happened to share.
        self._cam_xyz_by_path[file_path] = (metadata.get("cam_xyz"), None if is_triplet else metadata.get("camera_wb"))
        # ICE has cleaned the source already, or has said why it could not: no other repair stands in.
        ir_full = None if metadata.get("ice_status") else metadata.get("ir")

        if is_triplet:
            # Merged in float, as the preview merges: the align's cubic warp overshoots the
            # sensor ceiling, and a cast of the merge back to uint16 wraps it to black.
            def _decode(path: str) -> np.ndarray:
                return uint16_to_float32(rgb if path == file_path else decoded[path])

            f32_buffer = merge_rgb_triplet(_decode, file_path, rgbcfg.green_path, rgbcfg.blue_path, align=rgbcfg.align)
        elif hdr_active(params.hdr):
            # Merged straight to float32: the recovered detail sits below the reference
            # exposure's quantization step, so a uint16 round-trip would discard it. This
            # runs before flat-field and the sensor unmix, both applied below. The decode
            # pins the white level (adjust_maximum_thr=0.0), so saturation is exactly 1.0
            # and the merge's exclusion threshold means what it says. A gain map applied
            # first moves that point and skews the weights.
            #
            # Every frame decodes on the reference's white balance, never its own. The
            # transfer path already decodes neutral, but it is pinned here anyway, because
            # a bracket whose frames sit on different white balances solves wrong ratios
            # and reports nothing. An active reconstruction bakes the reference's real white
            # balance in (see highlight_reconstruction_bakes_wb), so siblings pin to that too.
            bracket_wb = metadata.get("camera_wb") if (bake_wb or not linear_raw) else None
            # fast_decode must ride along: a half-size primary against full-size
            # siblings is a shape mismatch, not just a slow merge.
            hdr_siblings = [p for p in dict.fromkeys(params.hdr.hdr_paths) if p != file_path]
            with ThreadPoolExecutor(max_workers=min(3, max(1, len(hdr_siblings)))) as pool:
                hdr_decoded = dict(
                    zip(
                        hdr_siblings,
                        pool.map(
                            lambda p: self._decode_sensor_rgb(
                                p,
                                linear_raw,
                                fast=fast_decode,
                                wb_override=bracket_wb,
                                demosaic=demosaic,
                                positive_decode=positive_decode(params.process),
                                highlight_mode=highlight_mode,
                            )[0],
                            hdr_siblings,
                        ),
                    )
                )
            f32_buffer = merge_bracket(
                lambda p: rgb if p == file_path else hdr_decoded[p],
                file_path,
                params.hdr,
            )
        else:
            f32_buffer = uint16_to_float32(rgb)

        if ir_full is not None and ir_full.shape[:2] != f32_buffer.shape[:2]:
            # Defensive: no current IR carrier half-sizes, but a mismatched plane must be
            # rescaled or the IR bake skips it. Routed through downsample_ir, not
            # INTER_AREA, so a sub-pixel hair keeps its dip.
            ih, iw = f32_buffer.shape[:2]
            ir_full = downsample_ir(ir_full, max(ih, iw), dims=(iw, ih))

        orientation = metadata.get("orientation", 1)
        f32_buffer = apply_exif_orientation(f32_buffer, orientation)
        if ir_full is not None:
            ir_full = apply_exif_orientation(ir_full, orientation)
        elif params.retouch.ir_dust_remove:
            # Before the lens warp: the two shots match as the camera took them.
            ir_full = load_camera_ir(file_path, f32_buffer, orientation)
            if ir_full is not None:
                ir_full = warp_camera_ir(ir_full, metadata, metadata_lens_corrections(params))
        if metadata_lens_corrections(params):
            f32_buffer = prepare_lens_source(f32_buffer, metadata, params.flatfield, metadata_lens_corrections(params))
        else:
            f32_buffer = apply_flatfield(f32_buffer, params.flatfield, orientation=orientation)
        if unmix and not is_triplet:
            f32_buffer = apply_sensor_correction(f32_buffer, effective_sensor_matrix(params.process), params.process.sensor_unmix)
        return f32_buffer, ir_full, source_cs

    def camera_wb_for(self, file_path: str) -> Optional[Sequence[float]]:
        """As-shot multipliers of a file this processor has already decoded, else None.

        Read from the decode memo rather than re-opening the RAW. The bracket solve uses it
        to put every frame on one file's white balance, the way `merge_bracket` does.
        """
        return self._cam_xyz_by_path.get(file_path, (None, None))[1]

    @staticmethod
    def _slice_half_source(
        f32_buffer: np.ndarray,
        ir_full: Optional[np.ndarray],
        half: int,
        split_x: float,
        crop_rect: Optional[tuple[float, float, float, float]] = None,
        gutter_thickness: float = 0.0,
        split_axis: str = "x",
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Slice a decoded source down to one half-frame; copies so the shared
        per-file decode cache is never mutated downstream. No-op when half == 0."""
        if not half:
            return f32_buffer, ir_full
        from negpy.services.assets.half_frame import slice_half

        f32_buffer = np.ascontiguousarray(
            slice_half(f32_buffer, half, split_x, crop_rect=crop_rect, gutter_thickness=gutter_thickness, split_axis=split_axis)
        )
        if ir_full is not None:
            ir_full = np.ascontiguousarray(
                slice_half(ir_full, half, split_x, crop_rect=crop_rect, gutter_thickness=gutter_thickness, split_axis=split_axis)
            )
        return f32_buffer, ir_full

    def _prepare_export_source(
        self,
        file_path: str,
        params: WorkspaceConfig,
        source_hash: str,
        half: int = 0,
        split_x: float = 0.5,
        crop_rect: Optional[tuple[float, float, float, float]] = None,
        gutter_thickness: float = 0.0,
        split_axis: str = "x",
    ) -> Tuple[np.ndarray, str, str]:
        """Decode, slice and bake one frame for export: (f32_buffer, source color
        space, bake token for the engine hash). Served from the handoff slot when
        prefetched, computed under the gate otherwise."""
        key = (file_path, source_hash, params, half, split_x, crop_rect, gutter_thickness, split_axis)
        slot = self._prepare_slot
        if slot is not None and slot[0] == key:
            timing.lap("source (prefetched)")
            return slot[1]
        with self._prepare_gate:
            timing.lap("wait for prefetch")
            slot = self._prepare_slot
            if slot is not None and slot[0] == key:
                return slot[1]
            return self._prepare_export_source_locked(
                file_path, params, source_hash, half, split_x, crop_rect, gutter_thickness, split_axis
            )

    def _prepare_export_source_locked(
        self,
        file_path: str,
        params: WorkspaceConfig,
        source_hash: str,
        half: int,
        split_x: float,
        crop_rect: Optional[tuple[float, float, float, float]],
        gutter_thickness: float,
        split_axis: str = "x",
    ) -> Tuple[np.ndarray, str, str]:
        f32_buffer, ir_full, source_cs = self._load_source_f32(file_path, params, unmix=not half)
        timing.lap("decode/flat-field/unmix")
        f32_buffer, ir_full = self._slice_half_source(
            f32_buffer, ir_full, half, split_x, crop_rect=crop_rect, gutter_thickness=gutter_thickness, split_axis=split_axis
        )
        if half:
            f32_buffer = _unmix_source(f32_buffer, params)
        timing.lap("half slice")
        auto_key, repair_key, detect_key = _bake_keys(
            source_hash + camera_ir_token(file_path, *params.stitch.stitch_paths),
            params,
            params.process.demosaic_export,
            ir_full is not None,
        )
        unbaked = _search_source(f32_buffer, params.retouch)
        f32_buffer, _, _, ir_routed = self._ir_bake(f32_buffer, ir_full, params, auto_key)
        timing.lap("IR repair")
        orig_ret = params.retouch
        detected, hair_masks = self._detect_luma(params, f32_buffer, auto_key)
        timing.lap("dust detect")
        dust_label = _dust_step_label(orig_ret)
        f32_buffer = self._luma_bake(f32_buffer, detected, auto_key + hair_bake_token(orig_ret), dust_label)
        timing.lap("dust repair")
        auto_hairs = hair_masks + ([] if ir_routed is None else [ir_routed])
        if auto_hairs:
            f32_buffer = self._hair_inpaint(f32_buffer, auto_hairs, auto_key + hair_bake_token(orig_ret), dust_label)
        timing.lap("hair repair")
        f32_buffer, manual_routed = self._manual_bake(f32_buffer, params, repair_key, unbaked)
        timing.lap("heal")
        f32_buffer = self._clone_bake(f32_buffer, params)
        timing.lap("clone")
        export_token = detect_key + (hair_bake_token(orig_ret) if (auto_hairs or manual_routed) else "")
        if not self._is_flat(params):
            f32_buffer = apply_grain_reduction(f32_buffer, params.lab.grain_reduction)
            export_token += grain_token(params.lab.grain_reduction)
            timing.lap("grain")
        return f32_buffer, source_cs, export_token

    def prefetch_export_source(
        self,
        file_path: str,
        params: WorkspaceConfig,
        source_hash: str,
        half: int = 0,
        split_x: float = 0.5,
        crop_rect: Optional[tuple[float, float, float, float]] = None,
        gutter_thickness: float = 0.0,
        split_axis: str = "x",
    ) -> None:
        """Prepare a source into the handoff slot ahead of its render. Failures are
        dropped; the render's own prepare raises them where they are reported."""
        key = (file_path, source_hash, params, half, split_x, crop_rect, gutter_thickness, split_axis)
        slot = self._prepare_slot
        if slot is not None and slot[0] == key:
            return
        try:
            with self._prepare_gate:
                slot = self._prepare_slot
                if slot is not None and slot[0] == key:
                    return
                with timing.collect() as times:
                    value = self._prepare_export_source_locked(
                        file_path, params, source_hash, half, split_x, crop_rect, gutter_thickness, split_axis
                    )
                self._prepare_slot = (key, value)
            logger.info("export-timing prefetch %s | %s", timing.summary(times), os.path.basename(file_path))
        except Exception:
            logger.exception(f"Export source prefetch failed for {file_path}")

    def _render_export_buffer(
        self,
        file_path: str,
        params: WorkspaceConfig,
        export_settings,  # ExportConfig or ExportPreset
        source_hash: str,
        metrics: Optional[Dict[str, Any]] = None,
        prefer_gpu: bool = True,
        bounds_override: Optional[Any] = None,
        half: int = 0,
        split_x: float = 0.5,
        crop_rect: Optional[tuple[float, float, float, float]] = None,
        gutter_thickness: float = 0.0,
        split_axis: str = "x",
    ) -> Tuple[np.ndarray, str, Optional[Tuple[int, int, int, int]]]:
        """Full-res render of one frame; returns the float buffer, its color space and the
        (x, y, w, h) the picture fills inside the mat."""
        f32_buffer, source_cs, export_token = self._prepare_export_source(
            file_path,
            params,
            source_hash,
            half=half,
            split_x=split_x,
            crop_rect=crop_rect,
            gutter_thickness=gutter_thickness,
            split_axis=split_axis,
        )
        # Ensure both GPU and CPU paths use the same export settings.
        params = dc_replace(params, export=export_settings)
        cam_xyz, camera_wb = self._cam_xyz_by_path.get(file_path, (None, None))
        # An Input ICC supplies its own primaries rotation; the camera's own must come
        # out as identity or the ICC's matrix at encode time corrects primaries twice.
        # The decode still needs the white-balance fold, so cam_xyz stands in rather
        # than nulling outright — see wb_only_cam_xyz.
        if params.export.icc_input_path:
            cam_xyz = wb_only_cam_xyz(cam_xyz)
        target_cs = export_settings.export_color_space
        if target_cs == ColorSpace.SAME_AS_SOURCE.value:
            target_cs = source_cs
        color_space = str(target_cs)

        h_raw, w_raw = f32_buffer.shape[:2]
        export_scale = render_scale_factor(f32_buffer.shape)

        # Only hits detection for an edit never previewed (armed by copy-settings or an old
        # sidecar); a previewed edit arrives with its rect frozen, so the export matches it.
        params, _ = _resolve_armed_autocrop(f32_buffer, params)
        params, _ = _resolve_meter_rect(f32_buffer, params)
        timing.lap("auto crop/meter area")

        if self._is_flat(params):
            prefer_gpu = False
        # A resized export sharpens after the resize, so the radius is in exported pixels as it is
        # in the preview's own pixels.
        sharpen_after = self._sharpens_after_resize(params)
        render_params = dc_replace(params, lab=dc_replace(params.lab, sharpen=0.0)) if sharpen_after else params

        if prefer_gpu and self.engine_gpu:
            # Mirrors run_pipeline's base_hash, so a multi-preset batch of one frame
            # reuses the source upload and the meter cache.
            render_params = _resolve_thin_lift(f32_buffer, render_params)
            f32_buffer = _lifted(f32_buffer, render_params)
            timing.lap("thin negative")
            export_token += thin.lift_token(render_params.process)
            export_hash = export_token + f"|res{w_raw}x{h_raw}|half{half}:{split_x}:{crop_rect}:{gutter_thickness}"
            with timing.step("GPU"):
                buffer, _gpu_metrics = self.engine_gpu.process(
                    f32_buffer,
                    render_params,
                    scale_factor=export_scale,
                    bounds_override=bounds_override,
                    readback_metrics=False,
                    cam_xyz=cam_xyz,
                    camera_wb=camera_wb,
                    source_hash=export_hash,
                    analysis_source_hash=export_hash,
                )
            content_rect = _gpu_metrics.get("content_rect")
        else:
            buffer, _ = self.run_pipeline(
                f32_buffer,
                render_params,
                source_hash,
                render_size_ref=float(APP_CONFIG.preview_render_size),
                metrics=metrics or {"log_bounds": bounds_override} if bounds_override else metrics,
                prefer_gpu=False,
                wants_uv_grid=False,
                cache_stages=False,
                skip_flatfield=True,  # f32_buffer already flat-fielded by _load_source_f32
                source_baked=True,
                cam_xyz=cam_xyz,
                camera_wb=camera_wb,
            )
            buffer, content_rect = PrintService.apply_layout(
                buffer,
                params.export,
                border_size=params.finish.border_size,
                border_color=PrintService.effective_border_color(params.finish, params.toning),
                finish=params.finish,
            )
            # Release full-res arrays pinned in the CPU stage cache.
            self.engine_cpu.cache.clear()
            timing.lap("print layout")

        if sharpen_after:
            buffer = self._sharpen_resized_content(buffer, content_rect, params)
            timing.lap("output sharpen")
        return buffer, color_space, content_rect

    @staticmethod
    def _sharpens_after_resize(params: WorkspaceConfig) -> bool:
        """A Print or Pixels export with Lab Sharpening on, or any with Auto Masking, which measures
        the whole exported image where a tiled render sees one tile. Otherwise an Original-size
        export and a flat master sharpen in the pipeline."""
        return (
            params.lab.sharpen > 0.0
            and (params.export.export_resolution_mode != ExportResolutionMode.ORIGINAL.value or params.lab.sharpen_auto_masking)
            and not ImageProcessor._is_flat(params)
        )

    @staticmethod
    def _sharpen_resized_content(
        buffer: np.ndarray, content_rect: Optional[Tuple[int, int, int, int]], params: WorkspaceConfig
    ) -> np.ndarray:
        """The Lab Sharpening on the scaled content inside the mat, on the CPU for both engines."""
        x, y, w, h = content_rect or (0, 0, buffer.shape[1], buffer.shape[0])
        if not buffer.flags.writeable:
            buffer = buffer.copy()
        buffer[y : y + h, x : x + w] = apply_resize_sharpening(buffer[y : y + h, x : x + w], params.lab)
        return buffer

    def render_export(
        self,
        file_path: str,
        params: WorkspaceConfig,
        export_settings,  # ExportConfig or ExportPreset
        source_hash: str,
        metrics: Optional[Dict[str, Any]] = None,
        prefer_gpu: bool = True,
        bounds_override: Optional[Any] = None,
        half: int = 0,
        split_x: float = 0.5,
        crop_rect: Optional[tuple[float, float, float, float]] = None,
        gutter_thickness: float = 0.0,
        split_axis: str = "x",
        diptych: Optional[Tuple[WorkspaceConfig, WorkspaceConfig]] = None,
    ) -> Tuple[Optional[np.ndarray], str]:
        """Full-res export render; returns (float buffer, its color space) or (None, error).

        ``diptych`` renders the scan's two halves with their own configs and joins them
        back into the original geometry. Each half is sliced before the pipeline, so its
        normalization sees the same pixels the user edited it on. ``params`` is unused
        then — the halves own the edit.
        """
        with timing.collect() as times:
            result = self._render_export(
                file_path,
                params,
                export_settings,
                source_hash,
                metrics,
                prefer_gpu,
                bounds_override,
                half,
                split_x,
                crop_rect,
                gutter_thickness,
                split_axis,
                diptych,
            )
        logger.info("export-timing render %s | %s", timing.summary(times), os.path.basename(file_path))
        return result

    def render_export_view(
        self,
        file_path: str,
        params: WorkspaceConfig,
        export_settings,
        source_hash: str,
        prefer_gpu: bool = True,
        bounds_override: Optional[Any] = None,
        half: int = 0,
        split_x: float = 0.5,
        crop_rect: Optional[tuple[float, float, float, float]] = None,
        gutter_thickness: float = 0.0,
        split_axis: str = "x",
        diptych: Optional[Tuple[WorkspaceConfig, WorkspaceConfig]] = None,
    ) -> Tuple[np.ndarray, Optional[Tuple[int, int, int, int]]]:
        """The export render of one frame, still in the working space, and the rect its picture
        fills inside the mat (None for a diptych). Raises on failure."""
        if diptych is not None:
            buffer, status = self.render_export(
                file_path,
                params,
                export_settings,
                source_hash,
                prefer_gpu=prefer_gpu,
                split_x=split_x,
                crop_rect=crop_rect,
                gutter_thickness=gutter_thickness,
                split_axis=split_axis,
                diptych=diptych,
            )
            if buffer is None:
                raise RuntimeError(status)
            return buffer, None
        buffer, _, content_rect = self._render_export_buffer(
            file_path,
            params,
            export_settings,
            source_hash,
            prefer_gpu=prefer_gpu,
            bounds_override=bounds_override,
            half=half,
            split_x=split_x,
            crop_rect=crop_rect,
            gutter_thickness=gutter_thickness,
            split_axis=split_axis,
        )
        return buffer, content_rect

    def _render_export(
        self,
        file_path: str,
        params: WorkspaceConfig,
        export_settings,
        source_hash: str,
        metrics: Optional[Dict[str, Any]],
        prefer_gpu: bool,
        bounds_override: Optional[Any],
        half: int,
        split_x: float,
        crop_rect: Optional[tuple[float, float, float, float]],
        gutter_thickness: float,
        split_axis: str,
        diptych: Optional[Tuple[WorkspaceConfig, WorkspaceConfig]],
    ) -> Tuple[Optional[np.ndarray], str]:
        try:
            if diptych is not None:
                from negpy.services.assets.half_frame import gap_px, half_hash, join_halves

                rendered = [
                    self._render_export_buffer(
                        file_path,
                        cfg,
                        export_settings,
                        half_hash(source_hash, n),
                        prefer_gpu=prefer_gpu,
                        half=n,
                        split_x=split_x,
                        crop_rect=crop_rect,
                        gutter_thickness=gutter_thickness,
                        split_axis=split_axis,
                    )
                    for n, cfg in ((1, diptych[0]), (2, diptych[1]))
                ]
                (left, color_space, _), (right, _, _) = rendered
                along = 1 if split_axis == "x" else 0
                buffer = join_halves(left, right, gap_px(left.shape[along], right.shape[along], gutter_thickness), axis=split_axis)
            else:
                buffer, color_space, _ = self._render_export_buffer(
                    file_path,
                    params,
                    export_settings,
                    source_hash,
                    metrics=metrics,
                    prefer_gpu=prefer_gpu,
                    bounds_override=bounds_override,
                    half=half,
                    split_x=split_x,
                    crop_rect=crop_rect,
                    gutter_thickness=gutter_thickness,
                    split_axis=split_axis,
                )
            return buffer, color_space
        except Exception as e:
            logger.error(f"Export render failed: {e}")
            return None, str(e)

    def encode_export(
        self,
        buffer: np.ndarray,
        export_settings,
        color_space: str,
        working_color_space: str = WORKING_COLOR_SPACE,
        embed_plan: Optional[tuple] = None,
        resolution: Any = _DERIVE_RESOLUTION,
    ) -> Tuple[Optional[bytes], str]:
        """Encode a rendered export buffer to file bytes; (bytes, format) or (None, error).
        Touches no processor state, so it can run on the finisher thread."""
        try:
            return self._encode_export(
                buffer, export_settings, color_space, working_color_space, embed_plan=embed_plan, resolution=resolution
            )
        except Exception as e:
            logger.error(f"Export encode failed: {e}")
            return None, str(e)

    def process_export(
        self,
        file_path: str,
        params: WorkspaceConfig,
        export_settings,  # ExportConfig or ExportPreset
        source_hash: str,
        metrics: Optional[Dict[str, Any]] = None,
        prefer_gpu: bool = True,
        bounds_override: Optional[Any] = None,
        working_color_space: str = WORKING_COLOR_SPACE,
        half: int = 0,
        split_x: float = 0.5,
        crop_rect: Optional[tuple[float, float, float, float]] = None,
        gutter_thickness: float = 0.0,
        split_axis: str = "x",
        diptych: Optional[Tuple[WorkspaceConfig, WorkspaceConfig]] = None,
        embed_plan: Optional[tuple] = None,
    ) -> Tuple[Optional[bytes], str]:
        """Performs high-resolution export with color management.

        ``embed_plan`` (from writer.export_embed_plan): TIFF/PNG embed it at the
        first encode instead of the post-hoc rewrite.
        """
        buffer, color_space = self.render_export(
            file_path,
            params,
            export_settings,
            source_hash,
            metrics=metrics,
            prefer_gpu=prefer_gpu,
            bounds_override=bounds_override,
            half=half,
            split_x=split_x,
            crop_rect=crop_rect,
            gutter_thickness=gutter_thickness,
            split_axis=split_axis,
            diptych=diptych,
        )
        if buffer is None:
            return None, color_space
        return self.encode_export(buffer, export_settings, color_space, working_color_space, embed_plan=embed_plan)

    def _encode_export(
        self,
        buffer: np.ndarray,
        export_settings,
        color_space: str,
        working_color_space: str = WORKING_COLOR_SPACE,
        embed_plan: Optional[tuple] = None,
        resolution: Any = _DERIVE_RESOLUTION,
    ) -> Tuple[bytes, str]:
        """Encodes a processed float buffer to the target format's file bytes.

        Input ICC overrides the source, output ICC the destination; both are always
        applied so the file matches the preview.
        """
        fmt = export_settings.export_fmt
        icc_input = export_settings.icc_input_path
        icc_output = export_settings.icc_output_path
        if resolution is _DERIVE_RESOLUTION:
            resolution = Resolution.from_dpi(PrintService.resolution_tag_dpi(export_settings))

        # A target with no ICC profile (ACES/XYZ, or a stale custom name) can be neither
        # converted to nor tagged, so the file would carry untagged working-space pixels.
        # Export the working space itself, tagged. An output override is exempt: it
        # supplies its own destination.
        if ColorSpaceRegistry.get_icc_path(color_space) is None and not (icc_output and os.path.exists(icc_output)):
            logger.warning(f"No ICC profile available for '{color_space}'; exporting as {working_color_space} instead")
            color_space = working_color_space

        is_greyscale = color_space == ColorSpace.GREYSCALE.value

        buffer, bypassed = self._try_matrix_bypass(buffer, icc_input)
        if bypassed:
            icc_input = None

        # JPEG and WebP have no higher depth, so the setting cannot reach them.
        depth = 8 if fmt in (ExportFormat.JPEG, ExportFormat.WEBP) else int(export_settings.export_bit_depth)
        img_out, icc_bytes = self._export_pixels(buffer, depth, is_greyscale, working_color_space, color_space, icc_output, icc_input)
        exif_bytes, xmp_bytes = (embed_plan[0], embed_plan[1]) if embed_plan is not None else (None, None)

        if fmt == ExportFormat.TIFF:
            from negpy.features.metadata.writer import attach_exif_ifd, tiff_metadata_kwargs

            meta_kwargs = {}
            if embed_plan is not None:
                plan_exif, plan_xmp, fold = embed_plan
                meta_kwargs = tiff_metadata_kwargs(plan_exif, plan_xmp, fold_user_comment=fold)
            tiff_bytes = encode_tiff(
                img_out,
                icc=icc_bytes,
                resolution=_tiff_resolution(resolution, export_settings),
                compression=export_settings.tiff_compression,
                **meta_kwargs,
            )
            if exif_bytes:
                tiff_bytes = attach_exif_ifd(tiff_bytes, exif_bytes)
            return tiff_bytes, "tiff"
        elif fmt == ExportFormat.PNG:
            return (
                encode_png(
                    img_out,
                    icc=icc_bytes,
                    resolution=resolution,
                    level=export_settings.png_compress_level,
                    exif=exif_bytes,
                    xmp=xmp_bytes,
                ),
                "png",
            )
        elif fmt == ExportFormat.JXL:
            tag = _JXL_COLOR.get(color_space)
            if tag is None:
                raise ValueError(
                    tr(
                        "JPEG XL export does not support the {color_space} color space. "
                        "Use sRGB, P3 D65, Rec 2020, or Greyscale, or pick another format.",
                        color_space=color_space,
                    )
                )
            photometric, primaries, transfer = tag
            return (
                encode_jxl(
                    img_out,
                    photometric=photometric,
                    primaries=primaries,
                    transfer=transfer,
                    lossless=export_settings.jxl_lossless,
                    distance=export_settings.jxl_distance,
                    effort=export_settings.jxl_effort,
                ),
                "jxl",
            )
        elif fmt == ExportFormat.WEBP:
            return (
                encode_webp(
                    img_out,
                    icc=icc_bytes,
                    lossless=export_settings.webp_lossless,
                    quality=export_settings.webp_quality,
                    method=export_settings.webp_method,
                ),
                "webp",
            )
        else:
            return (
                encode_jpeg(
                    img_out,
                    icc=icc_bytes,
                    resolution=resolution,
                    quality=export_settings.jpeg_quality,
                    progressive=export_settings.jpeg_progressive,
                ),
                "jpg",
            )

    def _export_pixels(
        self,
        buffer: np.ndarray,
        depth: int,
        is_greyscale: bool,
        working_color_space: str,
        color_space: str,
        icc_output: Optional[str],
        icc_input: Optional[str],
    ) -> Tuple[np.ndarray, Optional[bytes]]:
        """Quantise a float buffer to *depth* and color-manage it to the target space.

        Greyscale never goes through the RGB lcms transform: lcms refuses a
        1-channel image against an RGB working profile, so both grey paths use the
        synthetic re-encode instead.
        """
        if depth == 16:
            if is_greyscale:
                img_int = float_to_uint_luma(np.ascontiguousarray(buffer), bit_depth=16)
                return self._apply_color_management_u16_greyscale(img_int, working_color_space, color_space, icc_output, icc_input)
            return self._apply_color_management_u16(float_to_uint16(buffer), working_color_space, color_space, icc_output, icc_input)
        if is_greyscale:
            return self._greyscale_to_u8(buffer, working_color_space, color_space, icc_output, icc_input)
        if not self._has_custom_icc(icc_input, icc_output) and working_color_space == color_space:
            return float_to_uint8(buffer), self._get_target_icc_bytes(color_space, None)
        # Convert at 16 bits and round to 8 once: near the destination gamut edge, one 8-bit
        # source step moves a near-zero destination channel by many codes. The 8-bit PIL
        # transform is the fallback when the CMS codec cannot load or refuses the profiles.
        src_bytes = self._get_target_icc_bytes(working_color_space, icc_input)
        dst_bytes = self._get_target_icc_bytes(color_space, icc_output)
        if src_bytes and dst_bytes:
            img16 = float_to_uint16(buffer)
            out16 = apply_matrix_trc_u16(img16, src_bytes, dst_bytes)
            if out16 is None:
                try:
                    out16 = _cms_transform_strips(np.ascontiguousarray(img16), src_bytes, dst_bytes)
                except ImportError as e:
                    self._log_cms_codec_dlopen_error()
                    logger.warning(f"imagecodecs CMS codec unavailable on this build ({e}); using the 8-bit transform")
                except Exception as e:
                    logger.warning(f"16-bit CMS transform failed ({e}); using the 8-bit transform")
            if out16 is not None:
                return negpy_core.lut_u16(out16, _u16_to_u8_lut()), dst_bytes
        return self.apply_color_management(float_to_uint8(buffer), working_color_space, color_space, icc_output, icc_input)

    def render_display_array(
        self,
        file_path: str,
        params: WorkspaceConfig,
        source_hash: str,
        target_long_px: int,
        prefer_gpu: bool = True,
        working_color_space: str = WORKING_COLOR_SPACE,
        fast_decode: bool = False,
        half: int = 0,
        split_x: float = 0.5,
        crop_rect: Optional[tuple[float, float, float, float]] = None,
        gutter_thickness: float = 0.0,
        split_axis: str = "x",
        keep_source: bool = False,
        on_rotation: Optional[Callable[[int], None]] = None,
    ) -> Optional[np.ndarray]:
        """Render a file (with its edits) to a small sRGB uint8 RGB array for tiling.
        *on_rotation* gets the rotation it is drawn with, which Orient After Crop can change.

        Mirrors the export render path but at small resolution and in display space,
        so a contact-sheet tile matches the on-canvas look. Returns None on failure.

        The source is shrunk to target_long_px *before* the pipeline runs, and the
        paper layout is bounded to the same size. Rendering the full-res source and
        discarding all but a tile cost ~3.5GB peak RSS (CPU) / ~8GB commit (GPU) per
        24MP frame, so a large roll exhausted memory and tiles were silently dropped.
        """
        try:
            from negpy.infrastructure.display.color_mgmt import apply_display_transform

            f32_buffer, ir_full, _ = self._load_source_f32(file_path, params, fast_decode=fast_decode, unmix=not half)
            f32_buffer, ir_full = self._slice_half_source(
                f32_buffer, ir_full, half, split_x, crop_rect=crop_rect, gutter_thickness=gutter_thickness, split_axis=split_axis
            )
            if half:
                f32_buffer = _unmix_source(f32_buffer, params)

            # Proof scale: everything downstream only needs target_long_px. The
            # cached source buffer is shared, so resize (never mutate) it.
            f32_buffer = _downsample_to_long_edge(f32_buffer, target_long_px)
            if ir_full is not None and ir_full.shape[:2] != f32_buffer.shape[:2]:
                th, tw = f32_buffer.shape[:2]
                ir_full = negpy_core.resize_area(np.ascontiguousarray(ir_full, dtype=np.float32), (tw, th))
            # Keep the decode only for the other half of the same scan, rendered next; else it pins memory across the next decode.
            if not keep_source:
                self._source_cache_key = None
                self._source_cache_value = None
                self._precorrect_cache.clear()

            # A Print/Target-px export setting sizes the paper from print_size x DPI, which
            # re-inflates the tile to full print resolution right after the downsample. Bound
            # it with the virtual-DPI trick PrintService.preview_paper_layout uses, so
            # borders stay proportional.
            if params.export.export_resolution_mode != ExportResolutionMode.ORIGINAL.value:
                virtual_dpi = max(1, int((target_long_px * 2.54) / max(0.1, params.export.export_print_size)))
                params = dc_replace(
                    params,
                    export=dc_replace(
                        params.export,
                        export_resolution_mode=ExportResolutionMode.PRINT.value,
                        export_dpi=virtual_dpi,
                    ),
                )

            h_raw, w_raw = f32_buffer.shape[:2]
            scale_factor = max(1.0, max(h_raw, w_raw) / float(target_long_px))

            auto_key, repair_key, _ = _bake_keys(
                source_hash + camera_ir_token(file_path, *params.stitch.stitch_paths),
                params,
                params.process.demosaic_export,
                ir_full is not None,
            )
            unbaked = _search_source(f32_buffer, params.retouch)
            f32_buffer, _, _, ir_routed = self._ir_bake(f32_buffer, ir_full, params, auto_key)
            orig_ret = params.retouch
            detected, hair_masks = self._detect_luma(params, f32_buffer, auto_key)
            f32_buffer = self._luma_bake(f32_buffer, detected, auto_key + hair_bake_token(orig_ret))
            auto_hairs = hair_masks + ([] if ir_routed is None else [ir_routed])
            if auto_hairs:
                f32_buffer = self._hair_inpaint(f32_buffer, auto_hairs, auto_key + hair_bake_token(orig_ret))
            f32_buffer, _manual_routed = self._manual_bake(f32_buffer, params, repair_key, unbaked)
            f32_buffer = self._clone_bake(f32_buffer, params)

            params, _ = _resolve_armed_autocrop(f32_buffer, params)
            if on_rotation is not None:
                on_rotation(params.geometry.rotation)
            params, _ = _resolve_meter_rect(f32_buffer, params)

            if self._is_flat(params):
                prefer_gpu = False

            if prefer_gpu and self.engine_gpu:
                params = _resolve_thin_lift(f32_buffer, params)
                f32_buffer = _lifted(f32_buffer, params)
                buffer, _ = self.engine_gpu.process(
                    f32_buffer,
                    params,
                    scale_factor=scale_factor,
                    readback_metrics=False,
                    cam_xyz=self._cam_xyz_by_path.get(file_path, (None, None))[0],
                    camera_wb=self._cam_xyz_by_path.get(file_path, (None, None))[1],
                )
            else:
                buffer, _ = self.run_pipeline(
                    f32_buffer,
                    params,
                    source_hash,
                    render_size_ref=float(target_long_px),
                    prefer_gpu=False,
                    wants_uv_grid=False,
                    readback_metrics=False,
                    skip_flatfield=True,  # f32_buffer already flat-fielded by _load_source_f32
                    source_baked=True,
                    cam_xyz=self._cam_xyz_by_path.get(file_path, (None, None))[0],
                    camera_wb=self._cam_xyz_by_path.get(file_path, (None, None))[1],
                )
                buffer = self._apply_scaling_and_border_f32(buffer, params, params.export)
                self.engine_cpu.cache.clear()

            if isinstance(buffer, np.ndarray) and buffer.ndim == 3 and buffer.shape[2] == 4:
                buffer = buffer[:, :, :3]
            buffer = apply_display_transform(buffer, working_color_space)
            # Downsample after the display transform, where the sheet compositor resamples,
            # so the tile looks identical but smaller.
            buffer = _downsample_to_long_edge(buffer, target_long_px)
            return float_to_uint8(buffer)
        except Exception as e:
            logger.error(f"Contact-sheet tile render failed for {file_path}: {e}")
            return None

    def _apply_scaling_and_border_f32(self, img: np.ndarray, params: WorkspaceConfig, export_settings: ExportConfig) -> np.ndarray:
        """CPU fallback for layout application."""
        result, _ = PrintService.apply_layout(
            img,
            export_settings,
            border_size=params.finish.border_size,
            border_color=PrintService.effective_border_color(params.finish, params.toning),
            finish=params.finish,
        )
        return result

    def _get_target_icc_bytes(self, color_space: str, icc_path: Optional[str]) -> Optional[bytes]:
        """Loads ICC profile data for embedding (custom output profile or target space)."""
        if icc_path and os.path.exists(icc_path):
            return _read_icc_bytes(icc_path)
        path = ColorSpaceRegistry.get_icc_path(color_space)
        if path and os.path.exists(path):
            return _read_icc_bytes(path)
        return None

    @staticmethod
    def _try_matrix_bypass(buffer: np.ndarray, input_icc_path: Optional[str]) -> Tuple[np.ndarray, bool]:
        """Apply a primaries-only transform if the input ICC is a matrix/TRC profile.

        Returns (transformed_buffer, True) when the bypass fired, so the caller
        can clear icc_input and let the normal working→output CMS path run.
        Returns (buffer, False) unchanged for LUT-based profiles.
        """
        if not input_icc_path or not os.path.exists(input_icc_path):
            return buffer, False
        try:
            with open(input_icc_path, "rb") as f:
                icc_data = f.read()
            from negpy.infrastructure.display.icc_profile import (
                extract_primaries_matrix,
                is_matrix_trc_profile,
            )

            if not is_matrix_trc_profile(icc_data):
                return buffer, False
            src_to_xyz = extract_primaries_matrix(icc_data)
            if src_to_xyz is None:
                return buffer, False
            from negpy.kernel.image.logic import apply_primaries_transform

            return apply_primaries_transform(buffer, src_to_xyz), True
        except Exception as e:
            logger.warning("Matrix-TRC bypass failed, falling back to full CMS: %s", e)
            return buffer, False

    @staticmethod
    def _has_custom_icc(input_icc_path: Optional[str], output_icc_path: Optional[str]) -> bool:
        """True when an input or output ICC override file is present."""
        return bool((input_icc_path and os.path.exists(input_icc_path)) or (output_icc_path and os.path.exists(output_icc_path)))

    @staticmethod
    def _resolve_src_profile(working_color_space: str, input_icc_path: Optional[str]) -> Any:
        """Source profile: input ICC override if present, else the working space."""
        if input_icc_path and os.path.exists(input_icc_path):
            return ImageCms.getOpenProfile(input_icc_path)
        path_src = ColorSpaceRegistry.get_icc_path(working_color_space)
        return ImageCms.getOpenProfile(path_src) if path_src and os.path.exists(path_src) else ImageCms.createProfile("sRGB")

    @staticmethod
    def _resolve_dst_profile(color_space: str, output_icc_path: Optional[str]) -> Any:
        """Destination profile: output ICC override if present, else the target space (or None)."""
        if output_icc_path and os.path.exists(output_icc_path):
            return ImageCms.getOpenProfile(output_icc_path)
        path_dst = ColorSpaceRegistry.get_icc_path(color_space)
        return ImageCms.getOpenProfile(path_dst) if path_dst and os.path.exists(path_dst) else None

    @staticmethod
    def _is_print_profile(profile: Any) -> bool:
        """True for a paper/printer output profile (gets a paper-white soft proof)."""
        device_class = (getattr(profile.profile, "device_class", "") or "").strip()
        color_space = (getattr(profile.profile, "xcolor_space", "") or "").strip()
        return device_class == "prtr" or color_space == "CMYK"

    def _apply_color_management_u16_rgb(
        self,
        img_u16: np.ndarray,
        working_color_space: str,
        color_space: str,
        output_icc_path: Optional[str],
        input_icc_path: Optional[str] = None,
        lut_size: int = DEFAULT_LUT_SIZE,
    ) -> Tuple[np.ndarray, Optional[bytes]]:
        """ICC RGB transform for 16-bit arrays (PIL has no 16-bit RGB mode).

        Source is the input override or the working space; destination is the output
        override or the target space. One src→dst transform, so the embedded profile
        matches the pixels.

        Trilinear LUT approximation, not the exact per-pixel evaluation
        _apply_color_management_u16 gets from lcms2 via imagecodecs — this is the
        fallback for when that codec is unavailable (see its docstring), so accuracy
        trades off against not depending on it. ``lut_size`` lets an export ask for a
        finer grid than the interactive display LUT needs.
        """
        has_custom = self._has_custom_icc(input_icc_path, output_icc_path)
        if not has_custom and working_color_space == color_space:
            return img_u16, self._get_target_icc_bytes(color_space, None)
        try:
            p_src = self._resolve_src_profile(working_color_space, input_icc_path)
            p_dst = self._resolve_dst_profile(color_space, output_icc_path)
            if p_dst is None:
                return img_u16, self._get_target_icc_bytes(color_space, None)
            result = apply_icc_u16_rgb(
                img_u16,
                p_src,
                p_dst,
                ImageCms.Intent.RELATIVE_COLORIMETRIC,
                ImageCms.Flags.BLACKPOINTCOMPENSATION,
                size=lut_size,
            )
            return result, self._get_target_icc_bytes(color_space, output_icc_path)
        except Exception as e:
            logger.error(f"CMS transformation failed: {e}")
            return img_u16, self._get_target_icc_bytes(working_color_space, input_icc_path)

    def _apply_color_management_u16_greyscale(
        self,
        img_u16: np.ndarray,
        working_color_space: str,
        color_space: str,
        output_icc_path: Optional[str],
        input_icc_path: Optional[str] = None,
    ) -> Tuple[np.ndarray, Optional[bytes]]:
        """Re-encode a (H,W) uint16 luma buffer to the tagged grey profile's TRC.

        The buffer is luma in the working TRC. The bundled GrayGamma2.2.icc actually
        carries the sRGB TRC despite its name (verified against the profile; see the
        _JXL_COLOR note), and JXL tags greyscale as SRGB transfer — so encode with the
        sRGB OETF, not a pure 2.2 power, or the pixels won't match their own tag in
        the shadows. An RGB working profile can't drive a 1-channel ICC transform,
        hence this synthetic re-encode instead of lcms.
        """
        if working_color_space == color_space:
            return img_u16, self._get_target_icc_bytes(color_space, output_icc_path)
        out = negpy_core.lut_u16(np.ascontiguousarray(img_u16), _grey_reencode_lut(working_color_space, 16))
        return out, self._get_target_icc_bytes(color_space, output_icc_path)

    def _greyscale_to_u8(
        self,
        buffer: np.ndarray,
        working_color_space: str,
        color_space: str,
        output_icc_path: Optional[str],
        input_icc_path: Optional[str] = None,
    ) -> Tuple[np.ndarray, Optional[bytes]]:
        """Greyscale buffer -> color-managed 8-bit luma for JPEG/WebP.

        Runs the 16-bit grey re-encode first so the 8-bit result carries the same
        TRC (and profile bytes) as the greyscale TIFF/PNG of the same edit.
        """
        img16 = float_to_uint_luma(np.ascontiguousarray(buffer), bit_depth=16)
        icc_bytes = self._get_target_icc_bytes(color_space, output_icc_path)
        if working_color_space == color_space:
            return negpy_core.lut_u16(img16, _grey_reencode_lut(None, 8)), icc_bytes
        return negpy_core.lut_u16(img16, _grey_reencode_lut(working_color_space, 8)), icc_bytes

    def _apply_color_management_u16(
        self,
        img_u16: np.ndarray,
        working_color_space: str,
        color_space: str,
        output_icc_path: Optional[str],
        input_icc_path: Optional[str] = None,
    ) -> Tuple[np.ndarray, Optional[bytes]]:
        """ICC RGB transform for 16-bit arrays using lcms2 via imagecodecs.

        PIL has no 16-bit RGB mode so we use imagecodecs.cms_transform
        (already a dependency for JXL) which evaluates lcms2 at full
        16-bit precision on numpy arrays directly.

        cms_transform's underlying dlopen can fail (see
        LIBLCMS2_DYLIB_COLLISION.md for one real cause); imagecodecs' lazy
        resolver only surfaces that as a generic ImportError, discarding the
        real reason. Fall back to the LUT-based transform rather than
        silently export unmanaged pixels.
        """
        has_custom = self._has_custom_icc(input_icc_path, output_icc_path)
        if not has_custom and working_color_space == color_space:
            return img_u16, self._get_target_icc_bytes(color_space, None)

        try:
            src_bytes = self._get_target_icc_bytes(working_color_space, input_icc_path)
            dst_bytes = self._get_target_icc_bytes(color_space, output_icc_path)
            if src_bytes is None or dst_bytes is None:
                logger.warning("CMS skipped: ICC profile not found")
                return img_u16, self._get_target_icc_bytes(color_space, output_icc_path)

            # Matrix/TRC pairs take the exact kernel: lcms resamples a 16-bit transform to a
            # grid, which drifts near the destination gamut edge. LUT profiles keep lcms.
            if img_u16.ndim == 3:
                fast = apply_matrix_trc_u16(img_u16, src_bytes, dst_bytes)
                if fast is not None:
                    return fast, dst_bytes

            try:
                result = _cms_transform_strips(np.ascontiguousarray(img_u16), src_bytes, dst_bytes)
            except ImportError as e:
                self._log_cms_codec_dlopen_error()
                logger.warning(
                    f"imagecodecs CMS codec unavailable on this build ({e}); falling back to the LUT-based ICC transform for this export"
                )
                return self._apply_color_management_u16_rgb(
                    img_u16,
                    working_color_space,
                    color_space,
                    output_icc_path,
                    input_icc_path,
                    lut_size=PROOF_LUT_SIZE,
                )
            # imagecodecs outputs uint16 [0,65535] directly
            return result, self._get_target_icc_bytes(color_space, output_icc_path)
        except Exception as e:
            logger.error(f"CMS transformation failed: {e}")
            # The pixels never left the working space, so tag them with it. Untagged,
            # a 16-bit export reads as sRGB in every viewer.
            return img_u16, self._get_target_icc_bytes(working_color_space, input_icc_path)

    @staticmethod
    def _log_cms_codec_dlopen_error() -> None:
        """Log the real dlopen error behind a cms_transform ImportError, if any.

        Best-effort diagnostic only, never raises: reproduces imagecodecs'
        lazy import via ctypes.CDLL, which does not discard the OSError.
        """
        try:
            codec_path = os.path.join(os.path.dirname(imagecodecs.__file__), "_cms.abi3.so")
            ctypes.CDLL(codec_path)
        except OSError as dlopen_error:
            logger.warning(f"underlying dlopen error for imagecodecs' CMS codec: {dlopen_error}")
        except Exception:
            pass

    def apply_color_management(
        self,
        img: np.ndarray,
        working_color_space: str,
        color_space: str,
        output_icc_path: Optional[str],
        input_icc_path: Optional[str] = None,
    ) -> Tuple[np.ndarray, Optional[bytes]]:
        """ICC transform of a uint8 HxWx3 or HxW export buffer. Source is the input override or
        working space; destination is the output override or target space."""
        has_custom = self._has_custom_icc(input_icc_path, output_icc_path)
        if not has_custom and working_color_space == color_space:
            return img, self._get_target_icc_bytes(color_space, None)

        try:
            p_src = self._resolve_src_profile(working_color_space, input_icc_path)
            p_dst = self._resolve_dst_profile(color_space, output_icc_path)
            if p_dst is None:
                return img, self._get_target_icc_bytes(color_space, None)

            if img.ndim == 3:
                # Matrix/TRC pairs take the parallel kernel; LUT profiles (printer
                # ICCs) return None and fall through to exact lcms.
                src_bytes = self._get_target_icc_bytes(working_color_space, input_icc_path)
                dst_bytes = self._get_target_icc_bytes(color_space, output_icc_path)
                if src_bytes and dst_bytes:
                    fast = apply_matrix_trc_u8(img, src_bytes, dst_bytes)
                    if fast is not None:
                        return fast, dst_bytes

            pil_img = Image.fromarray(img)
            result_pil = ImageCms.profileToProfile(
                pil_img,
                p_src,
                p_dst,
                renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                outputMode="RGB" if pil_img.mode != "L" else "L",
                flags=ImageCms.Flags.BLACKPOINTCOMPENSATION,
            )
            out = np.asarray(result_pil) if result_pil else img
            return out, self._get_target_icc_bytes(color_space, output_icc_path)
        except Exception as e:
            logger.error(f"CMS transformation failed: {e}")
            # The pixels never left the working space, so tag them with it (a CMYK or Gray
            # profile cannot take RGB pixels). Untagged, the export reads as sRGB.
            return img, self._get_target_icc_bytes(working_color_space, input_icc_path)

    @staticmethod
    def soft_proof_preview(
        pil_img: Image.Image,
        working_color_space: str,
        input_icc_path: Optional[str],
        output_icc_path: Optional[str],
        monitor_icc_bytes: Optional[bytes] = None,
        intent: str = ProofIntent.RELATIVE_COLORIMETRIC.value,
        black_point: bool = True,
        paper_white: bool = True,
        ink_black: bool = False,
    ) -> Image.Image:
        """Soft-proof the preview into display space.

        For a paper/printer output profile, simulate the print on screen via a proof
        transform. For an export color space, do a gamut-only proof (relative colorimetric
        + BPC) ending at the display. ``display`` is the monitor profile when detected
        (``monitor_icc_bytes``), else sRGB. The output always lands in display space —
        otherwise it would leak output-space numbers to the screen and shift per output
        space (issue #243). The caller shows the result raw (no further display transform).

        The four proof settings shape the print branch only. ``paper_white`` is the
        absolute proof intent, which puts the paper's own tint and its lifted black on
        screen; ``ink_black`` drops black-point compensation so the paper's real D-max
        shows instead of being mapped onto display black. Both simulate the print's limits,
        so both make the picture look worse and read truer.
        """
        try:
            from negpy.infrastructure.display.color_mgmt import open_profile_from_bytes

            # littleCMS needs RGB against the RGB working/output profiles.
            if pil_img.mode != "RGB":
                pil_img = pil_img.convert("RGB")
            if input_icc_path and os.path.exists(input_icc_path):
                buf_f32, bypassed = ImageProcessor._try_matrix_bypass(uint8_to_float32(np.asarray(pil_img)), input_icc_path)
                if bypassed:
                    pil_img = Image.fromarray(float_to_uint8(buf_f32))
                    input_icc_path = None
            p_src = ImageProcessor._resolve_src_profile(working_color_space, input_icc_path)
            # Custom output profile, or the working space when only an input is set.
            p_dst = ImageProcessor._resolve_dst_profile(working_color_space, output_icc_path)
            if p_dst is None:
                return pil_img
            # Display the proof lands on: the monitor profile when detected, else sRGB.
            p_display = open_profile_from_bytes(monitor_icc_bytes) if monitor_icc_bytes else ImageCms.createProfile("sRGB")

            if ImageProcessor._is_print_profile(p_dst):
                # Paper/printer profile: simulate the print on screen through a proof
                # transform. Relative-colorimetric source to paper, then
                # absolute-colorimetric paper to display, so paper white and Dmax show.
                # Handles RGB and CMYK paper profiles.
                flags = ImageCms.Flags.SOFTPROOFING
                if black_point and not ink_black:
                    flags |= ImageCms.Flags.BLACKPOINTCOMPENSATION
                proof = ImageCms.buildProofTransform(
                    p_src,
                    p_display,
                    p_dst,
                    "RGB",
                    "RGB",
                    renderingIntent=_PROOF_INTENTS.get(intent, ImageCms.Intent.RELATIVE_COLORIMETRIC),
                    proofRenderingIntent=(ImageCms.Intent.ABSOLUTE_COLORIMETRIC if paper_white else ImageCms.Intent.RELATIVE_COLORIMETRIC),
                    flags=flags,
                )
                result = ImageCms.applyTransform(pil_img, proof)
                return result if result is not None else pil_img

            # Export color space or display-class profile: gamut-only proof. GRAY
            # destinations need an "L" intermediate.
            dst_space = (getattr(p_dst.profile, "xcolor_space", "RGB ") or "RGB ").strip()
            out_mode = "L" if dst_space == "GRAY" else "RGB"
            result = ImageCms.profileToProfile(
                pil_img,
                p_src,
                p_dst,
                renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                outputMode=out_mode,
                flags=ImageCms.Flags.BLACKPOINTCOMPENSATION,
            )
            if result is None:
                return pil_img
            # Output-to-display transform, always, or the proof leaks output-space numbers to the screen. A GRAY result goes
            # through it from "L" (its TRC fits only an sRGB-TRC display); a display profile lcms cannot target keeps the output-space result.
            try:
                proofed = ImageCms.profileToProfile(
                    result,
                    p_dst,
                    p_display,
                    renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                    outputMode="RGB",
                    flags=ImageCms.Flags.BLACKPOINTCOMPENSATION,
                )
            except Exception as e:
                logger.warning(f"Soft-proof display transform failed, showing the output-space proof: {e}")
                proofed = None
            if proofed is not None:
                result = proofed
            return result if result.mode == "RGB" else result.convert("RGB")
        except Exception as e:
            logger.error(f"Soft-proof preview failed: {e}")
            return pil_img

    @staticmethod
    @lru_cache(maxsize=8)
    def soft_proof_lut(
        working_color_space: str,
        input_icc_path: Optional[str],
        output_icc_path: Optional[str],
        monitor_icc_bytes: Optional[bytes] = None,
        size: int = PROOF_LUT_SIZE,
        intent: str = ProofIntent.RELATIVE_COLORIMETRIC.value,
        black_point: bool = True,
        paper_white: bool = True,
        ink_black: bool = False,
        gamut_warning: bool = False,
    ) -> Optional[np.ndarray]:
        """``soft_proof_preview`` baked into an (N,N,N,3) LUT, for the preview only.

        Built by pushing the identity grid through ``soft_proof_preview`` itself, so
        the print-profile / export-space / GRAY branches cannot drift from it. Export
        keeps the exact per-pixel transform.

        This is why a proof control is cheap: the transform runs once per condition over
        ``size**3`` nodes and the result is a texture the canvas samples, so no part of it
        is per-frame or per-pixel work.
        """
        try:
            axis = np.linspace(0, 255, size).round().astype(np.uint8)
            r, g, b = np.meshgrid(axis, axis, axis, indexing="ij")
            grid = np.ascontiguousarray(np.stack((r, g, b), axis=-1)).reshape(size, size * size, 3)
            proofed = ImageProcessor.soft_proof_preview(
                Image.fromarray(grid, mode="RGB"),
                working_color_space,
                input_icc_path,
                output_icc_path,
                monitor_icc_bytes,
                intent=intent,
                black_point=black_point,
                paper_white=paper_white,
                ink_black=ink_black,
            )
            lut = np.asarray(proofed, dtype=np.float32).reshape(size, size, size, 3) / 255.0
            if gamut_warning:
                # The warning is painted into the LUT the canvas already samples, so it
                # needs no shader and cannot diverge between the GPU and CPU display paths.
                # The sampler is trilinear, so the mark fades out over about one grid cell
                # rather than stopping at a hard edge.
                out = ImageProcessor.gamut_lut(working_color_space, input_icc_path, output_icc_path, size=size)
                if out is not None and out.shape == lut.shape[:3]:
                    lut = lut.copy()
                    lut[out] = GAMUT_WARNING_COLOR
            return np.ascontiguousarray(lut)
        except Exception as e:
            logger.warning("Soft-proof LUT build failed, falling back to the per-pixel transform", exc_info=e)
            return None

    @staticmethod
    def gamut_lut(
        working_color_space: str,
        input_icc_path: Optional[str],
        output_icc_path: Optional[str],
        size: int = COLOR_HIST_BINS,
    ) -> Optional[np.ndarray]:
        """(N, N, N) boolean grid: True where the output profile cannot print that color.

        Round-trips the identity grid source -> output -> source, relative colorimetric
        with no black-point compensation. An in-gamut color returns where it started; one
        clipped to the gamut surface on the way out cannot. Pillow exposes no alarm-code
        API for lcms's own gamut flag, so the displacement is the test.

        Grid centres, not corners: a corner node sits on the boundary, where the round trip
        is a coin toss. A GRAY destination returns None, since every chromatic color fails
        a mono profile and that is not the question being asked.
        """
        try:
            if not (output_icc_path and os.path.exists(output_icc_path)):
                # Without an output profile the destination falls back to the working space,
                # an identity that nothing can be outside of. That is not an answer, it is
                # the absence of a question.
                return None
            p_work = ImageProcessor._resolve_src_profile(working_color_space, None)
            p_src = p_work if not (input_icc_path and os.path.exists(input_icc_path)) else ImageCms.getOpenProfile(input_icc_path)
            p_dst = ImageProcessor._resolve_dst_profile(working_color_space, output_icc_path)
            if p_dst is None:
                return None
            dst_space = (getattr(p_dst.profile, "xcolor_space", "RGB ") or "RGB ").strip()
            if dst_space == "GRAY":
                return None
            axis = ((np.arange(size) + 0.5) / size * 255.0).round().astype(np.uint8)
            r, g, b = np.meshgrid(axis, axis, axis, indexing="ij")
            grid = np.ascontiguousarray(np.stack((r, g, b), axis=-1)).reshape(size, size * size, 3)

            img = Image.fromarray(grid, mode="RGB")
            to_out = ImageCms.profileToProfile(
                img,
                p_src,
                p_dst,
                renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC,
                outputMode=dst_space if dst_space == "CMYK" else "RGB",
            )
            if to_out is None:
                return None
            # An Input ICC is a source-only profile (an input-class profile has no B2A table),
            # so the return leg lands in the working space and the grid is carried there too.
            back = ImageCms.profileToProfile(to_out, p_dst, p_work, renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC, outputMode="RGB")
            if back is None:
                return None
            ref = (
                grid
                if p_work is p_src
                else np.asarray(
                    ImageCms.profileToProfile(img, p_src, p_work, renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC, outputMode="RGB")
                )
            )
            delta = np.abs(np.asarray(back, dtype=np.int16) - ref.astype(np.int16)).max(axis=-1)
            return np.ascontiguousarray((delta > GAMUT_ROUND_TRIP_TOLERANCE).reshape((size, size, size)))
        except Exception as e:
            logger.warning("Gamut LUT build failed; the printability read-out stays off", exc_info=e)
            return None

    def release_source_cache(self) -> None:
        """Drops the decoded-source and pre-correction caches (full-res arrays)."""
        self._source_cache_key = None
        self._source_cache_value = None
        self._precorrect_cache.clear()
        for cache in (self._hair_cache, self._ir_recon_cache, self._luma_cache, self._manual_cache, self._thin_cache):
            cache.drop_older()
        self._prepare_slot = None

    def cleanup(self, release_source_cache: bool = True, collect: bool = True, retain: Any = None) -> None:
        """Evacuates transient GPU resources; ``retain`` survives the teardown."""
        if release_source_cache:
            self.release_source_cache()
        if self.engine_gpu:
            self.engine_gpu.cleanup(collect=collect, retain=retain)

    def destroy_all(self) -> None:
        """Teardown GPU engine."""
        if self.engine_gpu:
            self.engine_gpu.destroy_all()
