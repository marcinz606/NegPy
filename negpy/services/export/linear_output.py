"""Linear Output: export a loader's decoded buffer as an untagged 16-bit file.

Output format is TIFF (zlib-compressed) or lossless JPEG XL.
"""

from negpy.kernel.system.i18n import mark, tr
import io
import os
from dataclasses import dataclass, replace
from typing import Any, Optional

import imagecodecs
import negpy_core
import numpy as np
import rawpy
import tifffile as _tifffile

from negpy.features.flatfield.logic import apply_flatfield as _apply_flatfield_correction
from negpy.features.retouch.ice import ICE_CLEANED, ice_scan
from negpy.features.retouch.models import IR_ICE, IceSettings, RetouchConfig
from negpy.services.rendering.ice import ice_film
from negpy.features.flatfield.models import FlatFieldConfig
from negpy.domain.models import TiffCompression
from negpy.features.metadata.resolution import Resolution
from negpy.features.metadata.fsdate import sync_export_filesystem_dates
from negpy.kernel.system.paths import replace_file, safe_unlink
from negpy.services.export.encoders import encode_tiff
from negpy.features.geometry.logic import apply_radial_distortion
from negpy.features.geometry.models import GeometryConfig
from negpy.features.lens.logic import apply_lens
from negpy.features.lens.models import LensCorrections, LensMetadata
from negpy.features.process.logic import triplet_demosaic
from negpy.features.process.models import DemosaicMode, ProcessConfig, SensorUnmix
from negpy.features.process.sensor import apply_sensor_correction
from negpy.features.hdr.logic import merge_bracket
from negpy.features.hdr.models import HdrConfig, hdr_active
from negpy.features.rgbscan.logic import merge_rgb_triplet
from negpy.features.rgbscan.models import RgbScanConfig, is_rgb_triplet
from negpy.features.stitch.logic import stitch_composite
from negpy.features.stitch.models import StitchConfig, stitch_has_triplets
from negpy.infrastructure.loaders.ahd import postprocess_f32
from negpy.infrastructure.loaders.constants import SUPPORTED_JPEG_EXTENSIONS, SUPPORTED_RAW_EXTENSIONS, SUPPORTED_TIFF_EXTENSIONS
from negpy.infrastructure.loaders.arq import ArqRaw, is_arq
from negpy.infrastructure.loaders.lens_metadata import bind_decode, read_lens_metadata
from negpy.infrastructure.loaders.helpers import NonStandardFileWrapper, read_orientation, resolve_demosaic
from negpy.infrastructure.loaders.pakon_loader import PakonLoader
from negpy.infrastructure.loaders.fff_loader import is_flextight_fff
from negpy.infrastructure.loaders.nef_loader import is_coolscan_nef
from negpy.infrastructure.loaders.noritsu_loader import is_noritsu_raw, detect_noritsu_dims
from negpy.infrastructure.loaders.rawpy_loader import (
    _find_linearraw_page,
    _is_dng,
    _peek_hdri_ir_page,
    _peek_linear_dng_rgb,
    _peek_linearraw_4ch,
)
from negpy.kernel.image.logic import _to_uint16_jit, apply_exif_orientation, apply_geometry_orientation
from negpy.services.rendering.camera_ir import load_camera_ir, warp_camera_ir


@dataclass(frozen=True)
class _CameraWB:
    """Camera white balance multipliers extracted before the unity-WB decode."""

    as_shot: tuple[float, float, float, float]
    daylight: tuple[float, float, float, float]


@dataclass(frozen=True)
class _SourceMeta:
    """Device and timestamp metadata from the source file."""

    make: Optional[str] = None
    model: Optional[str] = None
    datetime: Optional[str] = None
    # Resolved CFA interpolation label (e.g. "AHD", "Markesteijn 3-pass"), or None for a
    # source with no CFA. Set only by a camera-RAW decode; carried through every merge.
    demosaic: Optional[str] = None
    lens_corrected: bool = False
    ice_status: str = ""  # what ICE did to the scan (features.retouch.ice)


def _read_source_meta_tiff(file_path: str) -> _SourceMeta:
    try:
        with _tifffile.TiffFile(file_path) as tif:
            tags = tif.pages[0].tags
            make = tags.get("Make")
            model = tags.get("Model")
            dt = tags.get("DateTime")
            return _SourceMeta(
                make=str(make.value).strip() if make else None,
                model=str(model.value).strip() if model else None,
                datetime=str(dt.value).strip() if dt else None,
            )
    except Exception:
        return _read_source_meta_exif(file_path)


def _read_source_meta_exif(file_path: str) -> _SourceMeta:
    """Fallback: scan for an embedded EXIF TIFF block (works for RAF, ORF, etc.)."""
    try:
        with open(file_path, "rb") as f:
            header = f.read(4096)
        marker = header.find(b"Exif\x00\x00")
        if marker < 0:
            return _SourceMeta()
        tiff_bytes = header[marker + 6 :]
        import logging

        prev = logging.getLogger("tifffile").level
        logging.getLogger("tifffile").setLevel(logging.CRITICAL)
        try:
            tif = _tifffile.TiffFile(io.BytesIO(tiff_bytes))
        finally:
            logging.getLogger("tifffile").setLevel(prev)
        tags = tif.pages[0].tags
        make = tags.get("Make")
        model = tags.get("Model")
        dt = tags.get("DateTime")
        return _SourceMeta(
            make=str(make.value).strip() if make else None,
            model=str(model.value).strip() if model else None,
            datetime=str(dt.value).strip() if dt else None,
        )
    except Exception:
        return _SourceMeta()


def _read_fff_meta(file_path: str) -> _SourceMeta:
    """Build _SourceMeta from FFF proprietary tags (plist + firmware)."""
    try:
        from negpy.infrastructure.loaders.fff_loader import _parse_fff_firmware, _parse_fff_plist

        with _tifffile.TiffFile(file_path) as tif:
            p0_tags = getattr(tif.pages[0], "tags", None)
            if p0_tags is None:
                return _SourceMeta()
            parts: dict = {}
            plist_tag = p0_tags.get(50457)
            if plist_tag is not None and isinstance(plist_tag.value, bytes):
                parts.update(_parse_fff_plist(plist_tag.value))
            fw_tag = p0_tags.get(46279)
            if fw_tag is not None and isinstance(fw_tag.value, bytes):
                parts.update(_parse_fff_firmware(fw_tag.value))
        make = "Imacon/Hasselblad"
        serial = parts.get("scanner_serial", "")
        model_parts = [s for s in ("Flextight", serial) if s]
        model = " ".join(model_parts) if model_parts else None
        film = parts.get("film_stock")
        film_type = parts.get("film_type")
        if film and film_type:
            make = f"{make} ({film}, {film_type})"
        elif film:
            make = f"{make} ({film})"
        return _SourceMeta(make=make, model=model, datetime=parts.get("scan_date"))
    except Exception:
        return _SourceMeta(make="Imacon/Hasselblad")


def _is_camera_raw(file_path: str) -> bool:
    ext = os.path.splitext(file_path)[1].lower()
    if ext in SUPPORTED_TIFF_EXTENSIONS | SUPPORTED_JPEG_EXTENSIONS:
        return False
    if PakonLoader.can_handle(file_path):
        return False
    if is_coolscan_nef(file_path):
        return False
    if is_flextight_fff(file_path):
        return False
    if is_noritsu_raw(file_path):
        return False
    return ext in SUPPORTED_RAW_EXTENSIONS


def _is_tiff(file_path: str) -> bool:
    return os.path.splitext(file_path)[1].lower() in SUPPORTED_TIFF_EXTENSIONS


def is_linear_output_supported(file_path: str) -> bool:
    if PakonLoader.can_handle(file_path):
        return True
    if _is_dng(file_path):
        return _is_linearraw_dng(file_path) or _is_camera_raw(file_path)
    if is_coolscan_nef(file_path):
        return True
    if is_flextight_fff(file_path):
        return True
    if is_noritsu_raw(file_path):
        return True
    if _is_camera_raw(file_path):
        return True
    if _is_tiff(file_path):
        return True
    return False


# The only decodes that read Input gamma.
GAMMA_SOURCE_TYPES = ("tiff", "nef")


def linear_output_source_type(file_path: str) -> str:
    """Classify a file for Linear Output expansion options.

    Returns ``"pakon"``, ``"dng"``, ``"camera"``, ``"nef"``, ``"fff"``, ``"tiff"``, or ``"unsupported"``.
    """
    if PakonLoader.can_handle(file_path):
        return "pakon_f335" if _is_pakon_f335(file_path) else "pakon"
    if _is_dng(file_path) and _is_linearraw_dng(file_path):
        return "dng"
    if is_coolscan_nef(file_path):
        return "nef"
    if is_flextight_fff(file_path):
        return "fff"
    if is_noritsu_raw(file_path):
        return "noritsu"
    if _is_camera_raw(file_path):
        return "camera"
    if _is_tiff(file_path):
        return "tiff"
    return "unsupported"


def _is_linearraw_dng(file_path: str) -> bool:
    """True if the DNG contains a LinearRaw IFD (3 or 4 samples)."""
    try:
        with _tifffile.TiffFile(file_path) as tif:
            return _find_linearraw_page(tif, samples=4) is not None or _find_linearraw_page(tif, samples=3) is not None
    except Exception:
        return False


def _apply_user_geometry(f32: np.ndarray, geometry: GeometryConfig) -> np.ndarray:
    return apply_geometry_orientation(f32, geometry.rotation, geometry.flip_horizontal, geometry.flip_vertical)


TIFF_GAMMA_OPTIONS: list[tuple[str, str]] = [
    ("linear", mark("Linear (1.0)")),
    ("1.8", mark("Gamma 1.8")),
    ("2.2", mark("Gamma 2.2")),
    ("2.4", mark("Gamma 2.4")),
    ("2.6", mark("Gamma 2.6")),
    ("srgb", "sRGB"),
    ("lstar", "L*"),
    ("rec709", "Rec.709"),
]


def _linearize(f32: np.ndarray, gamma_key: str) -> np.ndarray:
    """Reverse a gamma encoding to recover linear-light values."""
    if gamma_key == "linear":
        return f32
    f32 = negpy_core.clip01(np.ascontiguousarray(f32, dtype=np.float32))
    if gamma_key in ("1.8", "2.2", "2.4", "2.6"):
        return negpy_core.oetf_decode(f32, float(gamma_key))
    if gamma_key == "srgb":
        return negpy_core.srgb_to_linear(f32)
    if gamma_key == "rec709":
        return negpy_core.piecewise_to_linear(f32, 0.081, 4.5, 0.099, 1.099, 1.0 / 0.45)
    if gamma_key == "lstar":
        return negpy_core.piecewise_to_linear(f32, 0.08, 9.0329, 0.16, 1.16, 3.0)
    return f32


def _expand(f32: np.ndarray, factor: float) -> np.ndarray:
    return negpy_core.scale_clip_unit(f32, [factor] * f32.shape[-1])


def _apply_white_balance(f32: np.ndarray, wb: _CameraWB) -> np.ndarray:
    """Multiply a linear RGB buffer by the as-shot white-balance gains."""
    return negpy_core.scale_clip_unit(np.ascontiguousarray(f32), list(_normalize_wb_rgb(wb.as_shot)))


def wb_bake_block_reason(rgbscan: Optional[RgbScanConfig], process: Optional[ProcessConfig]) -> str:
    """Why baking the as-shot WB gains cannot apply — "trichrome", "narrowband", or "" when it can.

    The as-shot gains are the camera's correction for a broadband scene under some assumed
    illuminant. A narrowband capture (Trichrome's three isolated exposures, or a Single Exposure with a sensor crosstalk profile) has no such scene: the gains are an artifact of whatever preset was
    dialed on the camera, not a correction the light or the film calls for. Channel separation
    for these captures comes from the triplet or the sensor unmix instead.

    A Single Exposure under narrowband light is flagged by its calibrated sensor crosstalk matrix.
    """
    if rgbscan is not None and is_rgb_triplet(rgbscan):
        return "trichrome"
    if process is not None and process.sensor_matrix is not None:
        return "narrowband"
    return ""


def _apply_ice(rgb: np.ndarray, ir: np.ndarray, retouch: RetouchConfig) -> np.ndarray:
    """Apply IR dust correction to a linear RGB buffer using the IR channel."""
    from negpy.features.retouch.logic import (
        apply_ir_attenuation,
        apply_score_repair,
        downsample_ir,
        ir_defect_score,
        ir_attenuation_onset,
        ir_detect_cutoff,
        ir_detect_target,
        ir_ratio_and_gain,
    )

    target = ir_detect_target(max(rgb.shape[:2]), max(rgb.shape[:2]))
    ir_det = downsample_ir(np.ascontiguousarray(ir, dtype=np.float32), target)
    h, w = rgb.shape[:2]
    if max(h, w) > target:
        s = target / max(h, w)
        rgb_det = negpy_core.resize_area(np.ascontiguousarray(rgb, dtype=np.float32), (max(1, round(w * s)), max(1, round(h * s))))
    else:
        rgb_det = rgb
    onset = ir_attenuation_onset(retouch.ir_threshold)
    ratio_det, gain_det, degenerate, _ = ir_ratio_and_gain(ir_det, rgb_det, onset)
    if degenerate:
        return rgb
    score_det = ir_defect_score(ratio_det, ir_detect_cutoff(retouch.ir_threshold, retouch.ir_attenuation), onset)
    out = apply_ir_attenuation(rgb, gain_det) if retouch.ir_attenuation else rgb
    out = apply_score_repair(out, score_det)
    return out


def _decode_linear(
    file_path: str,
    geometry: Optional[GeometryConfig] = None,
    expansion: Optional[float] = None,
    rgbscan: Optional[RgbScanConfig] = None,
    stitch: Optional[StitchConfig] = None,
    hdr: Optional[HdrConfig] = None,
    flatfield: Optional[FlatFieldConfig] = None,
    process: Optional[ProcessConfig] = None,
    apply_wb: bool = False,
    apply_flatfield: bool = False,
    apply_sensor: bool = False,
    apply_lens: bool = False,
    half: int = 0,
    gamma_key: str = "linear",
    ice: Optional[IceSettings] = None,
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[_CameraWB], _SourceMeta]:
    """Decode to an oriented float32 buffer. Returns (rgb, ir_or_none, camera_wb_or_none, source_meta)."""
    lens = LensCorrections()
    if apply_lens and geometry is not None:
        lens = LensCorrections(geometry.lens_distortion_from_metadata, geometry.lens_ca_from_metadata)
    rgb, ir, wb, meta = _decode_source(
        file_path,
        expansion=expansion,
        rgbscan=rgbscan,
        stitch=stitch,
        hdr=hdr,
        flatfield=flatfield,
        process=process,
        apply_wb=apply_wb,
        apply_flatfield=apply_flatfield,
        apply_sensor=apply_sensor,
        lens=lens,
        gamma_key=gamma_key,
        ice=ice,
    )
    if geometry is not None:
        rgb = _apply_user_geometry(rgb, geometry)
        if ir is not None:
            ir = _apply_user_geometry(ir, geometry)
    # After rot90 and flips, in GeometryProcessor's order; IR takes the same warp so ICE stays aligned.
    # A half skips it: its k1 is centered on the half, not on the whole scan the dump holds.
    if apply_lens and geometry is not None and geometry.distortion_k1 != 0.0 and not half:
        rgb = apply_radial_distortion(rgb, geometry.distortion_k1)
        if ir is not None:
            ir = apply_radial_distortion(ir, geometry.distortion_k1)
        meta = replace(meta, lens_corrected=True)
    return rgb, ir, wb, meta


def _decode_source(
    file_path: str,
    expansion: Optional[float] = None,
    rgbscan: Optional[RgbScanConfig] = None,
    stitch: Optional[StitchConfig] = None,
    hdr: Optional[HdrConfig] = None,
    flatfield: Optional[FlatFieldConfig] = None,
    process: Optional[ProcessConfig] = None,
    apply_wb: bool = False,
    apply_flatfield: bool = False,
    apply_sensor: bool = False,
    lens: LensCorrections = LensCorrections(),
    gamma_key: str = "linear",
    ice: Optional[IceSettings] = None,
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[_CameraWB], _SourceMeta]:
    """Source bakes and EXIF orientation, no user geometry. Flat Field runs before the lens warp.

    Only a single camera RAW takes the embedded warp, as in `prepare_lens_source`.
    """
    wb_blocked = bool(wb_bake_block_reason(rgbscan, process))
    demosaic = process.demosaic_export if process is not None else DemosaicMode.AUTO
    if stitch is not None and stitch.stitch_enabled and stitch.stitch_paths:
        rgb, ir, wb, meta = _decode_stitch(file_path, stitch, flatfield, process)
        if apply_wb and not wb_blocked and wb is not None:
            rgb = _apply_white_balance(rgb, wb)
        return rgb, ir, wb, meta
    # Ahead of every per-format branch below, because each of those returns. Otherwise a
    # bracket of anything but plain camera RAW would export as its unmerged reference frame:
    # the canvas merged, the file did not, and nothing said so.
    if hdr is not None and hdr_active(hdr):
        rgb, wb, meta = _decode_hdr(file_path, hdr, expansion=expansion, gamma_key=gamma_key, process=process)
        if apply_flatfield and flatfield is not None:
            rgb = _apply_flatfield_correction(rgb, flatfield, orientation=read_orientation(file_path))
        if apply_sensor and process is not None and process.sensor_matrix is not None:
            rgb = apply_sensor_correction(rgb, process.sensor_matrix, process.sensor_unmix)
        if apply_wb and not wb_blocked and wb is not None:
            rgb = _apply_white_balance(rgb, wb)
        return rgb, None, wb, meta
    if PakonLoader.can_handle(file_path):
        rgb, ir = _decode_pakon(file_path, expansion=expansion)
        meta = _SourceMeta(make="Pakon", model=_pakon_spec_desc(file_path))
        return rgb, ir, None, meta
    if _is_dng(file_path) and _is_linearraw_dng(file_path):
        meta = _read_source_meta_tiff(file_path)
        rgb, ir = _decode_dng(file_path, expansion=expansion)
        return rgb, ir, None, meta
    if is_coolscan_nef(file_path):
        meta = _read_source_meta_tiff(file_path)
        rgb, ir = _decode_nef(file_path, gamma_key=gamma_key)
        return rgb, ir, None, meta
    if is_flextight_fff(file_path):
        meta = _read_fff_meta(file_path)
        rgb, ir = _decode_fff(file_path)
        return rgb, ir, None, meta
    if is_noritsu_raw(file_path):
        rgb, ir = _decode_noritsu(file_path, expansion=expansion)
        meta = _SourceMeta(make="Noritsu")
        return rgb, ir, None, meta
    if _is_camera_raw(file_path):
        if rgbscan is not None and is_rgb_triplet(rgbscan):
            rgb, ir, wb, meta = _decode_camera_raw_triplet(file_path, rgbscan, demosaic)
            if apply_flatfield and flatfield is not None:
                rgb = _apply_flatfield_correction(rgb, flatfield, orientation=read_orientation(file_path))
            if apply_wb and not wb_blocked and wb is not None:
                rgb = _apply_white_balance(rgb, wb)
            return rgb, ir, wb, meta
        meta = _read_source_meta_tiff(file_path)
        rgb, wb, decode_meta, lens_meta = _decode_camera_raw_buffer(file_path, demosaic)
        orientation = read_orientation(file_path)
        ir = load_camera_ir(file_path, rgb, orientation)
        if ir is not None:
            ir = warp_camera_ir(ir, {"lens_correction": lens_meta, "orientation": orientation}, lens)
        if apply_flatfield and flatfield is not None:
            rgb = _apply_flatfield_correction(rgb, flatfield, orientation=read_orientation(file_path))
        warped = bool(lens.distortion and lens_meta.distortion or lens.ca and lens_meta.ca)
        if warped:
            rgb = apply_lens(rgb, lens_meta, read_orientation(file_path), lens)
        merged = _SourceMeta(
            make=meta.make or decode_meta.make,
            model=meta.model or decode_meta.model,
            datetime=meta.datetime or decode_meta.datetime,
            demosaic=decode_meta.demosaic,
            lens_corrected=warped,
        )
        if apply_sensor and process is not None and process.sensor_matrix is not None:
            rgb = apply_sensor_correction(rgb, process.sensor_matrix, process.sensor_unmix)
        if apply_wb and not wb_blocked and wb is not None:
            rgb = _apply_white_balance(rgb, wb)
        return rgb, ir, wb, merged
    if _is_tiff(file_path):
        meta = _read_source_meta_tiff(file_path)
        rgb, ir, ice_status = _decode_tiff(file_path, gamma_key=gamma_key, expansion=expansion, ice=ice)
        return rgb, ir, None, replace(meta, ice_status=ice_status)
    raise ValueError(tr("Linear Output is not supported for this file type: {value}", value=file_path))


PAKON_EXPANSION = 4.0
NORITSU_EXPANSION = 16.0
_F335_SIZE = 72000000


def _is_pakon_f335(file_path: str) -> bool:
    try:
        return abs(os.path.getsize(file_path) - _F335_SIZE) < 1024
    except OSError:
        return False


def _default_pakon_expansion(file_path: str) -> float:
    # F335 is 16-bit; all others assumed 14-bit (confirmed for F135, unverified for 2k Square / Panoram).
    return 1.0 if _is_pakon_f335(file_path) else PAKON_EXPANSION


def _pakon_spec_desc(file_path: str) -> str:
    try:
        file_size = os.path.getsize(file_path)
        spec = next((s for s in PakonLoader.PAKON_SPECS if abs(file_size - s["size"]) < 1024), None)
        if spec:
            return spec["desc"]
        header = PakonLoader.read_header(file_path)
        return f"{header[1]}x{header[0]}" if header else "Unknown"
    except OSError:
        return "Unknown"


def _decode_tiff(
    file_path: str,
    gamma_key: str = "linear",
    expansion: Optional[float] = None,
    ice: Optional[IceSettings] = None,
) -> tuple[np.ndarray, Optional[np.ndarray], str]:
    """Read a TIFF, optionally linearize. Returns (rgb, ir_or_none, ICE status)."""
    from negpy.infrastructure.loaders.ir_planes import find_ir_plane
    from negpy.infrastructure.loaders.tiff_loader import _extract_ir_from_extrasamples, _read_sidecar_ir, ice_readable

    from negpy.infrastructure.loaders.tiff_loader import planar_to_chunky

    with _tifffile.TiffFile(file_path) as tif:
        page = tif.pages[0]
        arr = planar_to_chunky(page.asarray(), getattr(page, "planarconfig", 1))
    if arr.dtype in (np.uint8, np.uint16):
        f32 = negpy_core.int_to_unit_float32(np.ascontiguousarray(arr))
    else:
        scale = 1.0 / float(np.iinfo(arr.dtype).max) if np.issubdtype(arr.dtype, np.integer) else 1.0
        f32 = arr.astype(np.float32) * scale

    ir: Optional[np.ndarray] = None
    valid: Optional[np.ndarray] = None
    if f32.ndim == 3 and f32.shape[2] == 4:
        f32, ir = _extract_ir_from_extrasamples(file_path, f32)
    elif f32.ndim == 2:
        f32 = np.stack([f32, f32, f32], axis=2)

    if ir is None:
        try:
            with _tifffile.TiffFile(file_path) as tif:
                ir = find_ir_plane(tif.pages[1:], f32.shape[0], f32.shape[1])
        except Exception:
            pass

    if ir is None:
        ir, valid = _read_sidecar_ir(file_path)

    ice_status = ""
    if ice is not None and ir is not None and arr.ndim == 3:
        samples = np.ascontiguousarray(arr[..., :3])
        scan = ice_readable(file_path, samples, ir)
        if scan is not None:
            samples, report = ice_scan(samples, ir, scan, ice, valid)
            ice_status = report.get("ice_status", "")
            if ice_status:
                f32 = negpy_core.int_to_unit_float32(samples)

    f32 = negpy_core.clip01(np.ascontiguousarray(f32))
    if gamma_key != "linear":
        f32 = _linearize(f32, gamma_key)
    if expansion is not None and expansion > 1.0:
        f32 = _expand(f32, expansion)
    orientation = read_orientation(file_path)
    f32 = apply_exif_orientation(f32, orientation)
    if ir is not None:
        ir = apply_exif_orientation(ir, orientation)
    return f32, ir, ice_status


def _decode_pakon(file_path: str, expansion: Optional[float] = None) -> tuple[np.ndarray, None]:
    loader = PakonLoader()
    ctx_mgr, metadata = loader.load(file_path)
    with ctx_mgr as wrapper:
        if not isinstance(wrapper, NonStandardFileWrapper):
            raise TypeError(tr("Expected NonStandardFileWrapper from PakonLoader"))
        f32 = wrapper.data
    factor = expansion if expansion is not None else _default_pakon_expansion(file_path)
    if factor > 1.0:
        f32 = _expand(f32, factor)
    f32 = apply_exif_orientation(f32, metadata.get("orientation", 0))
    return f32, None


def _decode_via_loader(
    loader: Any,
    file_path: str,
    gamma_key: str = "linear",
    expansion: Optional[float] = None,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    ctx_mgr, metadata = loader.load(file_path, linear_raw=True)
    with ctx_mgr as wrapper:
        f32 = wrapper.data if isinstance(wrapper, NonStandardFileWrapper) else np.asarray(wrapper)
    ir = metadata.get("ir")
    f32 = negpy_core.clip01(np.ascontiguousarray(f32, dtype=np.float32))
    if gamma_key != "linear":
        f32 = _linearize(f32, gamma_key)
    if expansion is not None and expansion > 1.0:
        f32 = _expand(f32, expansion)
    orientation = metadata.get("orientation", 0)
    f32 = apply_exif_orientation(f32, orientation)
    if ir is not None:
        ir = apply_exif_orientation(ir, orientation)
    return f32, ir


def _decode_nef(
    file_path: str,
    gamma_key: str = "linear",
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Read a Coolscan NEF via the main loader. Returns (rgb, ir_or_none)."""
    from negpy.infrastructure.loaders.nef_loader import NefLoader

    return _decode_via_loader(NefLoader(), file_path, gamma_key)


def _decode_fff(file_path: str) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Read a Flextight FFF via the main loader. Returns (rgb, ir_or_none)."""
    from negpy.infrastructure.loaders.fff_loader import FffLoader

    return _decode_via_loader(FffLoader(), file_path)


def _decode_noritsu(
    file_path: str,
    expansion: Optional[float] = None,
) -> tuple[np.ndarray, None]:
    """Read a headerless Noritsu EZController RAW. Returns (rgb, None)."""
    dims = detect_noritsu_dims(file_path)
    if dims is None:
        raise ValueError(tr("Unknown Noritsu dimensions for {value}", value=file_path))
    w, h = dims
    with open(file_path, "rb") as f:
        data = np.fromfile(f, dtype="<u2", count=w * h * 3)
    arr = data.reshape(h, w, 3)[:, :, ::-1]  # BGR → RGB
    f32 = negpy_core.normalized(np.ascontiguousarray(arr), 65535.0)
    factor = expansion if expansion is not None else NORITSU_EXPANSION
    if factor > 1.0:
        f32 = _expand(f32, factor)
    return f32, None


def _decode_dng(file_path: str, expansion: Optional[float] = None) -> tuple[np.ndarray, Optional[np.ndarray]]:
    peeked_4ch = _peek_linearraw_4ch(file_path)
    if peeked_4ch is not None:
        rgb, ir = peeked_4ch
        if expansion is not None and expansion > 1.0:
            rgb = _expand(rgb, expansion)
        orientation = read_orientation(file_path)
        return apply_exif_orientation(rgb, orientation), apply_exif_orientation(ir, orientation)

    # 3-channel LinearRaw (SilverFast HDRi, and DNG 1.7 JPEG-XL from DxO PhotoLab/PureRAW and
    # Lightroom Enhance): the same tag-aware decode as the RawpyLoader import fallback, so
    # BlackLevel, WhiteLevel and LinearizationTable are applied here too (see
    # _peek_linear_dng_rgb). It returns [0,1]-clamped data or raises, so wrap it and callers
    # still see ValueError on failure, not a raw tifffile, imagecodecs or numpy exception.
    try:
        peeked_3ch = _peek_linear_dng_rgb(file_path)
    except Exception as e:
        raise ValueError(tr("Failed to read LinearRaw data from {value}: {value1}", value=file_path, value1=e)) from e
    if peeked_3ch is None:
        raise ValueError(tr("No LinearRaw IFD found in {value}", value=file_path))
    rgb = peeked_3ch[0]
    if expansion is not None and expansion > 1.0:
        rgb = _expand(rgb, expansion)

    ir = _peek_hdri_ir_page(file_path)
    if ir is not None and ir.shape[:2] != rgb.shape[:2]:
        # DefaultCrop* trimmed rgb but the HDRi IR page is still full sensor size. Fail loudly
        # instead of pairing misaligned planes on export.
        raise ValueError(
            tr(
                "LinearRaw RGB {value} and IR plane {value1} size mismatch in {value2} (DefaultCrop* tag with an HDRi IR page?)",
                value=rgb.shape[:2],
                value1=ir.shape[:2],
                value2=file_path,
            )
        )
    orientation = read_orientation(file_path)
    rgb = apply_exif_orientation(rgb, orientation)
    if ir is not None:
        ir = apply_exif_orientation(ir, orientation)
    return rgb, ir


def _decode_camera_raw_buffer(file_path: str, demosaic: str = DemosaicMode.AUTO) -> tuple[np.ndarray, _CameraWB, _SourceMeta, LensMetadata]:
    """Decode a camera RAW to an oriented float32 buffer without applying user geometry.

    Returns (f32, camera_wb, source_meta, lens); `lens` is bound to this decode's visible area.
    """
    raw: Any = rawpy.imread(file_path)
    if is_arq(file_path):
        raw = ArqRaw(raw)
    wb = _CameraWB(
        as_shot=tuple(raw.camera_whitebalance),  # type: ignore[arg-type]
        daylight=tuple(raw.daylight_whitebalance),  # type: ignore[arg-type]
    )
    ts = raw.other.timestamp
    dt_str = ts.strftime("%Y:%m:%d %H:%M:%S") if ts else None
    algo, label = resolve_demosaic(raw, demosaic)
    lens = bind_decode(read_lens_metadata(file_path), raw)
    f32 = postprocess_f32(
        raw,
        file_path,
        gamma=(1, 1),
        no_auto_bright=True,
        user_wb=[1, 1, 1, 1],
        output_bps=16,
        output_color=rawpy.ColorSpace.raw,
        demosaic_algorithm=algo,
        user_flip=0,
        adjust_maximum_thr=0.0,
    )
    raw.close()
    orientation = read_orientation(file_path)
    f32 = apply_exif_orientation(f32, orientation)
    meta = _SourceMeta(datetime=dt_str, demosaic=label)
    return f32, wb, meta, lens


def _decode_hdr(
    file_path: str,
    hdr: HdrConfig,
    expansion: Optional[float] = None,
    gamma_key: str = "linear",
    process: Optional[ProcessConfig] = None,
) -> tuple[np.ndarray, Optional[_CameraWB], _SourceMeta]:
    """Decode a bracket and merge it into one buffer, in the reference frame's units.

    file_path is the reference, and every frame goes back through `_decode_linear` so a
    bracket decodes exactly as its frames do on their own — whatever the format. Source
    corrections are left to the caller: they belong after the merge, since the decode pins
    the white level the merge's thresholds key on.
    """

    # `process` rides along for the demosaic choice only; corrections stay after the merge.
    reference_f32, _, wb, meta = _decode_linear(file_path, expansion=expansion, gamma_key=gamma_key, process=process)

    def _decode(path: str) -> np.ndarray:
        # The reference is already decoded; only the siblings are pulled, one at a time.
        return reference_f32 if path == file_path else _decode_linear(path, expansion=expansion, gamma_key=gamma_key, process=process)[0]

    file_meta = _read_source_meta_tiff(file_path)
    merged_meta = _SourceMeta(
        make=file_meta.make or meta.make,
        model=file_meta.model or meta.model,
        datetime=file_meta.datetime or meta.datetime,
        demosaic=meta.demosaic,
    )
    f32 = merge_bracket(_decode, file_path, hdr)
    return f32, wb, merged_meta


def _decode_camera_raw_triplet(
    file_path: str, rgbscan: RgbScanConfig, demosaic: str = DemosaicMode.AUTO
) -> tuple[np.ndarray, Optional[np.ndarray], Optional[_CameraWB], _SourceMeta]:
    """Decode three narrowband exposures and merge into one RGB buffer."""
    demosaic = triplet_demosaic(demosaic)
    primary_f32, wb, meta, _ = _decode_camera_raw_buffer(file_path, demosaic)
    file_meta = _read_source_meta_tiff(file_path)
    merged_meta = _SourceMeta(
        make=file_meta.make or meta.make,
        model=file_meta.model or meta.model,
        datetime=file_meta.datetime or meta.datetime,
        demosaic=meta.demosaic,
    )

    cache: dict[str, np.ndarray] = {file_path: primary_f32}

    def _decode(path: str) -> np.ndarray:
        if path in cache:
            return cache[path]
        buf, _, _, _ = _decode_camera_raw_buffer(path, demosaic)
        cache[path] = buf
        return buf

    f32 = merge_rgb_triplet(_decode, file_path, rgbscan.green_path, rgbscan.blue_path, align=rgbscan.align)
    # The alignment warp's cubic interpolation rings past 1.0 near a sharp edge, and nothing
    # downstream clips before the final TIFF write, so a correction applied here would multiply
    # an out-of-range value instead of the ceiling it stands in for.
    f32 = np.clip(f32, 0.0, 1.0)
    return f32, load_camera_ir(file_path, f32, read_orientation(file_path)), wb, merged_meta


def _decode_stitch_part(
    file_path: str,
    rgbscan: Optional[RgbScanConfig],
    flatfield: Optional[FlatFieldConfig],
    process: Optional[ProcessConfig],
    unmix: bool = True,
) -> tuple[np.ndarray, Optional[_CameraWB], _SourceMeta]:
    """Decode one stitch part as it decodes alone: flatfield, a triplet merge for a triplet *rgbscan*, and the sensor
    correction when ``unmix``, never for a triplet (narrowband exposures carry no crosstalk). Returns (buffer, as-shot WB,
    source metadata)."""
    is_triplet = rgbscan is not None and is_rgb_triplet(rgbscan)
    demosaic = process.demosaic_export if process is not None else DemosaicMode.AUTO

    wb: Optional[_CameraWB] = None
    meta = _SourceMeta()
    if is_triplet:
        demosaic = triplet_demosaic(demosaic)
        primary_f32, wb, meta, _ = _decode_camera_raw_buffer(file_path, demosaic)
        cache: dict[str, np.ndarray] = {file_path: primary_f32}

        def _decode(path: str) -> np.ndarray:
            if path in cache:
                return cache[path]
            buf, _, _, _ = _decode_camera_raw_buffer(path, demosaic)
            cache[path] = buf
            return buf

        f32 = merge_rgb_triplet(_decode, file_path, rgbscan.green_path, rgbscan.blue_path, align=rgbscan.align)
        f32 = np.clip(f32, 0.0, 1.0)  # see _decode_camera_raw_triplet: the warp can ring past 1.0
    else:
        f32, _, wb, meta = _decode_linear(file_path, process=process)

    if flatfield is not None:
        f32 = _apply_flatfield_correction(f32, flatfield, orientation=read_orientation(file_path))
    if unmix and not is_triplet and process is not None and process.sensor_matrix is not None:
        f32 = apply_sensor_correction(f32, process.sensor_matrix, process.sensor_unmix)
    return f32, wb, meta


def _decode_stitch(
    file_path: str,
    stitch: StitchConfig,
    flatfield: Optional[FlatFieldConfig],
    process: Optional[ProcessConfig],
) -> tuple[np.ndarray, None, Optional[_CameraWB], _SourceMeta]:
    """Decode all stitch parts, apply per-part corrections, and assemble."""
    all_paths = [file_path, *stitch.stitch_paths]
    has_triplets = stitch_has_triplets(stitch)

    parts: list[np.ndarray] = []
    for i, path in enumerate(all_paths):
        part_rgbscan: Optional[RgbScanConfig] = None
        if i < len(stitch.stitch_triplets):
            green, blue = stitch.stitch_triplets[i]
            if green and blue:
                part_rgbscan = RgbScanConfig(enabled=True, green_path=green, blue_path=blue, align=stitch.stitch_align)
        # Unmixed once, assembled: the unmix reads the film base from the frame.
        f32, part_wb, part_meta = _decode_stitch_part(path, part_rgbscan, flatfield, process, unmix=has_triplets)
        parts.append(f32)
        if i == 0:
            wb, decode_meta = part_wb, part_meta

    primary_meta = _read_source_meta_tiff(file_path)
    merged_meta = _SourceMeta(
        make=primary_meta.make or decode_meta.make,
        model=primary_meta.model or decode_meta.model,
        datetime=primary_meta.datetime or decode_meta.datetime,
        demosaic=decode_meta.demosaic,
    )

    irs: list[None] = [None] * len(parts)
    f32, _ = stitch_composite(parts, irs, stitch)
    if not has_triplets and process is not None and process.sensor_matrix is not None:
        f32 = apply_sensor_correction(f32, process.sensor_matrix, process.sensor_unmix)
    return f32, None, wb if not has_triplets else None, merged_meta


def _normalize_wb_rgb(wb: tuple[float, float, float, float]) -> tuple[float, float, float]:
    """Normalize RGGB multipliers to green=1, return (R, G, B).

    A 3-color CFA (X-Trans and others) reports the second green multiplier as 0 rather
    than a duplicate of the first; averaging it in as-is would halve the green normalizer
    and double the R/B gains.
    """
    g2 = wb[3] if wb[3] > 0 else wb[1]
    g = (wb[1] + g2) / 2.0 if (wb[1] + g2) > 0 else 1.0
    return (wb[0] / g, 1.0, wb[2] / g)


def _build_xmp(source_path: str, wb: _CameraWB, title: str = "", wb_applied: bool = False) -> bytes:
    from xml.sax.saxutils import escape

    raw_name = escape(os.path.basename(source_path))
    title = escape(title)
    title_block = ""
    if title:
        title_block = f"  <dc:title>\n   <rdf:Alt>\n    <rdf:li xml:lang='x-default'>{title}</rdf:li>\n   </rdf:Alt>\n  </dc:title>\n"
    desc_block = ""
    if not wb_applied:
        r, g, b = _normalize_wb_rgb(wb.as_shot)
        desc_block = (
            "  <dc:description>\n"
            "   <rdf:Alt>\n"
            f"    <rdf:li xml:lang='x-default'>RAW-WB: {r:.6f} {g:.6f} {b:.6f}</rdf:li>\n"
            "   </rdf:Alt>\n"
            "  </dc:description>\n"
        )
    xmp = (
        "<?xpacket begin='﻿' id='W5M0MpCehiHzreSzNTczkc9d'?>\n"
        "<x:xmpmeta xmlns:x='adobe:ns:meta/'>\n"
        "<rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>\n"
        " <rdf:Description rdf:about=''\n"
        "  xmlns:crs='http://ns.adobe.com/camera-raw-settings/1.0/'>\n"
        f"  <crs:RawFileName>{raw_name}</crs:RawFileName>\n"
        " </rdf:Description>\n"
        " <rdf:Description rdf:about=''\n"
        "  xmlns:dc='http://purl.org/dc/elements/1.1/'>\n"
        f"{title_block}"
        f"{desc_block}"
        " </rdf:Description>\n"
        "</rdf:RDF>\n"
        "</x:xmpmeta>\n"
        "<?xpacket end='w'?>"
    )
    return xmp.encode("utf-8")


def _effective_expansion(file_path: str, expansion: Optional[float]) -> float:
    if PakonLoader.can_handle(file_path):
        factor = expansion if expansion is not None else _default_pakon_expansion(file_path)
        return factor if factor > 1.0 else 1.0
    if is_noritsu_raw(file_path):
        factor = expansion if expansion is not None else NORITSU_EXPANSION
        return factor if factor > 1.0 else 1.0
    if _is_dng(file_path) and _is_linearraw_dng(file_path):
        return expansion if (expansion is not None and expansion > 1.0) else 1.0
    if _is_tiff(file_path):
        return expansion if (expansion is not None and expansion > 1.0) else 1.0
    return 1.0


def _source_format_label(
    file_path: str,
    rgbscan: Optional[RgbScanConfig] = None,
    stitch: Optional[StitchConfig] = None,
) -> str:
    is_stitch = stitch is not None and stitch.stitch_enabled and stitch.stitch_paths
    if PakonLoader.can_handle(file_path):
        return f"Pakon {_pakon_spec_desc(file_path)}"
    if _is_dng(file_path) and _is_linearraw_dng(file_path):
        return "DNG LinearRaw"
    if is_coolscan_nef(file_path):
        return "Coolscan NEF"
    if is_flextight_fff(file_path):
        return "Flextight FFF"
    if is_noritsu_raw(file_path):
        return "Noritsu RAW"
    if _is_camera_raw(file_path):
        if is_stitch and stitch_has_triplets(stitch):
            n = 1 + len(stitch.stitch_paths)
            return f"camera RAW (stitch {n}-part, RGB triplet)"
        if is_stitch:
            n = 1 + len(stitch.stitch_paths)
            return f"camera RAW (stitch {n}-part)"
        if rgbscan is not None and is_rgb_triplet(rgbscan):
            return "camera RAW (RGB triplet)"
        return "camera RAW"
    if _is_tiff(file_path):
        return "TIFF"
    return "unknown"


def _parse_tiff_datetime(dt_str: Optional[str]) -> Optional[str]:
    """Validate/normalise a TIFF DateTime string to ``YYYY:MM:DD HH:MM:SS``."""
    if not dt_str:
        return None
    from datetime import datetime

    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y.%m.%d %H.%M.%S", "%Y:%m:%d", "%Y-%m-%d"):
        try:
            parsed = datetime.strptime(dt_str.strip(), fmt)
            return parsed.strftime("%Y:%m:%d %H:%M:%S")
        except ValueError:
            continue
    return None


def _sensor_record(process: Optional[ProcessConfig]) -> bool | str:
    """The unmix as the description records it: its Method's name when a matrix was applied."""
    if process is None or process.sensor_matrix is None:
        return True
    return SensorUnmix(process.sensor_unmix).label


def _linear_description(
    source_name: str,
    camera_wb: Optional[_CameraWB],
    expansion: float,
    source_format: str,
    wb_applied: bool,
    flatfield_applied: bool,
    sensor_applied: bool | str,
    ice_applied: bool,
    gamma_key: str,
    demosaic: Optional[str] = None,
    lens_applied: bool = False,
) -> str:
    """The processing record both linear writers stamp on their output."""
    parts = [f"source: {source_format or source_name}"]
    if expansion > 1.0:
        parts.append(f"expansion: x{expansion:g}")
    else:
        parts.append("no scaling")
    if gamma_key != "linear":
        gamma_labels = dict(TIFF_GAMMA_OPTIONS)
        parts.append(f"linearized from {gamma_labels.get(gamma_key, gamma_key)}")
    if demosaic:
        parts.append(f"demosaic: {demosaic}")
    if camera_wb is not None:
        r, g, b = _normalize_wb_rgb(camera_wb.as_shot)
        if wb_applied:
            parts.append(f"WB applied (as-shot: {r:.3f} {g:.3f} {b:.3f})")
        else:
            parts.append(f"no WB applied (as-shot: {r:.3f} {g:.3f} {b:.3f})")
    sensor = f"sensor ({sensor_applied})" if isinstance(sensor_applied, str) else "sensor"
    applied = (("flatfield", flatfield_applied), ("lens", lens_applied), (sensor, sensor_applied), ("ICE", ice_applied))
    corrections = [s for s, on in applied if on]
    if corrections:
        parts.append(f"corrections: {', '.join(corrections)}")
    parts.append("no color management")
    return f"NegPy Linear Output -- {', '.join(parts)}."


# A linear dump keeps the source's pixel dimensions, so it keeps its resolution. This is
# the fallback for a source that declares none: readers report tifffile's unit-less
# default as 1 DPI.
NOMINAL_DPI = 300


def _write_bytes(dest, data: bytes) -> None:
    """Write to a path or an already-open file-like *dest*."""
    if hasattr(dest, "write"):
        dest.write(data)
        return
    # Through a part file, so a failed write never destroys the file it would replace.
    part = f"{dest}.part"
    try:
        with open(part, "wb") as fh:
            fh.write(data)
        replace_file(part, dest)
    except BaseException:
        safe_unlink(part)
        raise


def _linear_resolution(source_path: Optional[str]) -> "Resolution":
    from negpy.features.metadata import resolution as resolution_source

    return resolution_source.read_source(source_path) or Resolution.from_dpi(NOMINAL_DPI)


def _write_tiff(
    f32: np.ndarray,
    dest,
    source_name: str,
    camera_wb: Optional[_CameraWB] = None,
    resolution: Optional[Resolution] = None,
    source_path: Optional[str] = None,
    source_meta: Optional[_SourceMeta] = None,
    expansion: float = 1.0,
    source_format: str = "",
    wb_applied: bool = False,
    flatfield_applied: bool = False,
    sensor_applied: bool | str = False,
    ice_applied: bool = False,
    gamma_key: str = "linear",
    compression: TiffCompression = TiffCompression.ZIP,
) -> None:
    """Write a float32 buffer as an untagged 16-bit TIFF to *dest* (path or file-like)."""
    res = resolution or _linear_resolution(source_path)
    u16 = _to_uint16_jit(np.ascontiguousarray(f32, dtype=np.float32))
    photometric = "rgb" if f32.ndim == 3 else "minisblack"
    description = _linear_description(
        source_name,
        camera_wb,
        expansion,
        source_format,
        wb_applied,
        flatfield_applied,
        sensor_applied,
        ice_applied,
        gamma_key,
        demosaic=source_meta.demosaic if source_meta is not None else None,
        lens_applied=source_meta is not None and source_meta.lens_corrected,
    )

    extratags: list[tuple] = []
    dt: Optional[str] = None
    try:
        if camera_wb is not None and source_path is not None:
            xmp_bytes = _build_xmp(source_path, camera_wb, title=description, wb_applied=wb_applied)
            extratags.append((700, 1, len(xmp_bytes), xmp_bytes, True))
        if source_meta is not None:
            if source_meta.make:
                extratags.append((271, 2, 0, source_meta.make, True))
            if source_meta.model:
                extratags.append((272, 2, 0, source_meta.model, True))
        dt = _parse_tiff_datetime((source_meta.datetime if source_meta else None) or None)
    except Exception:
        extratags = []
        dt = None

    _write_bytes(
        dest,
        encode_tiff(
            u16,
            resolution=res,
            compression=compression,
            photometric=photometric,
            description=description,
            software="NegPy",
            datetime=dt,
            extratags=extratags or None,
            metadata=None,
        ),
    )


def _write_ir_tiff(
    ir: np.ndarray, dest, resolution: Optional[Resolution] = None, compression: TiffCompression = TiffCompression.ZIP
) -> None:
    """Write a single-channel IR buffer as an untagged 16-bit grayscale TIFF."""
    u16 = _to_uint16_jit(np.ascontiguousarray(ir[:, :, np.newaxis] if ir.ndim == 2 else ir, dtype=np.float32))
    if u16.ndim == 3 and u16.shape[2] == 1:
        u16 = u16[:, :, 0]
    # No filename in the description: TIFF tag 270 is 7-bit ASCII only, and a
    # non-ASCII source name would make imwrite raise after the header is written.
    description = "NegPy Linear Output -- infrared channel."
    res = resolution or Resolution.from_dpi(NOMINAL_DPI)
    try:
        _write_bytes(
            dest,
            encode_tiff(u16, resolution=res, compression=compression, photometric="minisblack", description=description),
        )
    except Exception:
        # The sidecar is a bonus artifact; never let it kill the export or leave
        # a header-only stub that looks like a real file.
        try:
            os.unlink(dest)
        except OSError:
            pass


def _write_ir_jxl(ir: np.ndarray, dest, effort: int = 7) -> None:
    """Write a single-channel IR buffer as a lossless 16-bit grayscale JPEG XL.

    Unlike the RGB path (see _write_jxl), greyscale has no primaries field to get
    wrong — transfer=LINEAR is the only tag asserted, and it's true. The sidecar is an
    auxiliary data plane rather than a picture, so it carries no metadata box at all,
    resolution included.
    """
    u16 = _to_uint16_jit(np.ascontiguousarray(ir[:, :, np.newaxis] if ir.ndim == 2 else ir, dtype=np.float32))
    if u16.ndim == 3 and u16.shape[2] == 1:
        u16 = u16[:, :, 0]
    bits = imagecodecs.jpegxl_encode(
        np.ascontiguousarray(u16),
        bitspersample=16,
        photometric="GRAY",
        transfer="LINEAR",
        lossless=True,
        effort=effort,
        numthreads=0,
    )
    data = bytes(bits)
    if hasattr(dest, "write"):
        dest.write(data)
        return
    # Through a part file, so a failed write never destroys the file it would replace.
    part = f"{dest}.part"
    try:
        with open(part, "wb") as fh:
            fh.write(data)
        replace_file(part, dest)
    except BaseException:
        safe_unlink(part)
        raise


def _attach_jxl_provenance(
    data: bytes,
    description: str,
    camera_wb: Optional[_CameraWB],
    source_path: Optional[str],
    source_meta: Optional[_SourceMeta],
    wb_applied: bool,
    resolution: Optional[Resolution] = None,
) -> bytes:
    """Give the JPEG XL dump the same processing record and device metadata the TIFF
    one carries. The container holds it in boxes, so the encoder needs no say in it."""
    import piexif

    from negpy.features.metadata.writer import embed_jxl_boxes

    try:
        res = resolution or _linear_resolution(source_path)
        zeroth: dict = {
            piexif.ImageIFD.ImageDescription: description.encode("ascii", "replace"),
            piexif.ImageIFD.Software: b"NegPy",
            piexif.ImageIFD.XResolution: res.x,
            piexif.ImageIFD.YResolution: res.y,
            piexif.ImageIFD.ResolutionUnit: res.unit,
        }
        if source_meta is not None:
            if source_meta.make:
                zeroth[piexif.ImageIFD.Make] = source_meta.make.encode("ascii", "replace")
            if source_meta.model:
                zeroth[piexif.ImageIFD.Model] = source_meta.model.encode("ascii", "replace")
            dt = _parse_tiff_datetime(source_meta.datetime or None)
            if dt:
                zeroth[piexif.ImageIFD.DateTime] = dt.encode("ascii", "replace")
        exif_bytes = piexif.dump({"0th": zeroth, "Exif": {}, "GPS": {}, "Interop": {}, "1st": {}})
        xmp_bytes = None
        if camera_wb is not None and source_path is not None:
            xmp_bytes = _build_xmp(source_path, camera_wb, title=description, wb_applied=wb_applied)
    except Exception:
        return data
    return embed_jxl_boxes(data, exif_bytes, xmp_bytes)


def _write_jxl(
    f32: np.ndarray,
    dest,
    effort: int = 7,
    source_name: str = "",
    camera_wb: Optional[_CameraWB] = None,
    source_path: Optional[str] = None,
    source_meta: Optional[_SourceMeta] = None,
    expansion: float = 1.0,
    source_format: str = "",
    wb_applied: bool = False,
    flatfield_applied: bool = False,
    sensor_applied: bool | str = False,
    ice_applied: bool = False,
    gamma_key: str = "linear",
    resolution: Optional[Resolution] = None,
) -> None:
    """Write a float32 buffer as a lossless 16-bit JPEG XL to *dest* (path or file-like).

    JPEG XL has no legal "no color info" state (its all-default ColorEncoding still
    resolves to a concrete sRGB assertion, confirmed against both this binding and the
    reference cjxl CLI) — unlike the TIFF linear output, this can never be truly
    untagged. transfer=LINEAR is pinned explicitly since the data genuinely is linear
    and leaving it unset is one implicit-default change away from silently flipping to
    nonlinear sRGB. primaries is left at the library default (sRGB) for now: the
    buffer's real primaries are source-device-native and there's no truthful concrete
    option among what this binding exposes (photometric/primaries/transfer only —
    PRIMARIES.CUSTOM needs chromaticity coordinates the binding doesn't accept).
    """
    u16 = _to_uint16_jit(np.ascontiguousarray(f32, dtype=np.float32))
    bits = imagecodecs.jpegxl_encode(
        np.ascontiguousarray(u16),
        bitspersample=16,
        photometric="RGB",
        transfer="LINEAR",
        lossless=True,
        effort=effort,
        numthreads=0,
    )
    data = _attach_jxl_provenance(
        bytes(bits),
        _linear_description(
            source_name,
            camera_wb,
            expansion,
            source_format,
            wb_applied,
            flatfield_applied,
            sensor_applied,
            ice_applied,
            gamma_key,
            demosaic=source_meta.demosaic if source_meta is not None else None,
            lens_applied=source_meta is not None and source_meta.lens_corrected,
        ),
        camera_wb,
        source_path,
        source_meta,
        wb_applied,
        resolution,
    )
    if hasattr(dest, "write"):
        dest.write(data)
        return
    # Through a part file, so a failed write never destroys the file it would replace.
    part = f"{dest}.part"
    try:
        with open(part, "wb") as fh:
            fh.write(data)
        replace_file(part, dest)
    except BaseException:
        safe_unlink(part)
        raise


def export_linear_output(
    file_path: str,
    output_path: str,
    geometry: Optional[GeometryConfig] = None,
    expansion: Optional[float] = None,
    rgbscan: Optional[RgbScanConfig] = None,
    stitch: Optional[StitchConfig] = None,
    hdr: Optional[HdrConfig] = None,
    flatfield: Optional[FlatFieldConfig] = None,
    process: Optional[ProcessConfig] = None,
    apply_wb: bool = False,
    apply_flatfield: bool = False,
    apply_sensor: bool = False,
    apply_lens: bool = False,
    half: int = 0,
    apply_ice: bool = False,
    retouch: Optional[RetouchConfig] = None,
    gamma_key: str = "linear",
    output_format: str = "tiff",
    jxl_effort: int = 7,
    tiff_compression: TiffCompression = TiffCompression.ZIP,
) -> None:
    """Decode *file_path* and write a linear 16-bit file to *output_path*.

    *output_format*: ``"tiff"`` (default, zlib-compressed, genuinely untagged) or
    ``"jxl"`` (lossless JPEG XL — always carries a concrete color tag, see
    ``_write_jxl``; not equivalent to the TIFF path's untagged output). *jxl_effort*:
    1–9 (higher = smaller file, slower encode), used only for ``"jxl"``. The IR
    sidecar (when present and not consumed by ICE) follows the same *output_format*
    as the main file — single-channel greyscale either way.
    """
    eff = _effective_expansion(file_path, expansion)
    fmt = _source_format_label(file_path, rgbscan, stitch)
    wb_applied = apply_wb and not wb_bake_block_reason(rgbscan, process)
    # Input gamma is global and can carry over from an earlier TIFF.
    if linear_output_source_type(file_path) not in GAMMA_SOURCE_TYPES:
        gamma_key = "linear"
    ret = retouch if retouch is not None else RetouchConfig()
    film = ice_film(process.process_mode) if process is not None else "negative"
    f32, ir, camera_wb, meta = _decode_linear(
        file_path,
        geometry,
        expansion=expansion,
        rgbscan=rgbscan,
        stitch=stitch,
        hdr=hdr,
        flatfield=flatfield,
        process=process,
        apply_wb=apply_wb,
        apply_flatfield=apply_flatfield,
        apply_sensor=apply_sensor,
        apply_lens=apply_lens,
        half=half,
        gamma_key=gamma_key,
        ice=IceSettings(ret.ice_threshold, ret.ice_fine, film) if apply_ice and ret.ir_engine == IR_ICE else None,
    )
    ice_applied = meta.ice_status == ICE_CLEANED
    if apply_ice and ir is not None and not meta.ice_status:
        f32 = _apply_ice(f32, ir, ret)
        ice_applied = True
    is_stitch = stitch is not None and stitch.stitch_enabled and stitch.stitch_paths
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    resolution = _linear_resolution(file_path)

    if output_format == "jxl":
        _write_jxl(
            f32,
            output_path,
            effort=jxl_effort,
            source_name=os.path.basename(file_path),
            camera_wb=camera_wb,
            source_path=file_path,
            source_meta=meta,
            expansion=eff,
            source_format=fmt,
            wb_applied=wb_applied,
            flatfield_applied=apply_flatfield or is_stitch,
            sensor_applied=_sensor_record(process) if apply_sensor or is_stitch else False,
            ice_applied=ice_applied,
            gamma_key=gamma_key,
            resolution=resolution,
        )
    else:
        _write_tiff(
            f32,
            output_path,
            os.path.basename(file_path),
            camera_wb,
            source_path=file_path,
            source_meta=meta,
            expansion=eff,
            source_format=fmt,
            wb_applied=wb_applied,
            flatfield_applied=apply_flatfield or is_stitch,
            sensor_applied=_sensor_record(process) if apply_sensor or is_stitch else False,
            ice_applied=ice_applied,
            gamma_key=gamma_key,
            resolution=resolution,
            compression=tiff_compression,
        )

    # A new file, so its filesystem dates come from the write, as in workers/export.py.
    sync_export_filesystem_dates(output_path, file_path)

    if ir is not None and not ice_applied:
        stem, _ext = os.path.splitext(output_path)
        if output_format == "jxl":
            _write_ir_jxl(ir, f"{stem}_ir.jxl", effort=jxl_effort)
        else:
            _write_ir_tiff(ir, f"{stem}_ir.tiff", resolution=resolution)
        sync_export_filesystem_dates(f"{stem}_ir.jxl" if output_format == "jxl" else f"{stem}_ir.tiff", file_path)


def export_linear_output_bytes(
    file_path: str, geometry: Optional[GeometryConfig] = None, process: Optional[ProcessConfig] = None
) -> tuple[bytes, str]:
    """Like export_linear_output but returns (tiff_bytes, filename_stem) for in-memory use.

    IR is not included in the returned bytes (use export_linear_output for IR).
    """
    eff = _effective_expansion(file_path, None)
    fmt = _source_format_label(file_path)
    f32, _ir, camera_wb, meta = _decode_linear(file_path, geometry, process=process)
    buf = io.BytesIO()
    _write_tiff(f32, buf, os.path.basename(file_path), camera_wb, source_path=file_path, source_meta=meta, expansion=eff, source_format=fmt)
    stem = os.path.splitext(os.path.basename(file_path))[0]
    return buf.getvalue(), stem
