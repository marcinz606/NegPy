import os
from collections.abc import Callable
from typing import Any, ContextManager, NamedTuple, Optional, Tuple

import negpy_core
import numpy as np
import rawpy
import tifffile
from PIL import Image

from negpy.domain.interfaces import IImageLoader
from negpy.infrastructure.loaders.helpers import (
    NonStandardFileWrapper,
    dng_bounded_preview,
    dng_quick_preview,
    embedded_preview,
    fit_bounded_preview,
    is_scanned_dng,
    read_orientation,
    uncompressed_pixel_shift,
)
from negpy.infrastructure.loaders.ir_planes import find_ir_plane
from negpy.infrastructure.loaders.lens_metadata import bind_decode, read_lens_metadata
from negpy.infrastructure.loaders.memory import PreviewMemoryEstimate
from negpy.kernel.system.logging import get_logger
from negpy.kernel.system.memory import available_system_memory_bytes

logger = get_logger(__name__)

# DNG PhotometricInterpretation value for LinearRaw (TIFF/EP §6.10.4).
_LINEAR_RAW = 34892
_JPEG_XL_COMPRESSIONS = {50002, 52546}
_PREVIEW_SEGMENT_MAX_BYTES = 64 * 1024 * 1024
_PREVIEW_BAND_BYTES = 8 * 1024 * 1024
_EMBEDDED_PREVIEW_MAX_BYTES = 64 * 1024 * 1024
_NORMALIZED_SEGMENT_WORKING_MULTIPLIER = 16
_CONVERTED_SEGMENT_WORKING_MULTIPLIER = 6


def _find_linearraw_page(tif: "tifffile.TiffFile", samples: int) -> Optional[Any]:
    """Return the main-image page carrying `samples`-sample LinearRaw data: page 0 itself
    (single-IFD DNGs) or one of its SubIFDs (VueScan/SilverFast-style thumbnail + SubIFD DNGs).

    Only NewSubfileType 0 qualifies. Adobe DNG Converter stores reduced LinearRaw previews
    beside a CFA main image; they are tone-mapped, not sensor-linear."""
    page0 = tif.pages[0]
    for page in (page0, *(page0.pages or [])):
        tags = getattr(page, "tags", None)
        if tags is None or int(getattr(page, "subfiletype", 0)) != 0:
            continue
        spp_tag = tags.get("SamplesPerPixel")
        photo_tag = tags.get("PhotometricInterpretation")
        spp = int(spp_tag.value) if spp_tag is not None else 0
        photo = int(photo_tag.value) if photo_tag is not None else 0
        if spp == samples and photo == _LINEAR_RAW:
            return page
    return None


def _is_dng(file_path: str) -> bool:
    return os.path.splitext(file_path)[1].lower() == ".dng"


def _tag_floats(tag: Optional[Any]) -> Tuple[float, ...]:
    """Flatten a TIFF tag's value to floats. tifffile returns RATIONAL/SRATIONAL tags
    (dtype 5/10) as raw numerator/denominator pairs, not pre-divided values."""
    if tag is None:
        return ()
    value = tag.value
    if not isinstance(value, (tuple, list)):
        value = (value,)
    if int(tag.dtype) in (5, 10):
        return tuple(n / d if d else 0.0 for n, d in zip(value[0::2], value[1::2]))
    return tuple(float(v) for v in value)


def _broadcast3(values: Tuple[float, ...], default: float) -> np.ndarray:
    """First 3 entries of `values` as an (R, G, B) array; a single entry broadcasts to all
    three (some writers give one BlackLevel/WhiteLevel for the whole frame); empty falls
    back to `default`."""
    if len(values) >= 3:
        return np.asarray(values[:3], dtype=np.float64)
    if len(values) == 1:
        return np.full(3, values[0], dtype=np.float64)
    return np.full(3, default, dtype=np.float64)


def _stream_linearraw_preview(
    page: Any,
    page0: Any,
    max_edge: int,
    *,
    normalize_tags: bool,
    min_preserve_ir: bool = False,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> Optional[Tuple[np.ndarray, Tuple[int, int]]]:
    """Decode LinearRaw segments into a preview-size float32 buffer."""
    shape = tuple(int(v) for v in page.shape)
    if not _linearraw_page_is_streamable(page):
        return None
    height, width, samples = shape
    if should_cancel is not None and should_cancel():
        raise InterruptedError("preview load cancelled")

    scale = min(1.0, max(1, int(max_edge)) / max(height, width))
    out_height = max(1, int(round(height * scale)))
    out_width = max(1, int(round(width * scale)))
    output = np.zeros((out_height, out_width, samples), dtype=np.float32)

    def tag(name: str) -> Optional[Any]:
        return page.tags.get(name) or page0.tags.get(name)

    dtype_max = float(np.iinfo(page.dtype).max)
    linearization_tag = tag("LinearizationTable") if normalize_tags else None
    linearization = np.asarray(linearization_tag.value, dtype=np.float32) if linearization_tag is not None else None
    black = _broadcast3(_tag_floats(tag("BlackLevel")), 0.0).astype(np.float32)
    white = _broadcast3(_tag_floats(tag("WhiteLevel")), dtype_max).astype(np.float32)
    denominator = np.maximum(white - black, 1e-6).tolist()
    black = black.tolist()
    ir_kernel = None
    if min_preserve_ir and samples == 4 and scale < 1.0:
        size = max(1, int(round(1.0 / scale)) | 1)
        if size > 1:
            ir_kernel = negpy_core.ellipse_kernel((size, size))

    segments = _linearraw_bands(page) if _linearraw_page_is_banded(page) else page.segments(maxworkers=1)
    for decoded, position, _shape in segments:
        if should_cancel is not None and should_cancel():
            raise InterruptedError("preview load cancelled")
        if decoded is None:
            continue
        tile = decoded[0] if decoded.ndim == 4 else decoded
        if tile.ndim != 3 or tile.shape[2] < samples:
            return None
        y, x = int(position[2]), int(position[3])
        valid_height = min(tile.shape[0], height - y)
        valid_width = min(tile.shape[1], width - x)
        if valid_height <= 0 or valid_width <= 0:
            continue
        source = np.ascontiguousarray(tile[:valid_height, :valid_width, :samples])
        if normalize_tags:
            data = negpy_core.tile_levels(source, black, denominator, lut=linearization)
        else:
            data = negpy_core.normalized(source, dtype_max)

        left = int(round(x * out_width / width))
        top = int(round(y * out_height / height))
        right = int(round((x + valid_width) * out_width / width))
        bottom = int(round((y + valid_height) * out_height / height))
        if right <= left or bottom <= top:
            continue
        target = (right - left, bottom - top)
        if min_preserve_ir and samples == 4:
            output[top:bottom, left:right, :3] = negpy_core.resize_area(np.ascontiguousarray(data[:, :, :3], dtype=np.float32), target)
            ir = np.ascontiguousarray(data[:, :, 3], dtype=np.float32)
            if ir_kernel is not None:
                # A boundary defect needs its inward footprint without decoding adjacent segments.
                ir = negpy_core.morphology_ex(ir, negpy_core.MORPH_ERODE, ir_kernel, border_type=negpy_core.BORDER_REPLICATE)
            output[top:bottom, left:right, 3] = negpy_core.resize_area(ir, target)
        else:
            output[top:bottom, left:right] = negpy_core.resize_area(np.ascontiguousarray(data, dtype=np.float32), target)

    full_dims = (height, width)
    if normalize_tags:
        crop_origin = _tag_floats(tag("DefaultCropOrigin"))
        crop_size = _tag_floats(tag("DefaultCropSize"))
        if len(crop_origin) >= 2 and len(crop_size) >= 2:
            ox, oy = crop_origin[:2]
            crop_width, crop_height = crop_size[:2]
            box = (
                max(0, int(round(ox * out_width / width))),
                max(0, int(round(oy * out_height / height))),
                min(out_width, int(round((ox + crop_width) * out_width / width))),
                min(out_height, int(round((oy + crop_height) * out_height / height))),
            )
            if box[2] > box[0] and box[3] > box[1]:
                output = output[box[1] : box[3], box[0] : box[2]]
                full_dims = (int(round(crop_height)), int(round(crop_width)))
    return np.ascontiguousarray(output), full_dims


def _linearraw_page_is_streamable(page: Any) -> bool:
    segment_bytes = _linearraw_segment_bytes(page)
    return segment_bytes is not None and (segment_bytes <= _PREVIEW_SEGMENT_MAX_BYTES or _linearraw_page_is_banded(page))


def _linearraw_page_is_banded(page: Any) -> bool:
    """An uncompressed chunky page with an oversized strip is one run of rows in the file, so it reads in bands."""
    segment_bytes = _linearraw_segment_bytes(page)
    if segment_bytes is None or segment_bytes <= _PREVIEW_SEGMENT_MAX_BYTES:
        return False
    if page.is_tiled or int(page.compression) != 1 or int(getattr(page, "planarconfig", 1)) != 1:
        return False
    if int(page.bitspersample) != np.dtype(page.dtype).itemsize * 8 or int(page.predictor) != 1 or int(page.fillorder) != 1:
        return False
    offsets, counts = page.dataoffsets, page.databytecounts
    height, width, samples = (int(value) for value in page.shape)
    if sum(int(count) for count in counts) != height * width * samples * np.dtype(page.dtype).itemsize:
        return False
    return all(int(offsets[i]) + int(counts[i]) == int(offsets[i + 1]) for i in range(len(offsets) - 1))


def _linearraw_bands(page: Any) -> Any:
    """Yield `(rows, position, shape)` like `TiffPage.segments()`, reading bands straight from the file."""
    height, width, samples = (int(value) for value in page.shape)
    dtype = np.dtype(page.dtype).newbyteorder(page.parent.byteorder)
    row_bytes = width * samples * dtype.itemsize
    band_rows = max(1, _PREVIEW_BAND_BYTES // row_bytes)
    handle = page.parent.filehandle
    offset = int(page.dataoffsets[0])
    for y in range(0, height, band_rows):
        rows = min(band_rows, height - y)
        handle.seek(offset + y * row_bytes)
        data = handle.read(rows * row_bytes)
        if len(data) != rows * row_bytes:
            raise ValueError("LinearRaw DNG is shorter than its header says")
        band = np.frombuffer(data, dtype=dtype).reshape(rows, width, samples).astype(page.dtype)
        yield band, (0, 0, y, 0, 0), band.shape


def _linearraw_segment_bytes(page: Any) -> Optional[int]:
    shape = tuple(int(value) for value in page.shape)
    if len(shape) != 3 or shape[2] not in (3, 4) or page.dtype not in (np.uint8, np.uint16):
        return None
    height, width, samples = shape
    segment_height = int(page.tilelength if page.is_tiled else page.rowsperstrip or height)
    segment_width = int(page.tilewidth if page.is_tiled else width)
    return segment_height * segment_width * samples * int(np.dtype(page.dtype).itemsize)


def _streaming_linearraw_memory_estimate(
    page: Any,
    page0: Any,
    max_edge: int,
    *,
    normalize_tags: bool,
) -> Optional[PreviewMemoryEstimate]:
    """Estimate peak memory for the segmented LinearRaw preview path."""
    segment_bytes = _linearraw_segment_bytes(page)
    if segment_bytes is None:
        return None
    if segment_bytes > _PREVIEW_SEGMENT_MAX_BYTES:
        if not _linearraw_page_is_banded(page):
            return None
        segment_bytes = _PREVIEW_BAND_BYTES

    height, width, samples = (int(value) for value in page.shape)
    scale = min(1.0, max(1, int(max_edge)) / max(height, width))
    preview_width = max(1, int(round(width * scale)))
    preview_height = max(1, int(round(height * scale)))
    cached_bytes = preview_width * preview_height * samples * np.dtype(np.float32).itemsize

    linearization_bytes = 0
    if normalize_tags:
        linearization_tag = page.tags.get("LinearizationTable") or page0.tags.get("LinearizationTable")
        if linearization_tag is not None:
            linearization_bytes = max(0, int(getattr(linearization_tag, "count", 0))) * np.dtype(np.float32).itemsize
    segment_multiplier = _NORMALIZED_SEGMENT_WORKING_MULTIPLIER if normalize_tags else _CONVERTED_SEGMENT_WORKING_MULTIPLIER
    decode_working_bytes = segment_bytes * segment_multiplier + cached_bytes + linearization_bytes
    downstream_working_bytes = cached_bytes * 3 + linearization_bytes
    return PreviewMemoryEstimate(
        cached_bytes=int(cached_bytes),
        temporary_bytes=int(max(decode_working_bytes, downstream_working_bytes)),
        source_dimensions=(width, height),
    )


_D65_ILLUMINANT = 21


class AsShotColor(NamedTuple):
    """A LinearRaw DNG's as-shot color, the data a libraw decode carries: (R, G, B) white balance
    gains and the XYZ->camera matrix. Either is None when the file carries none."""

    wb_gains: Optional[Tuple[float, float, float]]
    cam_xyz: Optional[list]


def _as_shot_color(page0: Any) -> AsShotColor:
    """Read from IFD0 while the file is open. The matrix is the D65 ColorMatrix, the one libraw's own
    table holds, else ColorMatrix2, else ColorMatrix1. A file with no AsShotNeutral gets no matrix,
    because the matrix assumes the balanced signal that the as-shot fold rebuilds."""
    neutral = _tag_floats(page0.tags.get("AsShotNeutral"))
    if len(neutral) < 3 or not all(n > 0 for n in neutral[:3]):
        return AsShotColor(None, None)
    red, green, blue = neutral[:3]
    gains = (green / red, 1.0, green / blue)
    pairs = [(_tag_floats(page0.tags.get(f"ColorMatrix{i}")), _tag_floats(page0.tags.get(f"CalibrationIlluminant{i}"))) for i in (1, 2)]
    valid = [(m, illuminant) for m, illuminant in pairs if len(m) == 9 and all(np.isfinite(m))]
    if not valid:
        return AsShotColor(gains, None)
    m = next((m for m, illuminant in valid if illuminant[:1] == (_D65_ILLUMINANT,)), valid[-1][0])
    return AsShotColor(gains, [list(m[0:3]), list(m[3:6]), list(m[6:9])])


def _linear_dng_wrapper(
    file_path: str, rgb: np.ndarray, color: AsShotColor, full_output_hw: Optional[Tuple[int, int]] = None
) -> NonStandardFileWrapper:
    """A 3-sample LinearRaw DNG decoded without libraw, with the color data a libraw decode carries.
    A scanner DNG (`is_scanned_dng`) gets no matrix, as libraw gives a scanner none, and
    camera_wb_multipliers gives it no white balance."""
    wrapper = NonStandardFileWrapper(rgb, full_output_hw=full_output_hw, wb_gains=color.wb_gains)
    if not is_scanned_dng(file_path):
        wrapper.rgb_xyz_matrix = color.cam_xyz
    return wrapper


def _peek_linear_dng_rgb_preview(
    file_path: str,
    max_edge: int,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> tuple[bool, Optional[Tuple[np.ndarray, AsShotColor, Tuple[int, int]]]]:
    """Read a JPEG XL LinearRaw DNG directly into a bounded RGB preview."""
    if not _is_dng(file_path):
        return False, None
    handled = False
    try:
        with tifffile.TiffFile(file_path) as tif:
            page0 = tif.pages[0]
            main = _find_linearraw_page(tif, samples=3)
            if main is None or int(main.compression) not in _JPEG_XL_COMPRESSIONS:
                return False, None
            handled = True
            streamed = _stream_linearraw_preview(
                main,
                page0,
                max_edge,
                normalize_tags=True,
                should_cancel=should_cancel,
            )
            color = _as_shot_color(page0)
    except InterruptedError:
        raise
    except Exception as e:
        logger.warning(f"Linear DNG preview failed for {file_path}: {e}")
        return handled, None
    if streamed is None:
        return True, None
    rgb, full_dims = streamed
    return True, (rgb, color, full_dims)


def _peek_linearraw_4ch_preview(
    file_path: str,
    max_edge: int,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> tuple[bool, Optional[Tuple[np.ndarray, np.ndarray, Tuple[int, int]]]]:
    """Read a four-sample LinearRaw DNG directly into bounded RGB and IR previews."""
    if not _is_dng(file_path):
        return False, None
    handled = False
    try:
        with tifffile.TiffFile(file_path) as tif:
            page0 = tif.pages[0]
            page = _find_linearraw_page(tif, samples=4)
            if page is None:
                return False, None
            handled = True
            streamed = _stream_linearraw_preview(
                page,
                page0,
                max_edge,
                normalize_tags=False,
                min_preserve_ir=True,
                should_cancel=should_cancel,
            )
    except InterruptedError:
        raise
    except Exception as e:
        logger.warning(f"DNG RGB+IR preview failed for {file_path}: {e}")
        return handled, None
    if streamed is None:
        return True, None
    full, full_dims = streamed
    return True, (np.ascontiguousarray(full[:, :, :3]), np.ascontiguousarray(full[:, :, 3]), full_dims)


def _peek_linear_dng_rgb(file_path: str) -> Optional[Tuple[np.ndarray, AsShotColor]]:
    """Decode a 3-sample LinearRaw DNG that libraw can't read (DNG 1.7 JPEG-XL from DxO
    PhotoLab/PureRAW and Lightroom Enhance, and similar) directly via tifffile/imagecodecs,
    replaying the linearization/black-white steps libraw's postprocess() would otherwise
    apply. Returns (rgb, color): float32 [0,1] sensor-native RGB and its `AsShotColor`. Neither
    applies here: NonStandardFileWrapper.postprocess() applies the gains on use_camera_wb, and
    the matrix reaches the pipeline as cam_xyz, as a libraw decode's would (output_color=raw).
    """
    if not _is_dng(file_path):
        return None
    try:
        with tifffile.TiffFile(file_path) as tif:
            page0 = tif.pages[0]
            main = _find_linearraw_page(tif, samples=3)
            if main is None:
                return None
            arr = main.asarray()  # type: ignore[attr-defined]
            if arr.ndim != 3 or arr.shape[2] != 3:
                return None

            def tag(name: str) -> Optional[Any]:
                return main.tags.get(name) or page0.tags.get(name)

            # Resolved to plain values here, while the file is still open. TiffTag.value is read
            # lazily from the file handle, and tifffile only warns, reopening the path, rather than
            # erroring if that happens after this `with` exits.
            lin_tag = tag("LinearizationTable")
            lin_table = np.asarray(lin_tag.value, dtype=np.float64) if lin_tag is not None else None
            black = _tag_floats(tag("BlackLevel"))
            white = _tag_floats(tag("WhiteLevel"))
            color = _as_shot_color(page0)
            crop_origin = _tag_floats(tag("DefaultCropOrigin"))
            crop_size = _tag_floats(tag("DefaultCropSize"))
            active_area = _tag_floats(tag("ActiveArea"))
    except Exception as e:
        logger.warning(f"Linear DNG peek failed for {file_path}: {e}")
        return None

    dtype_max = float(np.iinfo(arr.dtype).max) if np.issubdtype(arr.dtype, np.integer) else 1.0
    black3 = _broadcast3(black, 0.0)
    white3 = _broadcast3(white, dtype_max)
    denominator = np.maximum(white3 - black3, 1e-6)

    if len(active_area) == 4:
        top, left, bottom, right = (int(v) for v in active_area)
        if 0 <= top < bottom <= arr.shape[0] and 0 <= left < right <= arr.shape[1]:
            arr = arr[top:bottom, left:right]

    if len(crop_origin) >= 2 and len(crop_size) >= 2:
        ox, oy = int(round(crop_origin[0])), int(round(crop_origin[1]))
        cw, ch = int(round(crop_size[0])), int(round(crop_size[1]))
        h, w = arr.shape[:2]
        if 0 <= oy < h and 0 <= ox < w and cw > 0 and ch > 0 and (cw, ch) != (w, h):
            arr = arr[oy : oy + ch, ox : ox + cw]

    if arr.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
        arr = arr.astype(np.float64)
    data = negpy_core.levels_to_unit(
        np.ascontiguousarray(arr),
        black3.tolist(),
        denominator.tolist(),
        lut=lin_table.tolist() if lin_table is not None else None,
    )

    return data, color


def _peek_linearraw_4ch(file_path: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Inspect a DNG. If it carries 4 linear samples (RGB + IR), return (rgb, ir) as float32 [0,1].

    Checks IFD0 and, for VueScan and Adobe-style DNGs, a SubIFD behind a thumbnail IFD0.
    Returns None for camera DNGs (Bayer, 3-channel, etc.) so rawpy can handle them.
    """
    if not _is_dng(file_path):
        return None
    try:
        with tifffile.TiffFile(file_path) as tif:
            page = _find_linearraw_page(tif, samples=4)
            if page is None:
                return None
            arr = page.asarray()  # type: ignore[attr-defined]
    except Exception as e:
        logger.warning(f"DNG peek failed for {file_path}: {e}")
        return None

    if arr.ndim != 3 or arr.shape[2] != 4:
        return None

    if arr.dtype not in (np.uint8, np.uint16):
        arr = arr.astype(np.float32)
    return negpy_core.split_rgb_ir(np.ascontiguousarray(arr))


def _peek_hdri_ir_page(file_path: str) -> Optional[np.ndarray]:
    """IR plane of a SilverFast HDRi DNG, or None.

    SilverFast writes the frame as a *3*-sample LinearRaw SubIFD behind a thumbnail IFD0 and
    puts the infrared record in its own full-resolution grayscale page (NewSubfileType=4) —
    the same layout as its HDRi TIFFs, so only the IR needs reading here: libraw decodes
    3-sample LinearRaw faithfully (a pass-through at `user_wb=[1,1,1,1]`), and keeping it on
    the rawpy path preserves the embedded-thumbnail splash and the half-size fast preview.
    """
    if not _is_dng(file_path):
        return None
    try:
        with tifffile.TiffFile(file_path) as tif:
            main = _find_linearraw_page(tif, samples=3)
            if main is None:
                return None
            main_h, main_w = int(main.shape[0]), int(main.shape[1])
            # Top-level pages are where SilverFast puts it, and SubIFDs are searched too for tools
            # that nest it. The main page carries 3 samples, so a 2-D dims match cannot select the
            # image itself.
            candidates = [*tif.pages, *(tif.pages[0].pages or [])]
            return find_ir_plane(candidates, main_h, main_w)
    except Exception as e:
        logger.warning(f"DNG IR-page peek failed for {file_path}: {e}")
    return None


def _unpacked(source: Any, should_cancel: Optional[Callable[[], bool]]) -> Any:
    """libraw on a path or an in-memory file, unpacked now: postprocess() would hit the same error later."""
    raw = rawpy.imread(source)
    try:
        if not isinstance(source, str):
            source.close()  # rawpy holds its own bytes; the buffer is a second copy of the image
        if should_cancel is not None and should_cancel():
            raise InterruptedError("preview load cancelled")
        raw.unpack()
        if should_cancel is not None and should_cancel():
            raise InterruptedError("preview load cancelled")
    except BaseException:
        raw.close()
        raise
    return raw


class RawpyLoader(IImageLoader):
    """
    Standard RAW loader (libraw). For LinearRaw 4-channel DNGs (RGB + IR), bypasses
    rawpy and reads via tifffile so the IR plane is preserved. SilverFast HDRi DNGs keep
    the libraw decode and get their IR from a separate grayscale page. A 3-channel
    LinearRaw DNG libraw can't unpack (DNG 1.7 JPEG-XL from DxO PhotoLab/PureRAW and
    Lightroom Enhance: libraw's DNG-SDK-gated support isn't linked into rawpy's wheels,
    see rawpy#207) falls back to the same tifffile decode as the SilverFast case.
    """

    @staticmethod
    def supports_cancellable_linear_preview(file_path: str) -> bool:
        """Return whether preview decode is bounded and checks cancellation between segments."""
        return RawpyLoader.estimate_cancellable_linear_preview_memory(file_path, 1) is not None

    @staticmethod
    def estimate_cancellable_linear_preview_memory(file_path: str, max_edge: int) -> Optional[PreviewMemoryEstimate]:
        """Estimate a segmented LinearRaw preview from TIFF metadata only."""
        if not _is_dng(file_path):
            return None
        try:
            with tifffile.TiffFile(file_path) as tif:
                page0 = tif.pages[0]
                page_4ch = _find_linearraw_page(tif, samples=4)
                if page_4ch is not None:
                    return _streaming_linearraw_memory_estimate(page_4ch, page0, max_edge, normalize_tags=False)
                page_3ch = _find_linearraw_page(tif, samples=3)
                if page_3ch is None or int(page_3ch.compression) not in _JPEG_XL_COMPRESSIONS:
                    return None
                return _streaming_linearraw_memory_estimate(
                    page_3ch,
                    page0,
                    max_edge,
                    normalize_tags=True,
                )
        except Exception:
            return None

    def load(
        self,
        file_path: str,
        preview_max_edge: Optional[int] = None,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> Tuple[ContextManager[Any], dict]:
        preview_dims: Optional[Tuple[int, int]] = None
        preview_ir: Optional[np.ndarray] = None
        if preview_max_edge is not None:
            handled_4ch, preview_4ch = _peek_linearraw_4ch_preview(file_path, preview_max_edge, should_cancel)
            if handled_4ch:
                if preview_4ch is None:
                    raise RuntimeError("LinearRaw DNG cannot be decoded within the preview memory limit")
                rgb, preview_ir, preview_dims = preview_4ch
                peeked = None
            else:
                handled_3ch, preview_3ch = _peek_linear_dng_rgb_preview(file_path, preview_max_edge, should_cancel)
                if handled_3ch:
                    if preview_3ch is None:
                        raise RuntimeError("LinearRaw DNG cannot be decoded within the preview memory limit")
                    rgb, color, preview_dims = preview_3ch
                    metadata = {
                        "orientation": read_orientation(file_path),
                        "raw_flip": 0,
                        "color_space": None,
                        "ir": None,
                    }
                    return _linear_dng_wrapper(file_path, rgb, color, preview_dims), metadata
                peeked = None
        else:
            peeked = _peek_linearraw_4ch(file_path)

        if preview_ir is not None and preview_dims is not None:
            metadata = {
                "orientation": read_orientation(file_path),
                "raw_flip": 0,
                "color_space": None,
                "ir": preview_ir,
            }
            return NonStandardFileWrapper(rgb, full_output_hw=preview_dims), metadata

        if peeked is not None:
            rgb, ir = peeked
            metadata = {
                "orientation": read_orientation(file_path),
                "raw_flip": 0,
                # Sensor-native linear samples; no ColorSpace names them.
                "color_space": None,
                "ir": ir,
            }
            return NonStandardFileWrapper(rgb), metadata

        if _is_dng(file_path):
            raw = None
            copy = uncompressed_pixel_shift(file_path, available_system_memory_bytes, should_cancel)
            if copy is not None:
                try:
                    raw = _unpacked(copy, should_cancel)
                except (rawpy.LibRawError, MemoryError):
                    logger.warning(f"libraw refused the Pixel Shift copy of {file_path}; reading the file")
                del copy
            try:
                if raw is None:
                    raw = _unpacked(file_path, should_cancel)
            except rawpy.LibRawError:
                fallback = _peek_linear_dng_rgb(file_path) if preview_max_edge is None else None
                if fallback is None:
                    raise
                rgb, color = fallback
                metadata = {
                    "orientation": read_orientation(file_path),
                    "raw_flip": 0,
                    "color_space": None,
                    "ir": None,
                }
                wrapper = _linear_dng_wrapper(file_path, rgb, color)
                metadata["lens_correction"] = bind_decode(read_lens_metadata(file_path), wrapper, fallback=True)
                return wrapper, metadata
        else:
            raw = rawpy.imread(file_path)
            if should_cancel is not None and should_cancel():
                raw.close()
                raise InterruptedError("preview load cancelled")

        metadata = {
            "orientation": read_orientation(file_path),
            "raw_flip": 0,
            # Decoded output_color=raw, so the file's own tags characterise nothing here.
            "color_space": None,
            "ir": _peek_hdri_ir_page(file_path),
        }

        metadata["lens_correction"] = bind_decode(read_lens_metadata(file_path), raw)
        return raw, metadata

    def load_bounded_preview(
        self,
        file_path: str,
        max_edge: int,
        *,
        fast_only: bool = False,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> Optional[Image.Image]:
        if should_cancel is not None and should_cancel():
            raise InterruptedError("preview cancelled")

        quick = dng_quick_preview(file_path)
        if quick is not None:
            return fit_bounded_preview(quick, max_edge)
        if not fast_only:
            handled, preview = dng_bounded_preview(file_path, max_edge, should_cancel=should_cancel)
            if handled:
                return preview

        try:
            with rawpy.imread(file_path) as raw:
                preview = embedded_preview(raw, file_path)
        except Exception:
            return None
        if preview is None:
            return None
        preview.draft("RGB", (max_edge, max_edge))
        if preview.width * preview.height * 3 > _EMBEDDED_PREVIEW_MAX_BYTES:
            return None
        return fit_bounded_preview(preview, max_edge, read_orientation(file_path))
