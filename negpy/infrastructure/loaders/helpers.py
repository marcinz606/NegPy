from negpy.kernel.system.i18n import tr
import functools
import os
import io
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, Callable, Optional, Sequence, Tuple

import negpy_core
import numpy as np
import rawpy
from PIL import Image, ImageCms

from negpy.domain.models import ColorSpace
from negpy.features.process.capture_color import is_source_profile
from negpy.features.process.models import DemosaicMode
from negpy.infrastructure.loaders.constants import SUPPORTED_RAW_EXTENSIONS
from negpy.kernel.image.logic import apply_exif_orientation, ensure_rgb, uint16_to_float32
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)


# (path) -> (mtime_ns, size, exif). A navigation reads the same file's EXIF for the metadata panel
# and again for the orientation tag; a RAW parse is tens of ms, a large TIFF hundreds.
_exif_cache: dict[str, tuple[int, int, Optional[dict]]] = {}
_EXIF_CACHE_MAX = 64


def read_exif_from_file(file_path: str) -> Optional[dict]:
    """Read EXIF data from a file as a piexif-format dict. Returns None on failure.
    Callers get their own copy, so mutating the result never leaks into a later read."""
    import copy

    try:
        st = os.stat(file_path)
    except OSError:
        return _read_exif_uncached(file_path)
    hit = _exif_cache.get(file_path)
    if hit is None or hit[0] != st.st_mtime_ns or hit[1] != st.st_size:
        if len(_exif_cache) >= _EXIF_CACHE_MAX:
            _exif_cache.clear()
        hit = (st.st_mtime_ns, st.st_size, _read_exif_uncached(file_path))
        _exif_cache[file_path] = hit
    return copy.deepcopy(hit[2])


def _read_exif_uncached(file_path: str) -> Optional[dict]:
    import mmap

    import piexif

    # Try piexif first (works for JPEG, TIFF). Given a path it reads a whole TIFF into
    # memory; a map pages in only the IFDs it walks.
    try:
        with open(file_path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
            return piexif.load(mapped)
    except Exception:
        pass

    # Fallback: try to read EXIF via PIL from RAW by opening the file
    try:
        from PIL import Image

        with Image.open(file_path) as img:
            exif_bytes = img.info.get("exif")
            if exif_bytes:
                return piexif.load(exif_bytes)
    except Exception:
        pass

    # PIL cannot open JPEG XL, so its EXIF comes out of the container by hand.
    try:
        from negpy.infrastructure.loaders.jxl_boxes import is_jxl, read_jxl_exif

        with open(file_path, "rb") as fh:
            data = fh.read()
        if is_jxl(data):
            exif_bytes = read_jxl_exif(data)
            if exif_bytes:
                return piexif.load(exif_bytes)
    except Exception:
        pass

    return None


def read_orientation(file_path: str) -> int:
    """Read the EXIF orientation tag (1-8) from a file. Returns 1 (normal) when absent."""
    import piexif

    # piexif reads entire TIFF files; orientation needs only the first IFD.
    try:
        with open(file_path, "rb") as source:
            marker = source.read(4)
            if marker in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
                import tifffile

                source.seek(0)
                with tifffile.TiffFile(source) as tif:
                    tag = tif.pages[0].tags.get("Orientation")
                    value = int(tag.value) if tag is not None else 1
                    return value if 1 <= value <= 8 else 1
    except (OSError, ValueError, IndexError, TypeError):
        return 1

    exif = read_exif_from_file(file_path)
    try:
        val = (exif or {}).get("0th", {}).get(piexif.ImageIFD.Orientation)
    except Exception:
        val = None
    if isinstance(val, int) and 1 <= val <= 8:
        return val
    return _libraw_orientation(file_path)


# LibRaw's flip codes as EXIF orientations: 3 is 180 degrees, 5 is 90 CCW, 6 is 90 CW.
_LIBRAW_FLIP_TO_EXIF = {0: 1, 3: 3, 5: 8, 6: 6}


def _libraw_orientation(file_path: str) -> int:
    """The orientation LibRaw reads from a camera RAW piexif cannot parse (CR3, RAF). 1 otherwise."""
    from negpy.infrastructure.loaders.constants import (
        SUPPORTED_JPEG_EXTENSIONS,
        SUPPORTED_JXL_EXTENSIONS,
        SUPPORTED_RAW_EXTENSIONS,
        SUPPORTED_TIFF_EXTENSIONS,
    )

    camera_raw = SUPPORTED_RAW_EXTENSIONS - SUPPORTED_TIFF_EXTENSIONS - SUPPORTED_JPEG_EXTENSIONS - SUPPORTED_JXL_EXTENSIONS
    if os.path.splitext(file_path)[1].lower() not in camera_raw:
        return 1
    try:
        import rawpy

        with rawpy.imread(file_path) as raw:
            return _LIBRAW_FLIP_TO_EXIF.get(int(raw.sizes.flip), 1)
    except Exception:
        return 1


def identify_color_space_from_icc(icc_bytes: Optional[bytes]) -> Optional[str]:
    """
    Resolve a ColorSpace enum value from an embedded ICC profile's description.
    Returns None when bytes are missing or the description doesn't match a known space.
    """
    if not icc_bytes:
        return None
    try:
        profile = ImageCms.getOpenProfile(io.BytesIO(icc_bytes))
        desc = (ImageCms.getProfileDescription(profile) or "").lower()
    except Exception as e:
        logger.warning(f"Could not parse embedded ICC profile: {e}")
        return None

    # The bundled v4 profiles (icc/) carry only these short tags as their description.
    short = {
        "a98c": ColorSpace.ADOBE_RGB.value,
        "romm": ColorSpace.PROPHOTO.value,
        "2020": ColorSpace.REC2020.value,
        "sp3": ColorSpace.P3_D65.value,
    }
    if desc.strip() in short:
        return short[desc.strip()]
    # Order matters: more specific matches first.
    if "prophoto" in desc:
        return ColorSpace.PROPHOTO.value
    if "rec. 2020" in desc or "rec2020" in desc or "bt.2020" in desc:
        return ColorSpace.REC2020.value
    if "display p3" in desc or "p3 d65" in desc:
        return ColorSpace.P3_D65.value
    if "aces" in desc:
        return ColorSpace.ACES.value
    if "adobe rgb" in desc or "adobe compat" in desc:
        return ColorSpace.ADOBE_RGB.value
    if "srgb" in desc or "iec 61966" in desc or "iec61966" in desc:
        return ColorSpace.SRGB.value
    return None


def _tiff_preview_page(file_path: str) -> Optional[Image.Image]:
    """Reduced-resolution preview page of a TIFF-based raw or scan, or None. Page 0 (8- or 16-bit) counts only when the
    full-res data sits in SubIFDs, as DNG lays it out; a later top-level page only when it is marked reduced or Nikon Scan wrote it.
    """
    try:
        import tifffile

        with tifffile.TiffFile(file_path) as tif:
            page = tif.pages[0]
            if not page.pages:  # type: ignore[union-attr]
                reduced = _reduced_top_level_page(tif)
                if reduced is None:
                    return None
                arr = reduced.asarray()
                if _is_nikon_scan(page) and page.dtype == np.uint16:  # type: ignore[union-attr]
                    # Nikon Scan's reduced page holds the high byte of page 0's linear samples.
                    arr = linear_uint16_to_display_uint8(arr.astype(np.uint16) << 8)
                return Image.fromarray(arr)
            if page.dtype not in (np.uint8, np.uint16):  # type: ignore[union-attr]
                return None
            decoded_bytes = int(np.prod(page.shape)) * int(np.dtype(page.dtype).itemsize)
            if decoded_bytes > _QUICK_PREVIEW_MAX_BYTES:
                return None
            arr = page.asarray()  # type: ignore[attr-defined]
    except Exception as e:
        logger.warning(f"TIFF preview page read failed for {file_path}: {e}")
        return None

    if arr.dtype == np.uint16:
        arr = (arr >> 8).astype(np.uint8)
    return Image.fromarray(ensure_rgb(arr))


def _is_nikon_scan(page: Any) -> bool:
    return str(page.software or "").startswith("Nikon Scan")


def _reduced_top_level_page(tif: Any) -> Optional[Any]:
    """8-bit RGB reduced copy of page 0 stored as a later top-level page, or None. Nikon Scan writes one as IFD1
    without the NewSubfileType reduced flag, so its Software tag stands in for the flag."""
    if len(tif.pages) < 2:
        return None
    main = tif.pages[0]
    nikon_scan = _is_nikon_scan(main)
    main_height, main_width = (int(v) for v in main.shape[:2])
    for page in tif.pages[1:]:
        subfile = page.tags.get("NewSubfileType")
        if not nikon_scan and not (subfile is not None and int(subfile.value) & 1):
            continue
        shape = tuple(int(v) for v in page.shape)
        if page.dtype != np.uint8 or len(shape) != 3 or shape[2] != 3 or int(page.photometric) != 2:
            continue
        if max(shape[:2]) < APP_CONFIG.thumbnail_size or int(np.prod(shape)) > _QUICK_PREVIEW_MAX_BYTES:
            continue
        if abs((shape[1] / shape[0]) / (main_width / main_height) - 1.0) > _REDUCED_PAGE_ASPECT_TOLERANCE:
            continue
        return page
    return None


_QUICK_PREVIEW_MAX_BYTES = 64 * 1024 * 1024
_REDUCED_PAGE_ASPECT_TOLERANCE = 0.02
_DNG_STREAM_PREVIEW_MAX_BYTES = 64 * 1024 * 1024
_TIFF_STREAM_PREVIEW_MAX_BYTES = 64 * 1024 * 1024
_TIFF_STREAM_BAND_BYTES = 8 * 1024 * 1024
# Strips a preview inflates at once, and how many it reads ahead of them; a background task keeps to a few cores.
_PREVIEW_DECODE_WORKERS = 4
_PREVIEW_DECODE_BATCH = 16
_DNG_LINEAR_RAW = 34892
_DNG_CFA = 32803

_linear_u16_levels = np.arange(65536, dtype=np.float32) / 65535.0
_linear_u16_low = _linear_u16_levels < 0.018
_linear_u16_levels[_linear_u16_low] *= 4.5
_linear_u16_levels[~_linear_u16_low] = 1.099 * np.power(_linear_u16_levels[~_linear_u16_low], 1.0 / 2.222) - 0.099
_LINEAR_U16_DISPLAY_LUT = np.clip(_linear_u16_levels * 255.0, 0, 255).astype(np.uint8)
_LINEAR_U16_DISPLAY_ROWS = np.ascontiguousarray(_LINEAR_U16_DISPLAY_LUT[None, :])
del _linear_u16_levels, _linear_u16_low


def linear_uint16_to_display_uint8(values: np.ndarray) -> np.ndarray:
    """Apply the loader display curve to linear uint16 preview samples."""
    return _LINEAR_U16_DISPLAY_LUT[values]


def _collect_dng_pages(tif: Any) -> list[Any]:
    pages: list[Any] = []
    seen: set[int] = set()

    def collect(page: Any) -> None:
        offset = int(getattr(page, "offset", id(page)))
        if offset in seen:
            return
        seen.add(offset)
        pages.append(page)
        for child in page.pages or ():
            collect(child)

    for root in tif.pages:
        collect(root)
    return pages


def _dng_tag_floats(tag: Any) -> np.ndarray:
    if tag is None:
        return np.empty(0, dtype=np.float32)
    try:
        values = np.asarray(tag.value, dtype=np.float32).reshape(-1)
        if int(tag.dtype) in (5, 10):
            if values.size % 2:
                return np.empty(0, dtype=np.float32)
            numerators = values[0::2]
            denominators = values[1::2]
            return np.divide(
                numerators,
                denominators,
                out=np.zeros_like(numerators),
                where=denominators != 0,
            )
        return values
    except (AttributeError, TypeError, ValueError):
        return np.empty(0, dtype=np.float32)


def _dng_rgb_values(values: np.ndarray, default: float) -> np.ndarray:
    if values.size >= 3:
        return values[:3].reshape(1, 1, 3)
    if values.size == 1:
        return np.full((1, 1, 3), float(values[0]), dtype=np.float32)
    return np.full((1, 1, 3), default, dtype=np.float32)


def dng_quick_preview(file_path: str) -> Optional[Image.Image]:
    """Decode the smallest usable reduced DNG IFD without reading the main image."""
    if os.path.splitext(file_path)[1].lower() != ".dng":
        return None
    try:
        import tifffile

        with tifffile.TiffFile(file_path) as tif:
            pages = _collect_dng_pages(tif)

            if not pages:
                return None
            largest_pixels = max(int(np.prod(page.shape[:2])) for page in pages if len(page.shape) >= 2)
            candidates: list[tuple[int, int, Any]] = []
            for page in pages:
                shape = tuple(int(v) for v in page.shape)
                if len(shape) not in (2, 3) or (len(shape) == 3 and shape[2] not in (1, 3, 4)):
                    continue
                tags = page.tags
                subfile = tags.get("NewSubfileType")
                reduced = bool(int(subfile.value) & 1) if subfile is not None else False
                pixels = shape[0] * shape[1]
                if not reduced and not (page is pages[0] and bool(page.pages) and pixels < largest_pixels):
                    continue
                photo_tag = tags.get("PhotometricInterpretation")
                photo = int(photo_tag.value) if photo_tag is not None else 0
                samples = shape[2] if len(shape) == 3 else 1
                if photo == _DNG_CFA or (photo == _DNG_LINEAR_RAW and samples < 3):
                    continue
                decoded_bytes = int(np.prod(shape)) * int(np.dtype(page.dtype).itemsize)
                if decoded_bytes > _QUICK_PREVIEW_MAX_BYTES or page.dtype not in (np.uint8, np.uint16):
                    continue
                long_edge = max(shape[:2])
                below_target = int(long_edge < 256)
                candidates.append((below_target, pixels if not below_target else -pixels, page))

            if not candidates:
                return None
            page = min(candidates, key=lambda item: (item[0], item[1]))[2]
            arr = page.asarray()  # type: ignore[attr-defined]
            orientation_tag = page.tags.get("Orientation") or pages[0].tags.get("Orientation")
            orientation = int(orientation_tag.value) if orientation_tag is not None else 1
    except Exception as e:
        logger.warning(f"DNG quick preview read failed for {file_path}: {e}")
        return None

    if arr.dtype == np.uint16:
        arr = (arr >> 8).astype(np.uint8)
    arr = ensure_rgb(arr)
    if arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[:, :, :3]
    if orientation != 1:
        arr = apply_exif_orientation(arr, orientation)
    return Image.fromarray(np.ascontiguousarray(arr))


def _dng_display_lut(dtype: Any, linearization: Optional[np.ndarray], black: np.ndarray, white: np.ndarray, wb: np.ndarray) -> np.ndarray:
    """The LinearRaw preview's display value of every code, per channel (3 x 65536 uint8):
    linearization, black/white normalize, as-shot white balance, the BT.709 curve."""
    codes = np.arange(int(np.iinfo(dtype).max) + 1, dtype=dtype)
    source = np.repeat(codes[:, None, None], 3, axis=2)
    if linearization is not None:
        indices = np.clip(source, 0, linearization.size - 1).astype(np.int32)
        data = linearization[indices]
    else:
        data = source.astype(np.float32)
    data = np.clip((data - black) / np.maximum(white - black, 1e-6), 0.0, 1.0)
    data = np.clip(data * wb, 0.0, 1.0)
    low = data < 0.018
    data[low] *= 4.5
    data[~low] = 1.099 * np.power(data[~low], 1.0 / 2.222) - 0.099
    table = np.zeros((3, 65536), dtype=np.uint8)
    table[:, : codes.size] = np.clip(data * 255.0, 0, 255).astype(np.uint8)[:, 0, :].T
    return table


def segment_decode_batch(page: Any) -> int:
    """How many segments of `page` `decoded_segments` holds decoded at once."""
    height, width = (int(v) for v in page.shape[:2])
    rows = int(page.tilelength if page.is_tiled else page.rowsperstrip or height)
    columns = int(page.tilewidth if page.is_tiled else width)
    samples = int(page.shape[2]) if len(page.shape) == 3 else 1
    segment_bytes = rows * columns * samples * int(np.dtype(page.dtype).itemsize)
    if int(page.compression) == 1 or segment_bytes <= 0:
        return 1
    return max(1, min(_PREVIEW_DECODE_BATCH, _TIFF_STREAM_BAND_BYTES // segment_bytes))


def decoded_segments(page: Any) -> Any:
    """`page.segments()` in file order, a few small compressed segments decoded at once.
    tifffile's own workers hold every segment of a read chunk, which is a whole flat image."""
    batch_size = segment_decode_batch(page)
    if batch_size < 2:
        yield from page.segments(maxworkers=1)
        return
    handle = page.parent.filehandle
    # The arguments TiffPage.segments() passes.
    decode_args: dict[str, Any] = {"_fullsize": page.is_tiled}
    if page.compression in {6, 7, 34892, 33007}:
        decode_args.update(jpegtables=page.jpegtables, jpegheader=page.jpegheader)

    def read(index: int) -> tuple[Optional[bytes], int]:
        offset, count = int(page.dataoffsets[index]), int(page.databytecounts[index])
        if not offset or not count:
            return None, index
        handle.seek(offset)
        return handle.read(count), index

    count = len(page.dataoffsets)
    with ThreadPoolExecutor(_PREVIEW_DECODE_WORKERS) as pool:
        for start in range(0, count, batch_size):
            batch = [read(index) for index in range(start, min(count, start + batch_size))]
            yield from pool.map(lambda item: page.decode(*item, **decode_args), batch)


#: The Software tag of a merged Pixel Shift DNG, before its shot count.
PIXEL_SHIFT_SOFTWARE = "NegPy Pixel Shift "
_LOSSLESS_JPEG = 7


def is_merged_pixel_shift(page: Any) -> bool:
    """Whether a DNG's first page is a merged Pixel Shift set in lossless JPEG tiles."""
    software = page.tags.get("Software")
    return int(page.compression) == _LOSSLESS_JPEG and software is not None and str(software.value).startswith(PIXEL_SHIFT_SOFTWARE)


def pixel_shift_raw(file_path: str, step: int = 1) -> Optional[tuple[np.ndarray, int]]:
    """Every `step`-th pixel of a merged Pixel Shift DNG as libraw's `raw_image_visible` holds it,
    with the LinearizationTable applied, and its white level. None for any other file, and for a
    set whose channels differ in black level: the table takes off only what they share. For reads
    that need the samples and no decode control: libraw decodes the tiles on one thread."""
    if os.path.splitext(file_path)[1].lower() != ".dng":
        return None
    try:
        import tifffile

        with tifffile.TiffFile(file_path) as tif:
            page = tif.pages[0]
            if not is_merged_pixel_shift(page) or page.dtype != np.uint16 or len(page.shape) != 3 or page.shape[2] != 3:
                return None
            black = page.tags.get("BlackLevel")
            if black is not None and any(np.atleast_1d(black.value)[0::2]):
                return None
            height, width = (int(v) for v in page.shape[:2])
            table_tag = page.tags.get("LinearizationTable")
            table = np.asarray(table_tag.value, dtype=np.uint16) if table_tag is not None else None
            output = np.empty((-(-height // step), -(-width // step), 3), dtype=np.uint16)
            for decoded, position, _shape in decoded_segments(page):
                if decoded is None:
                    return None
                y, x = int(position[2]), int(position[3])
                first_y, first_x = -y % step, -x % step  # the tile's first pixel on the image's grid
                part = decoded.reshape(decoded.shape[-3:])[first_y : height - y : step, first_x : width - x : step]
                if table is not None:
                    part = table[np.minimum(part, table.size - 1)]
                top, left = (y + first_y) // step, (x + first_x) // step
                output[top : top + part.shape[0], left : left + part.shape[1]] = part
            return output, int(min(np.atleast_1d(page.tags["WhiteLevel"].value)))
    except Exception as e:
        logger.warning(f"Pixel Shift tile read failed for {file_path}: {e}")
        return None


#: Tags that describe the pixel layout, the writer's own, and the Exif pointer, whose offset is the file's.
_LAYOUT_TAGS = {256, 257, 258, 259, 262, 273, 277, 278, 279, 282, 283, 284, 296, 305, 306, 322, 323, 324, 325, 339, 34665}
#: Free memory an in-memory copy needs, in images: libraw's own decode and develop, and the copy.
_LIBRAW_COPY_HEADROOM = 6


def pixel_shift_image_bytes(file_path: str) -> Optional[int]:
    """The decoded size of a merged Pixel Shift DNG, which its compressed file size does not tell. None for any other file."""
    if os.path.splitext(file_path)[1].lower() != ".dng":
        return None
    try:
        import tifffile

        with tifffile.TiffFile(file_path) as tif:
            page = tif.pages[0]
            return int(np.prod(page.shape)) * 2 if is_merged_pixel_shift(page) else None
    except Exception:
        return None


def uncompressed_pixel_shift(
    file_path: str, available: Callable[[], Optional[int]], should_cancel: Optional[Callable[[], bool]] = None
) -> Optional[io.BytesIO]:
    """A merged Pixel Shift DNG as an uncompressed DNG in memory, for libraw to open and develop:
    libraw decodes the tiles on one thread, tifffile on several. None for any other file, and when
    `available()` memory is unknown or short of the copy and libraw's own work. The copy has the
    file's pixels and color tags and no Exif."""
    if os.path.splitext(file_path)[1].lower() != ".dng":
        return None
    try:
        import tifffile

        with tifffile.TiffFile(file_path) as tif:
            page = tif.pages[0]
            if not is_merged_pixel_shift(page) or not page.is_tiled or page.dtype != np.uint16:
                return None
            if len(page.shape) != 3 or page.shape[2] != 3:
                return None
            height, width = (int(v) for v in page.shape[:2])
            free = available()
            if free is None or _LIBRAW_COPY_HEADROOM * height * width * 6 > free:
                return None
            tags = [(t.code, t.dtype, t.count, t.value, True) for t in page.tags if t.code not in _LAYOUT_TAGS]

            def rows() -> Any:
                """The image in bands of one tile row, as tifffile takes strips."""
                band = None
                for decoded, position, _shape in decoded_segments(page):
                    if should_cancel is not None and should_cancel():
                        raise InterruptedError("preview load cancelled")
                    y, x = int(position[2]), int(position[3])
                    if x == 0:
                        if band is not None:
                            yield band
                        band = np.empty((min(int(page.tilelength), height - y), width, 3), dtype=np.uint16)
                    tile = decoded.reshape(decoded.shape[-3:])[: band.shape[0], : width - x]
                    band[:, x : x + tile.shape[1]] = tile
                yield band

            buffer = io.BytesIO()
            tifffile.imwrite(
                buffer,
                rows(),
                shape=page.shape,
                dtype=np.uint16,
                photometric="rgb",
                planarconfig="contig",
                metadata=None,
                extratags=tags,
                rowsperstrip=int(page.tilelength),
            )
        buffer.seek(0)
        with tifffile.TiffFile(buffer, mode="r+") as tif:
            tif.pages[0].tags["PhotometricInterpretation"].overwrite(_DNG_LINEAR_RAW)  # tifffile writes it as RGB
        buffer.seek(0)
        return buffer
    except InterruptedError:
        raise
    except Exception as e:
        logger.warning(f"Pixel Shift copy for libraw failed for {file_path}: {e}")
        return None


def dng_bounded_preview(
    file_path: str,
    max_edge: int,
    *,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> tuple[bool, Optional[Image.Image]]:
    """Stream a LinearRaw DNG into a small preview with bounded segment memory.

    The boolean is true when the DNG's main image is LinearRaw and must not fall through to a
    full-array loader, including when its layout prevents a bounded preview.
    """
    if os.path.splitext(file_path)[1].lower() != ".dng":
        return False, None

    handled = False
    try:
        import tifffile

        with tifffile.TiffFile(file_path) as tif:
            pages = _collect_dng_pages(tif)
            candidates = []
            for page in pages:
                shape = tuple(int(v) for v in page.shape)
                photo_tag = page.tags.get("PhotometricInterpretation")
                photo = int(photo_tag.value) if photo_tag is not None else 0
                main_image = int(getattr(page, "subfiletype", 0)) == 0
                if main_image and len(shape) == 3 and shape[2] in (3, 4) and photo == _DNG_LINEAR_RAW:
                    candidates.append(page)
            if not candidates:
                return False, None

            handled = True
            page = max(candidates, key=lambda item: int(np.prod(item.shape[:2])))
            height, width, _samples = (int(v) for v in page.shape)
            itemsize = int(np.dtype(page.dtype).itemsize)
            segment_height = int(page.tilelength if page.is_tiled else page.rowsperstrip or height)
            segment_width = int(page.tilewidth if page.is_tiled else width)
            segment_bytes = segment_height * segment_width * int(page.samplesperpixel) * itemsize
            if page.dtype not in (np.uint8, np.uint16) or segment_bytes > _DNG_STREAM_PREVIEW_MAX_BYTES:
                return True, None

            scale = min(1.0, max(1, int(max_edge)) / max(height, width))
            out_height = max(1, int(round(height * scale)))
            out_width = max(1, int(round(width * scale)))
            output = np.zeros((out_height, out_width, 3), dtype=np.uint8)

            def tag(name: str) -> Any:
                return page.tags.get(name) or pages[0].tags.get(name)

            dtype_max = float(np.iinfo(page.dtype).max)
            black = _dng_rgb_values(_dng_tag_floats(tag("BlackLevel")), 0.0)
            white = _dng_rgb_values(_dng_tag_floats(tag("WhiteLevel")), dtype_max)
            neutral = _dng_tag_floats(pages[0].tags.get("AsShotNeutral"))
            wb = np.ones((1, 1, 3), dtype=np.float32)
            if neutral.size >= 3 and np.all(neutral[:3] > 0) and not is_scanned_dng(file_path):
                wb[0, 0] = (neutral[1] / neutral[0], 1.0, neutral[1] / neutral[2])
            linearization_tag = tag("LinearizationTable")
            linearization = np.asarray(linearization_tag.value, dtype=np.float32) if linearization_tag is not None else None
            crop_origin = _dng_tag_floats(tag("DefaultCropOrigin"))
            crop_size = _dng_tag_floats(tag("DefaultCropSize"))
            orientation_tag = tag("Orientation")
            orientation = int(orientation_tag.value) if orientation_tag is not None else 1
            lut = _dng_display_lut(page.dtype, linearization, black, white, wb)
            for decoded, position, _shape in decoded_segments(page):
                if should_cancel is not None and should_cancel():
                    raise InterruptedError("thumbnail cancelled")
                if decoded is None:
                    continue
                tile = decoded[0] if decoded.ndim == 4 else decoded
                if tile.ndim != 3 or tile.shape[2] < 3:
                    return True, None
                y, x = int(position[2]), int(position[3])
                valid_height = min(tile.shape[0], height - y)
                valid_width = min(tile.shape[1], width - x)
                if valid_height <= 0 or valid_width <= 0:
                    continue
                left = int(round(x * out_width / width))
                top = int(round(y * out_height / height))
                right = int(round((x + valid_width) * out_width / width))
                bottom = int(round((y + valid_height) * out_height / height))
                if right <= left or bottom <= top:
                    continue
                source = np.ascontiguousarray(tile[:valid_height, :valid_width, :3], dtype=np.uint16)
                negpy_core.box_into_u8(source, output[top:bottom, left:right], lut)

            image = Image.fromarray(output)
            if crop_origin.size >= 2 and crop_size.size >= 2:
                ox, oy = float(crop_origin[0]), float(crop_origin[1])
                crop_width, crop_height = float(crop_size[0]), float(crop_size[1])
                box = (
                    max(0, int(round(ox * out_width / width))),
                    max(0, int(round(oy * out_height / height))),
                    min(out_width, int(round((ox + crop_width) * out_width / width))),
                    min(out_height, int(round((oy + crop_height) * out_height / height))),
                )
                if box[2] > box[0] and box[3] > box[1]:
                    image = image.crop(box)
            if orientation != 1:
                image = Image.fromarray(apply_exif_orientation(np.asarray(image), orientation))
            return True, image
    except InterruptedError:
        raise
    except Exception as e:
        logger.warning(f"DNG bounded preview read failed for {file_path}: {e}")
        return handled, None


def fit_bounded_preview(image: Image.Image, max_edge: int, orientation: int = 1) -> Image.Image:
    """Return a loaded RGB preview with orientation and size applied."""
    result = image.convert("RGB")
    if orientation != 1:
        result = Image.fromarray(apply_exif_orientation(np.asarray(result), orientation))
    result.thumbnail((max(1, max_edge), max(1, max_edge)), Image.Resampling.LANCZOS)
    return result.copy()


def bounded_tiff_page_preview(
    page: Any,
    max_edge: int,
    *,
    should_cancel: Optional[Callable[[], bool]] = None,
) -> Optional[Image.Image]:
    """Stream a chunky grayscale or RGB TIFF page into a bounded preview."""
    shape = tuple(int(value) for value in page.shape)
    if len(shape) not in (2, 3) or (len(shape) == 3 and shape[2] not in (1, 3, 4)):
        return None
    if page.dtype not in (np.uint8, np.uint16) or int(getattr(page, "planarconfig", 1)) != 1:
        return None
    # Palette, MinIsWhite and CMYK samples are not intensities; the full decode handles them.
    if int(getattr(page, "photometric", 2)) not in (1, 2):
        return None

    height, width = shape[:2]
    samples = shape[2] if len(shape) == 3 else 1
    itemsize = int(np.dtype(page.dtype).itemsize)
    segment_height = int(page.tilelength if page.is_tiled else page.rowsperstrip or height)
    segment_width = int(page.tilewidth if page.is_tiled else width)
    banded = segment_height * segment_width * samples * itemsize > _TIFF_STREAM_PREVIEW_MAX_BYTES
    if banded and not page.is_final:
        return None

    scale = min(1.0, max(1, max_edge) / max(height, width))
    out_height = max(1, int(round(height * scale)))
    out_width = max(1, int(round(width * scale)))
    output = np.zeros((out_height, out_width, 3), dtype=np.uint8)

    def place(source: np.ndarray, y: int, x: int) -> None:
        left = int(round(x * out_width / width))
        top = int(round(y * out_height / height))
        right = int(round((x + source.shape[1]) * out_width / width))
        bottom = int(round((y + source.shape[0]) * out_height / height))
        if right <= left or bottom <= top:
            return
        lut = _LINEAR_U16_DISPLAY_ROWS if source.dtype == np.uint16 else None
        negpy_core.box_into_u8(np.ascontiguousarray(source), output[top:bottom, left:right], lut)

    if banded:
        # An uncompressed page is one run of rows at its first offset, so it reads in
        # bands of whole output rows whatever its strip layout.
        dtype = np.dtype(page.dtype).newbyteorder(page.parent.byteorder)
        row_bytes = width * samples * itemsize
        rows_per_output = -(-height // out_height)
        band_outputs = max(1, _TIFF_STREAM_BAND_BYTES // (row_bytes * rows_per_output))
        handle = page.parent.filehandle
        offset = int(page.dataoffsets[0])
        for top in range(0, out_height, band_outputs):
            if should_cancel is not None and should_cancel():
                raise InterruptedError("preview cancelled")
            bottom = min(out_height, top + band_outputs)
            y = int(round(top * height / out_height))
            rows = int(round(bottom * height / out_height)) - y
            handle.seek(offset + y * row_bytes)
            data = handle.read(rows * row_bytes)
            if len(data) != rows * row_bytes:
                return None
            band = np.frombuffer(data, dtype=dtype).reshape(rows, width, samples).astype(page.dtype)
            place(band, y, 0)
        return Image.fromarray(output)

    handle = page.parent.filehandle
    # The arguments TiffPage.segments() passes.
    decode_args: dict[str, Any] = {"_fullsize": page.is_tiled}
    if page.compression in {6, 7, 34892, 33007}:
        decode_args.update(jpegtables=page.jpegtables, jpegheader=page.jpegheader)

    def read(index: int) -> tuple[Optional[bytes], int]:
        offset, count = int(page.dataoffsets[index]), int(page.databytecounts[index])
        # A sparse segment has no data; decode() gives None for it.
        if not offset or not count:
            return None, index
        handle.seek(offset)
        return handle.read(count), index

    indices = _segments_in_preview(page, height, width, out_height, out_width)
    # The file reads stay on this thread; inflating a compressed strip releases the GIL, so a few run at once.
    with ThreadPoolExecutor(_PREVIEW_DECODE_WORKERS) as pool:
        for start in range(0, len(indices), _PREVIEW_DECODE_BATCH):
            if should_cancel is not None and should_cancel():
                raise InterruptedError("preview cancelled")
            batch = [read(index) for index in indices[start : start + _PREVIEW_DECODE_BATCH]]
            for decoded, position, _shape in pool.map(lambda item: page.decode(*item, **decode_args), batch):
                if decoded is None:
                    continue
                tile = decoded[0] if decoded.ndim == 4 else decoded
                if tile.ndim == 2:
                    tile = tile[:, :, None]
                if tile.ndim != 3 or tile.shape[2] not in (1, 3, 4):
                    return None
                y, x = int(position[2]), int(position[3])
                valid_height = min(tile.shape[0], height - y)
                valid_width = min(tile.shape[1], width - x)
                if valid_height <= 0 or valid_width <= 0:
                    continue
                place(tile[:valid_height, :valid_width], y, x)

    return Image.fromarray(output)


def _segments_in_preview(page: Any, height: int, width: int, out_height: int, out_width: int) -> list[int]:
    """The strips or tiles that land on at least one preview pixel, by the rounding place() uses. A strip
    thinner than a preview row lands on none, and decoding it is most of a compressed scan's preview."""
    segment_height = int(page.tilelength if page.is_tiled else page.rowsperstrip or height)
    segment_width = int(page.tilewidth if page.is_tiled else width)
    across = -(-width // segment_width)
    found = []
    for index in range(len(page.dataoffsets)):
        y, x = (index // across) * segment_height, (index % across) * segment_width
        bottom, right = min(height, y + segment_height), min(width, x + segment_width)
        rows = int(round(bottom * out_height / height)) - int(round(y * out_height / height))
        columns = int(round(right * out_width / width)) - int(round(x * out_width / width))
        if rows > 0 and columns > 0:
            found.append(index)
    return found


def embedded_preview(raw: Any, file_path: str) -> Optional[Image.Image]:
    """Embedded preview image of a raw file, or None when it has none to give.

    Only a JPEG thumb is taken from libraw. For a BITMAP thumb rawpy shapes the array
    (h, w, 3) from libraw's hardcoded colors=3 while the allocation holds only data_size
    bytes, and rawpy exposes no data_size — a grayscale thumb is then read three times
    past its end, which segfaults whenever the heap tail is unmapped. A TIFF-based file
    carries that same preview as its reduced-resolution page 0, so it is read from the
    file instead. Never touch `thumb.data` on a BITMAP thumb.
    """
    if not hasattr(raw, "extract_thumb"):
        return None
    try:
        thumb = raw.extract_thumb()
        if thumb.format == rawpy.ThumbFormat.JPEG:
            return Image.open(io.BytesIO(thumb.data))
        if thumb.format == rawpy.ThumbFormat.BITMAP:
            return _tiff_preview_page(file_path)
    except Exception:
        return None
    return None


class NonStandardFileWrapper:
    """
    numpy -> rawpy-like interface.
    """

    def __init__(
        self,
        data: Optional[np.ndarray] = None,
        full_output_hw: Optional[Tuple[int, int]] = None,
        wb_gains: Optional[Tuple[float, float, float]] = None,
        *,
        source_u16: Optional[np.ndarray] = None,
    ) -> None:
        self._data = data
        # A linear 16-bit source: float32 is made only on demand, and a linear 16-bit
        # postprocess() hands it back as it is. uint16 -> float32 -> uint16 restores every code.
        self._source_u16 = source_u16
        # If set, `sizes` reports this (h, w) for full image; else derived from `data` shape.
        self._full_output_hw: Optional[Tuple[int, int]] = full_output_hw
        # As-shot (R, G, B) white balance gains, applied by postprocess() when the caller asks
        # for camera WB and read through camera_whitebalance like a camera's. None means the source
        # has no WB to offer, as with NegPy's own scanner DNGs, which are always neutral.
        self.wb_gains: Optional[Tuple[float, float, float]] = wb_gains
        # XYZ->camera, read by camera_xyz_matrix like a camera's: a Positive source's own primaries
        # (source_cam_xyz), or the ColorMatrix of a LinearRaw camera DNG libraw cannot unpack.
        self.rgb_xyz_matrix: Optional[Sequence] = None

    @property
    def camera_whitebalance(self) -> list:
        """`wb_gains` in libraw's [R, G, B, G2] form, libraw's [0, 1, 0, 0] when there are none."""
        if self.wb_gains is None:
            return [0.0, 1.0, 0.0, 0.0]
        r, g, b = self.wb_gains
        return [r, g, b, 0.0]

    def _decode_gains(self, kwargs: dict) -> Optional[Tuple[float, float, float]]:
        """The gains a postprocess call asks for, as libraw resolves them: `user_wb` wins over
        `use_camera_wb`. None when the decode stays neutral."""
        user_wb = kwargs.get("user_wb")
        if user_wb is not None:
            r, g, b = (float(v) for v in user_wb[:3])
            gains = (r / g, 1.0, b / g) if g > 0 else (1.0, 1.0, 1.0)
        elif kwargs.get("use_camera_wb") and self.wb_gains is not None:
            gains = self.wb_gains
        else:
            return None
        return None if gains == (1.0, 1.0, 1.0) else gains

    @property
    def data(self) -> np.ndarray:
        if self._data is None:
            assert self._source_u16 is not None
            self._data = uint16_to_float32(self._source_u16)
        return self._data

    @property
    def sizes(self) -> Any:
        if self._full_output_hw is not None:
            h, w = self._full_output_hw
        else:
            source = self._data if self._data is not None else self._source_u16
            assert source is not None
            h, w = source.shape[0], source.shape[1]
        return SimpleNamespace(raw_height=int(h), raw_width=int(w))

    def __enter__(self) -> "NonStandardFileWrapper":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        pass

    def postprocess(self, **kwargs: Any) -> np.ndarray:
        bps = kwargs.get("output_bps", 8)
        half_size = kwargs.get("half_size", False)
        gamma = kwargs.get("gamma")
        gains = self._decode_gains(kwargs)
        linear16 = bps == 16 and gamma is not None and tuple(gamma) == (1, 1)
        if self._source_u16 is not None and linear16 and gains is None:
            return np.ascontiguousarray(self._source_u16[::2, ::2] if half_size else self._source_u16)
        data = self.data
        if half_size:
            data = data[::2, ::2]
        if linear16:
            # Float32 in [0, 1], LibRaw's u16 ceiling, so float sources keep their precision. Always a new array.
            # A clamp keeps NaN, and NaN in the source poisons the bounds percentiles.
            data = negpy_core.nan_to_num(np.ascontiguousarray(data), 0.0, 1.0, 0.0)
            return negpy_core.scale_clip_unit(data, [gains[0], 1.0, gains[2]]) if gains is not None else negpy_core.clip01(data)

        # LibRaw's default BT.709 display gamma, or linear thumbnails go near-black.
        display_gamma = gamma is None or tuple(gamma) != (1, 1)
        return negpy_core.display_decode(np.ascontiguousarray(data, dtype=np.float32), gains, display_gamma, 16 if bps == 16 else 8)


_DEMOSAIC_ALGORITHMS: dict[str, Any] = {
    DemosaicMode.LINEAR: rawpy.DemosaicAlgorithm.LINEAR,
    DemosaicMode.VNG: rawpy.DemosaicAlgorithm.VNG,
    DemosaicMode.PPG: rawpy.DemosaicAlgorithm.PPG,
    DemosaicMode.AHD: rawpy.DemosaicAlgorithm.AHD,
    DemosaicMode.DCB: rawpy.DemosaicAlgorithm.DCB,
    DemosaicMode.DHT: rawpy.DemosaicAlgorithm.DHT,
    DemosaicMode.AAHD: rawpy.DemosaicAlgorithm.AAHD,
}


def supported_demosaic_modes() -> list:
    """AUTO plus every algorithm this libraw build compiled in. The GPL demosaic packs
    (AMAZE, LMMSE, VCD) are absent from a permissive build and render as something else."""
    return [DemosaicMode.AUTO] + [m for m, algo in _DEMOSAIC_ALGORITHMS.items() if algo.isSupported]


def resolve_demosaic(raw: Any, mode: str) -> tuple[Any, Optional[str]]:
    """The rawpy algorithm to run, paired with a display label for what actually ran
    (None for a source with no CFA, where the mode is ignored).

    On a 6x6 X-Trans CFA no algorithm reaches ahd_interpolate: LibRaw routes filters==9
    to Markesteijn ahead of the quality dispatch, 3-pass above PPG and 1-pass at PPG or
    below in the rawpy DemosaicAlgorithm quality ordering.
    """
    if isinstance(raw, NonStandardFileWrapper):
        return rawpy.DemosaicAlgorithm.LINEAR, None

    try:
        # A 2x2 CFA block is Bayer, 6x6 is X-Trans. Anything else (Stack: Linear DNG, Foveon,
        # sRAW) arrives de-mosaiced and only LINEAR is meaningful.
        if raw.raw_type == rawpy.RawType.Flat and raw.raw_pattern.shape[0] in (2, 6):
            chosen = _DEMOSAIC_ALGORITHMS.get(DemosaicMode(mode))
            if chosen is None or not chosen.isSupported:
                chosen = rawpy.DemosaicAlgorithm.AHD
            if raw.raw_pattern.shape[0] == 6:
                label = "Markesteijn 3-pass" if chosen.value > rawpy.DemosaicAlgorithm.PPG.value else "Markesteijn 1-pass"
            else:
                label = chosen.name
            return chosen, label
    except (AttributeError, ValueError) as e:
        logger.exception(f"Failed to determine sensor CFA pattern: {e}. Falling back to LINEAR.")

    return rawpy.DemosaicAlgorithm.LINEAR, None


def get_best_demosaic_algorithm(raw: Any, mode: str = DemosaicMode.AUTO) -> Any:
    """The user's `mode` where it is meaningful, else AHD for a mosaiced sensor and LINEAR
    for anything that arrives de-mosaiced. A source with no CFA has nothing to interpolate,
    so the mode is ignored there."""
    return resolve_demosaic(raw, mode)[0]


def is_xtrans(raw: Any) -> bool:
    """True for a Fuji X-Trans sensor (6x6 CFA). half_size aliases its mosaic."""
    try:
        return raw.raw_pattern.shape[0] == 6
    except (AttributeError, ValueError):
        return False


def camera_xyz_matrix(raw: Any) -> Optional[Sequence]:
    """The decoder's XYZ->camera matrix as plain nested lists, or None if it carries none.

    Serialized out of the rawpy object deliberately: the metadata dict outlives the `with`
    block that owns the decoder, and the numpy view libraw hands back is backed by freed
    memory once it closes.
    """
    try:
        if is_source_profile(raw.rgb_xyz_matrix):
            return raw.rgb_xyz_matrix
        m = np.asarray(raw.rgb_xyz_matrix, dtype=np.float64)
    except Exception:
        return None
    if m.ndim != 2 or m.shape[0] < 3 or m.shape[1] != 3 or not np.all(np.isfinite(m[:3])):
        return None
    # All-zero is libraw's "no color data" sentinel, not a valid transform.
    if float(np.abs(m[:3]).max()) < 1e-12:
        return None
    return [[float(v) for v in row] for row in m[:3]]


_CAMERA_EXPOSURE_TAGS = ("ExposureTime", "FNumber")


@functools.lru_cache(maxsize=4096)
def _scanned_dng(file_path: str, mtime_ns: int, size: int) -> bool:
    import tifffile

    try:
        with tifffile.TiffFile(file_path) as tif:
            page0 = tif.pages[0]
            main = next((p for p in (page0, *(page0.pages or [])) if int(getattr(p, "subfiletype", 0)) == 0), None)
            if main is None or int(main.photometric) != _DNG_LINEAR_RAW:
                return False
            for page in (page0, main):
                # TIFF/EP lets a camera write the exposure tags in the IFD itself, beside the EXIF IFD.
                exif = page.tags.get("ExifTag")
                exif_tags = exif.value if exif is not None and isinstance(exif.value, dict) else {}
                if any(t in exif_tags or page.tags.get(t) is not None for t in _CAMERA_EXPOSURE_TAGS):
                    return False
            return True
    except Exception:
        return False


def is_scanned_dng(file_path: str) -> bool:
    """A DNG whose main image is LinearRaw and whose EXIF holds no exposure: a film scanner's
    file, or an editor's rebuild of one. A camera's DNG keeps ExposureTime or FNumber, and so does
    a LinearRaw one from DxO or Lightroom Enhance, because its pixels still need the as-shot decode."""
    if not file_path or os.path.splitext(file_path)[1].lower() != ".dng":
        return False
    try:
        st = os.stat(file_path)
    except OSError:
        return False
    return _scanned_dng(file_path, st.st_mtime_ns, st.st_size)


def camera_wb_multipliers(raw: Any, file_path: str = "") -> Optional[list]:
    """The as-shot white balance as [R, G, B] multipliers, or None if absent. A scanner DNG has
    none: the scanner balances its gains to its lamp. A decode without white balance (Linear RAW)
    folds these back in, because the row-normalized camera matrix assumes a neutral camera signal.
    Serialized out of the rawpy object for the same lifetime reason as camera_xyz_matrix."""
    if is_scanned_dng(file_path):
        return None
    try:
        wb = [float(v) for v in raw.camera_whitebalance[:3]]
    except Exception:
        return None
    if len(wb) != 3 or not all(np.isfinite(wb)) or min(wb) <= 0.0:
        return None
    return wb


def decodes_camera_wb(raw: Any, wanted: bool, file_path: str = "") -> bool:
    """Whether a decode that *wanted* the as-shot white balance gets it. A file with none
    (`camera_wb_multipliers`) decodes neutral, because libraw answers the request with its auto
    white balance, a gray world per frame. A NonStandardFileWrapper applies only gains it holds, and a
    scanner DNG never gets any, so a wrapper of one decodes neutral too."""
    if is_scanned_dng(file_path):
        return False
    return wanted and (not isinstance(raw, rawpy.RawPy) or camera_wb_multipliers(raw, file_path) is not None)


#: Nikon's High Efficiency (HE / HE*) raw on the Z 8 and Z 9 is intoPIX TicoRAW carrying a
#: plain-text vendor marker at the head of the strip. The TIFF tag still reads 34713
#: ("Nikon NEF Compressed"), the same value a lossless NEF uses, so only the payload can
#: tell them apart.
_TICORAW_MARKER = b"INTOPIX"
_NEF_COMPRESSED = 34713


def unsupported_raw_reason(file_path: str) -> Optional[str]:
    """Why libraw cannot decode this raw, in words a photographer can act on.

    None when nothing recognised is wrong -- the caller then reports libraw's own error,
    which is right for a genuinely corrupt or unknown file. This exists because the useful
    cases are indistinguishable from corruption by their tags: a High Efficiency NEF parses
    perfectly, reports full sensor dimensions, and only fails when the payload is unpacked.
    """
    if os.path.splitext(file_path)[1].lower() != ".nef":
        return None
    try:
        import tifffile

        with tifffile.TiffFile(file_path) as tif:
            for sub in tif.pages[0].pages or []:
                tags = getattr(sub, "tags", None)
                compression = tags.get("Compression") if tags else None
                if compression is None or int(compression.value) != _NEF_COMPRESSED:
                    continue
                offsets = tags.get("StripOffsets")
                if offsets is None:
                    continue
                offset = offsets.value[0] if isinstance(offsets.value, (tuple, list)) else int(offsets.value)
                with open(file_path, "rb") as f:
                    f.seek(int(offset))
                    if _TICORAW_MARKER in f.read(64):
                        return tr(
                            "Nikon High Efficiency (HE) raw — NegPy cannot decode this format. "
                            "Re-shoot as Lossless Compressed, or convert to DNG."
                        )
    except Exception:
        return None
    return None


def get_supported_raw_wildcards() -> str:
    """
    Returns raw formats as string for file dialogs.
    """
    wildcards = []
    for ext in sorted(SUPPORTED_RAW_EXTENSIONS):
        base = ext.lstrip(".")
        wildcards.append(f"*.{base}")
        wildcards.append(f"*.{base.upper()}")

    return " ".join(wildcards)
