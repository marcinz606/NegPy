"""Thumbnail fingerprints, stored in the JPEG comment so the record lives and dies with the image.

Anything that cannot be fingerprinted reads as stale: a false stale costs one render, a false current leaves a wrong thumbnail up."""

import functools
import hashlib
import json
import os
from dataclasses import asdict, fields
from itertools import product
from typing import Any, Optional, Tuple

from PIL import Image

from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.models import orients_on_arm
from negpy.features.geometry.orient import orientation_key

# Bump in any change that alters rendered pixels for unchanged settings, a changed default included.
THUMBNAIL_RENDER_VERSION = 53

# The mark of a thumbnail made from the source preview, which runs none of the frame's settings. See placed().
QUICK = "quick-2"
# The mark of one whose inversion measured the film holder too. It is made again once, when its frame loads.
OLD_QUICK = "quick"
# The mark of a rendered one that was out of date when it was turned with its frame, and that does not say how it
# stands. No settings give this value, so it stays out of date; without a mark nothing would ever render it again.
OUT_OF_DATE = "out-of-date"

# Follow a mark: how the picture stands, or that Orient After Crop turned it upright as it was drawn. They are
# saved as EXIF data, so that an older NegPy, which writes none, still reads the bare mark.
_STANDS = "@"
UPRIGHT = _STANDS + "upright"
_EXIF_DESCRIPTION = 0x010E

_COMMENT_PREFIX = "negpy-thumb:"
# Without the prefix above, so that an older NegPy reads no fingerprint instead of a stale one.
_QUICK_COMMENT_PREFIX = "negpy-"

# Sections that never reach the pixels; every other section counts as shaping the thumbnail.
NON_PIXEL_SECTIONS = frozenset({"metadata", "export"})

# Fields left out of a hashed section: export-only, labels, detail too fine for a thumbnail, the
# meter rect, which the source and geometry decide and whose effect lands in the stored bounds,
# a frame's picked film base, which only the preview's readouts use, and where Dmin/Dmax were picked.
_UNHASHED_FIELDS: dict[str, frozenset[str]] = {
    "geometry": frozenset({"rotated_by_hand"}),
    "process": frozenset(
        {
            "demosaic_export",
            "roll_name",
            "baseline_source",
            "demosaic_preview",
            "crosstalk_profile",
            "meter_rect",
            "meter_key",
            "film_base",
            "thin_reference",
            "manual_dmin_at",
            "manual_dmax_at",
            "fade_auto_red",
            "fade_red_trim",
            "fade_neutrals_mix",
        }
    ),
    "lab": frozenset(
        {"sharpen", "sharpen_method", "sharpen_radius", "sharpen_masking", "sharpen_auto_masking", "chroma_denoise", "grain_reduction"}
    ),
}

_BELOW_THUMBNAIL_SECTIONS = frozenset({"retouch"})


def _file_identity(path: Optional[str]) -> Optional[str]:
    """Path plus size and mtime: a file replaced under the same name changes the render."""
    if not path:
        return None
    try:
        stat = os.stat(path)
    except OSError:
        return f"{path}|missing"
    return f"{path}|{stat.st_size}|{stat.st_mtime_ns}"


_encode = json.JSONEncoder(sort_keys=True, default=str).encode  # json.dumps makes a new encoder for each value


def _serialize(value: Any) -> str:
    # JSON writes a float as its repr. Half the fields are floats, and the encoder takes ten times as long.
    return repr(value) if type(value) is float else _encode(value)


# What a missing field means where that is not its default. An edit on tone version 1 has the fingerprint it had
# before there was one, so it keeps its thumbnail; a new photo names its version and renders.
_MISSING_MEANS: dict[str, Any] = {"tone_version": 1}


@functools.cache
def _section_defaults(section_type: type) -> dict[str, str]:
    return {name: _serialize(_MISSING_MEANS.get(name, value)) for name, value in asdict(section_type()).items()}


def _changed_fields(section: Any, skip: frozenset[str]) -> dict[str, Any]:
    """The section's fields that differ from their defaults. A field at its default is left
    out, so a new defaulted field leaves every fingerprint as it was."""
    defaults = _section_defaults(type(section))
    return {k: v for k, v in asdict(section).items() if k not in skip and _serialize(v) != defaults.get(k)}


def _companion_paths(config: WorkspaceConfig) -> list[str]:
    """Files a composite reads besides the frame's own, which its hash already covers."""
    triplets = [path for pair in config.stitch.stitch_triplets for path in pair]
    paths = [*config.hdr.hdr_paths, config.rgbscan.green_path, config.rgbscan.blue_path, *config.stitch.stitch_paths, *triplets]
    return [p for p in paths if p]


def thumbnail_fingerprint(
    config: WorkspaceConfig,
    *,
    workspace_color_space: str,
    input_icc_path: Optional[str],
) -> str:
    """``config`` must be the resolved config the render ran on.

    The display transform is left out, so a monitor-profile or soft-proof change re-renders nothing.
    """
    sections = {}
    for f in fields(config):
        if f.name in NON_PIXEL_SECTIONS or f.name in _BELOW_THUMBNAIL_SECTIONS:
            continue
        sections[f.name] = _changed_fields(getattr(config, f.name), _UNHASHED_FIELDS.get(f.name, frozenset()))
    proc = config.process
    if proc.use_luma_average and proc.use_color_average and proc.thin_correction > 0.0 and proc.thin_lift is None:
        # With no saved bounds to go stale, the film base alone decides the lift of the next render.
        if any(base := (proc.film_base, proc.thin_reference)):
            sections["process"]["thin_base"] = base
    payload = {
        "v": THUMBNAIL_RENDER_VERSION,
        "config": sections,
        "workspace": workspace_color_space,
        "input_icc": _file_identity(input_icc_path),
        "companions": [_file_identity(p) for p in _companion_paths(config)],
    }
    if config.finish.carrier_width > 0.0:
        # The carrier's width is in print units, so the export print size reaches its pixels.
        payload["carrier_print_size"] = config.export.export_print_size
    blob = json.dumps(payload, sort_keys=True, default=str)
    digest, geometry = hashlib.sha256(blob.encode()).hexdigest(), config.geometry
    return digest + UPRIGHT if geometry.crop_from_auto and orients_on_arm(geometry) else standing(digest, orientation_key(geometry))


def encode_comment(fingerprint: Optional[str]) -> Optional[bytes]:
    if not fingerprint:
        return None
    bare = fingerprint.partition(_STANDS)[0]
    return f"{_QUICK_COMMENT_PREFIX if bare == QUICK else _COMMENT_PREFIX}{bare}".encode("ascii")


def encode_exif(fingerprint: Optional[str]) -> Image.Exif:
    exif = Image.Exif()
    if stands := (fingerprint or "").partition(_STANDS)[2]:
        exif[_EXIF_DESCRIPTION] = stands
    return exif


def decode_comment(raw: Any) -> Optional[str]:
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("ascii")
        except UnicodeDecodeError:
            return None
    if not isinstance(raw, str):
        return None
    if raw == _QUICK_COMMENT_PREFIX + QUICK:
        return QUICK
    if raw.startswith(_QUICK_COMMENT_PREFIX + "placed-"):  # by the first builds of Auto Orient, with the old inversion
        return OLD_QUICK
    if not raw.startswith(_COMMENT_PREFIX):
        return None
    return raw[len(_COMMENT_PREFIX) :] or None


def read_mark(img: Image.Image) -> Optional[str]:
    """The fingerprint that a stored thumbnail was saved with."""
    stored = decode_comment(img.info.get("comment"))
    if stored is None:
        return None
    stands = _STANDS + str(img.getexif().get(_EXIF_DESCRIPTION, ""))
    return stored + stands if stands == UPRIGHT or stands[1:] in _ORIENTATIONS else stored


def write_mark(img: Image.Image, fingerprint: str) -> None:
    """Marks a picture in memory, as one read back from the store is marked."""
    img.info["comment"] = encode_comment(fingerprint)
    img.getexif()[_EXIF_DESCRIPTION] = fingerprint.partition(_STANDS)[2]


def _code(orientation: Tuple[int, bool, bool]) -> str:
    rotation, flip_h, flip_v = orientation
    return f"{rotation % 4}{flip_h:d}{flip_v:d}"


_ORIENTATIONS = {_code(o): o for o in product(range(4), (False, True), (False, True))}


def placed(orientation: Tuple[int, bool, bool]) -> str:
    """The mark of a quick thumbnail that stands in *orientation* (see geometry.orient.orientation_key)."""
    return standing(QUICK, orientation)


def placed_orientation(stored: Optional[str]) -> Optional[Tuple[int, bool, bool]]:
    """What placed() was given, or None for any other mark."""
    return stands_as(stored) if is_quick(stored) else None


def standing(fingerprint: str, orientation: Tuple[int, bool, bool]) -> str:
    """*fingerprint* for a thumbnail that stands in *orientation*."""
    return fingerprint.partition(_STANDS)[0] + _STANDS + _code(orientation)


def stands_as(stored: Optional[str]) -> Optional[Tuple[int, bool, bool]]:
    """How a thumbnail with this mark stands, or None when the mark does not say."""
    return _ORIENTATIONS.get((stored or "").partition(_STANDS)[2])


def is_quick(stored: Optional[str]) -> bool:
    return (stored or "").partition(_STANDS)[0] in (QUICK, OLD_QUICK)


def is_current(stored: Optional[str], current: str) -> bool:
    return stored is not None and not is_quick(stored) and stored.partition(_STANDS)[0] == current.partition(_STANDS)[0]
