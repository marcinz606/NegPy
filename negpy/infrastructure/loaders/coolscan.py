"""Which scanner made a TIFF, and of what film: what ICE needs beside the pixels."""

import re
from dataclasses import dataclass
from typing import Optional

import tifffile

_INFO = re.compile(r"^NegPy Coolscan scan: (?P<model>LS-\d+), (?P<film>\w+), (?P<dpi>\d+) dpi")
_CANOSCAN_INFO = re.compile(r"^NegPy CanoScan 9000F scan: (?P<film>\w+), (?P<dpi>\d+) dpi")
# The description of a Nikon Scan profile, such as "LS5000_N v4.0.0.3000". An LS-50 has the LS-5000's.
_PROFILE = re.compile(rb"\bLS(?P<model>\d+)(?:LS\d+)?_(?P<film>MN|N|P|K) v\d")
# Where a file has no resolution. ICE only asks whether a scan is finer than a proof.
_USUAL_DPI = 4000
_PROFILE_FILMS = {b"N": "negative", b"MN": "mono", b"P": "positive", b"K": "kodachrome"}


@dataclass(frozen=True)
class ScanOrigin:
    model: Optional[str]  # None for a scanner that is not a known Coolscan
    film: str  # "" where the file does not say
    dpi: int


def coolscan_info(model: str, film: str, dpi: int) -> str:
    """The ImageDescription line that `read_coolscan_scan` reads back."""
    return f"NegPy Coolscan scan: {model}, {film}, {dpi} dpi"


def read_coolscan_scan(path: str) -> Optional[ScanOrigin]:
    """From the ImageDescription, or else from the embedded Nikon profile and the resolution. None for any other file."""
    try:
        with tifffile.TiffFile(path) as tif:
            tags = tif.pages[0].tags
            info = _INFO.match(str(tags.valueof("ImageDescription", "")))
            if info:
                return ScanOrigin(info["model"], info["film"], int(info["dpi"]))
            profile = _PROFILE.search(bytes(tags.valueof("InterColorProfile", b"")))
            across, per = tags.valueof("XResolution", (0, 1))
    except (OSError, ValueError, tifffile.TiffFileError):
        return None
    if profile is None or not across or not per:
        return None
    return ScanOrigin(f"LS-{profile['model'].decode()}", _PROFILE_FILMS[profile["film"]], round(across / per))


def canoscan_info(film: str, dpi: int) -> str:
    """The ImageDescription line that `read_canoscan_scan` reads back."""
    return f"NegPy CanoScan 9000F scan: {film}, {dpi} dpi"


def read_canoscan_scan(path: str) -> Optional[ScanOrigin]:
    """The CanoScan 9000F scan *path* is, by its ImageDescription. None for any other file."""
    try:
        with tifffile.TiffFile(path) as tif:
            info = _CANOSCAN_INFO.match(str(tif.pages[0].tags.valueof("ImageDescription", "")))
    except (OSError, ValueError, tifffile.TiffFileError):
        return None
    return ScanOrigin(None, info["film"], int(info["dpi"])) if info else None


def read_scan_origin(path: str) -> ScanOrigin:
    """The Coolscan scan *path* is, or else an unknown scanner at the resolution the file states."""
    known = read_coolscan_scan(path)
    if known is not None:
        return known
    dpi = 0.0
    try:
        with tifffile.TiffFile(path) as tif:
            tags = tif.pages.first.tags
            across, per = tags.valueof("XResolution", (0, 1))
            dpi = across / per * (2.54 if tags.valueof("ResolutionUnit", 2) == 3 else 1.0)
    except (OSError, ValueError, ZeroDivisionError, tifffile.TiffFileError):
        pass
    # 72 to 300 is what a program writes when it does not know.
    return ScanOrigin(None, "", round(dpi) if dpi > 300 else _USUAL_DPI)
