"""Which Coolscan made a TIFF, and of what film: what ICE needs beside the pixels."""

import re
from dataclasses import dataclass
from typing import Optional

import tifffile

_INFO = re.compile(r"^NegPy Coolscan scan: (?P<model>LS-\d+), (?P<film>\w+), (?P<dpi>\d+) dpi")
# The description of a Nikon Scan profile, such as "LS5000_N v4.0.0.3000". An LS-50 has the LS-5000's.
_PROFILE = re.compile(rb"\bLS(?P<model>\d+)(?:LS\d+)?_(?P<film>MN|N|P|K) v\d")
_PROFILE_FILMS = {b"N": "negative", b"MN": "mono", b"P": "positive", b"K": "kodachrome"}


@dataclass(frozen=True)
class CoolscanScan:
    model: str
    film: str
    dpi: int


def coolscan_info(model: str, film: str, dpi: int) -> str:
    """The ImageDescription line that `read_coolscan_scan` reads back."""
    return f"NegPy Coolscan scan: {model}, {film}, {dpi} dpi"


def read_coolscan_scan(path: str) -> Optional[CoolscanScan]:
    """From the ImageDescription, or else from the embedded Nikon profile and the resolution. None for any other file."""
    try:
        with tifffile.TiffFile(path) as tif:
            tags = tif.pages[0].tags
            info = _INFO.match(str(tags.valueof("ImageDescription", "")))
            if info:
                return CoolscanScan(info["model"], info["film"], int(info["dpi"]))
            profile = _PROFILE.search(bytes(tags.valueof("InterColorProfile", b"")))
            across, per = tags.valueof("XResolution", (0, 1))
    except (OSError, ValueError, tifffile.TiffFileError):
        return None
    if profile is None or not across or not per:
        return None
    return CoolscanScan(f"LS-{profile['model'].decode()}", _PROFILE_FILMS[profile["film"]], round(across / per))
