"""Camera RAW lens profiles from the Lensfun database.

The camera's own embedded correction comes first (Sony ARW/ARQ, DNG, Panasonic RW2).
This is the fallback for a camera RAW that carries no such data: match the camera and
lens named in EXIF, then let Lensfun's calibration supply distortion and lateral CA.
"""

from __future__ import annotations

import os
import re
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Any, Optional

from negpy.features.lens.models import LensMetadata
from negpy.features.lens.warps import LensfunWarp
from negpy.features.metadata.exif_read import extract_scan_from_exif
from negpy.infrastructure.loaders.helpers import read_exif_from_file
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

_WRITTEN_MAKE_SUFFIXES = ("incorporated", "corporation", "corp", "company", "limited", "ltd", "inc", "co")


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").casefold())


def _maker_forms(maker: str) -> set[str]:
    """The normalized maker, with common company suffixes removed for older EXIF strings."""
    norm = _norm(maker)
    forms = {norm} if norm else set()
    for suffix in _WRITTEN_MAKE_SUFFIXES:
        if norm.endswith(suffix) and len(norm) > len(suffix):
            forms.add(norm[: -len(suffix)])
    return forms


def _name_forms(name: str, makers: tuple[str, ...]) -> set[str]:
    """A normalized lens/camera name, also without a leading maker name."""
    norm = _norm(name)
    forms = {norm} if norm else set()
    for maker in makers:
        for form in _maker_forms(maker):
            if form and norm.startswith(form) and len(norm) > len(form):
                forms.add(norm[len(form) :])
    return forms


def _maker_matches(first: str, second: str) -> bool:
    a, b = _maker_forms(first), _maker_forms(second)
    return bool(a and b and any(x == y or x.startswith(y) or y.startswith(x) for x in a for y in b))


@lru_cache(maxsize=1)
def _database() -> Any:
    import lensfunpy

    return lensfunpy.Database()


def _find_camera(database: Any, make: str, model: str) -> Any:
    if not make or not model:
        return None
    direct = database.find_cameras(make, model)
    if direct:
        return direct[0]
    model_forms = _name_forms(model, (make,))
    for camera in database.cameras:
        if not _maker_matches(make, camera.maker):
            continue
        if _name_forms(camera.model, (camera.maker,)) & model_forms:
            return camera
    return None


def _find_lens(database: Any, camera: Any, lens_model: str, focal: Optional[float]) -> Any:
    if not lens_model:
        return None
    candidates = database.find_lenses(camera, None)
    target_forms = _name_forms(lens_model, (camera.maker,))
    for lens in candidates:
        if _name_forms(lens.model, (lens.maker, camera.maker)) & target_forms:
            return lens
    if focal is None:
        return None
    # Exif names often omit a Lensfun suffix (a revision code) or gain abbreviations the
    # database spells out. Accept only a clear best match at the right focal length.
    scored = []
    for lens in candidates:
        if not (lens.min_focal - 1e-6 <= focal <= lens.max_focal + 1e-6):
            continue
        lens_forms = _name_forms(lens.model, (lens.maker, camera.maker))
        score = max(
            (SequenceMatcher(None, target, candidate).ratio() for target in target_forms for candidate in lens_forms),
            default=0.0,
        )
        scored.append((score, lens))
    scored.sort(key=lambda item: item[0], reverse=True)
    if scored and scored[0][0] >= 0.94 and (len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.02):
        return scored[0][1]
    return None


def _lens_name(lens: Any) -> str:
    maker, model = lens.maker.strip(), lens.model.strip()
    if not maker or _norm(model).startswith(_norm(maker)):
        return model or maker
    return f"{maker} {model}"


def read_lensfun_metadata(file_path: str) -> Optional[LensMetadata]:
    """A Lensfun profile for a camera RAW, or None when the file has no usable EXIF match."""
    try:
        scan = extract_scan_from_exif(read_exif_from_file(file_path))
        if not scan.camera_make or not scan.camera_model or not scan.lens_model:
            return None
        import lensfunpy

        database = _database()
        camera = _find_camera(database, scan.camera_make, scan.camera_model)
        if camera is None:
            return None
        focal = scan.focal_length_mm
        lens = _find_lens(database, camera, scan.lens_model, focal)
        if lens is None or lens.type != lensfunpy.LensType.RECTILINEAR:
            return None
        if focal is None and abs(lens.max_focal - lens.min_focal) < 1e-6:
            focal = lens.min_focal
        if focal is None or not (lens.min_focal - 1e-6 <= focal <= lens.max_focal + 1e-6):
            return None
        aperture = scan.aperture if scan.aperture and scan.aperture > 0 else 8.0
        distortion = any(c.model != lensfunpy.DistortionModel.NONE and any(c.terms) for c in lens.calib_distortion)
        ca = any(c.model != lensfunpy.TCAModel.NONE and any(c.terms) for c in lens.calib_tca)
        if not distortion and not ca:
            return None
        name = _lens_name(lens)
        warp = LensfunWarp(
            lens=lens,
            name=name,
            crop_factor=float(camera.crop_factor),
            focal_length=float(focal),
            aperture=float(aperture),
            distortion=distortion,
            ca=ca,
        )
        logger.debug("Lensfun matched %s for %s", name, os.path.basename(file_path))
        return LensMetadata(source=f"Lensfun ({name})", warps=(warp,))
    except Exception as exc:  # noqa: BLE001 — lens data is best-effort, never a load failure
        logger.debug("Lensfun lens lookup skipped for %s: %s", os.path.basename(file_path), exc)
        return None
