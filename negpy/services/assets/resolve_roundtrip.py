"""Per-frame working files for the Resolve AI UltraNR round-trip."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from negpy.kernel.system.paths import get_default_user_dir

ROUNDTRIP_ROOT_NAME = "Resolve Roundtrip"


def roundtrip_root() -> str:
    """The folder holding every frame's Resolve handoff."""
    return os.path.join(get_default_user_dir(), ROUNDTRIP_ROOT_NAME)


def roundtrip_dir(file_hash: str) -> str:
    """The working folder for one source frame. The hash prevents same-named scans colliding."""
    safe = "".join(ch for ch in (file_hash or "current")[:12] if ch.isalnum() or ch in "-_")
    return os.path.join(roundtrip_root(), safe or "current")


def roundtrip_input_path(file_hash: str, source_path: str) -> str:
    """The full-resolution TIFF NegPy sends to Resolve."""
    stem = Path(source_path).stem
    return os.path.join(roundtrip_dir(file_hash), f"{stem}_negpy.tiff")


def ensure_roundtrip_dir(file_hash: str) -> str:
    folder = roundtrip_dir(file_hash)
    os.makedirs(folder, exist_ok=True)
    return folder


def receive_denoised(selected_path: str, file_hash: str, source_path: str) -> str:
    """Copy the TIFF exported from Resolve into the managed folder under a clear name.

    The original NegPy render and the source file are refused so a missed AI step cannot be
    mistaken for a denoised result. Existing returns are kept: a later pass gets a suffix.
    """
    selected = os.path.abspath(selected_path)
    source = os.path.abspath(source_path)
    if not os.path.isfile(selected):
        raise ValueError("The selected TIFF does not exist.")
    if os.path.splitext(selected)[1].lower() not in (".tif", ".tiff"):
        raise ValueError("Choose a TIFF exported from Resolve.")
    if os.path.abspath(roundtrip_input_path(file_hash, source_path)) == selected or source == selected:
        raise ValueError("Choose the Resolve-exported TIFF, not the NegPy input.")
    folder = ensure_roundtrip_dir(file_hash)
    stem = Path(source_path).stem or "frame"
    base = f"{stem}_denoised"
    target = os.path.join(folder, f"{base}.tiff")
    counter = 2
    while os.path.exists(target):
        target = os.path.join(folder, f"{base}_{counter}.tiff")
        counter += 1
    shutil.copy2(selected, target)
    return target
