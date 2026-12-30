import os
from typing import Optional, Set

SUPPORTED_TIFF_EXTENSIONS: Set[str] = {
    ".tif",
    ".tiff",
}

SUPPORTED_JPEG_EXTENSIONS: Set[str] = {
    ".jpg",
    ".jpeg",
}

SUPPORTED_JXL_EXTENSIONS: Set[str] = {
    ".jxl",
}

SUPPORTED_RAW_EXTENSIONS: Set[str] = (
    {
        ".3fr",
        ".ari",
        ".arq",
        ".arw",
        ".bay",
        ".braw",
        ".crw",
        ".cr2",
        ".cr3",
        ".cap",
        ".data",
        ".dcs",
        ".dcr",
        ".dng",
        ".drf",
        ".eip",
        ".erf",
        ".fff",
        ".gpr",
        ".iiq",
        ".k25",
        ".kdc",
        ".mdc",
        ".mef",
        ".mos",
        ".mrw",
        ".nef",
        ".nrw",
        ".obm",
        ".orf",
        ".pef",
        ".ptx",
        ".pxn",
        ".r3d",
        ".raf",
        ".raw",
        ".rwl",
        ".rw2",
        ".rwz",
        ".sr2",
        ".srf",
        ".srw",
        ".x3f",
    }
    | SUPPORTED_TIFF_EXTENSIONS
    | SUPPORTED_JPEG_EXTENSIONS
    | SUPPORTED_JXL_EXTENSIONS
)

# Longest first: "_ir_valid" must win before "_ir" is tested against the same stem.
IR_SIDECAR_SUFFIXES: tuple[str, ...] = ("_ir_valid", "_ir")


# Formats a camera's own infrared exposure comes in: every RAW, none of the picture formats.
_CAMERA_RAW_EXTENSIONS: Set[str] = (
    SUPPORTED_RAW_EXTENSIONS - SUPPORTED_TIFF_EXTENSIONS - SUPPORTED_JPEG_EXTENSIONS - SUPPORTED_JXL_EXTENSIONS
)


def is_hidden_path(path: str) -> bool:
    """True for a dot-prefixed name. Asset discovery skips these: `.DS_Store` and a macOS
    `._frame.dng` AppleDouble fork both pass an extension-only filter, since the fork keeps
    the real file's extension."""
    return os.path.basename(path).startswith(".")


def camera_ir_path(path: str) -> Optional[str]:
    """The `_IR` RAW a camera scan shot beside *path*, or None. It sits beside a one-exposure frame
    (`Frame001.ARW`) or a triplet's red (`Frame001_R.ARW`), both `Frame001_IR.ARW`."""
    base, ext = os.path.splitext(path)
    if ext.lower() not in _CAMERA_RAW_EXTENSIONS:
        return None
    stems = [base, base[:-2]] if base.lower().endswith("_r") else [base]
    for stem in stems:
        for token in ("_IR", "_ir"):
            if os.path.isfile(candidate := f"{stem}{token}{ext}"):
                return candidate
    return None


def is_ir_sidecar_path(path: str) -> bool:
    """True for an infrared file whose main file sits next to it: an `_IR`/`_IR_VALID` TIFF, or the
    `_IR` RAW `camera_ir_path` pairs. Asset discovery hides these; the main file's decode reads them.
    TIFF names compare case-insensitively (not os.path.exists) so a `Frame1.TIF` / `frame1_ir.tif`
    mix matches on case-sensitive filesystems. An orphan sidecar stays visible — nothing else would
    ever open it."""
    base, ext = os.path.splitext(path)
    if ext.lower() in _CAMERA_RAW_EXTENSIONS:
        stem = base[:-3]
        return (
            base.lower().endswith("_ir")
            and bool(os.path.basename(stem))
            and any(os.path.isfile(f"{stem}{suffix}{ext}") for suffix in ("", "_R", "_r"))
        )
    if ext.lower() not in SUPPORTED_TIFF_EXTENSIONS:
        return False
    stem = os.path.basename(base).lower()
    for suffix in IR_SIDECAR_SUFFIXES:
        if not stem.endswith(suffix):
            continue
        main = stem[: -len(suffix)]
        if not main:
            return False
        wanted = tuple(main + e for e in sorted(SUPPORTED_TIFF_EXTENSIONS))
        try:
            entries = os.listdir(os.path.dirname(path) or ".")
        except OSError:
            return False
        return any(name.lower() in wanted for name in entries)
    return False
