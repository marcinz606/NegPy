import json
import os
import tempfile
from typing import List, Optional

from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.normalization import BOUNDS_VERSION
from negpy.kernel.system.logging import get_logger
from negpy.kernel.system.paths import apply_umask_mode, replace_file, safe_unlink

logger = get_logger(__name__)

SIDECAR_EXT = ".negpy"


def sidecar_path_for(source_path: str, half: int = 0) -> str:
    """Sidecar path next to the source file: ``<basename>.negpy`` (``<basename>.<half>.negpy`` for half-frame assets)."""
    base = os.path.splitext(os.path.basename(source_path))[0]
    suffix = f".{half}" if half else ""
    return os.path.join(os.path.dirname(source_path), base + suffix + SIDECAR_EXT)


def write_sidecar(source_path: str, config: WorkspaceConfig, half: int = 0) -> str:
    """Write the full edit (``config.to_dict()``) as JSON next to the source. Returns the path written."""
    path = sidecar_path_for(source_path, half)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = json.dumps({**config.to_dict(), "bounds_version": BOUNDS_VERSION}, default=str, indent=2)
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=os.path.dirname(path), delete=False, suffix=".part", encoding="utf-8") as tmp:
            tmp_path = tmp.name
            tmp.write(payload)
        apply_umask_mode(tmp_path)
        replace_file(tmp_path, path)
    except Exception:
        safe_unlink(tmp_path)
        raise
    return path


def load_sidecar(source_path: str, half: int = 0) -> Optional[WorkspaceConfig]:
    """Load edits from a sidecar next to the source file. None if absent or malformed."""
    path = sidecar_path_for(source_path, half)
    if not os.path.exists(path):
        return None
    return read_sidecar(path)


def read_sidecar(path: str) -> Optional[WorkspaceConfig]:
    """Load edits from the sidecar at *path*. None if unreadable or malformed. Frame bounds saved
    under an older BOUNDS_VERSION are dropped, except under Lock Bounds, so the frame meters again."""
    try:
        with open(path, "r", encoding="utf-8") as f_in:
            data = json.load(f_in)
        if not isinstance(data, dict):
            return None
        if int(data.pop("bounds_version", 0) or 0) < BOUNDS_VERSION and not data.get("lock_bounds"):
            data.pop("local_floors", None)
            data.pop("local_ceils", None)
            data.pop("thin_lift", None)
        return WorkspaceConfig.from_flat_dict(data)
    except Exception as exc:
        logger.warning("Failed to load sidecar %s: %s", path, exc)
        return None


def load_or_promote(
    repo, file_hash: str, source_path: str, half: int = 0, composite: bool = False, forked: bool = False
) -> Optional[WorkspaceConfig]:
    """DB first; on miss, try path-based fallback (handles EXIF-modified files),
    then fall back to sidecar. Re-homes on successful path match.

    Both fallbacks are keyed by path, so they only apply where the hash *is* the identity
    of the file at that path. Three kinds of asset break that:

    - a **half-frame**, which shares its path with the other half; a path match would
      steal the sibling's edit.
    - a **composite** (HDR merge, stitch), whose path is its reference frame's. A path
      match hands the composite that frame's whole edit — its rotation, its film process
      — and `rehome_file_settings` then *moves* the row, so the source frame loses its
      own edit. That is how a merge of five slides opened rotated and in the wrong mode.
    - a **roll-forked edit**, which shares its path with the roll's shared edit. A path
      match would hand the fork the shared edit, and rehoming it would delete the shared
      row out from under every other roll still using it.

    A composite or a fork skips the sidecar too: the `.negpy` beside the source describes
    the shared frame, not a variant of it.
    """
    cfg = repo.load_file_settings(file_hash)
    if cfg is not None:
        return cfg

    if not half and not composite and not forked:
        path_result = repo.load_file_settings_by_path(source_path)
        if path_result is not None:
            old_hash, cfg = path_result
            repo.rehome_file_settings(old_hash, file_hash, source_path)
            return cfg

    if composite or forked:
        return None

    # Sidecar fallback
    cfg = load_sidecar(source_path, half)
    if cfg is not None:
        repo.save_file_settings(file_hash, cfg, file_path=source_path)
    return cfg


def promote_sidecars(repo, assets: List[dict]) -> None:
    """Promote the sidecar of every asset with no saved edit, so readers that go straight
    to the DB (batch export, thumbnails, search) see it before the frame is opened."""
    saved = repo.saved_hashes([a["hash"] for a in assets])
    for a in assets:
        if a["hash"] in saved:
            continue
        load_or_promote(
            repo,
            a["hash"],
            a["path"],
            half=int(a.get("half") or 0),
            composite=bool(a.get("hdr_paths") or a.get("stitch_paths")),
            forked="#roll:" in a["hash"],
        )
