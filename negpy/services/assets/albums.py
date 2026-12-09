"""Album summaries: what one roll shows on the album page.

The album page is the app's front door, so a card has to say what a roll is without
opening it: its name, how many frames it holds, which film and camera it was shot on,
and when it was imported. Every value comes from the roll's own record, so the page
never hashes a file or decodes a thumbnail.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Optional

from negpy.services.assets import rolls
from negpy.services.assets.composites import frame_count, saved_composites
from negpy.services.assets.library import folder_image_paths
from negpy.services.assets.rehome import gone_member_paths, member_folders, missing_member_folders
from negpy.services.assets.triplets import applied_triplets


@dataclass(frozen=True)
class AlbumSummary:
    """One roll as the album page shows it."""

    roll_id: str
    name: str
    kind: str
    frame_count: int
    created_at: float
    film: str
    camera: str
    lens: str
    process: str
    missing_count: int
    folder_missing: bool


def _folder_paths(entry: dict) -> list[str]:
    """A folder roll's frames: the folder's images minus the ones removed from it."""
    skip = {os.path.normcase(os.path.normpath(p)) for p in entry.get("excluded_paths") or ()}
    return [p for p in folder_image_paths(entry.get("folder_path", "")) if os.path.normcase(os.path.normpath(p)) not in skip]


def _roll_paths(entry: dict) -> list[str]:
    return _folder_paths(entry) if entry.get("kind") == "folder" else list(entry.get("member_paths") or ())


def roll_frame_count(repo: Any, roll_id: str, entry: dict, trichrome_mode: bool) -> int:
    """How many frames a roll opens as: a stitch, HDR merge or triplet counts as one."""
    paths = _roll_paths(entry)
    triplets = applied_triplets(repo, trichrome_mode)
    return frame_count(paths, saved_composites(repo), triplets)


def _film_name(defaults: dict, library: Any) -> str:
    """The roll's film, from its registered stock, else from the free-text names."""
    stock_id = defaults.get("film_stock_id") or ""
    if stock_id and library is not None:
        stock = library.get_film_stock(stock_id)
        if stock is not None:
            return stock.resolved_display_name
    film = str(defaults.get("film") or "").strip()
    maker = str(defaults.get("film_manufacturer") or "").strip()
    return " ".join(part for part in (maker, film) if part)


def _camera_name(defaults: dict) -> str:
    make = str(defaults.get("camera_make") or "").strip()
    model = str(defaults.get("camera_model") or "").strip()
    if model and make and model.lower().startswith(make.lower()):
        return model
    return " ".join(part for part in (make, model) if part)


def _frame_metadata(repo: Any, paths: list[str], configs_by_path: dict) -> dict:
    """The gear of the first frame of a roll that carries any.

    A roll's own defaults hold the gear only once the Roll tab sets it; until then
    the facts live on the frames' saved edits, so the card reads them there.
    """
    for path in paths:
        config = configs_by_path.get(path)
        if config is None:
            continue
        meta = config.metadata
        if meta.film or meta.film_stock_id or meta.camera_model or meta.camera_make or meta.lens_model:
            return {
                "film_stock_id": meta.film_stock_id,
                "camera_id": meta.camera_id,
                "lens_id": meta.lens_id,
                "film": meta.film,
                "film_manufacturer": meta.film_manufacturer,
                "film_iso": meta.film_iso,
                "film_color_type": meta.film_color_type,
                "format": meta.format,
                "format_other": meta.format_other,
                "camera_make": meta.camera_make,
                "camera_model": meta.camera_model,
                "lens_make": meta.lens_make,
                "lens_model": meta.lens_model,
                "focal_length_mm": meta.focal_length_mm,
                "max_aperture": meta.max_aperture,
                "developer": meta.developer,
            }
    return {}


def summarize_roll(
    repo: Any,
    roll_id: str,
    entry: dict,
    *,
    library: Any = None,
    trichrome_mode: bool = False,
    configs_by_path: Optional[dict] = None,
) -> AlbumSummary:
    """The album card's values for one roll."""
    defaults = dict(entry.get("defaults") or {})
    if configs_by_path:
        # The roll's own values win; a frame's saved gear fills what the roll does not carry.
        for name, value in _frame_metadata(repo, _roll_paths(entry), configs_by_path).items():
            defaults.setdefault(name, value)
    folder_missing = bool(entry.get("kind") == "folder" and not os.path.isdir(entry.get("folder_path", "")))
    missing = len(gone_member_paths(entry)) if entry.get("kind") == "virtual" else 0
    if folder_missing:
        missing = 0
    return AlbumSummary(
        roll_id=roll_id,
        name=str(entry.get("name") or ""),
        kind=str(entry.get("kind") or "virtual"),
        frame_count=roll_frame_count(repo, roll_id, entry, trichrome_mode),
        created_at=float(entry.get("created_at") or 0.0),
        film=_film_name(defaults, library),
        camera=_camera_name(defaults),
        lens=str(defaults.get("lens_model") or "").strip(),
        process=str(defaults.get("developer") or "").strip(),
        missing_count=missing,
        folder_missing=folder_missing,
    )


def album_summaries(
    repo: Any,
    *,
    library: Any = None,
    trichrome_mode_for: Any = None,
    configs_by_path: Optional[dict] = None,
) -> list[AlbumSummary]:
    """Every roll the Library lists, as album cards, name-sorted.

    ``trichrome_mode_for`` answers whether a roll assembles trichrome triplets; a
    callable taking a roll id, or None when the caller does not know.
    ``configs_by_path`` holds the frames' saved edits, so a card shows the gear a
    roll's frames already carry.
    """
    out = []
    for roll_id, entry in rolls.all_rolls_sorted(repo):
        trichrome = bool(trichrome_mode_for(roll_id)) if trichrome_mode_for is not None else False
        out.append(summarize_roll(repo, roll_id, entry, library=library, trichrome_mode=trichrome, configs_by_path=configs_by_path))
    return out


def album_cover_paths(repo: Any, roll_id: str, entry: dict, limit: int = 3) -> list[str]:
    """The first frames of a roll, for the card's cover strip.

    A frame whose file is gone is left out, so the cover shows pictures that exist.
    """
    return [p for p in _roll_paths(entry) if os.path.exists(p)][:limit]


def roll_folders_missing(entry: dict) -> list[str]:
    """The folders of a virtual roll's frames that are not on disk."""
    return missing_member_folders(entry)


def roll_folders(entry: dict) -> list[str]:
    """The folders that hold a virtual roll's frames."""
    return member_folders(entry)
