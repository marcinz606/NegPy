"""Download of an Auto Orient model: on demand, once, never shipped with the app."""

import os
from typing import Callable, Optional

from photo_upright import MODELS

from negpy.features.geometry.orient import orient_model_path
from negpy.services.assets.model_download import download_file


def download_orient_model(
    model: str,
    on_progress: Optional[Callable[[int, int], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> None:
    """Fetches *model*, a key of photo_upright.MODELS. `on_progress(done, total)` reports bytes. Raises ModelDownloadError."""
    wanted = MODELS[model]
    path = orient_model_path(model)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = 0

    def advance(count: int) -> None:
        nonlocal done
        done += count
        if on_progress is not None:
            on_progress(done, wanted.bytes)

    download_file(wanted.url, path, advance, is_cancelled, wanted.sha256)
