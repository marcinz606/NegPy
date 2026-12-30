"""Rewrite saved camera labels that carry a decimal comma ("0,4000s", "f/5,6") with a point.

A camera's own list is spelled with a point (`desktop.main._create_app`), and a write matches
a label exactly, so a label saved with a comma is one the camera does not offer. Idempotent.
"""

from __future__ import annotations

import re

from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.system.logging import get_logger
from negpy.services.capture.presets import PresetStore

logger = get_logger(__name__)

_SETTINGS_KEY = "scanlight_settings"
_LABEL_KEYS = ("shutter_r", "shutter_g", "shutter_b", "shutter_w", "shutter_ir", "aperture")
_DECIMAL_COMMA = re.compile(r"(?<=\d),(?=\d)")


def _with_points(saved: dict) -> dict:
    labels = {k: _DECIMAL_COMMA.sub(".", saved[k]) for k in _LABEL_KEYS if isinstance(saved.get(k), str)}
    return {**saved, **labels}


def migrate_capture_labels(repo: StorageRepository) -> None:
    try:
        settings = repo.get_global_setting(_SETTINGS_KEY, default={})
        if isinstance(settings, dict) and (fixed := _with_points(settings)) != settings:
            repo.save_global_setting(_SETTINGS_KEY, fixed)
        presets = repo.get_global_setting(PresetStore.KEY, default={})
        if isinstance(presets, dict):
            fixed = {name: _with_points(p) if isinstance(p, dict) else p for name, p in presets.items()}
            if fixed != presets:
                repo.save_global_setting(PresetStore.KEY, fixed)
    except Exception as e:  # startup must survive an unreadable setting
        logger.warning("Capture label migration skipped: %s", e)
