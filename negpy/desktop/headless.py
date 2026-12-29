"""``NegPy --render``: write positives of scanned negatives with no window, then exit.

Each scan renders with its saved NegPy edit, or with the standard settings and the film check a
first open runs. The command reads NegPy's databases and never writes them."""

from __future__ import annotations

import os
import sqlite3
import sys
from dataclasses import replace
from typing import Callable, List, Optional

from negpy.desktop.launch import LaunchRequest
from negpy.domain.models import (
    ExportConfig,
    ExportPreset,
    WorkspaceConfig,
    flat_export_config,
    flat_master_config,
    preset_from_export_config,
)
from negpy.features.exposure.auto_wb import with_auto_wb
from negpy.features.geometry.models import crops_frame, may_auto_orient, with_auto_crop
from negpy.features.geometry.orient import orient_model_available, orient_turns_for_linear
from negpy.features.process.logic import FilmReading
from negpy.features.process.models import with_process_mode
from negpy.infrastructure.loaders.source_kind import with_ice_default, with_scanner_positive_default
from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger
from negpy.services.export.launch_recipe import FILM_MODE_AUTO, FILM_MODES, LaunchRecipe, apply_recipe, recipe_intent

logger = get_logger(__name__)

EXIT_OK = 0
EXIT_FAILED = 1


class _ReadOnlyEdits:
    """Saved edits and export presets, read from the databases only when they exist: opening a
    missing SQLite file creates it, and this command never writes NegPy's data."""

    def __init__(self) -> None:
        self._repo = None
        if os.path.isfile(APP_CONFIG.edits_db_path) and os.path.isfile(APP_CONFIG.settings_db_path):
            from negpy.infrastructure.storage.repository import StorageRepository

            self._repo = StorageRepository(APP_CONFIG.edits_db_path, APP_CONFIG.settings_db_path)

    def edit_for(self, file_hash: str, path: str) -> Optional[WorkspaceConfig]:
        if self._repo is None:
            return None
        try:
            saved = self._repo.load_file_settings(file_hash)
            if saved is None:
                found = self._repo.load_file_settings_by_path(path)
                saved = found[1] if found else None
            return saved
        except Exception:
            logger.warning("Could not read the saved edit of %s", path, exc_info=True)
            return None

    def upright_for(self, file_hash: str) -> Optional[int]:
        """The way up that Auto Orient found for a scan, which NegPy shows it at before any edit."""
        if self._repo is None:
            return None
        try:
            return self._repo.load_upright_turns([file_hash]).get(file_hash)
        except sqlite3.OperationalError:  # a library that NegPy has not opened since Auto Orient came
            return None
        except Exception:
            logger.warning("Could not read which way up %s is", file_hash, exc_info=True)
            return None

    def auto_wb_for(self, file_hash: str) -> Optional[tuple]:
        """The ML AWB mark that NegPy opens a scan with before any edit."""
        if self._repo is None:
            return None
        try:
            return self._repo.load_auto_wb_marks([file_hash]).get(file_hash)
        except sqlite3.OperationalError:  # a library that NegPy has not opened since ML AWB came
            return None
        except Exception:
            logger.warning("Could not read the ML AWB of %s", file_hash, exc_info=True)
            return None

    def roll_name(self, path: str) -> str:
        """The Library roll name `{{ roll }}` falls back to: the file's home roll, as no roll is open here."""
        if self._repo is None:
            return ""
        try:
            from negpy.services.assets import rolls

            return rolls.export_roll_name(self._repo, None, path)
        except Exception:
            logger.warning("Could not read the roll of %s", path, exc_info=True)
            return ""

    def preset(self, name: str) -> Optional[ExportPreset]:
        if self._repo is None:
            return None
        wanted = name.strip().lower()
        try:
            return next((p for p in self._repo.load_export_presets() if p.name.strip().lower() == wanted), None)
        except Exception:
            logger.warning("Could not read the export presets", exc_info=True)
            return None


def expand_inputs(paths: tuple[str, ...]) -> tuple[List[str], List[str]]:
    """(scans to render, inputs not found). A folder gives its supported files, not its subfolders."""
    from negpy.infrastructure.loaders.constants import SUPPORTED_RAW_EXTENSIONS

    supported = {ext.lower() for ext in SUPPORTED_RAW_EXTENSIONS}
    scans: List[str] = []
    missing: List[str] = []
    for path in paths:
        if os.path.isdir(path):
            names = sorted(os.listdir(path), key=str.lower)
            scans += [
                os.path.join(path, n)
                for n in names
                if os.path.isfile(os.path.join(path, n)) and os.path.splitext(n)[1].lower() in supported
            ]
        elif os.path.isfile(path):
            scans.append(path)
        else:
            missing.append(path)
    return scans, missing


def _detect_film(path: str) -> Optional[FilmReading]:
    """The film measured from the scan, or None when it does not decode."""
    from negpy.features.process.logic import detect_process_and_source
    from negpy.services.rendering.preview_manager import PreviewManager

    scan = PreviewManager().decode_for_detection(path)
    return detect_process_and_source(scan) if scan is not None else None


def render_config(
    saved: Optional[WorkspaceConfig],
    recipe: LaunchRecipe,
    detect: Callable[[], Optional[FilmReading]],
    path: str = "",
    orient: Optional[Callable[[WorkspaceConfig], int]] = None,
    upright: Optional[int] = None,
    auto_wb: Optional[tuple] = None,
) -> WorkspaceConfig:
    """The edit a preview renders with: the saved one or the defaults, with the film check of a
    first open, and the way up (``upright``) and ML AWB (``auto_wb``) it got then.
    ``--film-mode`` sets the Film Mode of a scan with no saved edit, ``--auto-crop`` arms Auto Crop
    on a frame that has no crop of its own, and ``--auto-orient`` turns an unrotated frame upright."""
    config = saved if saved is not None else with_ice_default(WorkspaceConfig(), path)
    mode = FILM_MODES.get(recipe.film_mode or "")
    if config.process.source_color is None:
        film = detect()
        if film is not None:
            config = replace(config, process=replace(config.process, source_color=film.source_color))
            if recipe.film_mode == FILM_MODE_AUTO:
                mode = film.mode
    if saved is None and mode is not None:
        config = with_scanner_positive_default(with_process_mode(config, mode), path)
    if saved is None and upright:
        from negpy.desktop.session import resolve_asset_upright

        config = resolve_asset_upright(config, {"upright": upright})
    if saved is None and auto_wb is not None:
        config = replace(config, process=with_auto_wb(config.process, *auto_wb))
    if recipe.auto_crop and not crops_frame(config.geometry) and not config.geometry.crop_from_auto:
        config = with_auto_crop(config, True)
    if recipe.auto_orient and may_auto_orient(config.geometry):
        if config.geometry.crop_from_auto and not crops_frame(config.geometry):
            config = replace(config, geometry=replace(config.geometry, autocrop_orient=True, autocrop_oriented=False))
        elif orient is not None:
            turns = orient(config)
            if turns:
                from negpy.desktop.session import rotated_config

                config = rotated_config(config, turns)
    return config


def run_render(request: LaunchRequest, emit: Callable[[str], None] = lambda m: print(m, file=sys.stderr)) -> int:
    """Render every scan of ``request`` and return the exit code: 0 when all were written."""
    from negpy.desktop.workers.export import ExportTask, ExportWorker
    from negpy.kernel.image.logic import calculate_file_hash

    recipe = request.recipe
    edits = _ReadOnlyEdits()
    preset = None
    if recipe.preset:
        preset = edits.preset(recipe.preset)
        if preset is None:
            emit(f"NegPy: export preset not found: {recipe.preset}")
            return EXIT_FAILED
    if recipe.auto_orient and not orient_model_available():
        emit("NegPy: --auto-orient needs its model. Click Auto Orient in NegPy once to download it.")
        return EXIT_FAILED
    flat = recipe_intent(recipe, preset) == "flat"
    delivery = apply_recipe(ExportConfig(), recipe, preset)

    def _orient_scan(path: str, cfg: WorkspaceConfig) -> int:
        from negpy.services.rendering.preview_manager import PreviewManager

        scan = PreviewManager().decode_for_detection(path, turned=True)
        if scan is None:
            return 0
        return orient_turns_for_linear(scan, cfg.geometry, cfg.process.process_mode)

    scans, missing = expand_inputs(request.paths)
    failures = [f"not found: {p}" for p in missing]
    tasks = []
    for path in scans:
        try:
            file_hash = calculate_file_hash(path)
            config = render_config(
                edits.edit_for(file_hash, path),
                recipe,
                lambda p=path: _detect_film(p),
                path,
                lambda cfg, p=path: _orient_scan(p, cfg),
                edits.upright_for(file_hash),
                edits.auto_wb_for(file_hash),
            )
            export = flat_export_config(delivery) if flat else delivery
            params = replace(flat_master_config(config) if flat else config, export=export)
            tasks.append(
                ExportTask(
                    file_info={"path": path, "name": os.path.basename(path), "hash": file_hash},
                    params=params,
                    export_settings=preset_from_export_config(export),
                    metadata_config=params.metadata,
                    library_roll=edits.roll_name(path),
                )
            )
        except Exception as error:
            logger.exception("Could not prepare %s", path)
            failures.append(f"{os.path.basename(path)}: {error}")

    if tasks:
        worker = ExportWorker()
        worker.error.connect(failures.append)
        worker.warning.connect(lambda message: emit(f"NegPy: {message}"))
        worker.run_batch(tasks)

    for failure in failures:
        logger.error("Render failed: %s", failure)
        emit(f"NegPy: {failure}")
    if not scans and not missing:
        emit("NegPy: no supported scans found")
        return EXIT_FAILED
    logger.info("Render finished: %d scans, %d failures", len(scans), len(failures))
    return EXIT_FAILED if failures else EXIT_OK
