"""Bridge to a running DaVinci Resolve Studio for the final AI UltraNR pass.

Resolve's AI denoise is a closed, Studio-only feature inside Resolve. Nothing here embeds or
reimplements it: NegPy renders a full-resolution TIFF, imports that still into Resolve, and the
user applies AI UltraNR there. This module only uses Resolve's public scripting API for the
handoff (media import, a timeline, and opening the Color page).
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from dataclasses import dataclass

from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

_RESOLVE_SUBFOLDER = "NegPy Roundtrip"


@dataclass(frozen=True)
class ResolveImport:
    """Result of handing a rendered TIFF to Resolve."""

    ok: bool
    project: str = ""
    timeline: str = ""
    detail: str = ""


def _resolve_script_paths() -> tuple[str, str]:
    """Return (scripting API directory, fusionscript library) for this platform."""
    api = os.environ.get("RESOLVE_SCRIPT_API", "")
    lib = os.environ.get("RESOLVE_SCRIPT_LIB", "")
    if sys.platform == "darwin":
        default_api = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting"
        default_lib = "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so"
    elif sys.platform.startswith("win"):
        default_api = os.path.join(
            os.environ.get("PROGRAMDATA", r"C:\ProgramData"),
            "Blackmagic Design",
            "DaVinci Resolve",
            "Support",
            "Developer",
            "Scripting",
        )
        default_lib = os.path.join(
            os.environ.get("PROGRAMFILES", r"C:\Program Files"),
            "Blackmagic Design",
            "DaVinci Resolve",
            "fusionscript.dll",
        )
    else:
        default_api = "/opt/resolve/Developer/Scripting"
        default_lib = "/opt/resolve/libs/Fusion/fusionscript.so"
    return api or default_api, lib or default_lib


def _load_script_module():
    """Load Blackmagic's DaVinciResolveScript module from the installed Resolve, if any."""
    api, lib = _resolve_script_paths()
    modules = os.path.join(api, "Modules")
    if not os.path.isdir(modules) or not os.path.isfile(lib):
        return None
    os.environ["RESOLVE_SCRIPT_API"] = api
    os.environ["RESOLVE_SCRIPT_LIB"] = lib
    if modules not in sys.path:
        sys.path.append(modules)
    try:
        return importlib.import_module("DaVinciResolveScript")
    except Exception as exc:  # noqa: BLE001 - a bridge failure must not break NegPy startup
        logger.debug("Resolve scripting module unavailable: %s", exc)
        return None


def resolve_connection():
    """Return the running Resolve scripting object, or None when Resolve isn't reachable."""
    module = _load_script_module()
    if module is None:
        return None
    try:
        return module.scriptapp("Resolve")
    except Exception as exc:  # noqa: BLE001 - external scripting may be disabled by preference
        logger.debug("Resolve scripting connection unavailable: %s", exc)
        return None


def _unique_timeline_name(project, stem: str) -> str:
    existing = set()
    try:
        for index in range(1, int(project.GetTimelineCount()) + 1):
            timeline = project.GetTimelineByIndex(index)
            if timeline:
                existing.add(timeline.GetName())
    except Exception:  # noqa: BLE001 - names are best-effort; the API rejects a duplicate anyway
        pass
    base = f"NegPy - {stem}" if stem else "NegPy Roundtrip"
    name = base
    counter = 2
    while name in existing:
        name = f"{base} {counter}"
        counter += 1
    return name


def _find_or_create_folder(media_pool, name: str):
    root = media_pool.GetRootFolder()
    try:
        for folder in root.GetSubFolderList() or []:
            if folder.GetName() == name:
                return media_pool.SetCurrentFolder(folder) and folder
    except Exception:  # noqa: BLE001 - fall through to creating the folder
        pass
    return media_pool.AddSubFolder(root, name)


def _activate_resolve() -> None:
    """Bring Resolve forward after the API has switched its project and page."""
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", "-a", "DaVinci Resolve"])
        elif sys.platform.startswith("win"):
            # Resolve is already running; its main window can be raised by launching its exe
            # with no arguments. The single-instance app focuses the existing window.
            subprocess.Popen([os.path.join(_resolve_program_files(), "Blackmagic Design", "DaVinci Resolve", "Resolve.exe")])
    except Exception as exc:  # noqa: BLE001 - focus is a convenience, not part of the handoff
        logger.debug("Could not activate Resolve: %s", exc)


def _resolve_program_files() -> str:
    return os.environ.get("PROGRAMFILES", r"C:\Program Files")


def import_still(path: str, timeline_stem: str = "") -> ResolveImport:
    """Add *path* as a still on a new timeline in the current Resolve project.

    The current project is used so an open edit is not replaced. A ``NegPy Roundtrip`` media
    bin keeps the handoff separate, and the Color page is opened so AI UltraNR is one click away.
    """
    if not os.path.isfile(path):
        return ResolveImport(False, detail="The rendered TIFF does not exist.")
    resolve = resolve_connection()
    if resolve is None:
        return ResolveImport(False, detail="Resolve is not running or external scripting is disabled.")

    try:
        manager = resolve.GetProjectManager()
        project = manager.GetCurrentProject()
        if project is None:
            project = manager.CreateProject("NegPy Roundtrip")
        if project is None:
            return ResolveImport(False, detail="Resolve has no open project.")

        media_pool = project.GetMediaPool()
        folder = _find_or_create_folder(media_pool, _RESOLVE_SUBFOLDER)
        if not folder:
            return ResolveImport(False, detail="Could not create the NegPy Roundtrip bin.")
        media_pool.SetCurrentFolder(folder)
        clips = media_pool.ImportMedia([path])
        if not clips:
            return ResolveImport(False, detail="Resolve did not import the TIFF.")

        timeline_name = _unique_timeline_name(project, timeline_stem or os.path.splitext(os.path.basename(path))[0])
        timeline = media_pool.CreateEmptyTimeline(timeline_name)
        if not timeline:
            return ResolveImport(False, detail="Could not create the Resolve timeline.")
        media_pool.AppendToTimeline([clips[0]])
        project.SetCurrentTimeline(timeline)
        try:
            timeline.SetCurrentTimecode("00:00:00:00")
        except Exception:  # noqa: BLE001 - the playhead is only a convenience
            pass
        resolve.OpenPage("color")
        _activate_resolve()
        return ResolveImport(True, project=project.GetName(), timeline=timeline_name)
    except Exception as exc:  # noqa: BLE001 - report instead of crashing the editor
        logger.exception("Resolve import failed")
        return ResolveImport(False, detail=str(exc))
