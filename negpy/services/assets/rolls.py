"""Roll membership: a Roll is a named, navigable group of frames: either a folder roll,
the image files of one library folder minus those removed from it, or a virtual roll, a
fixed list of frames saved from whatever the Film Strip held (a search result, a
hand-picked selection).

Edits are not stored here and are not scoped by roll by default: they stay in the edits
DB under each frame's own content hash, exactly as if no Roll existed. A Roll only
decides which files show up when you open it -- with two exceptions. A path a user has
explicitly forked (``forked_paths``) gets its own edit identity for that roll alone,
suffixed onto the frame's content hash (``roll_edit_hash``), the same convention
half-frame scans already use for their two halves. And roll-wide defaults, below, hold
a handful of film, rig and scanning facts that describe the roll rather than one
frame's own look.
"""

import copy
from collections import Counter
import os
import re
import time
import uuid
from dataclasses import dataclass, replace
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Any, Callable, Collection, Dict, List, Optional, Sequence, Tuple

from negpy.domain.models import ExportConfig, ExportPresetOutputMode
from negpy.features.exposure.normalization import BOUNDS_VERSION
from negpy.features.metadata.models import GEAR_FIELDS, PROCESS_FIELDS, SCANNING_FIELDS
from negpy.features.process.models import FADE_CARD_FIELDS, neutral_axis_tuple, with_film_fields
from negpy.services.assets.library import folder_counts, folder_image_paths

if TYPE_CHECKING:
    from negpy.domain.models import WorkspaceConfig

# A folder roll is the image files in its folder minus its "excluded_paths". Nothing reads a record's
# "extra_paths"; a new folder roll keeps an empty one for older versions, which read it without a default.
ROLLS_KEY = "rolls_by_id"
IMPORT_SOURCES_KEY = "roll_import_sources"
DISMISSED_FOLDERS_KEY = "dismissed_folder_rolls"
ROLL_PATH_SEP = "/"
DISCOVERY_FILTERS_KEY = "roll_discovery_filters"
# The Library's collapsed folder rows, keyed by roll-name prefix.
COLLAPSED_FOLDERS_KEY = "library_collapsed_folders"
DEFAULT_DISCOVERY_FILTERS = ("export",)
_FORK_SEP = "#roll:"
# A folder roll a Discovery Filter skips keeps its record under this mark, out of every roll list,
# until its folder is recognized again. It stays in the one store, so every migration still reaches it.
FILTERED = "filtered"


def _read(repo: Any) -> Dict[str, dict]:
    """A private copy of the store, for a writer to change."""
    saved = repo.get_global_setting(ROLLS_KEY, default=None)
    return dict(saved) if isinstance(saved, dict) else {}


def _view(repo: Any) -> Dict[str, dict]:
    """The store shared between readers, parsed once per write: never mutate it."""
    saved = repo.read_global_setting(ROLLS_KEY, default=None)
    if not isinstance(saved, dict):
        saved = repo.get_global_setting(ROLLS_KEY, default=None)  # a repository stand-in
    return saved if isinstance(saved, dict) else {}


def _write(repo: Any, store: Dict[str, dict]) -> None:
    repo.save_global_setting(ROLLS_KEY, store)


def saved_rolls(repo: Any) -> Dict[str, dict]:
    """Every remembered roll, keyed by id."""
    return dict(_view(repo))


def roll_for_id(repo: Any, roll_id: str) -> Optional[dict]:
    return _view(repo).get(roll_id)


def _folder_key(path: str) -> str:
    """*path* in the form two spellings of one folder share: separators, case on Windows."""
    return os.path.normcase(os.path.normpath(path))


def folder_roll_id_for_path(repo: Any, path: str) -> Optional[str]:
    """The id of the roll recognizing *path*, or None if not yet recognized."""
    key = _folder_key(path)
    for roll_id, entry in _view(repo).items():
        if entry.get("kind") == "folder" and _folder_key(entry.get("folder_path") or "") == key:
            return roll_id
    return None


def roll_folder_name(text: str) -> Optional[str]:
    """*text* as the one folder name a scan's roll is written to; blank is "Roll001".
    None when it would leave the output folder."""
    name = text.strip() or "Roll001"
    if name in {".", ".."} or any(sep in name for sep in ("/", "\\", "\0")):
        return None
    return name


_TRAILING_NUMBER = re.compile(r"^(.*?)(\d+)$")
_COUNTER_SEPARATORS = "_- ."


def next_roll_name(name: str, taken: Callable[[str], bool]) -> str:
    """The roll name that follows *name*, skipping every name *taken* accepts.
    A trailing number steps up when it is zero-padded or follows a separator; any other name
    gains "_2", so the 400 of "portra400" stays."""
    match = _TRAILING_NUMBER.match(name)
    stem, digits = (match.group(1), match.group(2)) if match else (name, "")
    padded = len(digits) > 1 and digits.startswith("0")
    if digits and (padded or not stem or stem[-1] in _COUNTER_SEPARATORS):
        number, width = int(digits), len(digits)
    else:
        stem, number, width = f"{name}_", 1, 1
    while True:
        number += 1
        candidate = f"{stem}{number:0{width}d}"
        if not taken(candidate):
            return candidate


def recognize_folder(repo: Any, path: str, name: str = "") -> str:
    """Mark *path* as a recognized folder roll. Idempotent: returns the existing id
    when the folder is already recognized, without touching its stored name."""
    _undismiss(repo, path)
    existing = folder_roll_id_for_path(repo, path)
    if existing:
        if _view(repo)[existing].get(FILTERED):
            store = _read(repo)
            store[existing] = {k: v for k, v in store[existing].items() if k != FILTERED}
            _write(repo, store)
        return existing
    store = _read(repo)
    roll_id = uuid.uuid4().hex
    store[roll_id] = {
        "kind": "folder",
        "name": name or folder_roll_name(repo, path),
        "folder_path": path,
        "extra_paths": [],
        "created_at": time.time(),
    }
    _write(repo, store)
    return roll_id


def _undismiss(repo: Any, path: str) -> None:
    dismissed = _dismissed_folders(repo)
    kept = [p for p in dismissed if _folder_key(p) != _folder_key(path)]
    if kept != dismissed:
        repo.save_global_setting(DISMISSED_FOLDERS_KEY, kept)


def folder_roll_name(repo: Any, path: str) -> str:
    """The name a folder roll of *path* takes: its path from the import source, else the folder's name."""
    return import_name(repo, path) or _own_name(path)


def folder_scope(paths: Collection[str]) -> tuple[Optional[str], List[str]]:
    """The one folder every one of *paths* sits directly in, or None, and that folder's image files
    not among *paths*."""
    folders = {_folder_key(os.path.dirname(p)): os.path.dirname(p) for p in paths}
    if len(folders) != 1:
        return None, []
    folder = next(iter(folders.values()))
    have = {_folder_key(p) for p in paths}
    return folder, [p for p in folder_image_paths(folder) if _folder_key(p) not in have]


def create_folder_roll(repo: Any, path: str, excluded: Sequence[str] = ()) -> str:
    """A new folder roll of *path* that leaves out *excluded*; *path* must have no folder roll yet."""
    roll_id = recognize_folder(repo, path)
    if excluded:
        store = _read(repo)
        store[roll_id]["excluded_paths"] = list(excluded)
        _write(repo, store)
    return roll_id


def convert_to_folder_roll(repo: Any, roll_id: str, folder: str, excluded: Sequence[str]) -> str:
    """Make virtual roll *roll_id* the folder roll of *folder* in place, leaving out *excluded*.
    The id, and every record keyed by it, stays. Returns the roll's new name."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None or entry.get("kind") != "virtual":
        return ""
    _undismiss(repo, folder)
    name = folder_roll_name(repo, folder)
    entry.pop("member_paths", None)
    entry.update(kind="folder", name=name, folder_path=folder, extra_paths=[], excluded_paths=list(excluded))
    _write(repo, store)
    return name


def _own_name(path: str) -> str:
    return path.rstrip("/\\").replace("\\", "/").rsplit("/", 1)[-1] or path


def _parts_below(path: str, source: str) -> List[str]:
    return os.path.relpath(os.path.normpath(path), source).split(os.sep)


def _name_from(source: str, path: str) -> str:
    # The source's own spelling, so a case-different path on Windows joins the same tree node.
    return ROLL_PATH_SEP.join([os.path.basename(source), *_parts_below(path, source)])


def _strictly_under(path: str, sources: Sequence[str]) -> List[str]:
    key = _folder_key(path)
    return [s for s in sources if key != _folder_key(s) and _under(key, _folder_key(s))]


def _covering(sources: Sequence[str], skips: "FolderSkips", path: str, hidden: bool = True) -> List[str]:
    """The sources whose walk reaches *path*, outermost first: no folder below the source
    is skipped or, with *hidden*, starts with a dot. Names only, so an offline folder answers the same."""
    reach = [
        s
        for s in _strictly_under(path, sources)
        if not any((hidden and part.startswith(".")) or skips(part) for part in _parts_below(path, s))
    ]
    return sorted(reach, key=lambda source: len(source))


def _sources(repo: Any) -> List[str]:
    return [os.path.normpath(s) for s in import_sources(repo)]


def import_name(repo: Any, path: str) -> str:
    """*path* named from the parent of the outermost import source whose walk reaches it; "" when none does."""
    covering = _covering(_sources(repo), folder_skips(repo), path)
    return _name_from(covering[0], path) if covering else ""


def _auto_names(sources: Sequence[str], path: str) -> set:
    """Every name NegPy could have given the folder roll of *path*: from any source above it, or its own name."""
    return {_own_name(path), *(_name_from(s, path) for s in _strictly_under(path, sources))}


def rename_auto_named_rolls(repo: Any, moved: Optional[Tuple[str, str]] = None) -> int:
    """Give every folder roll whose name NegPy chose the name ``import_name`` gives it now, and
    carry the Library's collapsed folder rows with them; a name the user typed stays. *moved*
    is an (old, new) folder prefix a disk rename just applied: only rolls under it change, tested
    against their old path. Returns how many rolls it renamed."""
    sources, skips = _sources(repo), folder_skips(repo)

    def before(path: str) -> str:
        if moved and _under(_folder_key(path), _folder_key(moved[1])):
            return moved[0].rstrip("/\\") + os.path.normpath(path)[len(os.path.normpath(moved[1])) :]
        return path

    old_sources = [before(source) for source in sources]
    store = _read(repo)
    planned: List[Tuple[str, str, str]] = []
    for roll_id, entry in store.items():
        path = entry.get("folder_path") or ""
        if entry.get("kind") != "folder" or not path:
            continue
        if moved and not _under(_folder_key(path), _folder_key(moved[1])):
            continue
        name = entry.get("name", "")
        auto = _auto_names(old_sources, before(path))
        covering = _covering(sources, skips, path)
        target = _name_from(covering[0], path) if covering else _own_name(path)
        if name not in auto:
            # Rename… keeps the rows above and takes only the last part, so a NegPy prefix moves and the typed part stays.
            prefix, _sep, typed = name.rpartition(ROLL_PATH_SEP)
            if not prefix or prefix not in {a.rpartition(ROLL_PATH_SEP)[0] for a in auto}:
                continue
            target = ROLL_PATH_SEP.join(filter(None, [target.rpartition(ROLL_PATH_SEP)[0], typed]))
        if target != name:
            planned.append((roll_id, name, target))
    # A roll moves only onto a name no roll holds, so a blocked roll never shares the name it keeps.
    held = Counter(entry.get("name", "") for entry in store.values())
    renamed: List[Tuple[str, str]] = []
    while planned:
        waiting = []
        for roll_id, name, target in planned:
            if held[target]:
                waiting.append((roll_id, name, target))
                continue
            store[roll_id] = {**store[roll_id], "name": target}
            held[name] -= 1
            held[target] += 1
            renamed.append((name, target))
        if len(waiting) == len(planned):
            break
        planned = waiting
    if renamed:
        _write(repo, store)
        _carry_collapsed_folders(repo, renamed)
    return len(renamed)


def _carry_collapsed_folders(repo: Any, renamed: Sequence[Tuple[str, str]]) -> None:
    """Add, for each collapsed folder row a renamed roll sat under, the row it sits under now.
    An old name and its new one end on the same folders, so a row maps by its depth from the end.
    Old keys stay: the Library drops a key no row matches."""
    saved = repo.get_global_setting(COLLAPSED_FOLDERS_KEY, default=None)
    if not isinstance(saved, list):
        return
    keys = {key for key in saved if isinstance(key, str)}
    carried = set(keys)
    for key in keys:
        parts = key.split(ROLL_PATH_SEP)
        for old, new in renamed:
            old_parts, new_parts = old.split(ROLL_PATH_SEP), new.split(ROLL_PATH_SEP)
            depth = len(parts) + len(new_parts) - len(old_parts)
            if len(parts) < len(old_parts) and old_parts[: len(parts)] == parts and depth >= 1:
                carried.add(ROLL_PATH_SEP.join(new_parts[:depth]))
    if carried != keys:
        repo.save_global_setting(COLLAPSED_FOLDERS_KEY, sorted(carried))


def _dismissed_folders(repo: Any) -> List[str]:
    saved = repo.get_global_setting(DISMISSED_FOLDERS_KEY, default=None)
    return [p for p in saved if isinstance(p, str)] if isinstance(saved, list) else []


def import_sources(repo: Any) -> List[str]:
    """Parents imported with Import Subfolders as Rolls, which a Library refresh walks again."""
    saved = repo.get_global_setting(IMPORT_SOURCES_KEY, default=None)
    return [p for p in saved if isinstance(p, str)] if isinstance(saved, list) else []


def discovery_filters(repo: Any) -> List[str]:
    """Folder-name filters discovery skips, with their subfolders."""
    saved = repo.get_global_setting(DISCOVERY_FILTERS_KEY, default=None)
    if not isinstance(saved, list):
        return list(DEFAULT_DISCOVERY_FILTERS)
    return [p for p in saved if isinstance(p, str)]


# A carried export setting the user never changed is absent and takes ExportConfig's default.
_STICKY_EXPORT_DEFAULTS = {"output_mode": ExportConfig.output_mode, "output_subfolder": ExportConfig.output_subfolder}


def export_folder_names(repo: Any) -> frozenset:
    """The folder names Subfolder of Source exports into, from the carried export settings and
    every export preset; casefolded. A nested subfolder counts by its first folder."""
    sticky = repo.get_global_setting("last_export_config", default=None)
    presets = repo.get_global_setting("export_presets", default=None)
    configs = [({**_STICKY_EXPORT_DEFAULTS, **sticky} if isinstance(sticky, dict) else _STICKY_EXPORT_DEFAULTS)]
    configs += [p for p in presets if isinstance(p, dict)] if isinstance(presets, list) else []
    names = set()
    for conf in configs:
        subfolder = conf.get("output_subfolder")
        if conf.get("output_mode") == ExportPresetOutputMode.SUBFOLDER_OF_SOURCE and isinstance(subfolder, str):
            first = os.path.normpath(subfolder.strip()).replace("\\", "/").split("/")[0] if subfolder.strip() else ""
            if first not in ("", ".", ".."):
                names.add(first.casefold())
    return frozenset(names)


@dataclass(frozen=True)
class FolderSkips:
    """The folder names discovery skips with their subfolders: the Discovery Filters, and the export folders by whole name."""

    filters: Tuple[str, ...]
    exports: frozenset = frozenset()

    def __call__(self, name: str) -> bool:
        return name.casefold() in self.exports or matches_discovery_filter(name, self.filters)


def folder_skips(repo: Any) -> FolderSkips:
    return FolderSkips(tuple(discovery_filters(repo)), export_folder_names(repo))


def set_discovery_filters(repo: Any, filters: List[str]) -> None:
    repo.save_global_setting(DISCOVERY_FILTERS_KEY, [f.strip() for f in filters if f.strip()])


def matches_discovery_filter(name: str, filters: Sequence[str]) -> bool:
    """A filter with ``*`` matches the whole name, one without matches any part; case is ignored."""
    name = name.casefold()
    return any(fnmatchcase(name, f.casefold()) if "*" in f else f.casefold() in name for f in filters)


def discover_roll_folders(parent_path: str, filters: Sequence[str], exports: Collection[str] = ()) -> List[str]:
    """Every folder at or under *parent_path* that holds images directly, roll folders' subfolders
    included. Hidden folders, folders matching *filters* and export folders are skipped with their subfolders."""
    skips = FolderSkips(tuple(filters), frozenset(name.casefold() for name in exports))
    found = []
    for dirpath, dirnames, _filenames in os.walk(os.path.normpath(parent_path)):
        if folder_counts(dirpath)[0]:
            found.append(dirpath)
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and not skips(d))
    return found


def import_subfolders_as_rolls(repo: Any, parent_path: str, *, skip_dismissed: bool = False) -> List[str]:
    """Recognize every roll folder under *parent_path* and remember it as an import source.

    Idempotent per folder, so a re-run only creates the missing rolls. A roll is named by
    ``folder_roll_name`` ("20260901/kentmere_400_1"), so the source walked never changes a name.
    A new source above older ones renames their rolls to join it.
    *skip_dismissed* leaves out folders whose roll was deleted.
    """
    parent_path = os.path.normpath(parent_path)
    skips = folder_skips(repo)
    paths = discover_roll_folders(parent_path, skips.filters, skips.exports)
    if not paths:
        return []
    sources = import_sources(repo)
    if _folder_key(parent_path) not in {_folder_key(p) for p in sources}:
        repo.save_global_setting(IMPORT_SOURCES_KEY, [*sources, parent_path])
        rename_auto_named_rolls(repo)
    if skip_dismissed:
        dismissed = {_folder_key(p) for p in _dismissed_folders(repo)}
        paths = [p for p in paths if _folder_key(p) not in dismissed]
    return [recognize_folder(repo, path) for path in paths]


def _under(key: str, folder_key: str) -> bool:
    return key == folder_key or key.startswith(folder_key.rstrip(os.sep) + os.sep)


def prune_filtered_rolls(repo: Any) -> int:
    """Hide folder rolls under an import source that no source's walk reaches past a discovery
    filter; returns how many it hid. A source's own roll stays. A hidden roll keeps its settings,
    locks and forks, and a walk that finds its folder again shows it."""
    skips = folder_skips(repo)
    sources = _sources(repo)
    source_keys = {_folder_key(s) for s in sources}
    store = _read(repo)
    dropped = []
    for roll_id, entry in store.items():
        if entry.get("kind") != "folder" or entry.get(FILTERED):
            continue
        path = entry.get("folder_path") or ""
        if _folder_key(path) in source_keys or not _strictly_under(path, sources):
            continue
        # A roll in a hidden folder was opened on purpose; only a filter hides it.
        if not _covering(sources, skips, path, hidden=False):
            dropped.append(roll_id)
    for roll_id in dropped:
        store[roll_id] = {**store[roll_id], FILTERED: True}
    if dropped:
        _write(repo, store)
    return len(dropped)


def is_hidden(repo: Any, roll_id: Optional[str]) -> bool:
    """Whether a Discovery Filter hides *roll_id* from every roll list."""
    return bool(roll_id) and bool((_view(repo).get(roll_id) or {}).get(FILTERED))


def hidden_rolls_under(repo: Any, folders: Sequence[str]) -> List[str]:
    """The hidden folder rolls at or under one of *folders*."""
    keys = [_folder_key(folder) for folder in folders]
    return [
        roll_id
        for roll_id, entry in _view(repo).items()
        if entry.get(FILTERED) and any(_under(_folder_key(entry.get("folder_path") or ""), key) for key in keys)
    ]


def forget_import_sources(repo: Any, folders: List[str]) -> None:
    """Forget every import source at or under one of *folders* that no remaining folder roll
    sits under: Refresh still walks a source for the rolls it keeps."""
    keys = [_folder_key(folder) for folder in folders]
    remaining = [_folder_key(entry.get("folder_path") or "") for entry in _view(repo).values() if entry.get("kind") == "folder"]

    def forget(source: str) -> bool:
        key = _folder_key(source)
        return any(_under(key, folder) for folder in keys) and not any(_under(roll, key) for roll in remaining)

    sources = import_sources(repo)
    kept = [p for p in sources if not forget(p)]
    if kept != sources:
        repo.save_global_setting(IMPORT_SOURCES_KEY, kept)


def create_virtual_roll(repo: Any, name: str, member_paths: List[str]) -> str:
    store = _read(repo)
    roll_id = uuid.uuid4().hex
    store[roll_id] = {
        "kind": "virtual",
        "name": name,
        "member_paths": list(member_paths),
        "created_at": time.time(),
    }
    _write(repo, store)
    return roll_id


def add_members(repo: Any, roll_id: str, paths: List[str], parts: Sequence[str] = ()) -> List[str]:
    """Add *paths* to a roll, in one write. A virtual roll gains them in member_paths. A folder
    roll holds only its folder's files, so *paths* and *parts* (a composite's or triplet's other
    files) only leave its excluded_paths. Returns the *paths* that left excluded_paths."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return []
    if entry["kind"] == "folder":
        new = []
    else:
        known = set(entry["member_paths"])
        new = [p for p in dict.fromkeys(paths) if p not in known]
    added = {_folder_key(p) for p in (*paths, *parts)}
    excluded = entry.get("excluded_paths", [])
    kept = [p for p in excluded if _folder_key(p) not in added]
    if new:
        entry["member_paths"] = [*entry["member_paths"], *new]
    if kept != excluded:
        entry["excluded_paths"] = kept
    if new or kept != excluded:
        _write(repo, store)
    lifted = {_folder_key(p) for p in excluded} - {_folder_key(p) for p in kept}
    return [p for p in dict.fromkeys(paths) if _folder_key(p) in lifted]


def outside_folder(repo: Any, roll_id: str, paths: List[str]) -> List[str]:
    """The *paths* a folder roll cannot hold: those not directly in its folder. [] for a virtual roll."""
    entry = _view(repo).get(roll_id)
    if entry is None or entry.get("kind") != "folder":
        return []
    folder = _folder_key(entry.get("folder_path") or "")
    return [p for p in paths if _folder_key(os.path.dirname(p)) != folder]


def remove_members(repo: Any, roll_id: str, paths: List[str], hashes: List[str]) -> List[str]:
    """Take *paths* out of a roll, in one write, with every record the roll keeps for
    *hashes* (unforked): card locks, scene membership and forks. A file in a folder roll's
    own folder joins its excluded_paths, which every walk of that folder skips. Returns
    the hashes whose fork edit the caller must delete."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return []
    gone = {_folder_key(p) for p in paths}
    if "member_paths" in entry:
        entry["member_paths"] = [p for p in entry["member_paths"] if _folder_key(p) not in gone]
    if entry["kind"] == "folder":
        folder = _folder_key(entry["folder_path"])
        own = [p for p in dict.fromkeys(paths) if _folder_key(os.path.dirname(p)) == folder]
        excluded = entry.get("excluded_paths", [])
        known = {_folder_key(p) for p in excluded}
        entry["excluded_paths"] = [*excluded, *(p for p in own if _folder_key(p) not in known)]
    drop = set(hashes)
    if "frame_overrides" in entry:
        entry["frame_overrides"] = {h: cards for h, cards in entry["frame_overrides"].items() if h not in drop}
    if "frame_baselines" in entry:
        entry["frame_baselines"] = {h: cards for h, cards in entry["frame_baselines"].items() if h not in drop}
    if "scenes" in entry:
        scenes = dict(entry["scenes"])
        _pull_members(scenes, list(drop))
        entry["scenes"] = scenes
    forked = [h for h in entry.get("forked_hashes", []) if h in drop]
    if forked:
        entry["forked_hashes"] = [h for h in entry["forked_hashes"] if h not in drop]
    _write(repo, store)
    return forked


def excluded_paths(repo: Any, folders: Sequence[str]) -> frozenset:
    """The files a walk of *folders* skips: those removed from the roll of each, in
    `_folder_key` form. A folder that is no roll's adds nothing."""
    keys = {_folder_key(f) for f in folders}
    return frozenset(
        _folder_key(p)
        for entry in _view(repo).values()
        if entry.get("kind") == "folder" and _folder_key(entry.get("folder_path") or "") in keys
        for p in entry.get("excluded_paths", ())
    )


def is_excluded_key(path: str, excluded: Collection[str]) -> bool:
    return _folder_key(path) in excluded


def removed_paths(repo: Any, roll_id: str) -> List[str]:
    """The files Remove from Roll took out of a folder roll that are still on disk."""
    entry = _view(repo).get(roll_id)
    if entry is None or entry.get("kind") != "folder":
        return []
    return [p for p in entry.get("excluded_paths", ()) if os.path.isfile(p)]


def restore_removed(repo: Any, roll_id: str) -> List[str]:
    """Empty a folder roll's excluded_paths, in one write. Returns the files still on disk."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None or entry.get("kind") != "folder" or not entry.get("excluded_paths"):
        return []
    back = [p for p in entry["excluded_paths"] if os.path.isfile(p)]
    entry["excluded_paths"] = []
    _write(repo, store)
    return back


def roll_edit_hash(from_hash: str, roll_id: str) -> str:
    """The independent edit identity a fork of *from_hash* uses under *roll_id*.

    *from_hash* is whatever hash the asset currently resolves to -- the plain content
    hash for a whole frame, or an already-suffixed one (``#1``/``#2``) for a half-frame
    scan -- so each half forks to its own identity rather than collapsing together.
    """
    return f"{from_hash}{_FORK_SEP}{roll_id}"


def unforked_hash(file_hash: str) -> str:
    """*file_hash* with only a trailing ``#roll:<id>`` suffix removed, if present.

    Half-frame (``#1``/``#2``) and composite (``#stitch``/``#hdr``) hashes are left
    untouched -- those already carry their own independently-scoped edits and marks, and
    only a roll-fork is meant to share marks with whatever it was forked from.
    """
    idx = file_hash.find(_FORK_SEP)
    return file_hash[:idx] if idx != -1 else file_hash


def forked_edit_hashes(repo: Any, from_hash: str) -> List[str]:
    """Every roll's own edit hash for *from_hash*, where a roll forked it."""
    return [roll_edit_hash(from_hash, rid) for rid, entry in _view(repo).items() if from_hash in entry.get("forked_hashes", [])]


def is_forked(repo: Any, roll_id: str, from_hash: str) -> bool:
    """Whether *from_hash* has its own edit under *roll_id*, rather than the shared one.

    Keyed on the asset's exact pre-fork hash, not its path: a half-frame scan's two
    halves have different hashes, so forking one never silently drags the other along.
    """
    entry = _view(repo).get(roll_id)
    return bool(entry) and from_hash in entry.get("forked_hashes", [])


def fork_edit(repo: Any, roll_id: str, from_hash: str, source_path: str, config: "WorkspaceConfig") -> str:
    """Give *from_hash* its own edit under *roll_id*, seeded from *config* (the shared
    edit at fork time). Returns the forked hash. Idempotent: re-forking an
    already-forked hash only re-seeds it -- callers fork once and edit the result from
    then on, so this never runs twice for the same hash in practice."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return from_hash
    forked = roll_edit_hash(from_hash, roll_id)
    if from_hash not in entry.get("forked_hashes", []):
        entry["forked_hashes"] = [*entry.get("forked_hashes", []), from_hash]
        _write(repo, store)
    repo.save_file_settings(forked, config, file_path=source_path)
    return forked


def unfork_edit(repo: Any, roll_id: str, from_hash: str) -> None:
    """Undo `fork_edit`: drop *from_hash* from *roll_id*'s forked hashes and delete the
    forked edit, its history and its work prints. The shared edit under *from_hash*
    itself is untouched."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is not None and from_hash in entry.get("forked_hashes", []):
        entry["forked_hashes"] = [h for h in entry["forked_hashes"] if h != from_hash]
        _write(repo, store)
    repo.delete_file_settings(roll_edit_hash(from_hash, roll_id))


def home_roll_lookup(repo: Any) -> Callable[[str], Optional[str]]:
    """`home_roll` for many paths from one read of the store; a folder *path* answers the roll
    of that folder. A folder roll wins over a virtual one, the first in store order."""
    folders: Dict[str, str] = {}
    members: Dict[str, str] = {}
    for roll_id, entry in _view(repo).items():
        if entry.get("kind") == "folder":
            if entry.get("folder_path"):
                folders.setdefault(_folder_key(entry["folder_path"]), roll_id)
        else:
            for member in entry.get("member_paths", ()):
                members.setdefault(member, roll_id)

    def lookup(path: str) -> Optional[str]:
        if os.path.isdir(path):
            return folders.get(_folder_key(path))
        return folders.get(_folder_key(os.path.dirname(os.path.abspath(path)))) or members.get(path)

    return lookup


def home_roll(repo: Any, path: str) -> Optional[str]:
    """The roll *path* belongs to when none is active: a folder roll wins over a virtual
    one, being the file's physical home and the likeliest place its facts were set."""
    containing = rolls_containing_path(repo, path) if path else []
    for roll_id in containing:
        entry = roll_for_id(repo, roll_id)
        if entry and entry.get("kind") == "folder":
            return roll_id
    return containing[0] if containing else None


def frame_roll(repo: Any, active_roll_id: Optional[str], asset: dict) -> Optional[str]:
    """The roll a frame resolves through, and so the one its locks are written in: the
    active roll, else the file's home roll (a library search's mixed results)."""
    return active_roll_id or home_roll(repo, asset.get("path") or "")


def roll_leaf_name(entry: dict) -> str:
    """The name the Library shows for a roll: a folder roll's last path segment, a virtual roll's whole name."""
    name = str(entry.get("name") or "").strip()
    if entry.get("kind") == "folder":
        name = name.rsplit(ROLL_PATH_SEP, 1)[-1].strip()
    return name


def export_roll_name(repo: Any, active_roll_id: Optional[str], path: str) -> str:
    """The Library roll name an export of *path* takes, by `frame_roll`; "" for a file in no roll."""
    roll_id = frame_roll(repo, active_roll_id, {"path": path})
    entry = roll_for_id(repo, roll_id) if roll_id else None
    return roll_leaf_name(entry) if entry else ""


def rolls_containing_path(repo: Any, path: str) -> List[str]:
    """Every roll *path* belongs to: directly in a folder roll's folder (not a subfolder, which
    its walk never opens) and not removed from it, or listed in a virtual roll's member_paths.
    A cheap path comparison against the small rolls store, not a disk walk."""
    parent = os.path.normcase(os.path.dirname(os.path.abspath(path)))
    out = []
    for roll_id, entry in _view(repo).items():
        if entry.get("kind") == "folder":
            folder = entry.get("folder_path", "")
            in_folder = bool(folder) and os.path.normcase(os.path.abspath(folder)) == parent
            if in_folder and _folder_key(path) not in {_folder_key(p) for p in entry.get("excluded_paths", ())}:
                out.append(roll_id)
        elif path in entry.get("member_paths", []):
            out.append(roll_id)
    return out


def adopt_replacement(
    repo: Any,
    old_hash: str,
    new_hash: str,
    old_path: str,
    new_path: str,
    dropped_paths: List[str],
    keep_source: bool = False,
) -> List[str]:
    """Give *new_path* the membership, card locks, scene and forks of the file it replaces; *dropped_paths* leave every roll.

    The old hash keeps its records for a restore from the Trash; *keep_source* keeps the old path a member too.
    Returns the ids of the rolls whose fork of *old_hash* the caller must copy."""
    store = _read(repo)
    gone = set(dropped_paths)
    forked_in = []
    for roll_id, entry in store.items():
        if "member_paths" in entry:
            paths = [p for p in entry["member_paths"] if p not in gone]
            if old_path in paths:
                paths = [*paths, new_path] if keep_source else [new_path if p == old_path else p for p in paths]
            entry["member_paths"] = list(dict.fromkeys(paths))
        overrides = entry.get("frame_overrides", {})
        if old_hash in overrides and new_hash not in overrides:
            entry["frame_overrides"] = {**overrides, new_hash: list(overrides[old_hash])}
            baselines = entry.get("frame_baselines", {})
            if old_hash in baselines:
                entry["frame_baselines"] = {**baselines, new_hash: copy.deepcopy(baselines[old_hash])}
        for scene_id, scene in entry.get("scenes", {}).items():
            if old_hash in scene["member_hashes"] and new_hash not in scene["member_hashes"]:
                entry["scenes"][scene_id] = {**scene, "member_hashes": [*scene["member_hashes"], new_hash]}
        forked = entry.get("forked_hashes", [])
        if old_hash in forked:
            forked_in.append(roll_id)
            if new_hash not in forked:
                entry["forked_hashes"] = [*forked, new_hash]
    _write(repo, store)
    return forked_in


def rename_roll(repo: Any, roll_id: str, name: str) -> None:
    store = _read(repo)
    if roll_id in store:
        store[roll_id]["name"] = name
        _write(repo, store)


def rename_folder_roll_disk(repo: Any, roll_id: str, new_name: str) -> Optional[str]:
    """Rename a folder roll's actual folder on disk to *new_name*, in its current
    parent directory, and update the roll's own folder_path to match. Returns the
    new path, or None (and nothing is touched) when the roll is not a folder roll,
    its folder is missing, a sibling is already named that, or the OS rename fails
    (no permission, a mount that refuses it). *new_name* equal to the folder's
    current basename is a no-op success, not a collision.
    """
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None or entry.get("kind") != "folder":
        return None
    old_path = entry.get("folder_path", "")
    if not old_path or not os.path.isdir(old_path):
        return None
    parent = os.path.dirname(old_path.rstrip("/\\"))
    new_path = os.path.join(parent, new_name)
    if os.path.normcase(os.path.abspath(new_path)) == os.path.normcase(os.path.abspath(old_path)):
        return old_path
    if os.path.exists(new_path):
        return None
    try:
        os.rename(old_path, new_path)
    except OSError:
        return None
    entry["folder_path"] = new_path
    _write(repo, store)
    return new_path


def rehome_paths(repo: Any, move: Callable[[str], str]) -> None:
    """Pass every folder and member path of every roll through *move*."""
    store = _read(repo)
    owned = {_folder_key(e["folder_path"]): rid for rid, e in store.items() if e.get("kind") == "folder" and e.get("folder_path")}
    for roll_id, entry in store.items():
        if entry.get("folder_path"):
            moved = move(entry["folder_path"])
            # A folder roll never moves onto a folder that another folder roll holds; its removed frames stay with it.
            if owned.get(_folder_key(moved), roll_id) != roll_id:
                continue
            entry["folder_path"] = moved
        for key in ("member_paths", "excluded_paths"):
            if key in entry:
                entry[key] = [move(p) for p in entry[key]]
    _write(repo, store)
    # Import sources name rolls, so a source left on the old path would rename them wrongly.
    for key in (IMPORT_SOURCES_KEY, DISMISSED_FOLDERS_KEY):
        saved = repo.get_global_setting(key, default=None)
        if isinstance(saved, list):
            carried, seen = [], set()
            for path in saved:
                if isinstance(path, str):
                    path = move(path)
                    if _folder_key(path) in seen:
                        continue
                    seen.add(_folder_key(path))
                carried.append(path)
            if carried != saved:
                repo.save_global_setting(key, carried)


def delete_roll(repo: Any, roll_id: str) -> List[str]:
    """Forget a roll. A deleted folder roll is not recognized again by a Library refresh.
    Returns the edit hashes of its forks, which the caller deletes."""
    store = _read(repo)
    entry = store.pop(roll_id, None)
    if entry is None:
        return []
    _write(repo, store)
    path = entry.get("folder_path")
    if entry.get("kind") == "folder" and path:
        dismissed = _dismissed_folders(repo)
        if _folder_key(path) not in {_folder_key(p) for p in dismissed}:
            repo.save_global_setting(DISMISSED_FOLDERS_KEY, [*dismissed, path])
    return [roll_edit_hash(h, roll_id) for h in entry.get("forked_hashes", [])]


_ROLL_SETTINGS_KEYS = (
    "defaults",
    "frame_seed",
    "new_roll",
    "frame_overrides",
    "frame_baselines",
    "normalization",
    "scenes",
    "film_base",
    "fade_crossover_source",
)


def reset_roll_settings(repo: Any, roll_id: str) -> Dict[str, Any]:
    """Drop the roll's own values, card locks, baseline, film base and scenes. The name, the
    frames and the forks stay. Returns what it dropped, for restore_roll_settings."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return {}
    dropped = {key: entry.pop(key) for key in _ROLL_SETTINGS_KEYS if key in entry}
    if dropped:
        _write(repo, store)
    return dropped


def restore_roll_settings(repo: Any, roll_id: str, dropped: Dict[str, Any]) -> None:
    """Put back what reset_roll_settings dropped, over whatever the roll holds for those keys now."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return
    for key in _ROLL_SETTINGS_KEYS:
        entry.pop(key, None)
    entry.update(copy.deepcopy(dropped))
    _write(repo, store)


def all_rolls_sorted(repo: Any) -> List[tuple]:
    """(roll_id, entry) pairs for every roll the Library lists, folder and virtual alike,
    name-sorted: a roll a Discovery Filter hides is left out."""
    listed = (pair for pair in _view(repo).items() if not pair[1].get(FILTERED))
    return sorted(listed, key=lambda pair: pair[1].get("name", "").casefold())


def virtual_rolls(repo: Any) -> List[tuple]:
    """(roll_id, entry) pairs for every virtual roll, name-sorted."""
    return [pair for pair in all_rolls_sorted(repo) if pair[1].get("kind") == "virtual"]


# --- Roll-wide defaults ----------------------------------------------------------
#
# The fields each Roll-tab card edits, as (WorkspaceConfig section, field names) keyed
# by the card that owns them -- the same grouping a per-card lock button unlocks. A
# card names one section; the stored `defaults` dict stays flat, which WorkspaceConfig's
# own flat key namespace already makes unambiguous. White/Black Point and their trims
# stay off this list: they are exposure choices that legitimately vary shot to shot
# within a roll, unlike these, which describe the rig or the roll's own shared baseline.
ROLL_DEFAULT_FIELDS: Dict[str, tuple] = {
    # Which film type the roll is, and whether it is already a finished positive --
    # edited and locked away from the roll exactly like every other card here, even
    # though a roll being one film type, scanned one way, means the common case is
    # every frame following it.
    "film": ("process", ("process_mode", "positive_source", "slide_bw", "source_encoding")),
    "sensor": (
        "process",
        (
            "sensor_profile",
            "sensor_matrix",
            "sensor_unmix",
            "crosstalk_strength",
            "crosstalk_profile",
            "crosstalk_matrix",
            # Baked alongside the profile+matrix so the render can gate the unmix on it
            # without disk I/O -- travels with them, or another frame's roll-derived
            # crosstalk would be read back through its own, unrelated film process.
            "crosstalk_process",
            "hue_trim",
        ),
    ),
    # A roll's slides usually faded alike, so one Estimate or hand-tuned survival serves them
    # all; its own card, so a per-frame Estimate never locks the crosstalk. A camera RAW's white
    # stays per frame (`_without_decode_white`).
    "fade": ("process", FADE_CARD_FIELDS),
    # How the roll's camera RAWs decode: demosaic and highlight recovery. White Balance is each
    # scan's own, on its Setup (services/assets/scan_setup.py).
    "demosaic": ("process", ("demosaic_preview", "demosaic_export", "highlight_reconstruction")),
    "process": (
        "process",
        (
            "analysis_buffer",
            "luma_range_clip",
            "color_range_clip",
            "thin_correction",
            "thin_color",
        ),
    ),
    # Which baseline this frame's bounds come from -- the roll's shared meter or its own
    # analysis. locked_floors/locked_ceils themselves stay Roll Analysis's own job to
    # spread (a metering run, not an edit).
    "baseline": ("process", ("use_luma_average", "use_color_average", "use_cast_average")),
    "lens": ("geometry", ("distortion_k1", "lens_distortion_from_metadata", "lens_ca_from_metadata")),
    # A camera frame that names no profile_id takes the last chosen one, upstream of roll defaults.
    "flatfield": ("flatfield", ("apply", "profile_id")),
    # Metadata describes the roll almost by definition: one camera, one stock, one
    # development, one scanning rig. capture_frame is unique to one frame, and
    # protect_original_metadata and description_fields are export decisions, so all three
    # stay off the list.
    "metadata_gear": ("metadata", GEAR_FIELDS),
    "metadata_capture": (
        "metadata",
        ("capture_date", "gps_latitude", "gps_longitude", "location_city", "location_state", "location_country", "capture_timezone"),
    ),
    "metadata_process": ("metadata", PROCESS_FIELDS),
    "metadata_scanning": ("metadata", SCANNING_FIELDS + ("capture_roll",)),
    "metadata_exposure": ("metadata", ("exposure_override",)),
}


def card_fields(card_key: str) -> tuple:
    """The field names *card_key* owns, without its section."""
    return ROLL_DEFAULT_FIELDS[card_key][1]


def config_value(value: Any) -> Any:
    """*value* read back from this store with its tuples restored. The store is JSON, so
    a tuple comes back as a list at every depth."""
    if isinstance(value, (list, tuple)):
        return tuple(config_value(v) for v in value)
    return value


def same_value(a: Any, b: Any) -> bool:
    """Whether a config value equals one read back from this store."""
    return config_value(a) == config_value(b)


# The fade white of a camera RAW: a reading of one frame's decode, which moves with its exposure.
DECODE_WHITE_FIELDS = ("fade_white_r", "fade_white_g", "fade_white_b", "fade_white_space")


def _without_decode_white(fields: Dict[str, Any]) -> Dict[str, Any]:
    """*fields* without a camera RAW's fade white (a set `fade_white_space`), which no other frame can use."""
    if not fields.get("fade_white_space"):
        return fields
    return {k: v for k, v in fields.items() if k not in DECODE_WHITE_FIELDS}


def frame_roll_defaults(defaults: Dict[str, Any], process: Any) -> Dict[str, Any]:
    """*defaults* as they apply to a frame with *process*: a camera RAW frame that has measured
    its own white keeps it over a roll's scanner white."""
    if not getattr(process, "fade_white_space", ""):
        return defaults
    return {k: v for k, v in defaults.items() if k not in DECODE_WHITE_FIELDS}


def roll_defaults(repo: Any, roll_id: str) -> Dict[str, Any]:
    """The roll's own value for each field it has set at least once. A field absent
    here has no roll default yet -- the frame's own saved value is what is used,
    exactly as before roll defaults existed."""
    entry = roll_for_id(repo, roll_id)
    defaults = _without_decode_white(dict(entry["defaults"])) if entry and entry.get("defaults") else {}
    # A roll Red stored before the Red trim existed has no trim, so a frame's own trim would sit on it.
    if "fade_ratio_r" in defaults:
        defaults.setdefault("fade_red_trim", 1.0)
    return defaults


def set_roll_defaults(repo: Any, roll_id: str, **fields: Any) -> None:
    """Set one or more roll-default field values (ROLL_DEFAULT_FIELDS' names, or
    process_mode). Every member frame that has not locked the owning card away from
    the roll picks this up as soon as it is next loaded or rendered. No-op for an
    unknown roll id."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return
    defaults = dict(entry.get("defaults", {}))
    defaults.update(_without_decode_white(fields))
    entry["defaults"] = defaults
    _write(repo, store)


def mark_film_read(repo: Any, roll_id: str, mode: str = "") -> None:
    """A frame of this roll surely showed its film: no later reading sets the roll's Film Mode. A frame with no edit,
    or a reset one, starts from *mode* when the roll has no Film Mode of its own. No-op for an unknown id."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None or entry.get("film_read") == str(mode):
        return
    entry["film_read"] = str(mode)
    _write(repo, store)


def film_read(repo: Any, roll_id: str) -> Optional[str]:
    """The *mode* mark_film_read stored, None for a roll whose film was not read."""
    return (roll_for_id(repo, roll_id) or {}).get("film_read")


def set_roll_crossover_source(repo: Any, roll_id: str, name: str, table: Any) -> None:
    """Records the frame *name* whose crossover *table* Share Crossover gave the roll. No-op for an unknown id."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return
    entry["fade_crossover_source"] = {"name": name, "table": list(table)}
    _write(repo, store)


def roll_crossover_source(repo: Any, roll_id: str, table: Any) -> str:
    """The frame Share Crossover took *table* from, "" when the roll's table came from elsewhere since."""
    source = (roll_for_id(repo, roll_id) or {}).get("fade_crossover_source")
    if not isinstance(source, dict) or table is None or not same_value(tuple(source.get("table") or ()), tuple(table)):
        return ""
    return str(source.get("name", ""))


# A snapshot value for a field the roll had no default for.
_ABSENT = object()


def restore_roll_fields(repo: Any, roll_id: str, snapshot: Dict[str, Any]) -> None:
    """Put back the named roll-default fields from a roll_defaults() reading: a field the
    reading lacked is dropped, every other field is left as it is now."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return
    defaults = dict(entry.get("defaults", {}))
    for name, value in snapshot.items():
        if value is _ABSENT:
            defaults.pop(name, None)
        else:
            defaults[name] = value
    entry["defaults"] = defaults
    _write(repo, store)


def copy_roll_settings(repo: Any, from_id: str, to_id: str, file_hashes: Collection[str]) -> None:
    """Give roll *to_id* the roll-level settings of *from_id* (its defaults, frame seed and film read) and the
    card locks of *file_hashes* (unforked), in one write. A lock keeps a frame's own value against
    the copied defaults. Scenes, forks and the baseline stay behind. No-op for an unknown id."""
    store = _read(repo)
    source, target = store.get(from_id), store.get(to_id)
    if source is None or target is None:
        return
    for key in ("defaults", "frame_seed", "new_roll"):
        if source.get(key):
            target[key] = copy.deepcopy(source[key])
    if "film_read" in source:
        target["film_read"] = source["film_read"]
    locks = {h: list(cards) for h, cards in source.get("frame_overrides", {}).items() if h in file_hashes and cards}
    if locks:
        target["frame_overrides"] = locks
        baselines = {h: copy.deepcopy(b) for h, b in source.get("frame_baselines", {}).items() if h in locks}
        if baselines:
            target["frame_baselines"] = baselines
    _write(repo, store)


def frame_seed(repo: Any, roll_id: str) -> Dict[str, Any]:
    """The roll's values for fields no card of its holds, which a frame with no saved edit starts from."""
    entry = roll_for_id(repo, roll_id)
    return dict(entry.get("frame_seed", {})) if entry else {}


def add_frame_seed(repo: Any, roll_id: str, **fields: Any) -> None:
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return
    entry["frame_seed"] = {**entry.get("frame_seed", {}), **fields}
    _write(repo, store)


def start_roll(repo: Any, roll_id: str, plan: Dict[str, Any], defaults: Dict[str, Any], seed: Dict[str, Any]) -> None:
    """Record the New Roll *plan* a roll starts from, with the card *defaults* and the frame *seed* it gives."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return
    entry["new_roll"] = plan
    entry["defaults"] = {**entry.get("defaults", {}), **defaults}
    entry["frame_seed"] = seed
    _write(repo, store)


def roll_start(repo: Any, roll_id: str) -> Optional[Dict[str, Any]]:
    """The New Roll plan *roll_id* started from, None for a roll made another way."""
    return (roll_for_id(repo, roll_id) or {}).get("new_roll")


def roll_fields_snapshot(repo: Any, roll_id: str, names) -> Dict[str, Any]:
    """The roll's current value for each named field, or a marker where it has none."""
    defaults = roll_defaults(repo, roll_id)
    return {name: defaults.get(name, _ABSENT) for name in names}


def frame_override_cards(repo: Any, roll_id: str, file_hash: str) -> set:
    """Which of ROLL_DEFAULT_FIELDS' card keys this frame has locked to its own value,
    away from the roll's defaults, within this roll."""
    entry = roll_for_id(repo, roll_id)
    if not entry:
        return set()
    return set(entry.get("frame_overrides", {}).get(file_hash, ()))


def clear_frame_overrides(repo: Any, roll_id: str, file_hash: str) -> None:
    """Unlock every card for one frame within one roll, so it follows the roll's
    defaults again. No-op for an unknown roll id or a frame with nothing locked."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None or file_hash not in entry.get("frame_overrides", {}):
        return
    entry["frame_overrides"] = {h: cards for h, cards in entry["frame_overrides"].items() if h != file_hash}
    entry["frame_baselines"] = {h: b for h, b in entry.get("frame_baselines", {}).items() if h != file_hash}
    _write(repo, store)


def set_frame_override(
    repo: Any, roll_id: str, file_hash: str, card_key: str, locked: bool, baseline: Optional[Dict[str, Any]] = None
) -> None:
    """Lock (locked=True) or unlock (False) one card for one frame within one roll.
    Locking freezes that card at the frame's current (usually roll-default) value;
    unlocking reverts it to whatever the roll currently says. A new lock keeps *baseline*,
    a lock that already holds keeps its own, and an unlock drops it. No-op for an unknown roll id."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return
    overrides = dict(entry.get("frame_overrides", {}))
    cards = set(overrides.get(file_hash, ()))
    relock = locked and card_key in cards
    if locked:
        cards.add(card_key)
    else:
        cards.discard(card_key)
    if cards:
        overrides[file_hash] = sorted(cards)
    else:
        overrides.pop(file_hash, None)
    entry["frame_overrides"] = overrides
    baselines = dict(entry.get("frame_baselines", {}))
    frame = {c: v for c, v in baselines.get(file_hash, {}).items() if c != card_key or relock}
    if locked and baseline and not relock:
        frame[card_key] = dict(baseline)
    if frame:
        baselines[file_hash] = frame
    else:
        baselines.pop(file_hash, None)
    entry["frame_baselines"] = baselines
    _write(repo, store)


def card_locks_snapshot(repo: Any, roll_id: str, hashes) -> Dict[str, Any]:
    """For each of *hashes* (unforked) and each card, the baseline its lock holds, or None where the card follows the roll."""
    entry = roll_for_id(repo, roll_id) or {}
    overrides, baselines = entry.get("frame_overrides", {}), entry.get("frame_baselines", {})
    return {
        h: {c: dict(baselines.get(h, {}).get(c, {})) if c in overrides.get(h, ()) else None for c in ROLL_DEFAULT_FIELDS} for h in hashes
    }


def restore_card_locks(repo: Any, roll_id: str, card_keys, snapshot: Dict[str, Any]) -> None:
    """Puts back the locks and baselines a card_locks_snapshot holds for *card_keys*. No-op for an unknown roll id."""
    keys = set(card_keys)
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return
    overrides = dict(entry.get("frame_overrides", {}))
    baselines = dict(entry.get("frame_baselines", {}))
    for file_hash, saved in snapshot.items():
        cards = set(overrides.get(file_hash, ()))
        frame = dict(baselines.get(file_hash, {}))
        for card_key, baseline in saved.items():
            if card_key not in keys:
                continue
            frame.pop(card_key, None)
            if baseline is None:
                cards.discard(card_key)
            else:
                cards.add(card_key)
                if baseline:
                    frame[card_key] = dict(baseline)
        for table, value in ((overrides, sorted(cards)), (baselines, frame)):
            if value:
                table[file_hash] = value
            else:
                table.pop(file_hash, None)
    entry["frame_overrides"] = overrides
    entry["frame_baselines"] = baselines
    _write(repo, store)


def settle_card_lock(
    repo: Any,
    roll_id: str,
    file_hash: str,
    card_key: str,
    values: Dict[str, Any],
    before: Optional[Dict[str, Any]] = None,
    *,
    process: Any = None,
) -> None:
    """Locks *card_key* on the frame (unforked hash) where *values* differ from the roll, and unlocks it where
    they match again. A field the roll has no value for matches the frame's value from before the lock:
    *before* for a new lock, the stored baseline for a held one. With neither it cannot match, or a card's
    first edit would hide from Apply. A camera RAW frame's own white (*process*) never locks a card."""
    defaults = frame_roll_defaults(roll_defaults(repo, roll_id), process)
    if getattr(process, "fade_white_space", ""):
        values = {k: v for k, v in values.items() if k not in DECODE_WHITE_FIELDS}
    locked = card_key in frame_override_cards(repo, roll_id, file_hash)
    if locked:
        baseline = frame_baseline(repo, roll_id, file_hash, card_key)
    else:
        baseline = {name: value for name, value in (before or {}).items() if name not in defaults}
    reference = {**baseline, **defaults}
    diverged = not all(name in reference and same_value(value, reference[name]) for name, value in values.items())
    if diverged != locked:
        set_frame_override(repo, roll_id, file_hash, card_key, diverged, baseline=baseline)


def frame_baseline(repo: Any, roll_id: str, file_hash: str, card_key: str) -> Dict[str, Any]:
    """The values a locked card held before its lock, for the fields the roll had no value for.
    Editing the frame back to them and to the roll's own values unlocks the card."""
    entry = roll_for_id(repo, roll_id)
    if not entry:
        return {}
    return {n: config_value(v) for n, v in entry.get("frame_baselines", {}).get(file_hash, {}).get(card_key, {}).items()}


def resolve_roll_config(repo: Any, roll_id: Optional[str], file_hash: str, config: "WorkspaceConfig") -> "WorkspaceConfig":
    """Overlay this roll's defaults onto *config* for every card the frame has not
    locked to its own value. No roll, no defaults set yet, or every relevant card
    locked leaves *config* unchanged."""
    if roll_id is None:
        return config
    defaults = frame_roll_defaults(roll_defaults(repo, roll_id), config.process)
    if not defaults:
        return config
    locked_cards = frame_override_cards(repo, roll_id, file_hash)
    by_section: Dict[str, Dict[str, Any]] = {}
    for card_key, (section, field_names) in ROLL_DEFAULT_FIELDS.items():
        if card_key in locked_cards:
            continue
        for name in field_names:
            if name in defaults:
                by_section.setdefault(section, {})[name] = defaults[name]
    config = with_film_fields(config, by_section.get("process", {}))
    for section, updates in by_section.items():
        config = replace(config, **{section: replace(getattr(config, section), **updates)})
    return config


def drop_section_pushes(repo: Any) -> None:
    """Removes the ``section_pushes`` record, which nothing reads, from every roll."""
    store = _read(repo)
    if any(entry.pop("section_pushes", None) is not None for entry in list(store.values())):
        _write(repo, store)


def roll_normalization(repo: Any, roll_id: str) -> Optional[Dict[str, Any]]:
    """The roll's saved Roll Analysis baseline (floors, ceils, cast, the pooled neutral
    ``axis`` or None, the hashes of the frames that keep their own bounds, ``outliers``, and of
    the frames measured, ``frames``, None before frames were recorded), or None if it
    has never been analyzed. Unlike roll_defaults, this is written only by Batch
    Analysis itself -- a metering run over the roll's files, not a per-frame edit --
    so a frame's own Use Luma/Color Average axes borrow it directly rather than
    through the lock/override machinery above."""
    entry = roll_for_id(repo, roll_id)
    saved = entry.get("normalization") if entry else None
    if not saved:
        return None
    return {
        "floors": tuple(saved["floors"]),
        "ceils": tuple(saved["ceils"]),
        "cast": tuple(saved["cast"]),
        "axis": _saved_axis(saved),
        "outliers": tuple(saved.get("outliers", ())),
        "frames": tuple(saved["frames"]) if "frames" in saved else None,
        "inputs": dict(saved["inputs"]) if "inputs" in saved else None,
    }


def thin_base_measured(repo: Any, roll_id: str) -> bool:
    """Whether the roll's saved baseline comes from an analysis that also read the film base."""
    return "thin" in ((roll_for_id(repo, roll_id) or {}).get("normalization") or {})


def thin_reference(repo: Any, roll_id: Optional[str], own: Optional[tuple] = None, own_first: bool = False) -> Optional[tuple]:
    """The roll's clear film base and channel range ratio for Thin Negatives, six raw log10 and ratio
    numbers and a 1.0 after a picked base: the one picked with the Film Base tool, else the measured one. None before
    either. *own* is the frame's picked base, which wins over the measured one, and with *own_first* over the roll's pick."""
    entry = roll_for_id(repo, roll_id) if roll_id else None
    measured = ((entry or {}).get("normalization") or {}).get("thin")
    rolls_pick = roll_film_base(repo, roll_id)
    picked = own or rolls_pick if own_first else rolls_pick or own
    if measured is None:
        return (*picked, 1.0, 1.0, 1.0, 1.0) if picked and rolls_pick else None
    ratio = tuple(float(v) for v in measured[3:6])
    return (*picked, *ratio, 1.0) if picked else (*(float(v) for v in measured[:3]), *ratio)


def _saved_axis(saved: dict) -> Optional[tuple]:
    axis = saved.get("axis")
    return neutral_axis_tuple(axis) if axis is not None else None


def set_roll_normalization(
    repo: Any,
    roll_id: str,
    floors: tuple,
    ceils: tuple,
    cast: tuple = (0.0, 0.0, 0.0),
    outliers: tuple = (),
    axis: Optional[tuple] = None,
    bounds_version: int = BOUNDS_VERSION,
    frames: Optional[tuple] = None,
    inputs: Optional[Dict[str, str]] = None,
    thin: Any = _ABSENT,
) -> None:
    """Records a Roll Analysis result as the roll's own baseline, overwriting whatever was
    there. *inputs* is each measured frame's meter_inputs_key. *thin* is thin.pool_reference's; a caller
    that did not measure it keeps the roll's. No-op for an unknown roll id."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return
    kept = (entry.get("normalization") or {}).get("thin", _ABSENT)
    entry["normalization"] = {
        "floors": list(floors),
        "ceils": list(ceils),
        "cast": list(cast),
        "outliers": list(outliers),
        "axis": axis,
        "bounds_version": bounds_version,
    }
    if frames is not None:
        entry["normalization"]["frames"] = list(frames)
    if inputs is not None:
        entry["normalization"]["inputs"] = dict(inputs)
    thin = kept if thin is _ABSENT else thin
    if thin is not _ABSENT:
        entry["normalization"]["thin"] = list(thin) if thin is not None else None
    _write(repo, store)


def baseline_stale(saved: Optional[dict]) -> bool:
    """Whether a saved roll or scene baseline was measured under an older BOUNDS_VERSION."""
    return bool(saved) and int(saved.get("bounds_version", 0)) < BOUNDS_VERSION


def frame_baseline_stale(repo: Any, process: Any) -> bool:
    """Whether the roll or scene baseline a frame rides is stale. False for one taken
    from a frame or saved before sources were recorded: neither can tell."""
    kind, _, ref = process.baseline_source.partition(":")
    if kind == "roll":
        entry = roll_for_id(repo, ref)
        return baseline_stale(entry.get("normalization") if entry else None)
    if kind == "scene":
        for entry in _view(repo).values():
            scene = entry.get("scenes", {}).get(ref)
            if scene:
                return baseline_stale(scene.get("normalization"))
    return False


def frame_is_outlier(repo: Any, process: Any, file_hash: str) -> bool:
    """Whether the roll or scene baseline a frame rides measured it as far from the pooled color."""
    kind, _, ref = process.baseline_source.partition(":")
    saved: Optional[dict] = None
    if kind == "roll":
        entry = roll_for_id(repo, ref)
        saved = entry.get("normalization") if entry else None
    elif kind == "scene":
        for entry in _view(repo).values():
            scene = entry.get("scenes", {}).get(ref)
            if scene:
                saved = scene.get("normalization")
                break
    return bool(saved) and bool({file_hash, unforked_hash(file_hash)} & set(saved.get("outliers", ())))


def roll_film_base(repo: Any, roll_id: Optional[str]) -> Optional[tuple]:
    """The clear film base the user set on the roll with the Film Base tool, as per-channel
    raw log10 transmittance (every render unmixes it like the rebate reader's), or None."""
    entry = roll_for_id(repo, roll_id) if roll_id else None
    saved = entry.get("film_base") if entry else None
    return tuple(float(v) for v in saved) if saved else None


def set_roll_film_base(repo: Any, roll_id: str, base_log: Optional[tuple]) -> bool:
    """Records the roll's clear film base in raw log space; None clears it. False for an
    unknown roll id."""
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return False
    entry["film_base"] = None if base_log is None else [float(v) for v in base_log]
    _write(repo, store)
    return True


def roll_scenes(repo: Any, roll_id: Optional[str]) -> List[tuple]:
    """The roll's scenes as ``(scene_id, entry)`` pairs, in creation order: a scene's
    ordinal is its 1-based position here."""
    entry = roll_for_id(repo, roll_id) if roll_id else None
    return list((entry or {}).get("scenes", {}).items())


def _pull_members(scenes: Dict[str, dict], hashes: List[str]) -> None:
    """Removes *hashes* from every scene and drops a scene left empty: a frame is in at
    most one scene of a roll."""
    drop = set(hashes)
    for scene_id in list(scenes):
        members = [h for h in scenes[scene_id]["member_hashes"] if h not in drop]
        if members:
            scenes[scene_id] = {**scenes[scene_id], "member_hashes": members}
        else:
            del scenes[scene_id]


def _edit_scenes(repo: Any, roll_id: str, edit) -> Any:
    store = _read(repo)
    entry = store.get(roll_id)
    if entry is None:
        return None
    scenes = dict(entry.get("scenes", {}))
    result = edit(scenes)
    entry["scenes"] = scenes
    _write(repo, store)
    return result


def create_scene(repo: Any, roll_id: str, name: str, member_hashes: List[str]) -> Optional[str]:
    """Groups *member_hashes* (unforked content hashes) as a new scene, taking them out of
    any scene they were in. None for an unknown roll."""

    def edit(scenes: Dict[str, dict]) -> str:
        _pull_members(scenes, member_hashes)
        scene_id = uuid.uuid4().hex
        scenes[scene_id] = {"name": name, "member_hashes": list(dict.fromkeys(member_hashes)), "normalization": None}
        return scene_id

    return _edit_scenes(repo, roll_id, edit)


def add_to_scene(repo: Any, roll_id: str, scene_id: str, member_hashes: List[str]) -> None:
    def edit(scenes: Dict[str, dict]) -> None:
        if scene_id not in scenes:
            return
        target = scenes[scene_id]
        others = {sid: entry for sid, entry in scenes.items() if sid != scene_id}
        _pull_members(others, member_hashes)
        merged = {**target, "member_hashes": list(dict.fromkeys([*target["member_hashes"], *member_hashes]))}
        rebuilt = {sid: merged if sid == scene_id else others[sid] for sid in scenes if sid == scene_id or sid in others}
        scenes.clear()
        scenes.update(rebuilt)

    _edit_scenes(repo, roll_id, edit)


def remove_from_scenes(repo: Any, roll_id: str, member_hashes: List[str]) -> None:
    _edit_scenes(repo, roll_id, lambda scenes: _pull_members(scenes, member_hashes))


def rename_scene(repo: Any, roll_id: str, scene_id: str, name: str) -> None:
    def edit(scenes: Dict[str, dict]) -> None:
        if scene_id in scenes:
            scenes[scene_id] = {**scenes[scene_id], "name": name}

    _edit_scenes(repo, roll_id, edit)


def delete_scene(repo: Any, roll_id: str, scene_id: str) -> None:
    _edit_scenes(repo, roll_id, lambda scenes: scenes.pop(scene_id, None))


def scene_normalization(repo: Any, roll_id: str, scene_id: str) -> Optional[Dict[str, Any]]:
    """The scene's saved Scene Analysis baseline (floors, ceils, axis, outliers, and the ``frames``
    measured, None before frames were recorded), or None before one."""
    saved = dict(roll_scenes(repo, roll_id)).get(scene_id, {}).get("normalization")
    if not saved:
        return None
    return {
        "floors": tuple(saved["floors"]),
        "ceils": tuple(saved["ceils"]),
        "axis": _saved_axis(saved),
        "outliers": tuple(saved.get("outliers", ())),
        "frames": tuple(saved["frames"]) if "frames" in saved else None,
        "inputs": dict(saved["inputs"]) if "inputs" in saved else None,
    }


def set_scene_normalization(
    repo: Any,
    roll_id: str,
    scene_id: str,
    floors: tuple,
    ceils: tuple,
    outliers: tuple = (),
    axis: Optional[tuple] = None,
    frames: Optional[tuple] = None,
    inputs: Optional[Dict[str, str]] = None,
) -> None:
    def edit(scenes: Dict[str, dict]) -> None:
        if scene_id in scenes:
            saved = {
                "floors": list(floors),
                "ceils": list(ceils),
                "outliers": list(outliers),
                "axis": axis,
                "bounds_version": BOUNDS_VERSION,
            }
            if frames is not None:
                saved["frames"] = list(frames)
            if inputs is not None:
                saved["inputs"] = dict(inputs)
            scenes[scene_id] = {**scenes[scene_id], "normalization": saved}

    _edit_scenes(repo, roll_id, edit)


def scene_by_hash(repo: Any, roll_id: Optional[str]) -> Dict[str, tuple]:
    """``{unforked_hash: (ordinal, scene_id, name)}`` for every scene member of the roll."""
    return {h: (i, sid, entry["name"]) for i, (sid, entry) in enumerate(roll_scenes(repo, roll_id), 1) for h in entry["member_hashes"]}


def next_scene_name(repo: Any, roll_id: Optional[str]) -> str:
    return next_scene_names(repo, roll_id, 1)[0]


def next_scene_names(repo: Any, roll_id: Optional[str], count: int) -> List[str]:
    """*count* free "Scene N" names, numbered on from the roll's scenes."""
    taken = {entry["name"] for _sid, entry in roll_scenes(repo, roll_id)}
    n = len(taken)
    names: List[str] = []
    while len(names) < count:
        n += 1
        if f"Scene {n}" not in taken:
            names.append(f"Scene {n}")
    return names


def resolve_roll_baseline(repo: Any, roll_id: str, file_hash: str, config: "WorkspaceConfig") -> "WorkspaceConfig":
    """A frame riding Use Luma/Color Average without a baseline of its own takes its
    scene's, else the roll's, neutral axis included: a frame loaded after the analysis ran
    still follows it. A frame that already carries one, or has Lock Bounds on, keeps it."""
    process = config.process
    if process.lock_bounds or process.is_locked_initialized or not (process.use_luma_average or process.use_color_average):
        return config
    found = frame_saved_baseline(repo, roll_id, file_hash)
    if found is None:
        return config
    saved, source = found
    return replace(
        config,
        process=replace(
            process,
            locked_floors=saved["floors"],
            locked_ceils=saved["ceils"],
            locked_neutral_axis=saved["axis"],
            baseline_source=source,
        ),
    )


def average_scope(process: Any) -> Optional[str]:
    """``"roll"`` for a frame that chose the roll's average over its scene's, else None."""
    return "roll" if process.baseline_source.startswith("roll:") else None


def frame_saved_baseline(repo: Any, roll_id: Optional[str], file_hash: str, scope: Optional[str] = None) -> Optional[Tuple[dict, str]]:
    """The baseline a frame's Use Average reads, its scene's else its roll's (always the roll's
    with *scope* ``"roll"``), with its ``baseline_source``; None before that baseline is measured."""
    if roll_id is None:
        return None
    scene = None if scope == "roll" else scene_by_hash(repo, roll_id).get(unforked_hash(file_hash))
    saved = scene_normalization(repo, roll_id, scene[1]) if scene else roll_normalization(repo, roll_id)
    if not saved:
        return None
    return saved, f"scene:{scene[1]}" if scene else f"roll:{roll_id}"


def baseline_label(repo: Any, process: Any) -> str:
    """What a frame's locked baseline was taken from, for display: “Roll …”, “Scene …” or
    “Frame …”. A baseline saved before sources were recorded names its roll_name, if any."""
    if not process.baseline_source:
        return f"Roll “{process.roll_name}”" if process.roll_name else "a saved baseline"
    return source_label(repo, process.baseline_source)


def source_label(repo: Any, source: str) -> str:
    """A ``baseline_source`` for display: “Roll …”, “Scene …” or “Frame …”."""
    kind, _, ref = source.partition(":")
    if kind == "roll":
        entry = roll_for_id(repo, ref)
        return f"Roll “{entry['name']}”" if entry else "a deleted roll"
    if kind == "scene":
        for entry in _view(repo).values():
            scene = entry.get("scenes", {}).get(ref)
            if scene:
                return f"Scene “{scene['name']}”"
        return "a deleted scene"
    if kind == "frame":
        return f"Frame “{ref}”"
    return "a saved baseline"
