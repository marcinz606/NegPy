"""The New Roll plan: the choices a roll starts with, saved at Start Roll and given to the roll the
next scan creates. Film and metadata become the roll's defaults; orientation, crop and look become its
frame seed, which every frame with no saved edit starts from."""

import os
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Any, Callable, Dict, Iterable, Optional

from negpy.desktop.settings_catalog import LOOK_ROWS, apply_selected_fields, preset_config, selected_flat_dict
from negpy.domain.models import WorkspaceConfig
from negpy.features.geometry.models import AspectRatio, GeometryConfig
from negpy.features.metadata.models import GEAR_FIELDS, PROCESS_FIELDS, SCANNING_FIELDS, MetadataConfig
from negpy.features.process.models import ProcessMode, SourceEncoding, with_film_fields
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG
from negpy.services.assets import rolls
from negpy.services.assets import scan_setup as scan_setups
from negpy.services.assets.presets import Presets, RollPresets, preset_fields

SETTINGS_KEY = "new_roll_settings"
PLAN_KEY = "new_roll_plan"
HALF_FRAME_MODE_BY_ROLL_KEY = "half_frame_mode_by_roll"

COLOR, BW, SLIDE = "color", "bw", "slide"
FILM_MODES = {COLOR: ProcessMode.C41, BW: ProcessMode.BW, SLIDE: ProcessMode.E6}

LOOK_LAST, LOOK_DEFAULTS, LOOK_PRESET = "last", "defaults", "preset"

# The place and date of one roll; a plan holds them, the remembered choices do not.
ONCE_FIELDS = rolls.card_fields("metadata_capture")
# The Scanning card's roll name is not among them: each scan records its own.
METADATA_FIELDS = (*GEAR_FIELDS, *PROCESS_FIELDS, *SCANNING_FIELDS)

_SENSOR_ROW_ID = "process.sensor_profile"


@dataclass(frozen=True)
class NewRollSettings:
    """The remembered choices, which a roll preset also holds."""

    film: str = COLOR
    source: str = scan_setups.CAMERA
    light: str = scan_setups.WHITE
    half_frame: bool = False
    rotation: int = 0  # quarter turns counter-clockwise, as GeometryConfig.rotation
    flip_horizontal: bool = False
    flip_vertical: bool = False
    auto_orient: bool = True  # this roll's own Auto Orient New Photos
    auto_crop: bool = False
    square_first: bool = False
    crop_ratio: str = AspectRatio.FREE.value
    look: str = LOOK_LAST
    edit_preset: str = ""
    roll_preset: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> "NewRollSettings":
        """*data* read back from the store or a preset file; an unknown key or value takes the default."""
        if not isinstance(data, dict):
            return cls()
        known = {f.name for f in fields(cls)}
        out = cls(**{k: v for k, v in data.items() if k in known})
        meta = out.metadata if isinstance(out.metadata, dict) else {}
        return replace(
            out,
            film=out.film if out.film in FILM_MODES else COLOR,
            source=out.source if out.source in (scan_setups.CAMERA, scan_setups.SCANNER) else scan_setups.CAMERA,
            light=out.light if out.light in (scan_setups.WHITE, scan_setups.NARROWBAND) else scan_setups.WHITE,
            rotation=out.rotation % 4 if isinstance(out.rotation, int) else 0,
            crop_ratio=GeometryConfig(autocrop_ratio=out.crop_ratio).autocrop_ratio.value,
            look=out.look if out.look in (LOOK_LAST, LOOK_DEFAULTS, LOOK_PRESET) else LOOK_LAST,
            metadata={k: v for k, v in meta.items() if k in METADATA_FIELDS},
        )


@dataclass(frozen=True)
class NewRollPlan:
    settings: NewRollSettings
    once: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Any) -> Optional["NewRollPlan"]:
        if not isinstance(data, dict) or "settings" not in data:
            return None
        once = data.get("once")
        once = {k: v for k, v in once.items() if k in ONCE_FIELDS} if isinstance(once, dict) else {}
        return cls(NewRollSettings.from_dict(data["settings"]), once)


def first_settings(config: WorkspaceConfig) -> NewRollSettings:
    """The first window's choices, read from *config*, the settings that carry to the next frame."""
    film = next(film for film, mode in FILM_MODES.items() if mode == config.process.process_mode)
    geometry = config.geometry
    return NewRollSettings(
        film=film,
        flip_horizontal=geometry.flip_horizontal,
        flip_vertical=geometry.flip_vertical,
        auto_crop=geometry.crop_from_auto,
        square_first=geometry.autocrop_square,
        crop_ratio=str(geometry.autocrop_ratio.value),
    )


def load_settings(repo: Any, carried: Callable[[], WorkspaceConfig]) -> NewRollSettings:
    """The remembered choices. The scanner and the light are the Scan tab's own; an edit preset that
    no longer exists stays named, for the window to report."""
    saved = repo.get_global_setting(SETTINGS_KEY, default=None)
    if isinstance(saved, dict):
        settings = NewRollSettings.from_dict(saved)
    else:
        settings = replace(first_settings(carried()), auto_orient=bool(repo.get_global_setting("auto_orient_new", default=True)))
    if settings.roll_preset and not RollPresets.exists(settings.roll_preset):
        settings = replace(settings, roll_preset="")
    return replace(settings, source=scan_setups.next_capture(repo), light=scan_setups.default_light(repo))


def load_plan(repo: Any) -> Optional[NewRollPlan]:
    return NewRollPlan.from_dict(repo.get_global_setting(PLAN_KEY, default=None))


def save_settings(repo: Any, settings: NewRollSettings) -> None:
    repo.save_global_setting(SETTINGS_KEY, asdict(settings))


def save_plan(repo: Any, plan: NewRollPlan) -> None:
    save_settings(repo, plan.settings)
    repo.save_global_setting(PLAN_KEY, asdict(plan))


def drop_plan(repo: Any) -> None:
    repo.save_global_setting(PLAN_KEY, None)


def started_plan(repo: Any, roll_id: Optional[str]) -> Optional[NewRollPlan]:
    """The plan *roll_id* started from, None for a roll made another way."""
    return None if roll_id is None else NewRollPlan.from_dict(rolls.roll_start(repo, roll_id))


def current_plan(repo: Any, roll_id: str) -> Optional[NewRollPlan]:
    """The plan *roll_id* started from, with the film and metadata the roll holds now and
    the light of the next scan."""
    plan = started_plan(repo, roll_id)
    if plan is None:
        return None
    held = rolls.roll_defaults(repo, roll_id)
    blank = MetadataConfig()

    def now(names: Iterable[str], start: Dict[str, Any]) -> Dict[str, Any]:
        values = {n: rolls.config_value(held[n]) if n in held else start.get(n, getattr(blank, n)) for n in names}
        return {n: v for n, v in values.items() if v != getattr(blank, n)}

    film = next((film for film, mode in FILM_MODES.items() if mode == held.get("process_mode")), plan.settings.film)
    settings = replace(
        plan.settings, film=film, light=scan_setups.default_light(repo), metadata=now(METADATA_FIELDS, plan.settings.metadata)
    )
    return NewRollPlan(settings, now(ONCE_FIELDS, plan.once))


def name_taken(repo: Any, folder: str, name: str) -> bool:
    """Whether *folder*/*name* already holds files or already is a roll."""
    path = os.path.join(folder, name)
    if rolls.folder_roll_id_for_path(repo, path) is not None:
        return True
    try:
        with os.scandir(path) as entries:
            return any(True for _ in entries)
    except OSError:
        # An unreadable folder is taken; a name the disk refuses is not, or the search for a free one never ends.
        return os.path.lexists(path)


def name_refused(folder: str, name: str) -> bool:
    """Whether the disk refuses *folder*/*name*: a name it cannot hold, or a folder NegPy may not look into."""
    try:
        os.lstat(os.path.join(folder, name))
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def with_default_look(config: WorkspaceConfig) -> WorkspaceConfig:
    """*config* with the NegPy Defaults of its own film. The sensor profile stays: it belongs to the rig."""
    film = {f: getattr(config.process, f) for f in rolls.card_fields("film")}
    look = with_film_fields(DEFAULT_WORKSPACE_CONFIG, film)
    return apply_selected_fields(look, config, [r for r in LOOK_ROWS if r.id != _SENSOR_ROW_ID])


def look_seed(settings: NewRollSettings) -> Dict[str, Any]:
    """The preset's look; empty where the look carries from the last edit, and for NegPy Defaults, which
    follow the film the roll holds when a frame opens. Each frame's own
    Setup then picks between the print stocks of the light (DesktopSessionManager._with_roll_look)."""
    data = Presets.load_preset(settings.edit_preset) if settings.look == LOOK_PRESET else None
    if not data:
        return {}
    stored = preset_fields(data)
    return selected_flat_dict(preset_config(data), [r for r in LOOK_ROWS if any(f in stored for f in r.fields)])


def frame_seed(settings: NewRollSettings) -> Dict[str, Any]:
    return {
        **look_seed(settings),
        "crop_rect": None,
        "rotation": settings.rotation,
        "flip_horizontal": settings.flip_horizontal,
        "flip_vertical": settings.flip_vertical,
        "crop_from_auto": settings.auto_crop,
        "autocrop_square": settings.square_first,
        "autocrop_ratio": settings.crop_ratio,
    }


def roll_defaults(plan: NewRollPlan) -> Dict[str, Any]:
    """The Film card and the metadata cards whole, blanks included: a blank left out would let the last
    roll's carried value through. The film stock is metadata only: it decides nothing on the Film card."""
    settings = plan.settings
    slide = settings.film == SLIDE
    out: Dict[str, Any] = {
        "process_mode": FILM_MODES[settings.film].value,
        "positive_source": slide and settings.source == scan_setups.SCANNER,
        "slide_bw": False,
        "source_encoding": SourceEncoding.AUTO.value,
    }
    blank = MetadataConfig()
    chosen = {**settings.metadata, **plan.once}
    out.update({n: chosen.get(n, getattr(blank, n)) for n in (*METADATA_FIELDS, *ONCE_FIELDS)})
    return out


def write_to_roll(repo: Any, roll_id: str, plan: NewRollPlan, before: Optional[NewRollPlan] = None) -> set:
    """Make *plan* what *roll_id* starts its frames from; returns the roll cards it wrote. With *before*,
    only what *plan* changes in it is written, so a value set on the roll itself stays."""
    defaults = roll_defaults(plan)
    if before is not None:
        old = roll_defaults(before)
        film = rolls.card_fields("film")
        same_film = plan.settings.film == before.settings.film
        defaults = {n: v for n, v in defaults.items() if (not same_film if n in film else v != old[n])}
    rolls.start_roll(repo, roll_id, asdict(plan), defaults, frame_seed(plan.settings))
    return {card for card, (_section, names) in rolls.ROLL_DEFAULT_FIELDS.items() if any(n in defaults for n in names)}


def open_scan_roll(repo: Any, folder: str, source: str) -> str:
    """The roll of *folder*, which a scan was just written to. The scan that creates the roll gives it
    the waiting plan, so this runs before discovery, which is when Half Frame splits.
    *source* made the scan, whatever the plan says: it decides Positive."""
    known = rolls.folder_roll_id_for_path(repo, folder) is not None
    roll_id = rolls.recognize_folder(repo, folder)
    plan = None if known else load_plan(repo)
    if plan is not None:
        write_to_roll(repo, roll_id, replace(plan, settings=replace(plan.settings, source=source)))
        by_roll = dict(repo.get_global_setting(HALF_FRAME_MODE_BY_ROLL_KEY, default=None) or {})
        by_roll[roll_id] = plan.settings.half_frame
        repo.save_global_setting(HALF_FRAME_MODE_BY_ROLL_KEY, by_roll)
        drop_plan(repo)
    return roll_id
