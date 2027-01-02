from negpy.kernel.system.text import plural
from negpy.kernel.system.i18n import mark, tr
import functools
import os
import re
import threading
from dataclasses import dataclass, field, fields, replace
from enum import Enum, auto
from contextlib import contextmanager
from typing import Any, Callable, Collection, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
from PyQt6.QtCore import QAbstractListModel, QModelIndex, QObject, Qt, pyqtSignal

from negpy.desktop import new_roll
from negpy.desktop.settings_catalog import (
    BW_UNUSED_LAB_FIELDS,
    GLOBAL_TIER_SECTIONS,
    LOOK_ROWS,
    ROLL_CARD_LABELS,
    WHITE_BALANCE_ROW_ID,
    apply_selected_fields,
    preset_config,
    same_meter_inputs,
    selected_flat_dict,
)
from negpy.features.retouch.models import HEAL_SIZE_MAX, HEAL_SIZE_MIN
from negpy.services.capture.presets import PresetStore
from negpy.desktop.sticky import (
    ALWAYS_STICKY_PROCESS,
    BRUSH_SIZE_KEY,
    DESCRIPTION_FIELDS_KEY,
    EXPORT_REMAINDER,
    STICKY_CONFIG_KEY,
    load_sticky_config,
    load_sticky_rows,
    migrate_legacy,
    migrate_auto_crop_sticky_row,
    migrate_carried_chroma_zero,
    migrate_orient_after_crop_sticky_row,
    migrate_square_before_crop_sticky_row,
    migrate_legacy_export_destination,
    sticky_snapshot,
)
from negpy.desktop.view.canvas.crop_guides import CropGuide
from negpy.domain.models import PROOF_INTENT_LABELS, ExportPreset, ProofIntent, WorkspaceConfig
from negpy.features.exposure.auto_wb import with_auto_wb
from negpy.services.assets.white_model import set_white_model_gpu_enabled
from negpy.features.exposure.models import apply_targets
from negpy.desktop.proof_session import ProofSession
from negpy.features.process.capture_color import is_source_profile
from negpy.features.process.path import is_mono, render_path
from negpy.services.rendering.ice import ice_film
from negpy.features.geometry.logic import (
    autocrop_detection_key,
    flip_geometry_and_analysis,
    has_manual_crop,
    mirror_normalized_rect,
    move_meter_rect_and_key,
    rotate_geometry_and_analysis,
    rotate_normalized_rect,
)
from negpy.features.process.models import (
    SCAN_SETUP_PAPERS,
    ProcessMode,
    invalidate_local_bounds,
    mode_aware_exposure_reset,
    scan_setup_values,
    with_film_fields,
    with_process_mode,
)
from negpy.infrastructure.loaders.source_kind import is_scanned_positive_source, with_ice_default, with_scanner_positive_default
from negpy.features.rgbscan.models import RgbScanConfig, is_rgb_triplet
from negpy.features.hdr.logic import resolve_anchor, seed_shadow_density
from negpy.features.hdr.models import ANCHOR_EV_UNSET, HdrConfig, hdr_frame_paths
from negpy.features.stitch.models import StitchConfig
from negpy.features.lens.models import LensMetadata
from negpy.infrastructure.display.color_spaces import WORKING_COLOR_SPACE
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.system.config import APP_CONFIG, DEFAULT_WORKSPACE_CONFIG
from negpy.kernel.system.text import count_of
from negpy.features.geometry.models import AspectRatio, GeometryConfig
from negpy.features.geometry.orient import orientation_key, rotation_from_upright
from negpy.infrastructure.scanners.params import film_format_crop_ratio
from negpy.services.assets.capture_facts import capture_facts, scan_film
from negpy.services.assets.capture_modes import BLEND, SINGLE, capture_modes
from negpy.services.assets.composites import remember_composites
from negpy.services.assets import scan_setup as scan_setups
from negpy.services.assets.triplets import remember_triplets, triplet_record
from negpy.services.assets.flatfield import FlatFieldProfiles
from negpy.services.assets import rolls
from negpy.services.assets import semantic_model
from negpy.services.assets.rolls import unforked_hash
from negpy.services.assets.migrations.roll_fields import with_frame_seed
from negpy.services.assets.search import facts_for, match, parse_query
from negpy.services.assets.sidecar import load_or_promote, read_sidecar
from negpy.services.assets.thumbnails import asset_thumbnail_key


class ToolMode(Enum):
    NONE = auto()
    WB_PICK = auto()
    CROP_MANUAL = auto()
    DUST_PICK = auto()
    SCRATCH_PICK = auto()
    SCRATCH_LINE = auto()
    CLONE = auto()
    LOCAL_DRAW = auto()
    LOCAL_OVAL = auto()
    LOCAL_GRADIENT = auto()
    ANALYSIS_DRAW = auto()
    STRAIGHTEN = auto()
    KEYSTONE_LINES = auto()
    ZONE_PLACE = auto()
    FILM_BASE = auto()
    DMIN_PICK = auto()
    DMAX_PICK = auto()


# These tools' renders carry crop_preview_full, which skips the crop, the border and the filed carrier.
# Film Base shows the whole scan too: the rebate it reads lies outside the crop.
UNCROPPED_PREVIEW_TOOLS = frozenset(
    {ToolMode.CROP_MANUAL, ToolMode.ANALYSIS_DRAW, ToolMode.KEYSTONE_LINES, ToolMode.FILM_BASE, ToolMode.DMIN_PICK, ToolMode.DMAX_PICK}
)
# Tools whose marks change only the print: Flat Scan grays out the cards that own them.
PRINT_ONLY_TOOLS = frozenset(
    {
        ToolMode.DUST_PICK,
        ToolMode.SCRATCH_PICK,
        ToolMode.SCRATCH_LINE,
        ToolMode.CLONE,
        ToolMode.LOCAL_DRAW,
        ToolMode.LOCAL_OVAL,
        ToolMode.LOCAL_GRADIENT,
        ToolMode.ZONE_PLACE,
    }
)
# Esc puts back what these changed since they opened: each adjusts one thing as often as it likes.
REVERTIBLE_TOOLS = frozenset({ToolMode.CROP_MANUAL, ToolMode.ANALYSIS_DRAW})
RETOUCH_TOOLS = frozenset({ToolMode.DUST_PICK, ToolMode.SCRATCH_PICK, ToolMode.SCRATCH_LINE, ToolMode.CLONE})

# Settings that describe a camera, which carry to camera frames only.
# The sensor unmix describes the camera's sensor, and Hue Trim the narrowband light it scans under.
_CAMERA_ONLY_FIELDS = frozenset(
    rolls.card_fields("lens")
    + rolls.card_fields("flatfield")
    + ("highlight_reconstruction", "sensor_profile", "sensor_matrix", "sensor_unmix", "hue_trim")
)

# Zone Overlay looks, by stored key and menu label.
ZONE_STYLES = {"false_color": tr("Color"), "zone_map": tr("Grayscale"), "grid": tr("Grid")}


@dataclass
class AppState:
    """
    Reactive state object for the desktop session.
    """

    current_file_path: Optional[str] = None
    current_file_hash: Optional[str] = None
    source_cs: str = ""
    # Not a bare WorkspaceConfig(): a slider's double-click restores the value it was built with,
    # which must be the value a card's Reset lands on.
    config: WorkspaceConfig = field(default_factory=lambda: DEFAULT_WORKSPACE_CONFIG)
    workspace_color_space: str = WORKING_COLOR_SPACE
    is_processing: bool = False
    active_tool: ToolMode = ToolMode.NONE
    # Clone tool source on the open frame, raw-normalized: the point Alt-click set, and once a
    # stroke starts, the destination-to-source offset every later stroke keeps (aligned).
    clone_source: Optional[Tuple[float, float]] = None
    clone_offset: Optional[Tuple[float, float]] = None
    # The next Clone click picks the source instead of painting.
    clone_picking: bool = False
    # Color page region (0 Global, 1 Shadows, 2 Highlights): scopes the WB
    # picker so a pick writes the selected region's CMY fields.
    wb_pick_region: int = 0
    uploaded_files: List[Dict[str, Any]] = field(default_factory=list)
    thumbnails: Dict[str, Any] = field(default_factory=dict)  # asset_thumbnail_key -> QIcon/QPixmap
    # Keys whose thumbnail came from a canvas render, so it is correctly inverted. The batch
    # generator must not overwrite these with its cheaper source-decode placeholder.
    rendered_thumbnails: Set[str] = field(default_factory=set)
    # Keys whose cached bitmap predates a settings write that reached the file without a
    # render (a bulk apply, not the active canvas). Cleared once a render refreshes it.
    stale_thumbnails: Set[str] = field(default_factory=set)
    # Paths add_files turned away because a loaded frame already holds their content. They
    # are absent from uploaded_files by design, so a caller that decides what is new by
    # path (the Hot Folder poll) would otherwise offer the same file every round forever.
    duplicate_paths: Set[str] = field(default_factory=set)
    # Frames in no roll, by hash: the Film Mode that the reading of one of them gave those with no edit, or None
    # once somebody picked one or undid that, so no later reading sets it.
    loose_film: Dict[str, Optional[ProcessMode]] = field(default_factory=dict)
    source_exif: Dict[str, Any] = field(default_factory=dict)  # file_hash -> piexif dict
    selected_file_idx: int = -1
    selected_indices: List[int] = field(default_factory=list)
    # Detect Scenes' groups waiting for Accept or Discard: {"roll", "name", "hashes"} each, never saved.
    found_scenes: List[Dict[str, Any]] = field(default_factory=list)
    # The roll (negpy.services.assets.rolls) the loaded frames came from, if any -- a
    # plain Add Files pick or a clear leaves this None. Files appended while it is set
    # join it when it is a virtual roll; a folder roll holds only its folder's files.
    active_roll_id: Optional[str] = None
    # Half Frame for frames in no roll: this session's choice, saved with it, cleared by Unload All.
    half_frame_loose: bool = False
    active_adjustment_idx: int = 0
    last_metrics: Dict[str, Any] = field(default_factory=dict)
    metrics_lock: threading.Lock = field(default_factory=threading.Lock, init=False, compare=False, repr=False)
    # file_hash -> the meters its last plain render published (desktop.auto_sliders).
    auto_meters: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    preview_raw: Optional[Any] = None
    # Decoder XYZ->camera matrix for preview_raw. Only the transparency transfer reads it.
    # None for sources that carry no camera matrix (scanner TIFF, JPEG). A Positive decode carries
    # its profile's primaries here instead (source_cam_xyz), so a camera is camera_raw_preview().
    preview_cam_xyz: Optional[list] = None
    preview_camera_wb: Optional[list] = None
    # EXIF orientation the decode baked into preview_raw; the flat-field gain takes it.
    preview_orientation: int = 1
    preview_lens: Optional[LensMetadata] = None
    preview_lens_path: str = ""
    preview_lens_token: str = ""
    # Preview-resolution stand-in for a full-size preview_raw. Interactive frames render
    # against it. None when preview_raw is already small enough.
    preview_proxy: Optional[Any] = None
    preview_ir: Optional[Any] = None  # downsampled IR float32 [0,1] (H,W); None if source has no IR
    # IR plane matched to preview_proxy. The pipeline reads the IR against whichever
    # image it is given, and a mismatched pair mis-corrects silently.
    preview_ir_proxy: Optional[Any] = None
    # Min-pooled visible plane for optical dust detection, and its proxy twin. None when the
    # preview is the decoded buffer itself.
    preview_detect: Optional[Any] = None
    preview_detect_proxy: Optional[Any] = None
    # The file's own embedded preview, read on first peek and kept for the rest of the frame.
    # None before that read and on a source that carries none.
    preview_embedded: Optional[Any] = None
    has_ir: bool = False
    ice_scan: Optional[Any] = None  # what made this scan (loaders.coolscan.ScanOrigin); None where ICE cannot read it
    ice_status: str = ""  # what ICE did in the decode of preview_raw (features.retouch.ice)
    ice_share: float = 0.0  # share of the scan ICE rebuilt
    preview_ice: Optional[Any] = None  # strength of the Marked overlay, float32 0-1 (H,W)
    ir_degenerate: bool = False  # IR plane carries image content (B&W/Kodachrome) → IR restore disabled
    original_res: tuple[int, int] = (0, 0)
    clipboard: Optional[WorkspaceConfig] = None
    # The rows a card copy holds; Paste offers only them. None after a whole copy.
    clipboard_rows: Optional[list] = None
    # A Roll tab card copy: its values are one unit, so Paste starts with every row on.
    clipboard_whole_card: bool = False
    # The clipboard's Rotation is the way up of the copied photo, not a turn by hand: Paste leaves it off.
    clipboard_rotation_found: bool = False

    # ICC Management
    icc_input_path: Optional[str] = None
    icc_output_path: Optional[str] = None
    # Effective monitor ICC profile bytes for every preview-to-display transform.
    # None means treat the display as sRGB. Resolved from the override, else from the
    # auto-detected profile below.
    monitor_icc_bytes: Optional[bytes] = None
    # Raw profile auto-detected from the active screen (drives the "As detected" option).
    monitor_icc_detected_bytes: Optional[bytes] = None
    # User override: a ColorSpace value (e.g. "Display P3") or None = use detected.
    monitor_profile_override: Optional[str] = None
    # Soft-proof toggle: when off, Output/Input ICC affect the export only. On by default,
    # so the preview matches the export.
    soft_proof_enabled: bool = True
    # What the proof simulates. Preview-only, app-level rather than per-edit: a proof is a
    # property of the printer and paper in the room, not of the photograph.
    # None = proof through the Export profile, which is what it did before the proof target
    # could be set on its own.
    proof_icc_path: Optional[str] = None
    proof_intent: str = ProofIntent.RELATIVE_COLORIMETRIC.value
    # Off by default: these simulate a sheet of paper's limits, and no paper is named until
    # a proof profile is. See AppController.reset_proof_condition, the None preset.
    proof_black_point: bool = False
    proof_paper_white: bool = False
    proof_ink_black: bool = False
    proof_gamut_warning: bool = False
    # The Analysis scopes and clipping read the proofed print while the proof is on.
    proof_scopes: bool = False
    # Saved printer x paper conditions: [{"name": str, "icc": str|None, "intent": str, ...}].
    proof_conditions: list = field(default_factory=list)

    # Hardware Acceleration
    gpu_enabled: bool = True
    # The viewport's own GPU surface failed to start (reason). The pipeline may still run on
    # the GPU; the display then reads every frame back to the CPU.
    gpu_viewport_failed: str = ""

    # Search by meaning (CLIP). Off by default: the model downloads on first opt-in,
    # not bundled (semantic_model.MODEL_DOWNLOAD_SIZE).
    semantic_search_enabled: bool = False
    # In-session cache of cached vectors already loaded from the DB or just computed,
    # file_hash -> L2-normalized embedding. Scoped to uploaded_files, like thumbnails.
    embeddings: Dict[str, Any] = field(default_factory=dict)

    # `preview_raw` is the photo at full size: a half-frame pair, which has no sharp view to add the detail
    preview_full: bool = False

    # Canvas background color swatch index (0=Black, 1=Dark Gray, 2=Mid Gray, 3=White, 4=Light Gray)
    canvas_bg_index: int = 2
    # A thin line around the photo on the canvas
    canvas_outline: bool = False
    # The scroll bar under the Film Strip; the wheel and a trackpad scroll the strip without it
    film_strip_scrollbar: bool = True
    # The Analysis card under the Roll and Frame tabs' controls instead of above them
    analysis_below: bool = False
    # Render the thumbnails of frames a bulk edit wrote without opening them; off marks them stale
    auto_thumbnail_refresh: bool = False
    # Measure the roll average in the background when a frame lacks it; off waits for Roll Analysis
    auto_roll_average: bool = True
    # Turn each photo upright once, when it is first loaded; off waits for the Auto Orient buttons
    auto_orient_new: bool = True
    # Turn ML AWB on once for each color negative, when it is first loaded; off waits for its buttons
    auto_wb_new: bool = False
    # Preferences > Interface, a key into styles.color_vision.PALETTES
    color_vision: str = "standard"

    # When True, switching to a different image keeps the current zoom level
    # instead of resetting to fit-to-window.
    sticky_zoom: bool = False
    # After a mouse edit, a toast shows the control's keyboard shortcut (view/shortcut_hints.py).
    shortcut_hints: bool = True

    # Master switch for the Persistent Settings overlay on a freshly opened file with no
    # saved edit. Off, a new file gets bare WorkspaceConfig() defaults for every catalog
    # row; the user's row picks (STICKY_ROWS_KEY/STICKY_CONFIG_KEY) are untouched.
    sticky_settings_enabled: bool = True
    # When True, a right-click on the canvas excludes the mark under it from Optical Removal
    # and the canvas context menu is unreachable while the removal is on. Off, a right-click
    # opens that menu and its Exclude item does the same job in one more step.
    right_click_excludes: bool = False

    # Crop tool composition guide (CropGuide value); display-only, so not in GeometryConfig
    crop_guide: str = "thirds"
    crop_guide_orientation: int = 0

    # Dust-detection overlay mode ("off"|"spots"|"marked"|"ir"): a display-only, session-only
    # diagnostic. Never persisted.
    dust_overlay_mode: str = "off"

    # Adams-zone overlay on the canvas: display-only and session-only, never persisted.
    zones_overlay: bool = False
    # Its look, a ZONE_STYLES key. A persisted preference.
    zones_style: str = "false_color"
    # Clipping Overlay (paper black and paper white marked on the frame) and the zone the
    # zone strip's hover lights up. Display-only, session-only.
    clipping_overlay: bool = False
    zone_highlight: Optional[int] = None
    # A persisted preference.
    zone_hover_highlight: bool = True

    # Grain focuser: a near-1:1 loupe following the cursor. Display-only, session-only.
    grain_focuser: bool = False
    # Densitometer reading in a chip beside the pointer. A persisted preference.
    cursor_probe: bool = False
    # Canvas strip frame info: 0 off, 1 basic, 2 full (hud.INFO_*). A persisted preference.
    canvas_info_level: int = 1

    # Printing notes: the dodge/burn map and print recipe over the frame. Display-only and
    # session-only, never persisted.
    printing_notes: bool = False

    # Display-only, session-only.
    local_masks_shown: bool = True

    # Zone-placement pins (ZonePin: probed spot + target zone). Session-only and dropped by
    # any real render, like the test strip. Never persisted.
    zone_pins: List[Any] = field(default_factory=list)

    # Zone picked on the strip and waiting for the canvas click that spends it.
    zone_arm_target: Optional[float] = None

    # The open proof view, or None. Any real render closes it.
    proof: Optional[ProofSession] = None
    # The Filtration card's range (0 global, 1 shadows, 2 highlights); the Ring-around opens on it.
    filtration_region: int = 0

    # Reverse scroll-wheel zoom direction on the image viewer (scroll up = zoom out).
    invert_zoom_scroll: bool = False

    # Local adjustments UI state (not persisted in workspace config)
    local_selected_mask: int = -1
    # Per-file sets of mask indices whose outline is hidden on the canvas, keyed by content
    # hash. Empty or absent means all shown. Persisted as the "hidden_masks_by_hash" global
    # setting, written through on every toggle. Read the current file's set through the
    # local_hidden_masks property below.
    local_hidden_masks_by_hash: dict = field(default_factory=dict)

    # History tracking
    undo_index: int = 0
    max_history_index: int = 0

    # Dirty flag: True when explicit persist=True edits have been made since last file open/switch
    is_dirty: bool = False

    # True while the before/after split shows the un-graded auto baseline beside the edit
    compare_mode: bool = False
    # The stashed baseline frame painted left of the divider: display buffer, its content
    # rect (border/mat padding), and the render key it was captured under.
    compare_before: Optional[Any] = None
    compare_before_rect: Optional[Tuple[int, int, int, int]] = None
    compare_before_key: str = ""
    # Divider position, content-normalized x (0 = all after, 1 = all before)
    compare_split: float = 0.5
    # True while the compare key is held: the whole picture shows the baseline.
    compare_hold: bool = False
    # A history step or work print the split compares against instead of the default
    # conversion, and its badge text. Held as a config: a later edit can delete the step.
    compare_reference: Optional[Any] = None
    compare_reference_label: str = ""

    # Export presets (globally managed, not per-file)
    export_presets: List[ExportPreset] = field(default_factory=list)

    # Flat "for editing elsewhere" master output (digital intermediate).
    # When on, export and the optional preview-peek use the flat render intent.
    flat_output: bool = False
    # Transient: preview is currently peeking the flat render (not persisted).
    flat_peek: bool = False
    # Transient: which Analysis chart tab is in front ("curve", "waveform", "parade", "vectorscope"),
    # so mid-drag renders skip scope shaders that are not on screen.
    active_analysis_view: str = "curve"
    # Transient: preview is showing the decoded source as loaded, un-inverted.
    negative_peek: bool = False
    # Transient: preview is printing the frame on the roll average, with average_peek_axes on.
    average_peek: bool = False
    average_peek_axes: dict = field(default_factory=dict)
    # "roll" while a scene frame peeks at the roll's average instead of its scene's.
    average_peek_scope: Optional[str] = None
    # Transient: preview is showing the camera's own embedded preview, as a reference.
    embedded_peek: bool = False
    # Transient: preview is showing the selected Flat Field profile's self-check.
    flatfield_peek: bool = False
    # Transient: preview is showing the frame as it exports, at the export size.
    export_size_view: bool = False
    # The open frame's export render for the current edit, for Export Size and the loupe:
    # {"key", "buffer", "content_rect"}. None while it renders or nothing asks for it.
    export_view: Optional[Dict[str, Any]] = None
    # A painted peek's canvas keys (negative, embedded, Check Flat Field), apart from last_metrics,
    # which holds the print. Stays until the print is painted again, not until the peek flag drops.
    peek_frame: Optional[Dict[str, Any]] = None

    # Linear Output: export the loader's raw decoded buffer as an untagged 16-bit TIFF.
    linear_output: bool = False
    # Linear Output expansion factor override. None = source-type default (4× Pakon, off DNG).
    linear_expansion: float | None = None
    # Linear Output optional corrections, off by default because this is a raw dump.
    linear_apply_wb: bool = False
    linear_apply_flatfield: bool = False
    linear_apply_sensor: bool = False
    linear_apply_lens: bool = False
    linear_apply_ice: bool = False
    linear_gamma_key: str = "linear"
    linear_format: str = "tiff"
    linear_jxl_effort: int = 7

    # Bake on Export: freeze Auto Density / Auto Grade on every export, app-wide.
    bake_on_export: bool = False

    @property
    def ice_readable(self) -> bool:
        """ICE can clean this scan. A scan that does not name its film takes the frame's."""
        return self.ice_scan is not None and (self.ice_scan.film or ice_film(self.config.process.process_mode)) != "mono"

    @property
    def local_hidden_masks(self) -> set:
        """The current file's hidden-mask indices (empty = all shown). Returns a fresh,
        clamped copy: indices outside the current mask list are dropped, so a config swap
        that shrinks the mask count (undo/redo/jump-to-step) can't leave stale entries
        pointing past the end. Assign a set to update the current file's stored entry."""
        stored = self.local_hidden_masks_by_hash.get(self.current_file_hash, ())
        n = len(self.config.local.masks)
        return {i for i in stored if 0 <= i < n}

    @local_hidden_masks.setter
    def local_hidden_masks(self, value: set) -> None:
        h = self.current_file_hash
        if h is None:
            return
        # Keep the store free of empty sets so "all shown" is a missing key, not {}.
        if value:
            self.local_hidden_masks_by_hash[h] = set(value)
        else:
            self.local_hidden_masks_by_hash.pop(h, None)

    def canvas_value(self, key: str, default: Any = None) -> Any:
        """A last_metrics key as the canvas shows it: the painted peek's value while it is on screen."""
        peek = self.peek_frame
        if peek is not None and key in peek:
            return peek[key]
        return self.last_metrics.get(key, default)


def _with_turned_geometry(config: WorkspaceConfig, turned: tuple, move: Callable) -> WorkspaceConfig:
    geometry, analysis_rect = turned
    process = config.process
    meter_rect, meter_key = move_meter_rect_and_key(process.meter_rect, process.meter_key, config.geometry, geometry, move)
    process = replace(process, analysis_rect=analysis_rect, meter_rect=meter_rect, meter_key=meter_key)
    return replace(config, geometry=geometry, process=process)


def rotated_config(config: WorkspaceConfig, direction: int) -> WorkspaceConfig:
    """The edit after a visual quarter-turn: its geometry, analysis rect and metered box."""
    geometry = config.geometry
    if geometry.crop_from_auto and geometry.crop_detect_key != autocrop_detection_key(geometry):
        config = replace(config, geometry=replace(geometry, crop_detect_key=""))  # the turn must not make an outdated key fit
    turned = rotate_geometry_and_analysis(config.geometry, config.process.analysis_rect, direction)
    return _with_turned_geometry(config, turned, lambda rect: rotate_normalized_rect(rect, direction))


def hand_rotated_config(config: WorkspaceConfig, direction: int) -> WorkspaceConfig:
    """rotated_config for the user's own Rotate, which Auto Orient then leaves alone."""
    turned = rotated_config(config, direction)
    return replace(turned, geometry=replace(turned.geometry, rotated_by_hand=True))


def found_rotation(asset: dict) -> int:
    """An unmirrored photo's rotation before any turn by hand: the way up that Auto Orient found, else 0."""
    return int(asset.get("upright") or 0)


def turned_by_hand(geometry: GeometryConfig, asset: dict) -> bool:
    """Whether the photo stands another way than the one Auto Orient found, mirrored before or after that."""
    upright = asset.get("upright")
    if geometry.rotation in ((0,) if upright is None else (upright, rotation_from_upright(upright, geometry))):
        return False
    return geometry.rotation != 0 or geometry.rotated_by_hand  # Undo of Orient After Crop goes back to 0


def flipped_config(config: WorkspaceConfig, horizontal: bool) -> WorkspaceConfig:
    """The edit after a mirror: its geometry, analysis rect and metered box."""
    turned = flip_geometry_and_analysis(config.geometry, config.process.analysis_rect, horizontal)
    return _with_turned_geometry(config, turned, lambda rect: mirror_normalized_rect(rect, horizontal))


def _row_fields(rows: Iterable[Any]) -> frozenset:
    """The config field names that catalog *rows* write."""
    return frozenset(f for row in rows for f in row.fields)


def camera_raw_preview(state: Any) -> bool:
    """The open frame carries a camera's matrix, not a Positive decode's source primaries."""
    return state.preview_cam_xyz is not None and not is_source_profile(state.preview_cam_xyz)


def _asset_key(asset: Dict[str, Any]) -> tuple:
    """A file's stable identity: its content hash, plus which half for a half-frame pair
    sharing that hash. Survives `uploaded_files` gaining or losing rows, unlike its position."""
    return (asset.get("hash"), asset.get("half"))


def _asset_mtime(asset: Dict[str, Any]) -> float:
    """Discovery stamps ``mtime`` on every asset; ones assembled elsewhere (triplet
    edit, stitch) fall back to a stat so a mixed list still sorts by date."""
    stamped = asset.get("mtime")
    if stamped is not None:
        return float(stamped)
    try:
        return os.path.getmtime(asset["path"])
    except OSError:
        return 0.0


def composite_kind(asset: Dict[str, Any]) -> str:
    """Which multi-file construction an asset is: stitch, hdr, rgb, half, diptych, or "" for
    a plain frame.

    Order is load-bearing: a stitch of triplets also carries the primary part's
    green/blue pair (``controller._on_stitch_registered``), so it must be tested first.
    """
    if asset.get("stitch_paths"):
        return "stitch"
    if asset.get("hdr_paths"):
        return "hdr"
    if asset.get("green_path") and asset.get("blue_path"):
        return "rgb"
    if asset.get("half"):
        return "half"
    if asset.get("diptych"):
        return "diptych"
    return ""


def can_edit_triplet(asset: Dict[str, Any]) -> bool:
    """Edit Trichrome rebuilds a plain frame or a triplet; it would drop a composite's parts or a half's split."""
    return composite_kind(asset) in ("", "rgb") and not asset.get("half")


def trichrome_doubt(file_hash: str) -> str:
    """The key in `upright_turns` for a trichrome that Auto Orient looked at itself. A trichrome keeps the hash of
    its red exposure, and a doubt about that one says nothing about the merged picture."""
    return file_hash + "#rgb"


def is_plain_triplet(asset: Dict[str, Any]) -> bool:
    return composite_kind(asset) == "rgb" and not asset.get("half")


def trichrome_merge_indices(files: List[Dict[str, Any]], indices: Collection[int]) -> List[int]:
    """The selection Merge Exposures (Trichrome) joins: three plain frames of three files, else []."""
    picked = sorted({i for i in indices if 0 <= i < len(files)})
    if len(picked) != 3 or any(composite_kind(files[i]) for i in picked):
        return []
    return picked if len({files[i]["path"] for i in picked}) == 3 else []


#: Part rows a stitch tooltip lists before it folds the rest into "+N more".
STITCH_TOOLTIP_PARTS = 8


def composite_summary(asset: Dict[str, Any]) -> str:
    """Tooltip text naming what a frame is built from, or how a capture shot it. Empty for a plain frame."""
    kind = composite_kind(asset)
    if kind == "stitch":
        return _stitch_summary(asset)
    if kind == "hdr":
        return tr("HDR merge of {value}", value=count_of(len(hdr_frame_paths(asset)), "exposure"))
    if kind == "rgb":
        return tr("Trichrome triplet")
    if kind == "half":
        return tr("Half-frame split ({value} of 2)", value=int(asset["half"]))
    if kind == "diptych":
        return tr("Diptych: both halves, each with its own edit")
    if asset.get("capture") == BLEND:
        return tr("Blend capture")
    if asset.get("capture") == SINGLE:
        return tr("Single Exposure capture")
    return ""


def _stitch_summary(asset: Dict[str, Any]) -> str:
    """The part count, then one file name per part. A Trichrome part shows by its red file only."""
    parts = [asset["path"], *asset["stitch_paths"]]
    count = count_of(len(parts), "frame")
    if any(green and blue for green, blue in asset.get("stitch_triplets") or ()):
        header = tr("Stitched composite of {value} (Trichrome)", value=count)
    else:
        header = tr("Stitched composite of {value}", value=count)
    shown = parts if len(parts) <= STITCH_TOOLTIP_PARTS else parts[: STITCH_TOOLTIP_PARTS - 1]
    lines = [header, *(f"  {os.path.basename(p)}" for p in shown)]
    if len(shown) < len(parts):
        lines.append("  " + tr("+{value} more", value=len(parts) - len(shown)))
    return "\n".join(lines)


class AssetListModel(QAbstractListModel):
    """
    Model for the uploaded files list with thumbnail support.
    """

    def __init__(self, state: AppState, facts_provider: Optional[Any] = None):
        super().__init__()
        self._state = state
        # Returns {asset hash: facts}. Without one, plain queries see file facts only
        # (name, ext, date), which is all a model built outside a session can know.
        self._facts_provider = facts_provider
        self._sort_order = "name"  # "name" | "date" | "scene" | "frame"
        self._sort_descending = False
        self._filter_text: str = ""
        self._filter_regex: bool = False
        self._filter_pattern: Optional[re.Pattern] = None
        self._filter_terms: list = []
        self._sheet_filter: str = "all"  # "all" | "keepers" | "unrejected" | "unmarked" | "unsure"
        self._semantic_query: Optional[np.ndarray] = None
        self._sorted_indices: list[int] = []
        # Each display row's stable identity as of the last rebuild — a cache, not a re-derive
        # from `uploaded_files`, so `_apply_reindex` can look up an old row's file even after a
        # row was removed from (or inserted into) that list before it runs.
        self._sorted_keys: list[tuple] = []
        self._thumbnail_rows: Optional[dict[str, list[int]]] = None
        self._rebuild_indices()

    def _rebuild_indices(self) -> None:
        self._thumbnail_rows = None
        files = self._state.uploaded_files
        indices = list(range(len(files)))

        if self._sheet_filter == "keepers":
            indices = [i for i in indices if files[i].get("keeper")]
        elif self._sheet_filter == "unrejected":
            indices = [i for i in indices if not files[i].get("excluded")]
        elif self._sheet_filter == "unmarked":
            indices = [i for i in indices if not files[i].get("keeper") and not files[i].get("excluded")]
        elif self._sheet_filter == "unsure":
            indices = [i for i in indices if files[i].get("upright", 0) is None]

        if self._semantic_query is not None:
            self._sorted_indices = self._rank_by_similarity(indices, files)
            return

        order = self.effective_sort_order
        if order == "date":
            indices.sort(key=lambda i: _asset_mtime(files[i]), reverse=self._sort_descending)
        elif order == "frame":
            facts = self._facts_provider() if self._facts_provider else {}
            indices.sort(key=lambda i: self._frame_rank(files[i], facts), reverse=self._sort_descending)
        else:
            indices.sort(key=lambda i: files[i]["name"].lower(), reverse=self._sort_descending)
        if order == "scene":
            indices.sort(key=lambda i: self._scene_rank(files[i]))

        if self._filter_text:
            if self._filter_pattern is not None:
                pattern = self._filter_pattern
                indices = [i for i in indices if pattern.search(files[i]["name"])]
            elif self._filter_terms:
                facts = self._facts_provider() if self._facts_provider else {}
                indices = [i for i in indices if match(self._filter_terms, facts.get(files[i]["hash"]) or facts_for(files[i]))]

        self._sorted_indices = indices
        self._sorted_keys = [_asset_key(files[i]) for i in indices]

    def _apply_reindex(self) -> None:
        """Rebuilds `_sorted_indices` and remaps persistent indexes (Qt's selection, current
        index, and the shift-click anchor) to follow the same files, keyed by each row's
        cached identity from the last rebuild — not `uploaded_files`, which may already
        reflect the delete/insert `refresh()` calls this for."""
        self.layoutAboutToBeChanged.emit()
        old_persistent = self.persistentIndexList()
        old_keys = [self._sorted_keys[pidx.row()] if 0 <= pidx.row() < len(self._sorted_keys) else None for pidx in old_persistent]
        self._rebuild_indices()
        key_to_display = {key: display for display, key in enumerate(self._sorted_keys)}
        new_persistent = [self.index(key_to_display[key], 0) if key in key_to_display else QModelIndex() for key in old_keys]
        self.changePersistentIndexList(old_persistent, new_persistent)
        self.layoutChanged.emit()

    def _rank_by_similarity(self, indices: list[int], files: list) -> list[int]:
        """Cosine similarity against the query, most relevant first. A file with no
        cached embedding yet is excluded rather than scored zero, so it drops out of
        the strip until indexing catches up instead of landing at the bottom as a
        false "no match". Shares its threshold/ranking rule with the whole-library
        search via semantic_model.rank_by_similarity, keyed by index rather than hash
        so two entries that happen to share a hash (a fork, a half-frame split) each
        keep their own slot."""
        candidates = {i: vec for i in indices if (vec := self._state.embeddings.get(files[i]["hash"])) is not None}
        return semantic_model.rank_by_similarity(self._semantic_query, candidates)

    def set_semantic_query(self, embedding: Optional[np.ndarray]) -> None:
        """Switches to (embedding given) or out of (None) search-by-meaning ranking.
        Mutually exclusive with the structured query language -- the two are never
        blended in the same result set."""
        self._semantic_query = embedding
        self._rebuild_indices()
        self.layoutChanged.emit()

    def clear_filters(self) -> None:
        """Clears both the plain/structured filter and the semantic query in one
        rebuild -- for a hand-off (a library-wide search's own result set) that
        already IS the filtered result and must not be filtered again by whatever
        was left over from an earlier, unrelated search in the same box."""
        self._semantic_query = None
        self._filter_text = ""
        self._filter_regex = False
        self._filter_pattern = None
        self._filter_terms = []
        self._rebuild_indices()
        self.layoutChanged.emit()

    @property
    def semantic_query_active(self) -> bool:
        return self._semantic_query is not None

    def set_sheet_filter(self, mode: str) -> None:
        if mode not in ("all", "keepers", "unrejected", "unmarked", "unsure"):
            mode = "all"
        self._sheet_filter = mode
        self._apply_reindex()

    @property
    def sheet_filter(self) -> str:
        return self._sheet_filter

    @property
    def filter_text(self) -> str:
        return self._filter_text

    def set_sort_order(self, order: str) -> None:
        if order not in ("name", "date", "scene", "frame"):
            order = "name"
        self._sort_order = order
        self._apply_reindex()

    @property
    def has_scenes(self) -> bool:
        return any(f.get("scene") or f.get("found_scene") for f in self._state.uploaded_files)

    @property
    def has_found_scenes(self) -> bool:
        return any(f.get("found_scene") for f in self._state.uploaded_files)

    @property
    def effective_sort_order(self) -> str:
        """The order the frames are in: Scene sort reads as Name while no loaded frame is in
        a scene, so the choice survives a roll without scenes."""
        if self._sort_order == "scene" and not self.has_scenes:
            return "name"
        return self._sort_order

    def _scene_rank(self, file_info: dict) -> tuple:
        """Scene sort's outer key. Frames in no scene come last in either direction."""
        scene = file_info.get("scene") or file_info.get("found_scene")
        if not scene:
            return (1, 0)
        return (0, -scene[0] if self._sort_descending else scene[0])

    def _frame_rank(self, file_info: dict, facts: dict) -> tuple:
        """Frame No. sort: the frame's metadata Roll, then its Frame No., the name a tie."""
        f = facts.get(file_info["hash"]) or {}
        num = f.get("frame")
        return (f.get("capture_roll", ""), num if num is not None else 0, file_info["name"].lower())

    def scene_runs(self) -> list[tuple[Optional[int], int, int]]:
        """``(scene ordinal or None, first row, last row)`` for each scene's block of display
        rows, frames in no scene as the last block. Empty unless sorted by Scene."""
        if self.effective_sort_order != "scene" or self._semantic_query is not None:
            return []
        files = self._state.uploaded_files
        runs: list[tuple[Optional[int], int, int]] = []
        for row, i in enumerate(self._sorted_indices):
            scene = files[i].get("scene") or files[i].get("found_scene")
            ordinal = scene[0] if scene else None
            if runs and runs[-1][0] == ordinal:
                runs[-1] = (ordinal, runs[-1][1], row)
            else:
                runs.append((ordinal, row, row))
        return runs

    def set_sort_descending(self, descending: bool) -> None:
        self._sort_descending = descending
        self._apply_reindex()

    def set_filter(self, text: str, regex: bool) -> bool:
        """Updates filter. Returns True on success, False if regex failed to compile.

        Regex mode stays a whole-text pattern on the filename; plain mode is the
        `field:value` query language (a bare word still matches the filename)."""
        text = text.strip()
        if not text:
            self._filter_text = ""
            self._filter_regex = regex
            self._filter_pattern = None
            self._filter_terms = []
            self._apply_reindex()
            return True

        if regex:
            try:
                pattern = re.compile(text, re.IGNORECASE)
            except re.error:
                return False
            self._filter_text = text
            self._filter_regex = True
            self._filter_pattern = pattern
            self._filter_terms = []
        else:
            self._filter_text = text.lower()
            self._filter_regex = False
            self._filter_pattern = None
            self._filter_terms = parse_query(text)

        self._apply_reindex()
        return True

    def visible_actual_indices(self) -> set[int]:
        return set(self._sorted_indices)

    def visible_actual_indices_ordered(self) -> list[int]:
        return list(self._sorted_indices)

    def display_to_actual(self, display_row: int) -> int:
        if display_row < 0 or display_row >= len(self._sorted_indices):
            return -1
        return self._sorted_indices[display_row]

    def actual_to_display(self, actual_idx: int) -> int:
        try:
            return self._sorted_indices.index(actual_idx)
        except ValueError:
            return -1

    def rowCount(self, parent=QModelIndex()) -> int:
        return len(self._sorted_indices)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole) -> Any:
        if not index.isValid() or index.row() >= len(self._sorted_indices):
            return None

        file_info = self._state.uploaded_files[self._sorted_indices[index.row()]]

        if role == Qt.ItemDataRole.DisplayRole:
            return file_info["name"]

        if role == Qt.ItemDataRole.DecorationRole:
            return self._state.thumbnails.get(asset_thumbnail_key(file_info))

        if role == Qt.ItemDataRole.ToolTipRole:
            failed = file_info.get("decode_failed")
            if failed:
                return file_info["path"] + "\n" + tr("Failed to load: {error}", error=failed) + "\n" + tr("Click to retry.")
            lines = [file_info["path"]]
            summary = composite_summary(file_info)
            if summary:
                lines.append(summary)
            if file_info.get("scene"):
                lines.append(tr("Scene: {name}", name=file_info["scene"][2]))
            average = file_info.get("average")
            if average:
                lines.append(
                    tr("Prints on the roll average. Its color is far from the other frames.")
                    if average == "outlier"
                    else tr("Prints on the roll average.")
                )
            if file_info.get("own_cards"):
                names = dict.fromkeys(ROLL_CARD_LABELS.get(k, k) for k in file_info["own_cards"])
                lines.append(tr("Keeps its own value on: {value}", value=", ".join(names)))
            if asset_thumbnail_key(file_info) in self._state.stale_thumbnails:
                lines.append(tr("Thumbnail predates a settings change; open the frame or use Update Thumbnails to refresh it."))
            return "\n".join(lines)

        if role == Qt.ItemDataRole.UserRole:
            return file_info

        return None

    def refresh(self) -> None:
        self._apply_reindex()

    def refresh_thumbnails(self, keys: Collection[str]) -> None:
        """Repaints the rows showing *keys*. A thumbnail never moves a row, so no reindex."""
        for row in sorted(row for key in set(keys) for row in self.rows_showing(key)):
            index = self.index(row, 0)
            self.dataChanged.emit(index, index)

    def rows_showing(self, key: str) -> list[int]:
        """The display rows whose thumbnail is *key*. A reindex rebuilds the map, as one follows a frame's new
        hash; a found row that no longer shows *key* rebuilds it too."""
        files = self._state.uploaded_files
        rows = self._thumbnail_rows.get(key) if self._thumbnail_rows is not None else None
        if self._thumbnail_rows is None or (
            rows
            and any(self._sorted_indices[row] >= len(files) or asset_thumbnail_key(files[self._sorted_indices[row]]) != key for row in rows)
        ):
            self._thumbnail_rows = {}
            for row, i in enumerate(self._sorted_indices):
                if i < len(files):
                    self._thumbnail_rows.setdefault(asset_thumbnail_key(files[i]), []).append(row)
            rows = self._thumbnail_rows.get(key)
        return rows or []


def _source_effective_bounds(process) -> Optional[tuple]:
    """The floors/ceils a source frame is currently rendering with.

    Roll baseline when the source is on one, else its per-frame meter. Returns
    None when the source was never analysed (all-zero) — nothing to broadcast.
    """
    if process.is_locked_initialized and (process.use_luma_average or process.use_color_average):
        return process.locked_floors, process.locked_ceils
    if process.is_local_initialized:
        return process.local_floors, process.local_ceils
    return None


def _triplet_composition(config: RgbScanConfig) -> tuple:
    """Which exposures the assembled source takes its channels from; () when not a triplet.

    `align` is excluded on purpose: sub-pixel registration cannot move a whole-frame
    percentile, so it must not cost a re-analysis.
    """
    return (config.green_path, config.blue_path) if is_rgb_triplet(config) else ()


def resolve_asset_rgbscan(params: WorkspaceConfig, asset: dict) -> WorkspaceConfig:
    """Overlay a frame's own RGB-scan triplet paths (from the asset dict) onto its export
    params — the authoritative source select_file uses. A non-triplet frame gets rgbscan
    reset so a batch frame never inherits the currently-open frame's leaked/stale triplet.

    A triplet keeps the red exposure's content hash (it *is* that asset, with green/blue
    riding along), so it loads the lone red exposure's saved edit — including per-frame
    bounds measured when green and blue held nothing but sensor leak. Applying those to a
    three-band composite puts its real G/B densities above their ceils and inverts both to
    black, leaving a solid red frame. So a change of composition drops the bounds and the
    stretch re-derives from the assembled source. Stitch and HDR need no such guard: they
    get a fresh hash, so they never inherit a member's bounds.
    """
    green, blue = asset.get("green_path"), asset.get("blue_path")
    if green and blue:
        align = bool(asset.get("align", params.rgbscan.align))
        resolved = RgbScanConfig(enabled=True, green_path=green, blue_path=blue, align=align)
    else:
        resolved = RgbScanConfig()
    if _triplet_composition(resolved) == _triplet_composition(params.rgbscan):
        return replace(params, rgbscan=resolved)
    return replace(params, rgbscan=resolved, process=replace(params.process, **invalidate_local_bounds(params.process)))


def resolve_asset_process_mode(params: WorkspaceConfig, asset: dict) -> WorkspaceConfig:
    """Overlay the film process a composite inherited from the frames it was built from.

    A composite gets a fresh content hash, so it has no saved edit and would otherwise
    take the *sticky* global mode — which is stale whenever the source frames got their
    mode from autodetect rather than a manual switch. Merging five E-6 exposures and
    landing in C41 is that path. Applied only when the composite has no saved edit of its
    own, so changing the mode on it afterwards still wins.
    """
    mode = asset.get("process_mode")
    if not mode:
        return params
    return with_process_mode(params, str(mode))


def resolve_asset_upright(params: WorkspaceConfig, asset: dict) -> WorkspaceConfig:
    """Turn a frame to the way up that Auto Orient found (``upright``, a stored rotation without mirrors)."""
    upright = asset.get("upright")
    if upright is None:
        return params
    geometry = params.geometry
    turns = (rotation_from_upright(upright, geometry) - geometry.rotation) % 4
    if not turns:
        return params
    return rotated_config(params, -turns if geometry.flip_horizontal != geometry.flip_vertical else turns)


def resolve_asset_auto_wb(params: WorkspaceConfig, asset: dict) -> WorkspaceConfig:
    """ML AWB as marked on a frame with no saved edit (``auto_wb``: on, and its film contrast). It stays
    on under any Film Mode, because the film check of a first load can still change that."""
    mark = asset.get("auto_wb")
    return params if mark is None else replace(params, process=with_auto_wb(params.process, *mark))


def resolve_asset_capture(params: WorkspaceConfig, asset: dict, roll_decides: bool = False) -> WorkspaceConfig:
    """Open a fresh Blend or Single Exposure frame as its capture imported it: C-41, with the
    narrowband rig's decode and print stock. The import applies these only to a frame opened in
    the capture session; a trichrome needs no such record, because its triplet decides its decode.
    Applied only when the frame has no saved edit, so a later change on it still wins.
    *roll_decides*: a New Roll plan already set the film and the print stock, so only the decode applies."""
    if asset.get("capture") not in (BLEND, SINGLE):
        return params
    linear_raw, paper = scan_setup_values("camera", "narrowband")
    if roll_decides:
        return replace(params, process=replace(params.process, linear_raw=linear_raw))
    params = with_process_mode(params, ProcessMode.C41)
    params = replace(params, process=replace(params.process, linear_raw=linear_raw))
    if params.exposure.paper_profile in SCAN_SETUP_PAPERS:
        params = replace(params, exposure=replace(params.exposure, paper_profile=paper))
    return params


def resolve_asset_hdr_seed(params: WorkspaceConfig, asset: dict) -> WorkspaceConfig:
    """Open a fresh merge with its recovered shadow range already dialled in.

    Derived from the stored ratios, so nothing extra is persisted and it cannot drift from
    the merge it describes. Applied only when the composite has no saved edit, so zeroing
    the slider — which returns the render that is faithful to the metered frame — sticks.
    """
    ratios = asset.get("hdr_ratios")
    if not asset.get("hdr_paths") or not ratios:
        return params
    ratios = [float(r) for r in ratios]
    seed = seed_shadow_density(ratios, resolve_anchor(hdr_frame_paths(asset), ratios, resolve_asset_hdr(params, asset).hdr))
    if seed == 0.0:
        return params
    return replace(params, exposure=replace(params.exposure, shadow_density=seed))


def resolve_asset_hdr(params: WorkspaceConfig, asset: dict) -> WorkspaceConfig:
    """Overlay a merged frame's bracket (from the asset dict — the authoritative source)
    onto its params. A non-HDR asset gets hdr reset so a plain frame never inherits a
    leaked bracket. Session/JSON round-trips lists — coerce to tuples so the frozen config
    stays hashable."""
    paths = asset.get("hdr_paths")
    if paths:
        return replace(
            params,
            hdr=HdrConfig(
                hdr_enabled=True,
                hdr_paths=tuple(str(p) for p in paths),
                hdr_ratios=tuple(float(r) for r in asset.get("hdr_ratios") or ()),
                hdr_align=bool(asset.get("hdr_align", True)),
                hdr_anchor=str(asset.get("hdr_anchor", "") or ""),
                hdr_anchor_ev=float(asset.get("hdr_anchor_ev", ANCHOR_EV_UNSET)),
            ),
        )
    return replace(params, hdr=HdrConfig())


def resolve_asset_stitch(params: WorkspaceConfig, asset: dict) -> WorkspaceConfig:
    """Overlay a composite's stored registration (from the asset dict — the authoritative
    source) onto its params. A non-stitch asset gets stitch reset so a plain frame never
    inherits a leaked composite config. Session/JSON round-trips lists — coerce to tuples
    so the frozen config stays hashable."""
    paths = asset.get("stitch_paths")
    if paths:
        canvas = asset.get("stitch_canvas") or (0, 0)
        return replace(
            params,
            stitch=StitchConfig(
                stitch_enabled=True,
                stitch_paths=tuple(paths),
                stitch_transforms=tuple(tuple(float(v) for v in t) for t in asset.get("stitch_transforms") or ()),
                stitch_canvas=(int(canvas[0]), int(canvas[1])),
                stitch_sizes=tuple((int(s[0]), int(s[1])) for s in asset.get("stitch_sizes") or ()),
                stitch_triplets=tuple((str(t[0]), str(t[1])) for t in asset.get("stitch_triplets") or ()),
                stitch_align=bool(asset.get("stitch_align", True)),
                stitch_k1=float(asset.get("stitch_k1", 0.0)),
            ),
        )
    return replace(params, stitch=StitchConfig())


@dataclass
class FrameBatch:
    """What a change to several frames overwrote: each frame's config before it, the open frame's,
    each frame's card locks per roll, and what it changed outside the edits, such as a roll's values
    (`roll_undo` puts that back, and returns how many frames it moved that are not in `frames`).
    `after` holds what the batch wrote to each frame, and `followers` the config before and after of each frame
    that shows a push through the roll: opening one saves the pushed values into its own edit, whose state
    at the push is in `rows`."""

    label: str
    active_hash: Optional[str]
    active_before: WorkspaceConfig
    frames: Dict[str, WorkspaceConfig] = field(default_factory=dict)
    locks: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    after: Dict[str, WorkspaceConfig] = field(default_factory=dict)
    followers: Dict[str, tuple[WorkspaceConfig, WorkspaceConfig]] = field(default_factory=dict)
    rows: Dict[str, WorkspaceConfig] = field(default_factory=dict)
    roll_undo: Optional[Callable[[], Optional[int]]] = None
    automatic: bool = False  # NegPy made the change itself: `earlier` is the user's own last one, still to be undone
    earlier: Optional["FrameBatch"] = None


_AVERAGE_CHOICES = ("use_luma_average", "use_color_average", "use_cast_average")


def _undo_batch_fields(
    before: WorkspaceConfig, after: WorkspaceConfig, now: WorkspaceConfig, saved: WorkspaceConfig
) -> tuple[WorkspaceConfig, set]:
    """*now* with each field the batch changed from *before* to *after* put back, and the (section, field)
    pairs that changed again since and keep their value. A later change is one in the *saved* edit, so a
    value that only the open frame's roll and sticky overlays show is none, nor are points a render measured
    since. Returns *now* when nothing goes back."""
    sections: Dict[str, Any] = {}
    kept: set = set()
    for section in fields(WorkspaceConfig):
        old, wrote, stored = (getattr(c, section.name) for c in (before, after, saved))
        changes = {}
        for f in fields(old):
            if not f.init or rolls.same_value(getattr(old, f.name), getattr(wrote, f.name)):
                continue
            if f.name == "rotated_by_hand" and stored.rotation != wrote.rotation:
                continue  # a turn by hand since the batch keeps its mark
            if any(rolls.same_value(getattr(stored, f.name), getattr(c, f.name)) for c in (wrote, old)):
                changes[f.name] = getattr(old, f.name)  # *old* while the batch's own value is not saved yet
            else:
                kept.add((section.name, f.name))
        if changes:
            sections[section.name] = replace(getattr(now, section.name), **changes)
    points = {("process", "local_floors"), ("process", "local_ceils")}
    if kept & points and not after.process.is_local_initialized and not saved.process.lock_bounds:
        kept -= points
        old, wrote = before.process, after.process
        as_written = replace(saved.process, local_floors=wrote.local_floors, local_ceils=wrote.local_ceils)
        if as_written == wrote and saved.geometry == after.geometry:
            measured = {"local_floors": old.local_floors, "local_ceils": old.local_ceils}
        else:  # the old points no longer fit, so the frame measures again
            measured = {"local_floors": wrote.local_floors, "local_ceils": wrote.local_ceils}
        sections["process"] = replace(sections.get("process", now.process), **measured)
    return (replace(now, **sections) if sections else now), kept


def _undo_measured_bounds(before: WorkspaceConfig, now: WorkspaceConfig, undone: WorkspaceConfig) -> WorkspaceConfig:
    """*undone* without the bounds that a render since the batch measured under the batch's own settings.
    A Lock Bounds that comes back brings the bounds it held."""

    def measured_alike(a: WorkspaceConfig, b: WorkspaceConfig) -> bool:
        return same_meter_inputs(a, b) and render_path(a.process) is render_path(b.process)

    locked = undone.process.lock_bounds
    if undone is now or (now.process.lock_bounds if locked else measured_alike(now, undone)):
        return undone
    if locked or measured_alike(before, undone):
        bounds = {name: getattr(before.process, name) for name in ("local_floors", "local_ceils")}
    else:
        bounds = invalidate_local_bounds(undone.process)
    return replace(undone, process=replace(undone.process, **bounds))


def _records_batch(label: str):
    """A session method that changes several frames, recorded as one batch for undo_last_batch."""

    def wrap(method):
        @functools.wraps(method)
        def recorded(self, *args, **kwargs):
            with self.recording_batch(tr(label)):
                return method(self, *args, **kwargs)

        return recorded

    return wrap


class DesktopSessionManager(QObject):
    """
    Manages application state, file list, and configuration persistence.
    """

    state_changed = pyqtSignal()
    files_changed = pyqtSignal()  # File list additions only — does not trigger sidebar sync
    history_changed = pyqtSignal()  # Emitted when undo/redo/persist happens
    work_prints_changed = pyqtSignal()  # A named version was saved, renamed or deleted
    settings_saved = pyqtSignal()
    frame_previews_ending = pyqtSignal()  # The live config is about to become a stored edit: a preview a tool owns ends here
    slider_values_due = pyqtSignal()  # The sliders are about to show something else: one still moving sends its last value now
    active_file_changing = pyqtSignal()  # Outgoing file about to be replaced — last chance to snapshot it
    settings_copied = pyqtSignal()
    settings_pasted = pyqtSignal()
    # A view that reads styles.color_vision repaints on this.
    color_vision_changed = pyqtSignal()
    auto_thumbnail_refresh_changed = pyqtSignal(bool)
    auto_roll_average_changed = pyqtSignal(bool)
    auto_orient_new_changed = pyqtSignal(bool)
    auto_wb_new_changed = pyqtSignal(bool)
    canvas_bg_changed = pyqtSignal()
    canvas_outline_changed = pyqtSignal()
    film_strip_scrollbar_changed = pyqtSignal(bool)
    analysis_below_changed = pyqtSignal(bool)
    settings_synced = pyqtSignal(str)  # Bulk "Apply to selected" done — carries a status message
    frames_edited_offscreen = pyqtSignal(list)  # hashes whose saved edits changed without a render
    carried_turn_changed = pyqtSignal()  # frames with no edit now open turned or mirrored another way
    batch_recorded = pyqtSignal()  # a change to several frames that undo_last_batch can take back
    file_selected = pyqtSignal(str)  # Emits file path when active file changes
    session_emptied = pyqtSignal()  # Last file removed — the viewer must blank the stale frame
    _pending_brush_before: Optional[Tuple[Optional[str], WorkspaceConfig]] = None
    _committing_brush: bool = False

    @property
    def _config_dirty(self) -> bool:
        return self.state.is_dirty

    @_config_dirty.setter
    def _config_dirty(self, value: bool) -> None:
        self.state.is_dirty = value

    def __init__(self, repo: StorageRepository):
        super().__init__()
        self.repo = repo
        self.state = AppState()
        self._preview_history: Optional[Tuple[str, WorkspaceConfig]] = None
        self._pending_brush_before: Optional[Tuple[Optional[str], WorkspaceConfig]] = None
        self._committing_brush: bool = False
        self._batch: Optional[FrameBatch] = None
        self.last_batch: Optional[FrameBatch] = None
        self._search_facts: Optional[Dict[str, Dict[str, Any]]] = None
        self.asset_model = AssetListModel(self.state, self.search_facts)
        # Both signals already fire from every mutation that can change a frame's
        # searchable facts: file list changes and any settings write.
        self.files_changed.connect(self._invalidate_search_facts)
        self.settings_saved.connect(self._invalidate_search_facts)
        # is_dirty initialised to False via AppState default

        # Set by carried_crop_kept: a save inside keeps the carried crop as it was.
        self._keep_carried_crop = False
        # The turn and mirrors frames with no edit open with, as the last save left them.
        self._carried_turn: Optional[dict] = None
        # Stored Setup records by base hash, and those a capture or scan names for a path not yet hashed.
        self._scan_setups: dict[str, scan_setups.ScanSetup] = {}
        self.pending_scan_setups: dict[str, scan_setups.ScanSetup] = {}
        migrate_legacy(self.repo)
        migrate_legacy_export_destination(self.repo)
        migrate_auto_crop_sticky_row(self.repo)
        migrate_square_before_crop_sticky_row(self.repo)
        migrate_orient_after_crop_sticky_row(self.repo)
        migrate_carried_chroma_zero(self.repo)

        # Load global hardware settings
        saved_gpu = self.repo.get_global_setting("gpu_enabled")
        if saved_gpu is not None:
            self.state.gpu_enabled = bool(saved_gpu)
        set_white_model_gpu_enabled(self.state.gpu_enabled)

        saved_semantic = self.repo.get_global_setting("semantic_search_enabled")
        if saved_semantic is not None:
            self.state.semantic_search_enabled = bool(saved_semantic)

        saved_bg = self.repo.get_global_setting("canvas_bg_index")
        if saved_bg is not None:
            self.state.canvas_bg_index = int(saved_bg)
        self.state.canvas_outline = bool(self.repo.get_global_setting("canvas_outline", False))
        self.state.film_strip_scrollbar = bool(self.repo.get_global_setting("film_strip_scrollbar", True))
        self.state.analysis_below = bool(self.repo.get_global_setting("analysis_below", False))
        self.state.auto_thumbnail_refresh = bool(self.repo.get_global_setting("auto_thumbnail_refresh", False))
        self.state.auto_roll_average = bool(self.repo.get_global_setting("auto_roll_average", True))
        self.state.auto_orient_new = bool(self.repo.get_global_setting("auto_orient_new", True))
        self.state.auto_wb_new = bool(self.repo.get_global_setting("auto_wb_new", False))
        self.state.color_vision = str(self.repo.get_global_setting("color_vision", "standard") or "standard")
        self.state.zone_hover_highlight = bool(self.repo.get_global_setting("zone_hover_highlight", True))
        self.state.cursor_probe = bool(self.repo.get_global_setting("cursor_probe", False))
        style = self.repo.get_global_setting("zones_style", "false_color")
        self.state.zones_style = style if style in ZONE_STYLES else "false_color"
        self.state.canvas_info_level = int(self.repo.get_global_setting("canvas_info_level", 1) or 0) % 3

        saved_sticky_zoom = self.repo.get_global_setting("sticky_zoom")
        if saved_sticky_zoom is not None:
            self.state.sticky_zoom = bool(saved_sticky_zoom)
        saved_hints = self.repo.get_global_setting("shortcut_hints")
        if saved_hints is not None:
            self.state.shortcut_hints = bool(saved_hints)

        saved_sticky_enabled = self.repo.get_global_setting("sticky_settings_enabled")
        if saved_sticky_enabled is not None:
            self.state.sticky_settings_enabled = bool(saved_sticky_enabled)
        saved_right_click_excludes = self.repo.get_global_setting("right_click_excludes")
        if saved_right_click_excludes is not None:
            self.state.right_click_excludes = bool(saved_right_click_excludes)

        saved_guide = self.repo.get_global_setting("crop_guide")
        if saved_guide in set(CropGuide):
            self.state.crop_guide = str(saved_guide)
        saved_guide_orient = self.repo.get_global_setting("crop_guide_orientation")
        if saved_guide_orient is not None:
            self.state.crop_guide_orientation = int(saved_guide_orient) % 8

        # User-tuned Auto Density / Auto Grade targets (app-global, Set Targets dialog).
        saved_targets = self.repo.get_global_setting("exposure_targets")
        if isinstance(saved_targets, dict):
            apply_targets(saved_targets)

        saved_invert_zoom = self.repo.get_global_setting("invert_zoom_scroll")
        if saved_invert_zoom is not None:
            self.state.invert_zoom_scroll = bool(saved_invert_zoom)

        # Per-file mask hide-state (hash -> hidden indices); JSON stores sets as lists.
        saved_hidden = self.repo.get_global_setting("hidden_masks_by_hash")
        if isinstance(saved_hidden, dict):
            self.state.local_hidden_masks_by_hash = {
                h: {int(i) for i in idxs} for h, idxs in saved_hidden.items() if isinstance(idxs, list) and idxs
            }

        saved_icc_in = self.repo.get_global_setting("icc_input_path")
        if saved_icc_in and os.path.exists(saved_icc_in):
            self.state.icc_input_path = saved_icc_in
        saved_icc_out = self.repo.get_global_setting("icc_output_path")
        if saved_icc_out and os.path.exists(saved_icc_out):
            self.state.icc_output_path = saved_icc_out
        saved_monitor_override = self.repo.get_global_setting("monitor_profile_override")
        if saved_monitor_override:
            self.state.monitor_profile_override = saved_monitor_override
        saved_soft_proof = self.repo.get_global_setting("soft_proof_enabled")
        if saved_soft_proof is not None:
            self.state.soft_proof_enabled = bool(saved_soft_proof)
        saved_proof_icc = self.repo.get_global_setting("proof_icc_path")
        if saved_proof_icc and os.path.exists(saved_proof_icc):
            self.state.proof_icc_path = saved_proof_icc
        saved_intent = self.repo.get_global_setting("proof_intent")
        if saved_intent in PROOF_INTENT_LABELS:
            self.state.proof_intent = saved_intent
        for key in ("proof_black_point", "proof_paper_white", "proof_ink_black", "proof_gamut_warning", "proof_scopes"):
            saved = self.repo.get_global_setting(key)
            if saved is not None:
                setattr(self.state, key, bool(saved))
        saved_conditions = self.repo.get_global_setting("proof_conditions")
        if isinstance(saved_conditions, list):
            self.state.proof_conditions = [c for c in saved_conditions if isinstance(c, dict) and c.get("name")]

        saved_flat_output = self.repo.get_global_setting("flat_output")
        if saved_flat_output is not None:
            self.state.flat_output = bool(saved_flat_output)

        saved_linear_output = self.repo.get_global_setting("linear_output")
        if saved_linear_output is not None:
            self.state.linear_output = bool(saved_linear_output)
        for key in ("linear_apply_wb", "linear_apply_flatfield", "linear_apply_sensor", "linear_apply_lens", "linear_apply_ice"):
            val = self.repo.get_global_setting(key)
            if val is not None:
                setattr(self.state, key, bool(val))
        saved_gamma = self.repo.get_global_setting("linear_gamma_key")
        if saved_gamma is not None:
            self.state.linear_gamma_key = str(saved_gamma)
        saved_linear_fmt = self.repo.get_global_setting("linear_format")
        if saved_linear_fmt is not None:
            # "tiff_jxl" was retired because too few readers support the tag. Anyone with it
            # saved falls back to plain TIFF.
            self.state.linear_format = str(saved_linear_fmt) if saved_linear_fmt in ("tiff", "jxl") else "tiff"
        saved_jxl_effort = self.repo.get_global_setting("linear_jxl_effort")
        if saved_jxl_effort is not None:
            self.state.linear_jxl_effort = int(saved_jxl_effort)

        saved_bake_export = self.repo.get_global_setting("bake_on_export")
        if saved_bake_export is not None:
            self.state.bake_on_export = bool(saved_bake_export)

        self.state.export_presets = self.repo.load_export_presets()
        self.state.config = self.carried_config()

    def _invalidate_search_facts(self) -> None:
        self._search_facts = None

    def _drop_thumbnail(self, asset: Dict[str, Any]) -> None:
        """Forget an unloaded asset's in-memory thumbnail (the disk cache keeps it)."""
        key = asset_thumbnail_key(asset)
        self.state.thumbnails.pop(key, None)
        self.state.rendered_thumbnails.discard(key)
        self.state.stale_thumbnails.discard(key)
        self.state.embeddings.pop(asset.get("hash"), None)

    def _carry_thumbnail(self, old: Dict[str, Any], new: Dict[str, Any]) -> None:
        """Give a replacement frame the thumbnail of the frame it was made from.

        A picture that was rendered beats the quick one the background pass would make.
        """
        old_key, new_key = asset_thumbnail_key(old), asset_thumbnail_key(new)
        icon = self.state.thumbnails.get(old_key)
        if icon is None or new_key in self.state.thumbnails:
            return
        self.state.thumbnails[new_key] = icon
        for flags in (self.state.rendered_thumbnails, self.state.stale_thumbnails):
            if old_key in flags:
                flags.add(new_key)

    def search_facts(self) -> Dict[str, Dict[str, Any]]:
        """Searchable facts per asset hash, rebuilt on first use after any change.

        The saved edits come back in one query rather than one per frame, so a whole
        roll's metadata costs a single round trip on the first keystroke after a change.
        """
        if self._search_facts is None:
            files = self.state.uploaded_files
            configs = self.repo.load_file_settings_many([f["hash"] for f in files])
            self._search_facts = {f["hash"]: facts_for(f, configs.get(f["hash"])) for f in files}
        return self._search_facts

    def set_gpu_enabled(self, enabled: bool) -> None:
        """Updates and persists the hardware acceleration preference."""
        set_white_model_gpu_enabled(enabled)
        if self.state.gpu_enabled != enabled:
            self.state.gpu_enabled = enabled
            self.repo.save_global_setting("gpu_enabled", enabled)
            self.state_changed.emit()

    def set_semantic_search_enabled(self, enabled: bool) -> None:
        """Updates and persists the search-by-meaning opt-in."""
        if self.state.semantic_search_enabled != enabled:
            self.state.semantic_search_enabled = enabled
            self.repo.save_global_setting("semantic_search_enabled", enabled)
            self.state_changed.emit()

    def set_sticky_zoom(self, enabled: bool) -> None:
        """Updates and persists whether zoom carries over between images."""
        if self.state.sticky_zoom != enabled:
            self.state.sticky_zoom = enabled
            self.repo.save_global_setting("sticky_zoom", enabled)
            self.state_changed.emit()

    def set_shortcut_hints(self, enabled: bool) -> None:
        if self.state.shortcut_hints != enabled:
            self.state.shortcut_hints = enabled
            self.repo.save_global_setting("shortcut_hints", enabled)

    def set_sticky_settings_enabled(self, enabled: bool) -> None:
        """Updates and persists whether Persistent Settings applies to a fresh file."""
        if self.state.sticky_settings_enabled != enabled:
            self.state.sticky_settings_enabled = enabled
            self.repo.save_global_setting("sticky_settings_enabled", enabled)

    def set_right_click_excludes(self, enabled: bool) -> None:
        """Updates and persists whether a right-click excludes instead of opening the menu."""
        if self.state.right_click_excludes != enabled:
            self.state.right_click_excludes = enabled
            self.repo.save_global_setting("right_click_excludes", enabled)
            self.state_changed.emit()

    def set_invert_zoom_scroll(self, enabled: bool) -> None:
        """Updates and persists whether the wheel zoom direction is reversed."""
        if self.state.invert_zoom_scroll != enabled:
            self.state.invert_zoom_scroll = enabled
            self.repo.save_global_setting("invert_zoom_scroll", enabled)
            self.state_changed.emit()

    def set_canvas_bg(self, index: int) -> None:
        """Updates and persists the canvas background color index."""
        if self.state.canvas_bg_index != index:
            self.state.canvas_bg_index = index
            self.repo.save_global_setting("canvas_bg_index", index)
            self.canvas_bg_changed.emit()

    def set_canvas_outline(self, enabled: bool) -> None:
        if self.state.canvas_outline != enabled:
            self.state.canvas_outline = enabled
            self.repo.save_global_setting("canvas_outline", enabled)
            self.canvas_outline_changed.emit()

    def set_film_strip_scrollbar(self, shown: bool) -> None:
        if self.state.film_strip_scrollbar != shown:
            self.state.film_strip_scrollbar = shown
            self.repo.save_global_setting("film_strip_scrollbar", shown)
            self.film_strip_scrollbar_changed.emit(shown)

    def set_analysis_below(self, below: bool) -> None:
        if self.state.analysis_below != below:
            self.state.analysis_below = below
            self.repo.save_global_setting("analysis_below", below)
            self.analysis_below_changed.emit(below)

    def set_auto_thumbnail_refresh(self, on: bool) -> None:
        if self.state.auto_thumbnail_refresh != on:
            self.state.auto_thumbnail_refresh = on
            self.repo.save_global_setting("auto_thumbnail_refresh", on)
            self.auto_thumbnail_refresh_changed.emit(on)

    def set_auto_roll_average(self, on: bool) -> None:
        if self.state.auto_roll_average != on:
            self.state.auto_roll_average = on
            self.repo.save_global_setting("auto_roll_average", on)
            self.auto_roll_average_changed.emit(on)

    def set_auto_orient_new(self, on: bool) -> None:
        if self.state.auto_orient_new != on:
            self.state.auto_orient_new = on
            self.repo.save_global_setting("auto_orient_new", on)
            self.auto_orient_new_changed.emit(on)

    def set_auto_wb_new(self, on: bool) -> None:
        if self.state.auto_wb_new != on:
            self.state.auto_wb_new = on
            self.repo.save_global_setting("auto_wb_new", on)
            self.auto_wb_new_changed.emit(on)

    def set_color_vision(self, key: str) -> None:
        if self.state.color_vision != key:
            self.state.color_vision = key
            self.repo.save_global_setting("color_vision", key)
            self.color_vision_changed.emit()

    def set_crop_guide(self, guide: str) -> None:
        """Updates and persists the crop composition guide."""
        if self.state.crop_guide != guide:
            self.state.crop_guide = guide
            self.repo.save_global_setting("crop_guide", guide)

    def set_crop_guide_orientation(self, orientation: int) -> None:
        """Updates and persists the crop guide orientation step."""
        if self.state.crop_guide_orientation != orientation:
            self.state.crop_guide_orientation = orientation
            self.repo.save_global_setting("crop_guide_orientation", orientation)

    def save_icc_prefs(self) -> None:
        """Persists current ICC profile settings."""
        self.repo.save_global_setting("icc_input_path", self.state.icc_input_path)
        self.repo.save_global_setting("icc_output_path", self.state.icc_output_path)
        self.repo.save_global_setting("monitor_profile_override", self.state.monitor_profile_override)
        self.repo.save_global_setting("soft_proof_enabled", self.state.soft_proof_enabled)
        self.repo.save_global_setting("proof_icc_path", self.state.proof_icc_path)
        self.repo.save_global_setting("proof_intent", self.state.proof_intent)
        self.repo.save_global_setting("proof_black_point", self.state.proof_black_point)
        self.repo.save_global_setting("proof_paper_white", self.state.proof_paper_white)
        self.repo.save_global_setting("proof_ink_black", self.state.proof_ink_black)
        self.repo.save_global_setting("proof_gamut_warning", self.state.proof_gamut_warning)
        self.repo.save_global_setting("proof_scopes", self.state.proof_scopes)
        self.repo.save_global_setting("proof_conditions", self.state.proof_conditions)

    def save_export_presets(self) -> None:
        """Persists current export presets."""
        self.repo.save_export_presets(self.state.export_presets)

    def save_flat_output_prefs(self) -> None:
        """Persists the flat / linear output preferences."""
        self.repo.save_global_setting("flat_output", self.state.flat_output)
        self.repo.save_global_setting("linear_output", self.state.linear_output)
        self.repo.save_global_setting("linear_apply_wb", self.state.linear_apply_wb)
        self.repo.save_global_setting("linear_apply_flatfield", self.state.linear_apply_flatfield)
        self.repo.save_global_setting("linear_apply_sensor", self.state.linear_apply_sensor)
        self.repo.save_global_setting("linear_apply_lens", self.state.linear_apply_lens)
        self.repo.save_global_setting("linear_apply_ice", self.state.linear_apply_ice)
        self.repo.save_global_setting("linear_gamma_key", self.state.linear_gamma_key)
        self.repo.save_global_setting("linear_format", self.state.linear_format)
        self.repo.save_global_setting("linear_jxl_effort", self.state.linear_jxl_effort)

    def _apply_sticky_settings(
        self, config: WorkspaceConfig, only_global: bool = False, path: str = "", asset: Optional[dict] = None
    ) -> WorkspaceConfig:
        """
        Overlays globally persisted settings onto the config.

        Which settings carry is the user's choice, held as catalog row ids and edited in
        the Persistent Settings dialog. Two tiers:
        - only_global=True  (file has a sidecar): only GLOBAL_TIER_SECTIONS rows carry, so
          the saved edit keeps its own look.
        - only_global=False (new file, no sidecar): every chosen row carries, unless
          `sticky_settings_enabled` is off, in which case none of them do and the file
          gets bare WorkspaceConfig() defaults for every catalog field.

        The carries below are hard-coded because they are not plain config-value copies:
        the last chosen flat-field profile, the Kelvin roll-locks, the export fields with no
        catalog row, the demosaic preferences and *asset*'s Setup. They apply regardless of
        `sticky_settings_enabled`, which only gates the catalog-row overlay above.

        A film scanner *path* (film_scanner_file) takes no _CAMERA_ONLY_FIELDS and no last chosen profile.
        """
        from negpy.features.metadata.models import resolve_description_fields

        config = self._with_brush_size(config)
        sticky_export = self.repo.get_global_setting("last_export_config")
        if sticky_export:
            remainder = {k: v for k, v in sticky_export.items() if k in EXPORT_REMAINDER}
            if remainder:
                config = replace(config, export=replace(config.export, **remainder))

        if only_global:
            rows = load_sticky_rows(self.repo)
            rows = [r for r in rows if r.section in GLOBAL_TIER_SECTIONS]
        elif self.state.sticky_settings_enabled:
            rows = load_sticky_rows(self.repo)
        else:
            rows = []

        active_ff = self.repo.get_global_setting("flatfield_active_profile")
        ff_id = active_ff if active_ff and FlatFieldProfiles.get(active_ff) is not None else ""
        camera_rows = [r for r in rows if _CAMERA_ONLY_FIELDS.intersection(r.fields)]
        # Telling a Coolscan NEF from a camera NEF opens the file, so ask only when a camera setting would carry.
        if (ff_id or camera_rows) and self.film_scanner_file(path, asset):
            ff_id = ""
            rows = [r for r in rows if r not in camera_rows]
        config = self._with_known_flatfield_profile(config, ff_id)
        # Distortion left the profile for the per-image geometry; adopt a legacy value once,
        # from the frame's own profile, on frames that carry none of their own.
        own_ff = FlatFieldProfiles.get(config.flatfield.profile_id) if config.flatfield.profile_id else None
        if config.geometry.distortion_k1 == 0.0 and own_ff is not None and own_ff.k1 != 0.0:
            config = replace(config, geometry=replace(config.geometry, distortion_k1=own_ff.k1))

        # Description fields carry on their own key, so the last Description… confirm wins
        # for the roll rather than whichever frame was saved last.
        wants_desc = any("description_fields" in r.fields for r in rows)
        rows = [r for r in rows if "description_fields" not in r.fields]

        sticky_cfg = load_sticky_config(self.repo)
        if sticky_cfg is not None and not sticky_cfg.geometry.rotated_by_hand:
            rows = [r for r in rows if r.id != "geometry.rotation"]  # Auto Orient found it for that photo alone
        if sticky_cfg is not None and rows:
            config = apply_selected_fields(sticky_cfg, config, rows, by_hand=False)

        # Unset (None) inherits the sticky roll choice, then the gear-only defaults; an
        # explicit per-frame tuple is left alone.
        if config.metadata.description_fields is None:
            sticky_desc = self.repo.get_global_setting(DESCRIPTION_FIELDS_KEY) if wants_desc else None
            config = replace(
                config,
                metadata=replace(
                    config.metadata,
                    description_fields=resolve_description_fields(None, sticky_desc),
                ),
            )

        if only_global:
            return config

        # On with the last chosen profile, unless the user carries the Flat Field row itself.
        if sticky_cfg is not None and any(r.section == "flatfield" for r in rows):
            config = self._with_known_flatfield_profile(config, ff_id)
        else:
            config = replace(config, flatfield=replace(config.flatfield, profile_id=ff_id, apply=bool(ff_id)))

        return self._with_scan_setup(config, asset)

    @staticmethod
    def _with_known_flatfield_profile(config: WorkspaceConfig, fallback_id: str) -> WorkspaceConfig:
        """A frame keeps its own flat-field profile, because lights and film formats each need one.
        A profile this machine does not have counts as none and takes *fallback_id*, the last chosen."""
        if config.flatfield.profile_id and FlatFieldProfiles.get(config.flatfield.profile_id) is not None:
            return config
        return replace(config, flatfield=replace(config.flatfield, profile_id=fallback_id))

    def carried_config(self) -> WorkspaceConfig:
        """The config with no frame loaded: what the next fresh frame gets. Any persisted
        edit snapshots it as the sticky config, so it must hold the sticky values."""
        return self._apply_sticky_settings(DEFAULT_WORKSPACE_CONFIG, only_global=False)

    def _with_brush_size(self, config: WorkspaceConfig) -> WorkspaceConfig:
        """The user's brush size (BRUSH_SIZE_KEY) over the frame's own."""
        size = self.repo.get_global_setting(BRUSH_SIZE_KEY)
        if isinstance(size, bool) or not isinstance(size, (int, float)):
            return config
        size = int(round(min(HEAL_SIZE_MAX, max(HEAL_SIZE_MIN, size))))
        return replace(config, retouch=replace(config.retouch, manual_dust_size=size))

    def _with_scan_setup(self, config: WorkspaceConfig, asset: Optional[dict] = None) -> WorkspaceConfig:
        """Overlay the demosaic preferences (ALWAYS_STICKY_PROCESS) and *asset*'s Setup, a camera
        under the default light with no asset: they describe the rig, so a fresh file and a reset both take them."""
        new_process = config.process
        for legacy_key, attr in ALWAYS_STICKY_PROCESS:
            val = self.repo.get_global_setting(legacy_key)
            if val is not None:
                # No cast: the store round-trips JSON.
                new_process = replace(new_process, **{attr: val})
        setup = (
            self.scan_setup_for(asset)
            if asset
            else scan_setups.rig(scan_setups.CAMERA, scan_setups.default_light(self.repo), scan_setups.ORIGIN_FILE)
        )
        return scan_setups.with_setup(replace(config, process=new_process), setup)

    def scan_setup_for(self, asset: dict) -> "scan_setups.ScanSetup":
        """*asset*'s Setup: its stored record, the record a capture or scan named for its path, else
        read from the file and its saved edit (scan_setups.inferred). Reading stores nothing."""
        key = scan_setups.setup_key(asset.get("hash") or "")
        if key and key not in self._scan_setups:
            self._scan_setups.update(scan_setups.load(self.repo, [key]))
        if key in self._scan_setups:
            return self._scan_setups[key]
        pending = self.pending_scan_setups.get(os.path.normcase(os.path.abspath(asset.get("path") or "")))
        if pending is not None:
            return pending
        saved = self.repo.load_file_settings(asset["hash"]) if asset.get("hash") else None
        saved = saved if isinstance(saved, WorkspaceConfig) else None
        setup = scan_setups.inferred(scan_setups.capture_of(asset), saved, scan_setups.default_light(self.repo))
        if saved is None and (kept := self.repo.get_global_setting(scan_setups.ROLL_WHITE_BALANCE_KEY)) and isinstance(kept, dict):
            roll_id = rolls.frame_roll(self.repo, self.state.active_roll_id, asset)
            if roll_id in kept:
                setup = replace(setup, linear_raw=bool(kept[roll_id]))
        return setup

    def current_scan_setup(self) -> Optional["scan_setups.ScanSetup"]:
        """The open frame's Setup; None with no frame open."""
        file_hash = self.state.current_file_hash
        if not file_hash:
            return None
        asset = next((a for a in self.state.uploaded_files if a.get("hash") == file_hash), None)
        return self.scan_setup_for(asset or {"hash": file_hash, "path": self.state.current_file_path or ""})

    def store_scan_setups(self, assets: Sequence[dict]) -> None:
        """Store a Setup for each of *assets* that has none, in one transaction, so a later change
        of the default light leaves it as it is."""
        keys = {scan_setups.setup_key(a["hash"]): a for a in assets if a.get("hash")}
        missing = [k for k in keys if k not in self._scan_setups]
        if missing:
            self._scan_setups.update(scan_setups.load(self.repo, missing))
        records = {k: (self.scan_setup_for(a), a.get("path") or "") for k, a in keys.items() if k not in self._scan_setups}
        if not records:
            return
        scan_setups.save(self.repo, records)
        self._scan_setups.update({k: setup for k, (setup, _path) in records.items()})
        for a in keys.values():
            self.pending_scan_setups.pop(os.path.normcase(os.path.abspath(a.get("path") or "")), None)

    def forget_scan_setups(self) -> None:
        """Drop the cached records, after the store was cleared."""
        self._scan_setups.clear()

    def set_scan_setup(self, assets: Sequence[dict], setup: "scan_setups.ScanSetup") -> None:
        """Store *setup* for each of *assets*."""
        records = {scan_setups.setup_key(a["hash"]): (setup, a.get("path") or "") for a in assets if a.get("hash")}
        scan_setups.save(self.repo, records)
        self._scan_setups.update({k: setup for k in records})

    def inherit_scan_setup(self, composite: dict, primary: dict) -> None:
        """Give a merge or stitch with no record and no edit yet the Setup of its *primary* frame: its
        fresh hash would otherwise read as a camera under the default light."""
        if not scan_setups.load(self.repo, [composite["hash"]]) and self.repo.load_file_settings(composite["hash"]) is None:
            self.set_scan_setup([composite], self.scan_setup_for(primary))

    @contextmanager
    def carried_crop_kept(self) -> Iterator[None]:
        """Saves inside leave the carried crop (Auto Crop, rect, key) as it was. A Geometry
        reset clears one frame's placement, which is no choice about auto-crop for later scans."""
        self._keep_carried_crop = True
        try:
            yield
        finally:
            self._keep_carried_crop = False

    def _persist_sticky_settings(self, config: WorkspaceConfig) -> None:
        """Snapshot the settings a fresh file can inherit, in a single transaction.

        `last_export_config` is separate from the snapshot because EXPORT_REMAINDER — the
        export and contact-sheet output folders, ICC paths — has no catalog row to travel on.
        """
        from dataclasses import asdict

        snapshot = sticky_snapshot(config)
        snapshot["rotated_by_hand"] = not self.rotation_is_found(self.state.selected_file_idx, config)

        def keep_stored(keys: Iterable[str]) -> None:
            stored = self.repo.get_global_setting(STICKY_CONFIG_KEY)
            stored = stored if isinstance(stored, dict) else {}
            for key in keys:
                if key in stored:
                    snapshot[key] = stored[key]
                else:
                    snapshot.pop(key, None)

        if PresetStore(self.repo).owns_sensor_profile(config.process.sensor_profile):
            # A Scanlight preset's profile reaches a roll through that preset's scans. Carried
            # from here it would land on rolls scanned another way.
            keep_stored(("sensor_profile", "sensor_matrix"))
        if has_manual_crop(config.geometry) or self._keep_carried_crop:
            # A hand-drawn crop, or a reset of one, is one frame's placement: the carried crop stays as it was, whole.
            keep_stored(("crop_from_auto", "crop_rect", "crop_detect_key"))
        if self.film_scanner_file(self.state.current_file_path or ""):
            keep_stored(_CAMERA_ONLY_FIELDS)
        if is_mono(config.process):
            # The color controls a black-and-white frame hides: a value there was never seen.
            keep_stored(BW_UNUSED_LAB_FIELDS)
        self.repo.save_global_settings(
            {
                STICKY_CONFIG_KEY: snapshot,
                "last_export_config": asdict(config.export),
                "last_demosaic_preview": str(config.process.demosaic_preview),
                "last_demosaic_export": str(config.process.demosaic_export),
                BRUSH_SIZE_KEY: int(config.retouch.manual_dust_size),
            }
        )
        turning = {"geometry.rotation", "geometry.flip_horizontal", "geometry.flip_vertical"}
        turn = {row.id: selected_flat_dict(config, [row]) for row in load_sticky_rows(self.repo) if row.id in turning}
        if "geometry.rotation" in turn:
            turn["geometry.rotation"]["rotated_by_hand"] = snapshot["rotated_by_hand"]
        if turn != self._carried_turn:
            self._carried_turn = turn
            self.carried_turn_changed.emit()

    def _asset_defaults(self, config: WorkspaceConfig, asset: dict) -> WorkspaceConfig:
        """Overlay everything an asset contributes that is not an edit: what the asset *is*.

        Its film process if it is a composite (a fresh hash would otherwise take the stale
        sticky mode), which way up Auto Orient found it, its ML AWB mark, a merge's seeded
        shadow lift, and the triplet/stitch/bracket wiring — which also *clears* those on a plain frame,
        so nothing leaks between assets.

        Shared by hydration and by Reset Settings so the two cannot drift on what an asset
        contributes. They still differ on the edit itself: a fresh open starts from the
        sticky settings, a reset from bare defaults.
        """
        config = resolve_asset_process_mode(config, asset)
        config = resolve_asset_capture(config, asset, roll_decides=self._started_by_new_roll(asset))
        config = resolve_asset_upright(config, asset)
        config = resolve_asset_auto_wb(config, asset)
        config = resolve_asset_hdr_seed(config, asset)
        return resolve_asset_hdr(resolve_asset_stitch(resolve_asset_rgbscan(config, asset), asset), asset)

    def _overlay_roll_defaults(self, config: WorkspaceConfig, asset: dict, fresh: bool = False) -> WorkspaceConfig:
        """Roll-wide film, rig and scanning facts win over this frame's own saved
        value, on every card it has not locked away from the roll within this
        roll. Applied before the asset-identity overlays below, so a composite's own
        required wiring (a trichrome triplet's forced narrowband decode, a merge's
        process mode) always has the last word over a roll preference.

        Keyed on the unforked hash: a lock is about this physical frame's relationship
        to the roll, and must survive forking or unforking its edit identity.
        A *fresh* frame, one with no saved edit, also takes the roll's frame seed. A frame in
        no roll has no roll baseline to average, so an average it does not already ride is off.
        """
        roll_id = rolls.frame_roll(self.repo, self.state.active_roll_id, asset)
        if roll_id is None:
            return self._without_unbaselined_averages(config)
        if fresh and (seed := rolls.frame_seed(self.repo, roll_id)):
            if rolls.roll_start(self.repo, roll_id) is not None:
                config = self._with_roll_look(config, asset, roll_id, seed)
            config = with_frame_seed(config, seed)
        file_hash = unforked_hash(asset["hash"])
        config = rolls.resolve_roll_config(self.repo, roll_id, file_hash, config)
        return rolls.resolve_roll_baseline(self.repo, roll_id, file_hash, config)

    def _with_roll_look(self, config: WorkspaceConfig, asset: dict, roll_id: str, seed: dict) -> WorkspaceConfig:
        """*config* with the look a New Roll plan put in *seed*. The roll's film goes first, because a
        switch of Film Mode moves the defaults that the look then sets. The frame's own Setup goes last,
        because one roll can hold frames of both lights."""
        defaults = rolls.roll_defaults(self.repo, roll_id)
        config = with_film_fields(config, {f: defaults[f] for f in rolls.card_fields("film") if f in defaults})
        plan = new_roll.started_plan(self.repo, roll_id)
        rows = [r for r in LOOK_ROWS if all(f in seed for f in r.fields)]
        if plan is not None and plan.settings.look == new_roll.LOOK_DEFAULTS:
            config = new_roll.with_default_look(config)
        elif rows:
            look = preset_config({f: seed[f] for f in ("tone_version", *(f for r in rows for f in r.fields)) if f in seed})
            config = apply_selected_fields(look, config, rows)
        return scan_setups.with_setup(config, self.scan_setup_for(asset))

    def _started_by_new_roll(self, asset: dict) -> bool:
        roll_id = rolls.frame_roll(self.repo, self.state.active_roll_id, asset)
        return roll_id is not None and rolls.roll_start(self.repo, roll_id) is not None

    @staticmethod
    def _without_unbaselined_averages(config: WorkspaceConfig) -> WorkspaceConfig:
        """Use Average off where nothing saved backs it: Luma and Color without a baseline, Cast
        without a neutral axis. The render ignores such an average, so no pixel changes."""
        proc = config.process
        off = {}
        if not proc.is_locked_initialized:
            off.update({k: False for k in ("use_luma_average", "use_color_average") if getattr(proc, k)})
        if proc.use_cast_average and proc.locked_neutral_axis is None:
            off["use_cast_average"] = False
        return replace(config, process=replace(proc, **off)) if off else config

    def load_edit_from_sidecar(self, path: str) -> bool:
        """Replace the active frame's edit with the sidecar at *path*, as an undoable
        history step. Like a work print, its own values beat the roll's, so diverged cards
        lock. False when the file is not a readable sidecar."""
        idx = self.state.selected_file_idx
        if not 0 <= idx < len(self.state.uploaded_files):
            return False
        saved = read_sidecar(path)
        if saved is None:
            return False
        asset = self.state.uploaded_files[idx]
        config = self._apply_sticky_settings(saved, only_global=True, path=asset["path"])
        before = self.state.config
        self.update_config(resolve_asset_hdr(resolve_asset_stitch(resolve_asset_rgbscan(config, asset), asset), asset), persist=True)
        self.relock_diverged_cards(before)
        return True

    def _hydrate_asset_config(self, asset: dict) -> WorkspaceConfig:
        """Build an asset's effective config."""
        saved_config = load_or_promote(
            self.repo,
            asset["hash"],
            asset["path"],
            half=int(asset.get("half") or 0),
            composite=bool(asset.get("hdr_paths") or asset.get("stitch_paths")),
            forked="#roll:" in asset["hash"],
        )
        if saved_config is not None:
            # A saved edit keeps its own process mode and shadow lift, which are the user's
            # now, so only the wiring overlays apply.
            config = self._overlay_roll_defaults(self._apply_sticky_settings(saved_config, only_global=True, path=asset["path"]), asset)
            # The saved bounds were measured under the row's own values.
            if not same_meter_inputs(config, saved_config):
                config = replace(config, process=replace(config.process, **invalidate_local_bounds(config.process)))
            return resolve_asset_hdr(resolve_asset_stitch(resolve_asset_rgbscan(config, asset), asset), asset)
        # Sticky settings include the global process mode, which a composite must not take over
        # the mode of the frames it was built from. _asset_defaults applies after.
        #
        # Not a bare WorkspaceConfig(): only this config holds the shipped autocrop fields, and the
        # print/transfer curves are an identity at it (transfer_grade_ref, test_transparency_transfer.py).
        config = self._apply_sticky_settings(DEFAULT_WORKSPACE_CONFIG, only_global=False, path=asset["path"], asset=asset)
        config = self._with_read_film(config, asset)
        config = self._overlay_roll_defaults(self._with_capture_facts(config, asset["path"]), asset, fresh=True)
        config = with_ice_default(self._asset_defaults(config, asset), asset["path"])
        return config if self._roll_sets_positive(asset) else with_scanner_positive_default(config, asset["path"])

    def _with_read_film(self, config: WorkspaceConfig, asset: dict) -> WorkspaceConfig:
        """*config* in the Film Mode that a reading found for *asset*'s roll, or for the frames in no roll beside it."""
        roll_id = rolls.frame_roll(self.repo, self.state.active_roll_id, asset)
        read = self.state.loose_film.get(asset["hash"]) if roll_id is None else rolls.film_read(self.repo, roll_id)
        return with_scanner_positive_default(with_process_mode(config, read), asset["path"]) if read else config

    def _with_capture_facts(self, config: WorkspaceConfig, path: str) -> WorkspaceConfig:
        """A fresh frame's scanned roll name, frame number, Film Mode and crop ratio. A saved edit
        already holds its own. Applied before the roll's defaults, so a value set on the roll wins."""
        mode, film_format = scan_film(self.repo, path)
        if mode is not None:
            config = with_process_mode(config, mode)
        if (ratio := film_format_crop_ratio(film_format)) is not None:
            config = replace(config, geometry=replace(config.geometry, autocrop_ratio=AspectRatio(ratio)))
        roll, frame = capture_facts(self.repo, path)
        if not roll and frame is None:
            return config
        meta = config.metadata
        return replace(
            config,
            metadata=replace(
                meta, capture_roll=roll or meta.capture_roll, capture_frame=frame if frame is not None else meta.capture_frame
            ),
        )

    def film_scanner_file(self, path: str, asset: Optional[dict] = None) -> bool:
        """*path* is not a camera RAW, or its frame's Setup (*asset*, else the loaded frame at *path*)
        says Film Scanner. A pick of Camera does not cover a TIFF: camera-only settings act only on a RAW decode."""
        if not path:
            return False
        if is_scanned_positive_source(path):
            return True
        if asset is None:
            asset = next((a for a in self.state.uploaded_files if a.get("path") == path), None)
        return asset is not None and self.scan_setup_for(asset).capture == scan_setups.SCANNER

    def _roll_sets_positive(self, asset: dict) -> bool:
        """The frame's roll holds a Positive value on its Film card, which beats the scanner default."""
        roll_id = rolls.frame_roll(self.repo, self.state.active_roll_id, asset)
        return roll_id is not None and "positive_source" in rolls.roll_defaults(self.repo, roll_id)

    def config_for_asset(self, asset: dict) -> WorkspaceConfig:
        """Return an asset's hydrated config without changing the active session state.

        Saved DB/path/sidecar edits retain their per-file settings and receive only
        global overlays. Fresh assets start from clean defaults plus sticky workflow
        preferences. RGB-scan paths always come from the asset itself.
        """
        return self._hydrate_asset_config(asset)

    def stored_process_mode(self, asset: dict) -> str:
        """The film process already decided for an asset, or "" when nothing has decided.

        A composite's inherited mode, else a saved edit's. Deliberately not the sticky
        global: that is a guess about the next file, and a caller asking this question
        wants to know whether an answer exists, not to be handed the last roll's default.
        """
        return str(asset["process_mode"]) if asset.get("process_mode") else self.stored_mode_and_orientation(asset)[0]

    def opening_process_mode(self, asset: dict) -> str:
        """The film process the frame opens with: the decided one, else its roll's or the carried Film Mode."""
        return self.stored_process_mode(asset) or str(self.config_for_asset(asset).process.process_mode)

    def stored_mode_and_orientation(self, asset: dict) -> Tuple[str, Tuple[int, bool, bool]]:
        """stored_process_mode, and how the frame stands: by its saved edit, else by the way up Auto Orient
        found. A mirror carried to a frame with no edit is not seen.

        Cheaper than config_for_asset on purpose — the filmstrip asks it once per frame of
        a roll, and a full hydration would read every sticky global that many times.
        """
        saved = load_or_promote(
            self.repo,
            asset["hash"],
            asset["path"],
            half=int(asset.get("half") or 0),
            composite=bool(asset.get("hdr_paths") or asset.get("stitch_paths")),
            forked="#roll:" in asset["hash"],
        )
        mode = asset.get("process_mode") or (saved.process.process_mode if saved is not None else "")
        return str(mode), (int(asset.get("upright") or 0) % 4, False, False) if saved is None else orientation_key(saved.geometry)

    def save_open_frame(self) -> None:
        """Save the open frame's edit before it leaves the canvas, but only one the user made."""
        self.commit_brush_size()
        if not self.state.current_file_hash:
            return
        self.end_frame_previews()
        self._commit_preview()
        if self._config_dirty:
            self.repo.save_file_settings(self.state.current_file_hash, self.state.config, file_path=self.state.current_file_path or "")
            self.settings_saved.emit()
        # Re-entry resumes at the top stored step, so the live config must be that step.
        if 0 < self.state.undo_index == self.state.max_history_index:
            self.repo.save_history_step(self.state.current_file_hash, self.state.undo_index, self.state.config)

    def select_file(self, index: int, selection_override: Optional[List[int]] = None) -> None:
        """
        Changes active file and hydrates state from repository.
        """
        if 0 <= index < len(self.state.uploaded_files):
            self.save_open_frame()
            if self.state.current_file_hash:
                self.active_file_changing.emit()
            self._config_dirty = False

            file_info = self.state.uploaded_files[index]
            self.state.selected_file_idx = index
            self.state.selected_indices = selection_override if selection_override is not None else [index]
            self.state.current_file_path = file_info["path"]
            self.state.current_file_hash = file_info["hash"]

            # Read source EXIF for metadata display
            from negpy.infrastructure.loaders.helpers import read_exif_from_file

            exif = read_exif_from_file(file_info["path"])
            if exif:
                self.state.source_exif[file_info["hash"]] = exif
            elif file_info["hash"] in self.state.source_exif:
                del self.state.source_exif[file_info["hash"]]

            # Restore history state for file
            self.state.undo_index = self.repo.get_max_history_index(file_info["hash"])
            self.state.max_history_index = self.state.undo_index

            self.state.config = self._hydrate_asset_config(file_info)

            self.file_selected.emit(file_info["path"])
            self.state_changed.emit()
            self._persist_session()

    def update_selection(self, indices: List[int]) -> None:
        """Updates the list of currently selected indices."""
        self.state.selected_indices = indices
        self.state_changed.emit()

    def toggle_mark(self, mark: str) -> None:
        """Triage marks: 'keeper' or 'excluded' (reject), mutually exclusive per
        frame. Targets the multi-selection (else the active frame); a block clears
        only when every target already has the mark. Kept out of WorkspaceConfig so
        Ctrl+Z never unmarks a frame."""
        if mark not in ("keeper", "excluded"):
            return
        state = self.state
        targets = [i for i in (state.selected_indices or [state.selected_file_idx]) if 0 <= i < len(state.uploaded_files)]
        if not targets:
            return
        other = "excluded" if mark == "keeper" else "keeper"
        set_all = not all(state.uploaded_files[i].get(mark) for i in targets)
        # Read before the refresh: under a mark filter the marked frame leaves the view.
        row = self.asset_model.actual_to_display(targets[0])
        advance_to = None
        if (
            set_all
            and len(targets) == 1
            and 0 <= row < self.asset_model.rowCount() - 1
            and self.repo.get_global_setting("advance_after_mark", False)
        ):
            advance_to = self.asset_model.display_to_actual(row + 1)
        for i in targets:
            f = state.uploaded_files[i]
            f[mark] = set_all
            if set_all:
                f[other] = False
            self.repo.save_file_mark(unforked_hash(f["hash"]), mark if set_all else None, file_path=f.get("path", ""))
        self.asset_model.refresh()
        self.files_changed.emit()
        if advance_to is not None:
            self.select_file(advance_to)

    def _stamp_scenes(self) -> None:
        """Marks each loaded frame with its scene, ``(ordinal, scene_id, name)``, or its found scene,
        ``(ordinal, index, name)`` numbered on from the scenes. Found scenes of another roll drop."""
        roll_id = self.state.active_roll_id
        by_hash = rolls.scene_by_hash(self.repo, roll_id)
        self.state.found_scenes = [s for s in self.state.found_scenes if s["roll"] == roll_id]
        first = len(rolls.roll_scenes(self.repo, roll_id)) + 1
        found = {h: (first + k, k, s["name"]) for k, s in enumerate(self.state.found_scenes) for h in s["hashes"]}
        for f in self.state.uploaded_files:
            for key, hit in (("scene", by_hash.get(unforked_hash(f["hash"]))), ("found_scene", found.get(f["hash"]))):
                if hit:
                    f[key] = hit
                else:
                    f.pop(key, None)

    def _stamp_averages(self, hashes: Optional[Collection[str]] = None) -> bool:
        """Marks each loaded frame (or each of *hashes*) that uses the roll average, ``average`` "on"
        or "outlier", for the Film Strip. True when a mark changed."""
        files = [f for f in self.state.uploaded_files if hashes is None or f["hash"] in hashes]
        saved = self.repo.load_file_settings_many([f["hash"] for f in files])
        # The roll's Use Average default reaches every frame that has not locked Roll Analysis,
        # a saved edit included, as hydration lays it over the edit.
        defaults = rolls.roll_defaults(self.repo, self.state.active_roll_id) if self.state.active_roll_id else {}
        roll_rides = any(rolls.config_value(defaults[k]) for k in rolls.card_fields("baseline") if k in defaults)
        changed = False
        for f in files:
            if f["hash"] == self.state.current_file_hash:
                process = self.state.config.process
            elif f["hash"] in saved:
                process = (self._overlay_roll_defaults(saved[f["hash"]], f) if roll_rides else saved[f["hash"]]).process
            elif roll_rides:
                process = self.config_for_asset(f).process
            else:
                process = None
            mark = None
            if process is not None and (process.use_luma_average or process.use_color_average or process.use_cast_average):
                mark = "outlier" if rolls.frame_is_outlier(self.repo, process, f["hash"]) else "on"
            if mark != f.get("average"):
                changed = True
                if mark:
                    f["average"] = mark
                else:
                    f.pop("average", None)
        return changed

    def _stamp_capture_modes(self) -> None:
        """Marks each loaded single-file frame that a Blend or Single Exposure capture shot, ``capture``."""
        modes = capture_modes(self.repo, [f["path"] for f in self.state.uploaded_files if f.get("path")])
        for f in self.state.uploaded_files:
            mode = modes.get(f.get("path", ""))
            if mode:
                f["capture"] = mode
            else:
                f.pop("capture", None)

    def _stamp_upright(self) -> None:
        """Marks each loaded frame Auto Orient looked at with the rotation it found, ``upright``: None when it could not tell."""
        files = [f for f in self.state.uploaded_files if f.get("hash")]
        found = self.repo.load_upright_turns([unforked_hash(f["hash"]) for f in files])
        for f in files:
            key = unforked_hash(f["hash"])
            if key in found:
                f["upright"] = found[key]
            else:
                f.pop("upright", None)

    def store_upright(self, found: Dict[str, Optional[int]]) -> None:
        """Remember Auto Orient's {asset hash: rotation, or None when it could not tell}, so it looks at
        no photo twice. A frame with no saved edit opens that way up from now on."""
        if found:
            rows = {unforked_hash(h): rotation for h, rotation in found.items()}
            trichromes = {unforked_hash(f["hash"]) for f in self.state.uploaded_files if is_plain_triplet(f)}
            rows |= {trichrome_doubt(h): None for h in trichromes & rows.keys()}
            self.repo.save_upright_turns(rows)
            self._stamp_upright()

    def _stamp_auto_wb(self) -> None:
        """Marks each loaded frame that has an ML AWB mark with it, ``auto_wb``: (on, film contrast)."""
        files = [f for f in self.state.uploaded_files if f.get("hash")]
        found = self.repo.load_auto_wb_marks([unforked_hash(f["hash"]) for f in files])
        for f in files:
            mark = found.get(unforked_hash(f["hash"]))
            if mark is None:
                f.pop("auto_wb", None)
            else:
                f["auto_wb"] = mark

    def store_auto_wb(self, marks: Dict[str, Optional[tuple]]) -> None:
        """Remember {asset hash: (on, film contrast)} for frames with no saved edit, which open that way from now
        on. None forgets a mark."""
        rows = {unforked_hash(h): mark for h, mark in marks.items()}
        self.repo.delete_auto_wb_marks([h for h, mark in rows.items() if mark is None])
        self.repo.save_auto_wb_marks({h: mark for h, mark in rows.items() if mark is not None})
        self._stamp_auto_wb()

    def stand_upright(self, file_hash: str, upright: int) -> None:
        """Turn a photo to the way up that Auto Orient's first look found (*upright*, as in resolve_asset_upright).
        Its saved edit, its undo steps and the last batch's copies of it all turn alike, so the turn is no edit:
        Undo, Redo and Undo Last Batch go on as if the photo had come in upright. A copy turned by hand stays."""

        def turned(config: WorkspaceConfig) -> WorkspaceConfig:
            return config if config.geometry.rotated_by_hand else resolve_asset_upright(config, {"upright": upright})

        # A roll's own edit was split off while the photo waited, so the shared one waited too.
        for key in {file_hash, unforked_hash(file_hash)}:
            self.repo.rewrite_edits(key, turned)
        batch = self.last_batch
        while batch is not None:
            for configs in (batch.frames, batch.after):
                if file_hash in configs:
                    configs[file_hash] = turned(configs[file_hash])
            if batch.active_hash == file_hash:
                batch.active_before = turned(batch.active_before)
            batch = batch.earlier
        if file_hash == self.state.current_file_hash:
            if self._preview_history is not None and self._preview_history[0] == file_hash:
                self._preview_history = (file_hash, turned(self._preview_history[1]))
            if self._pending_brush_before is not None and self._pending_brush_before[0] == file_hash:
                self._pending_brush_before = (file_hash, turned(self._pending_brush_before[1]))
            self.state.config = turned(self.state.config)

    def refresh_unsure_frames(self) -> None:
        """Lists the frames again after an Auto Orient run, when the strip shows the ones it was not sure
        about. This can open another frame, so it comes after every write to the open one."""
        if self.asset_model.sheet_filter == "unsure":
            self.asset_model.refresh()
            self.files_changed.emit()

    def refresh_capture_marks(self) -> None:
        self._stamp_capture_modes()
        self.asset_model.refresh()
        self.files_changed.emit()

    def refresh_average_marks(self, hashes: Optional[Collection[str]] = None) -> None:
        changed = self._stamp_averages(hashes)
        if self._stamp_own_cards() or changed:
            self.asset_model.refresh()
            self.files_changed.emit()

    def refresh_own_marks(self) -> None:
        """Re-reads which loaded frames keep their own value on a Roll-tab card."""
        if self._stamp_own_cards():
            self.asset_model.refresh()
            self.files_changed.emit()

    def _stamp_own_cards(self) -> bool:
        """Stamps each loaded frame with the cards it locks away from the active roll, ``own_cards``,
        for the Film Strip. True when a mark changed."""
        entry = rolls.roll_for_id(self.repo, self.state.active_roll_id) if self.state.active_roll_id else None
        overrides = (entry or {}).get("frame_overrides", {})
        changed = False
        for f in self.state.uploaded_files:
            own = tuple(sorted(overrides.get(unforked_hash(f["hash"]), ())))
            if own != f.get("own_cards", ()):
                changed = True
                if own:
                    f["own_cards"] = own
                else:
                    f.pop("own_cards", None)
        return changed

    def refresh_scene_marks(self) -> None:
        """Re-reads the active roll's scenes onto the loaded frames after a scene edit."""
        self._stamp_scenes()
        self._stamp_averages()
        self._stamp_capture_modes()
        self.asset_model.refresh()
        self.files_changed.emit()

    def selection_is_open_frame(self) -> bool:
        """True when an action targets the open frame alone: nothing is selected, or the open
        frame is the whole selection. A Light Table click selects a frame without opening it,
        so a single selected frame can be another one."""
        selected = self.state.selected_indices
        return not selected or list(selected) == [self.state.selected_file_idx]

    def _scope_indices(self, scope: str) -> List[int]:
        """Frames a scoped apply targets: "roll" (every visible frame) or "selection".
        A hidden frame is never a target: a filename filter is a non-destructive view."""
        ordered = self.asset_model.visible_actual_indices_ordered()
        if scope == "roll":
            return ordered
        visible = set(ordered)
        return [i for i in self.state.selected_indices if i in visible]

    @_records_batch(mark("Apply to Frames"))
    def sync_selected_settings(self, rows, bounds_flags: tuple[bool, bool] = (False, False), scope: str = "selection") -> int:
        """
        Apply the active frame's chosen settings to other frames. Returns the count changed.

        rows:         SettingRows (from the granular picker) to copy from the source.
        bounds_flags: (luma, color) roll-baseline axes to broadcast; these need the
                      source's rendered bounds, not a config field.
        scope:        "selection" (the multi-selected frames) or "roll" (all loaded frames).
        """
        rows = list(rows)
        luma, color = bounds_flags
        if self.state.selected_file_idx == -1 or not (rows or luma or color):
            return 0

        source_config = self.state.config

        src_bounds = None
        if luma or color:
            src_bounds = _source_effective_bounds(source_config.process)
            if src_bounds is None:
                self.settings_synced.emit(tr("Render the source frame before syncing bounds"))
                return 0
            # A source riding a baseline passes that baseline on, so its origin goes with it.
            rides = src_bounds == (source_config.process.locked_floors, source_config.process.locked_ceils)
            src_source = source_config.process.baseline_source if rides else f"frame:{os.path.basename(self.state.current_file_path or '')}"

        target_indices = self._scope_indices(scope)
        self._paste_white_balance(
            source_config,
            rows,
            [
                self.state.uploaded_files[i]
                for i in target_indices
                if i != self.state.selected_file_idx and 0 <= i < len(self.state.uploaded_files)
            ],
        )

        count = 0
        changed_hashes: list[str] = []
        for idx in target_indices:
            if idx == self.state.selected_file_idx or not (0 <= idx < len(self.state.uploaded_files)):
                continue
            target_hash = self.state.uploaded_files[idx]["hash"]
            target_config = self.config_for_asset(self.state.uploaded_files[idx])
            target_path = self.state.uploaded_files[idx]["path"]
            synced = apply_selected_fields(source_config, target_config, rows)
            if src_bounds is not None:
                floors, ceils = src_bounds
                changes: dict = {"locked_floors": floors, "locked_ceils": ceils, "baseline_source": src_source}
                if luma:
                    changes["use_luma_average"] = True
                if color:
                    changes["use_color_average"] = True
                synced = replace(synced, process=replace(synced.process, **changes))
            self.push_external_history(target_hash, target_config, synced)
            self.repo.save_file_settings(target_hash, synced, file_path=target_path)
            self._lock_diverged_cards(self.state.uploaded_files[idx], synced, target_config, applied=_row_fields(rows))
            changed_hashes.append(target_hash)
            count += 1

        if count:
            settings = count_of(len(rows) + int(luma) + int(color), "setting")
            if scope == "roll":
                msg = tr("{value} applied to the whole roll ({value1})", value=settings, value1=count_of(count, "frame"))
            else:
                msg = tr("{value} applied to {value1}", value=settings, value1=count_of(count, "frame"))
            self.settings_synced.emit(msg)
            self.settings_saved.emit()
            self.frames_edited_offscreen.emit(changed_hashes)
        return count

    def carried_rows(self) -> list:
        """The catalog rows a fresh frame takes from the carried settings. Description fields
        carry on their own key, which only the Description… dialog writes; a film scanner
        as the next scan's source carries no camera-only rows."""
        if not self.state.sticky_settings_enabled:
            return []
        rows = [r for r in load_sticky_rows(self.repo) if "description_fields" not in r.fields]
        if scan_setups.next_capture(self.repo) == scan_setups.SCANNER:
            rows = [r for r in rows if not _CAMERA_ONLY_FIELDS.intersection(r.fields)]
        return rows

    def apply_preset_to_carried(self, source: WorkspaceConfig, rows) -> int:
        """With no frame open, overlay a preset's carried rows onto the carried settings.
        The persist keeps some stored values (see _persist_sticky_settings), so the count is
        read back from what the next file gets. Returns the number of rows that took."""
        if self.state.current_file_hash:
            self.settings_synced.emit(tr("A frame opened, so the preset did not apply. Apply it again."))
            return 0
        carried = {r.id for r in self.carried_rows()}
        rows = list({r.id: r for r in rows if r.id in carried}.values())
        if not rows:
            return 0
        self.update_config(apply_selected_fields(source, self.state.config, rows), persist=True, render=False)
        self.state.config = self.carried_config()

        def values(config: WorkspaceConfig, row) -> dict:
            return {k: v for k, v in selected_flat_dict(config, [row]).items() if k != "tone_version"}  # never carried

        took = [r for r in rows if values(self.state.config, r) == values(source, r)]
        kept = len(rows) - len(took)
        if not took:
            msg = tr("The preset changed nothing. {kept} {kept_noun} kept the carried value.", kept=kept, kept_noun=plural(kept, "setting"))
        elif kept:
            msg = tr(
                "Preset applied: {n} {noun} for the next file you open. {kept} {kept_noun} kept the carried value.",
                n=len(took),
                noun=plural(len(took), "setting"),
                kept=kept,
                kept_noun=plural(kept, "setting"),
            )
        else:
            msg = tr("Preset applied: {n} {noun} for the next file you open", n=len(took), noun=plural(len(took), "setting"))
        self.settings_synced.emit(msg)
        self.state_changed.emit()
        return len(took)

    @_records_batch(mark("Apply Settings"))
    def apply_preset_fields(
        self,
        source: WorkspaceConfig,
        rows,
        scope: str = "current",
        finish: Optional[Callable[[WorkspaceConfig], WorkspaceConfig]] = None,
        label: str = tr("Preset applied"),
    ) -> int:
        """Overlay a preset's rows onto the current frame, the selection or the visible roll; the
        active frame is a target too. `finish` runs on each overlaid config, for fields outside
        the catalog. Returns frames changed."""
        rows = list(rows)
        if not (rows or finish) or self.state.selected_file_idx == -1:
            return 0

        if scope in ("roll", "selection"):
            target_indices = self._scope_indices(scope)
        else:
            target_indices = [self.state.selected_file_idx]
        # The open frame last: once it is saved, a frame with no edit takes its new mirror.
        target_indices = sorted(target_indices, key=lambda i: i == self.state.selected_file_idx)

        count = 0
        changed_hashes: list[str] = []
        for idx in target_indices:
            if not (0 <= idx < len(self.state.uploaded_files)):
                continue
            if idx == self.state.selected_file_idx:
                before = self.state.config
                overlaid = apply_selected_fields(source, before, rows)
                self.update_config(finish(overlaid) if finish else overlaid, persist=True, render=False)
                self.relock_diverged_cards(before, applied=_row_fields(rows))
                count += 1
                continue
            target_hash = self.state.uploaded_files[idx]["hash"]
            target_config = self.config_for_asset(self.state.uploaded_files[idx])
            synced = apply_selected_fields(source, target_config, rows)
            if finish:
                synced = finish(synced)
            self.push_external_history(target_hash, target_config, synced)
            self.repo.save_file_settings(target_hash, synced, file_path=self.state.uploaded_files[idx]["path"])
            self._lock_diverged_cards(self.state.uploaded_files[idx], synced, target_config, applied=_row_fields(rows))
            changed_hashes.append(target_hash)
            count += 1

        if count:
            n = len(rows) + int(finish is not None)
            noun = plural(n, "setting")
            self.settings_synced.emit(
                tr(
                    "{label}: {n} {noun} to {count} {frame_word}",
                    label=label,
                    n=n,
                    noun=noun,
                    count=count,
                    frame_word=plural(count, "frame"),
                )
            )
            self.settings_saved.emit()
            if changed_hashes:
                self.frames_edited_offscreen.emit(changed_hashes)
        return count

    def assign_sequential_frame_numbers(self, start: int, step: int, direction: str, scope: str, skip_rejected: bool = False) -> int:
        """Assign a running capture-frame number to the selection or the whole (visible)
        roll, in film order. The first frame gets `start` and each later one adds `step`
        (subtracts it when descending). The active frame is a target too, so it runs through
        update_config like a normal edit; the rest are written offscreen, each with an undo
        step. When `skip_rejected` is set, rejected (excluded) frames leave the run and the
        numbers fill the frames that remain. Returns the frames changed."""
        if self.state.selected_file_idx == -1:
            return 0
        if scope == "roll":
            target_indices = self.asset_model.visible_actual_indices_ordered()
        else:
            # The active frame is the one the user is looking at, so it is always a target
            # even when the multi-selection was built without it (a Ctrl-toggle range).
            indices = set(self.state.selected_indices)
            indices.add(self.state.selected_file_idx)
            # Number visible, selected frames in Film Strip display order; a selected
            # frame a filter hid stays a target, after the visible ones, in index order.
            visible = self.asset_model.visible_actual_indices_ordered()
            visible_set = set(visible)
            target_indices = [i for i in visible if i in indices]
            target_indices += sorted(i for i in indices if i not in visible_set)
        if skip_rejected:
            target_indices = [
                i for i in target_indices if 0 <= i < len(self.state.uploaded_files) and not self.state.uploaded_files[i].get("excluded")
            ]
        n_frames = len(target_indices)
        if n_frames == 0:
            return 0
        values = [start - i * step if direction == "desc" else start + i * step for i in range(n_frames)]
        count = 0
        changed_hashes: list[str] = []
        for idx, value in zip(target_indices, values):
            if not (0 <= idx < len(self.state.uploaded_files)):
                continue
            asset = self.state.uploaded_files[idx]
            target_hash = asset["hash"]
            if idx == self.state.selected_file_idx:
                new = replace(self.state.config, metadata=replace(self.state.config.metadata, capture_frame=value))
                self.update_config(new, persist=True, render=False)
                count += 1
                continue
            old = self.repo.load_file_settings(target_hash) or self.config_for_asset(asset)
            new = replace(old, metadata=replace(old.metadata, capture_frame=value))
            self.push_external_history(target_hash, old, new)
            self.repo.save_file_settings(target_hash, new, file_path=asset["path"])
            changed_hashes.append(target_hash)
            count += 1
        if count:
            self.settings_saved.emit()
            self.settings_synced.emit(tr("Assigned {count} sequential frame numbers", count=count))
            if changed_hashes:
                self.frames_edited_offscreen.emit(changed_hashes)
        return count

    @_records_batch(mark("Assign Capture Times"))
    def assign_capture_times(self, changes: Dict[str, Dict[str, Any]]) -> int:
        """Write Assign Capture Times results: metadata fields per frame, keyed by file hash.
        The active frame goes through update_config. The others are saved without a render, each
        with undo steps, and every frame locks the cards on which it now differs from the roll."""
        count = 0
        changed_hashes: list[str] = []
        for idx, asset in enumerate(self.state.uploaded_files):
            fields = changes.get(asset.get("hash", ""))
            if not fields:
                continue
            if idx == self.state.selected_file_idx:
                before = self.state.config
                self.update_config(replace(before, metadata=replace(before.metadata, **fields)), persist=True, render=False)
                self.relock_diverged_cards(before)
            else:
                old = self.config_for_asset(asset)
                new = replace(old, metadata=replace(old.metadata, **fields))
                self.push_external_history(asset["hash"], old, new)
                self.repo.save_file_settings(asset["hash"], new, file_path=asset["path"])
                self._lock_diverged_cards(asset, new, old)
                changed_hashes.append(asset["hash"])
            count += 1
        if count:
            self.settings_saved.emit()
            self.settings_synced.emit(tr("Capture times assigned to {value}", value=count_of(count, "frame")))
            if changed_hashes:
                self.frames_edited_offscreen.emit(changed_hashes)
        return count

    @_records_batch(mark("Reset Frames"))
    def reset_roll_settings(self, scope: str = "roll") -> int:
        """Reset every frame in scope to its own asset defaults, same as Reset Settings
        but for many frames. Each frame keeps what it *is* (_asset_defaults).
        scope is "roll" (every visible frame) or "selection" (the file-list selection)."""
        if self.state.selected_file_idx == -1:
            return 0
        target_indices = self._scope_indices(scope)
        count = 0
        changed_hashes: list[str] = []
        for idx in target_indices:
            if not (0 <= idx < len(self.state.uploaded_files)):
                continue
            asset = self.state.uploaded_files[idx]
            # Read before the reset unlocks the cards, which makes the frame resolve to the roll.
            target_config = self.config_for_asset(asset)
            self._note_card_locks(asset)
            defaults = self._reset_frame(asset)
            if idx == self.state.selected_file_idx:
                self.update_config(defaults, persist=True, render=False)
            else:
                target_hash = asset["hash"]
                self.push_external_history(target_hash, target_config, defaults)
                self.repo.save_file_settings(target_hash, defaults, file_path=asset["path"])
                changed_hashes.append(target_hash)
            count += 1
        if count:
            self.settings_synced.emit(tr("Reset {count} {frame_word} to defaults", count=count, frame_word=plural(count, "frame")))
            self.settings_saved.emit()
            if changed_hashes:
                self.frames_edited_offscreen.emit(changed_hashes)
        return count

    def _turn_selected_frames(self, turn: Callable[[WorkspaceConfig], WorkspaceConfig]) -> List[str]:
        """Applies *turn* to every selected frame but the open one, each from its own geometry.
        Returns the thumbnail keys touched, so the caller can invalidate them."""
        if self.selection_is_open_frame():
            return []

        touched_keys = []
        # Two open paths sharing a content hash share an edit row, which must turn only once.
        seen_hashes = {self.state.current_file_hash}
        for idx in self.state.selected_indices:
            if idx == self.state.selected_file_idx or not (0 <= idx < len(self.state.uploaded_files)):
                continue
            asset = self.state.uploaded_files[idx]
            target_hash = asset["hash"]
            if target_hash in seen_hashes:
                continue
            seen_hashes.add(target_hash)
            target_config = self.config_for_asset(asset)
            new_config = turn(target_config)
            self.push_external_history(target_hash, target_config, new_config)
            self.repo.save_file_settings(target_hash, new_config, file_path=asset["path"])
            touched_keys.append(asset_thumbnail_key(asset))
        return touched_keys

    def rotate_selected_frames(self, direction: int, active_included: bool = True) -> List[str]:
        """Rotates the other selected frames by a quarter-turn. `active_included` only affects the
        count in the status message."""
        touched_keys = self._turn_selected_frames(lambda config: hand_rotated_config(config, direction))
        if touched_keys:
            total = len(touched_keys) + int(active_included)
            self.settings_synced.emit(tr("Rotated {total} {frame_word}", total=total, frame_word=plural(total, "frame")))
            self.settings_saved.emit()
        return touched_keys

    def flip_selected_frames(self, horizontal: bool, active_included: bool = True) -> List[str]:
        """Mirrors the other selected frames. See rotate_selected_frames."""
        touched_keys = self._turn_selected_frames(lambda config: flipped_config(config, horizontal))
        if touched_keys:
            total = len(touched_keys) + int(active_included)
            self.settings_synced.emit(tr("Flipped {total} {frame_word}", total=total, frame_word=plural(total, "frame")))
            self.settings_saved.emit()
        return touched_keys

    def next_file(self) -> None:
        display_idx = self.asset_model.actual_to_display(self.state.selected_file_idx)
        if display_idx == -1:
            return
        if display_idx < self.asset_model.rowCount() - 1:
            self.select_file(self.asset_model.display_to_actual(display_idx + 1))

    def first_file(self) -> None:
        self._select_display_row(0)

    def last_file(self) -> None:
        self._select_display_row(self.asset_model.rowCount() - 1)

    def _select_display_row(self, row: int) -> None:
        if 0 <= row < self.asset_model.rowCount():
            target = self.asset_model.display_to_actual(row)
            if target != self.state.selected_file_idx:
                self.select_file(target)

    def prev_file(self) -> None:
        display_idx = self.asset_model.actual_to_display(self.state.selected_file_idx)
        if display_idx == -1:
            return
        if display_idx > 0:
            self.select_file(self.asset_model.display_to_actual(display_idx - 1))

    def preview_brush_size(self, size: int) -> None:
        """Update brush diameter in memory during a wheel/pinch gesture without touching SQLite
        or colliding with slider `_preview_history`."""
        if self._pending_brush_before is None:
            self._commit_preview()
            self._pending_brush_before = (self.state.current_file_hash, self.state.config)
        self.state.config = replace(self.state.config, retouch=replace(self.state.config.retouch, manual_dust_size=size))

    def commit_brush_size(self) -> None:
        """Flush a debounced wheel/pinch brush-size change as a single persisted step."""
        if self._pending_brush_before is None or self._committing_brush:
            return
        file_hash, before = self._pending_brush_before
        self._pending_brush_before = None
        after = self.state.config
        if file_hash != self.state.current_file_hash or after == before:
            return
        self._committing_brush = True
        try:
            self.state.config = before
            self.update_config(after, persist=True, render=False)
        finally:
            self._committing_brush = False

    def update_config(
        self, config: WorkspaceConfig, persist: bool = False, render: bool = True, record_history: bool = True, carry: bool = True
    ) -> None:
        """
        Updates global config and optionally saves to disk. *carry* False for what a render measured: only looking
        at a frame does not change the settings that a new one starts from.
        """
        persisted_config = config
        if not self._committing_brush and self._pending_brush_before is not None:
            if record_history:
                self.commit_brush_size()
            elif self._pending_brush_before[0] != self.state.current_file_hash:
                self._pending_brush_before = None
            else:
                before_size = self._pending_brush_before[1].retouch.manual_dust_size
                persisted_config = replace(config, retouch=replace(config.retouch, manual_dust_size=before_size))
                self._pending_brush_before = (self.state.current_file_hash, persisted_config)
        if persist and record_history and self._batch is None:
            # An edit after a batch: undoing the batch now would take this edit with it.
            self.last_batch = None
        history_requested = record_history
        before = self.state.config
        if self._preview_history is not None:
            if self._preview_history[0] == self.state.current_file_hash:
                before = self._preview_history[1]
            else:
                self._preview_history = None

        # Each edit keeps its undo baseline from before the first preview.
        if not persist and record_history and self.state.current_file_hash:
            self._preview_history = None if config == before else (self.state.current_file_hash, before)
        if persist and record_history and config == before:
            record_history = False

        stepped = False
        if persist and record_history and self.state.current_file_hash:
            # If editing after an undo, drop the now-orphaned future branch
            if self.state.undo_index < self.state.max_history_index:
                self.repo.truncate_history_above(self.state.current_file_hash, self.state.undo_index)
            self.repo.save_history_step(self.state.current_file_hash, self.state.undo_index, before)
            self.state.undo_index += 1
            self.state.max_history_index = self.state.undo_index

            if self.state.undo_index > APP_CONFIG.max_history_steps:
                self.repo.prune_history(self.state.current_file_hash, max_steps=APP_CONFIG.max_history_steps)

            stepped = True

        self.state.config = config
        if persist and history_requested:
            self._preview_history = None

        # After the assignment: the step above is the *previous* config, and a handler that
        # reads state.config (the canvas HUD) must see the new one.
        if stepped:
            self.history_changed.emit()

        if persist:
            self._config_dirty = True
            if carry:
                self._persist_sticky_settings(persisted_config)
            if self.state.current_file_hash:
                self.repo.save_file_settings(self.state.current_file_hash, persisted_config, file_path=self.state.current_file_path or "")
                self.settings_saved.emit()
                self.refresh_average_marks({self.state.current_file_hash})

        if render:
            self.state_changed.emit()

    def end_frame_previews(self) -> None:
        """Call before the active frame is left or its live config is copied to another edit row,
        so a tool that previews on the frame takes its preview back first."""
        self.slider_values_due.emit()  # before the previews end: a tool's own slider would preview again
        self.frame_previews_ending.emit()

    def discard_preview(self) -> bool:
        """Return the active frame to its config before its unsaved preview. False when there is none."""
        self.commit_brush_size()
        if self._preview_history is None or self._preview_history[0] != self.state.current_file_hash:
            return False
        self.state.config = self._preview_history[1]
        self._preview_history = None
        return True

    def _commit_preview(self) -> None:
        self.slider_values_due.emit()
        self.commit_brush_size()
        if self._preview_history is not None:
            self.update_config(self.state.config, persist=True, render=False)

    def persist_active_batch_config(self, config: WorkspaceConfig) -> None:
        """Persist the active frame's Auto-crop all frames result before it goes live in memory,
        so a storage error never leaves an unsaved crop live."""
        if not self.state.current_file_hash:
            raise RuntimeError(tr("Cannot persist batch settings without an active file"))
        self.repo.save_file_settings(
            self.state.current_file_hash,
            config,
            file_path=self.state.current_file_path or "",
        )
        self.update_config(config, persist=True, render=False)

    @contextmanager
    def recording_batch(self, label: str) -> Iterator[FrameBatch]:
        """Records what a change to several frames overwrites, so undo_last_batch takes it all
        back from any frame. A batch inside a batch joins the outer one."""
        if self._batch is not None:
            yield self._batch
            return
        batch = FrameBatch(label, self.state.current_file_hash, self.state.config)
        self._batch = batch
        idx = self.state.selected_file_idx
        if batch.active_hash and 0 <= idx < len(self.state.uploaded_files):
            self._note_card_locks(self.state.uploaded_files[idx])
        try:
            yield batch
        finally:
            self._batch = None
            moved = (
                bool(batch.active_hash) and batch.active_hash == self.state.current_file_hash and self.state.config != batch.active_before
            )
            if moved:
                batch.after[batch.active_hash] = self.state.config
            # An apply that changes no value can still release a lock, which Undo must give back.
            relocked = any(rolls.card_locks_snapshot(self.repo, r, list(held)) != held for r, held in batch.locks.items())
            if batch.frames or moved or batch.roll_undo or relocked:
                self.last_batch = batch
                self.batch_recorded.emit()

    def undo_last_batch(self) -> tuple[int, int]:
        """Puts back every setting the last batch changed, and the roll's values it pushed. A setting
        changed again after the batch keeps that value; every other setting stays as it is now. Each
        frame also gets an ordinary history step. Returns how many frames moved or got a lock back, and how many kept a later change."""
        batch, self.last_batch = self.last_batch, None
        if batch is None:
            return 0, 0
        current = self.state.current_file_hash
        # A frame with no `after` is one the batch did not write, such as the source of Apply to Frames.
        plans: Dict[str, tuple] = {}
        for file_hash, after in batch.after.items():
            before = batch.frames.get(file_hash, batch.active_before)
            saved = self.repo.load_file_settings(file_hash)
            now = self.state.config if file_hash == current else (saved or before)
            undone, kept_fields = _undo_batch_fields(before, after, now, saved or now)
            plans[file_hash] = (now, _undo_measured_bounds(before, now, undone), kept_fields)
        for file_hash, (before, after) in batch.followers.items():
            saved = self.repo.load_file_settings(file_hash)
            if file_hash != current and (saved is None or saved == batch.rows.get(file_hash)):
                continue  # not opened since
            live = self.state.config if file_hash == current else saved
            now, undone, kept_fields = plans.get(file_hash, (live, live, set()))
            back, _ = _undo_batch_fields(before, after, undone, saved or live)
            if back is not undone:
                plans[file_hash] = (now, _undo_measured_bounds(before, now, back), kept_fields)

        kept_cards: Dict[str, set] = {}
        for file_hash, (_now, _undone, kept_fields) in plans.items():
            cards = kept_cards.setdefault(unforked_hash(file_hash), set())
            cards.update(c for c, (section, names) in rolls.ROLL_DEFAULT_FIELDS.items() if any((section, n) in kept_fields for n in names))
        relocked = set()
        for roll_id, locks in batch.locks.items():
            for base, snapshot in locks.items():
                cards = [c for c in rolls.ROLL_DEFAULT_FIELDS if c not in kept_cards.get(base, ())]
                now_locks = rolls.card_locks_snapshot(self.repo, roll_id, [base])[base]
                if any(now_locks[c] != snapshot[c] for c in cards):
                    relocked.add(base)
                rolls.restore_card_locks(self.repo, roll_id, cards, {base: snapshot})
        outside = (batch.roll_undo() or 0) if batch.roll_undo is not None else 0

        paths = {f["hash"]: f.get("path", "") for f in self.state.uploaded_files}
        changed = []
        moved = kept = 0
        for file_hash, (now, undone, kept_fields) in plans.items():
            kept += bool(kept_fields)
            if undone is now:
                continue
            moved += 1
            if file_hash == current:
                self.update_config(undone, persist=True)
                continue
            self.push_external_history(file_hash, now, undone)
            path = paths.get(file_hash) or self.repo.path_for_file_hash(file_hash) or ""  # its roll may be closed by now
            self.repo.save_file_settings(file_hash, undone, file_path=path)
            changed.append(file_hash)
        # A card that keeps a later change keeps the lock that change left, settled against the values Undo wrote.
        for roll_id, locks in batch.locks.items():
            for file_hash, (now, undone, _kept) in plans.items():
                base = unforked_hash(file_hash)
                for card_key in kept_cards.get(base, ()) if base in locks else ():
                    section, names = rolls.ROLL_DEFAULT_FIELDS[card_key]
                    values = {n: getattr(getattr(undone, section), n) for n in names}
                    old = {n: getattr(getattr(now, section), n) for n in names}
                    rolls.settle_card_lock(self.repo, roll_id, base, card_key, values, old, process=undone.process)
        if changed:
            self.frames_edited_offscreen.emit(changed)
        self.last_batch = batch.earlier
        moved_bases = {unforked_hash(h) for h, (now, undone, _kept) in plans.items() if undone is not now}
        return moved + outside + len(relocked - moved_bases), kept

    def follow_last_batch(self, file_hash: str, config: WorkspaceConfig, names: Iterable[str]) -> None:
        """An automatic write of process *names* to a frame whose baseline or Use Average choices the last
        batch changed: the write follows from the batch, so its Undo takes the write back too."""
        batch = self.last_batch
        after = batch.after.get(file_hash) if batch is not None else None
        if after is None:
            return
        names = tuple(names)
        before = batch.frames.get(file_hash, batch.active_before)
        if all(rolls.same_value(getattr(before.process, n), getattr(after.process, n)) for n in (*names, *_AVERAGE_CHOICES)):
            return
        batch.after[file_hash] = replace(after, process=replace(after.process, **{n: getattr(config.process, n) for n in names}))

    def write_frame_fields(self, assets: list, section: str, changes: dict) -> list[str]:
        """Writes *changes* into each of *assets*' own edits and settles its roll locks; every other field
        stays. A frame that follows the roll already shows them and is skipped. Returns the written hashes."""
        written = []
        for asset in assets:
            before = self.config_for_asset(asset)
            after = replace(before, **{section: replace(getattr(before, section), **changes)})
            if after == before:
                continue
            self.push_external_history(asset["hash"], before, after)
            self.repo.save_file_settings(asset["hash"], after, file_path=asset["path"])
            self._lock_diverged_cards(asset, after, before)
            written.append(asset["hash"])
        return written

    def push_external_history(self, file_hash: str, old_config: WorkspaceConfig, new_config: WorkspaceConfig) -> None:
        """Record a bulk apply (roll bake, apply-to-roll…) in a NON-ACTIVE file's
        history so plain Ctrl+Z recovers it after switching to that frame. Two steps
        are written (pre-apply, then post-apply) because undo() overwrites the top
        step with the live config when undo_index == max — a single appended step
        would be clobbered by the first Ctrl+Z."""
        asset = next((f for f in self.state.uploaded_files if f.get("hash") == file_hash), None)
        if self._batch is not None:
            self._batch.frames.setdefault(file_hash, old_config)
            self._note_card_locks(asset)
            self._batch.after[file_hash] = new_config
        base = self.repo.get_max_history_index(file_hash)
        if base == 0 and self.repo.load_history_step(file_hash, 0) is None:
            first = 0
        else:
            first = base + 1
        self.repo.save_history_step(file_hash, first, old_config)
        self.repo.save_history_step(file_hash, first + 1, new_config)

        if asset is not None:
            # Written without a render; the filmstrip flags the cell until one lands.
            self.state.stale_thumbnails.add(asset_thumbnail_key(asset))

    def _note_card_locks(self, asset: Optional[dict]) -> None:
        """Keeps *asset*'s card locks as the recording batch found them, before its first write there."""
        if self._batch is None or not asset or not asset.get("hash"):
            return
        roll_id = rolls.frame_roll(self.repo, self.state.active_roll_id, asset)
        if roll_id is None:
            return
        held = self._batch.locks.setdefault(roll_id, {})
        base = unforked_hash(asset["hash"])
        if base not in held:
            held.update(rolls.card_locks_snapshot(self.repo, roll_id, [base]))

    def relock_diverged_cards(self, before: Optional[WorkspaceConfig] = None, applied: frozenset = frozenset()) -> None:
        """Lock each roll card on which the restored config differs from the roll's: history, a work
        print and a paste restore no locks, and an unlocked card takes the roll's values on load.
        A card that the step from *before* changed or *applied* covers also unlocks where it matches the roll again."""
        idx = self.state.selected_file_idx
        if not self.state.current_file_hash or not (0 <= idx < len(self.state.uploaded_files)):
            return
        self._lock_diverged_cards(self.state.uploaded_files[idx], self.state.config, before, applied)

    def _lock_diverged_cards(
        self, asset: dict, config: WorkspaceConfig, before: Optional[WorkspaceConfig] = None, applied: frozenset = frozenset()
    ) -> None:
        """*applied* holds the field names an apply wrote: a card it covers whole settles even when its values did
        not change, so applying the roll's values releases a frame that already holds them."""
        roll_id = rolls.frame_roll(self.repo, self.state.active_roll_id, asset)
        if roll_id is None:
            return
        defaults = rolls.frame_roll_defaults(rolls.roll_defaults(self.repo, roll_id), config.process)
        base = unforked_hash(asset["hash"])
        locked = rolls.frame_override_cards(self.repo, roll_id, base)
        for card_key, (section, names) in rolls.ROLL_DEFAULT_FIELDS.items():
            values = {n: getattr(getattr(config, section), n) for n in names}
            old = None if before is None else {n: getattr(getattr(before, section), n) for n in names}
            # A pin on a card the step did not touch stays.
            touched = old is not None and not all(rolls.same_value(values[n], old[n]) for n in names)
            if touched or (old is not None and applied.issuperset(names)):
                rolls.settle_card_lock(self.repo, roll_id, base, card_key, values, old, process=config.process)
            elif card_key not in locked and any(n in defaults and not rolls.same_value(values[n], defaults[n]) for n in names):
                rolls.set_frame_override(self.repo, roll_id, base, card_key, True)

    def undo(self) -> None:
        self._commit_preview()
        if self.state.undo_index > 0 and self.state.current_file_hash:
            if self.state.undo_index == self.state.max_history_index:
                self.repo.save_history_step(self.state.current_file_hash, self.state.undo_index, self.state.config)

            self.state.undo_index -= 1
            prev_config = self.repo.load_history_step(self.state.current_file_hash, self.state.undo_index)
            if prev_config:
                before = self.state.config
                self.state.config = prev_config
                self._config_dirty = True
                self.relock_diverged_cards(before)
                self.state_changed.emit()
                self.history_changed.emit()

    def step_back_to(self, config: WorkspaceConfig) -> None:
        """Undo the last step, but take *config* instead of the stored one. Redo returns to the live edit."""
        if self.state.undo_index <= 0 or not self.state.current_file_hash:
            return
        if self.state.undo_index == self.state.max_history_index:
            self.repo.save_history_step(self.state.current_file_hash, self.state.undo_index, self.state.config)
        self.state.undo_index -= 1
        self.update_config(config, persist=True, record_history=False)
        self.history_changed.emit()

    def redo(self) -> None:
        self._commit_preview()
        if self.state.undo_index < self.state.max_history_index and self.state.current_file_hash:
            self.state.undo_index += 1
            next_config = self.repo.load_history_step(self.state.current_file_hash, self.state.undo_index)
            if next_config:
                before = self.state.config
                self.state.config = next_config
                self._config_dirty = True
                self.relock_diverged_cards(before)
                self.state_changed.emit()
                self.history_changed.emit()

    def work_prints(self) -> List[str]:
        """This frame's named versions, newest first."""
        if not self.state.current_file_hash:
            return []
        return self.repo.list_work_prints(self.state.current_file_hash)

    def next_work_print_name(self) -> str:
        """Default name offered for the next save: the first free `Work print N`."""
        taken = set(self.work_prints())
        n = 1
        while tr("Work print {n}", n=n) in taken:
            n += 1
        return tr("Work print {n}", n=n)

    def save_work_print(self, name: str) -> None:
        """Keep the live edit under `name`. Unlike a history step this is never pruned
        and never truncated by a later edit."""
        if not (self.state.current_file_hash and name):
            return
        self.repo.save_work_print(self.state.current_file_hash, name, self.state.config)
        self.work_prints_changed.emit()

    def work_print_apply_metadata(self) -> bool:
        """The Load Metadata global toggle: on restores a work print's saved metadata, off
        (the default) keeps the metadata on screen now and drops the print's."""
        return bool(self.repo.get_global_setting("work_print_apply_metadata", False))

    def set_work_print_apply_metadata(self, enabled: bool) -> None:
        self.repo.save_global_setting("work_print_apply_metadata", bool(enabled))

    def load_work_print(self, name: str) -> None:
        """Make a named version live. Committed through update_config, so it lands on the
        undo stack and a plain Ctrl+Z puts back what was on screen before. Load Metadata
        (off by default) keeps the live metadata; on restores the print's."""
        if not self.state.current_file_hash:
            return
        config = self.repo.load_work_print(self.state.current_file_hash, name)
        if config is not None:
            if not self.work_print_apply_metadata():
                config = replace(config, metadata=self.state.config.metadata)
            before = self.state.config
            self.update_config(config, persist=True)
            self.relock_diverged_cards(before)

    def rename_work_print(self, name: str, new_name: str, replace_existing: bool = False) -> None:
        if not (self.state.current_file_hash and new_name) or new_name == name:
            return
        if new_name in self.work_prints():
            if not replace_existing:
                return
            self.repo.delete_work_print(self.state.current_file_hash, new_name)
        self.repo.rename_work_print(self.state.current_file_hash, name, new_name)
        self.work_prints_changed.emit()

    def delete_work_print(self, name: str) -> None:
        if not self.state.current_file_hash:
            return
        self.repo.delete_work_print(self.state.current_file_hash, name)
        self.work_prints_changed.emit()

    def jump_to_step(self, index: int) -> None:
        """Load an arbitrary history step (random-access undo/redo)."""
        if not self.state.current_file_hash:
            return
        self._commit_preview()
        if index == self.state.undo_index or not (0 <= index <= self.state.max_history_index):
            return

        # Preserve the live top before stepping away (same guard as undo()).
        if self.state.undo_index == self.state.max_history_index:
            self.repo.save_history_step(self.state.current_file_hash, self.state.undo_index, self.state.config)

        config = self.repo.load_history_step(self.state.current_file_hash, index)
        if config is None:
            return
        self.state.undo_index = index
        before = self.state.config
        self.state.config = config
        self._config_dirty = True
        self.relock_diverged_cards(before)
        self.state_changed.emit()
        self.history_changed.emit()

    def _reset_frame(self, asset: dict) -> WorkspaceConfig:
        """Unlock *asset*'s roll cards and return what a reset writes: what a fresh frame
        in its roll gets, less the sticky look. DEFAULT_WORKSPACE_CONFIG, the demosaic
        preferences and the frame's Setup, the film read, the roll's defaults, then what the asset itself is."""
        self.commit_brush_size()
        config = self._with_brush_size(self._with_scan_setup(DEFAULT_WORKSPACE_CONFIG, asset if asset.get("hash") else None))
        if asset.get("hash"):
            config = self._with_read_film(config, asset)
        config = self._with_capture_facts(config, asset.get("path") or "")
        if asset.get("hash"):
            roll_id = rolls.frame_roll(self.repo, self.state.active_roll_id, asset)
            if roll_id is not None:
                rolls.clear_frame_overrides(self.repo, roll_id, unforked_hash(asset["hash"]))
            config = self._overlay_roll_defaults(config, asset, fresh=True)
        config = self._asset_defaults(config, asset)
        # A New Roll plan's look already sets these per film, or on purpose otherwise.
        return config if asset.get("hash") and self._started_by_new_roll(asset) else self._mode_aware_reset_defaults(config)

    @staticmethod
    def _mode_aware_reset_defaults(config: WorkspaceConfig) -> WorkspaceConfig:
        """`config`'s exposure section, with Cast Removal's own mode-dependent default
        (cast_removal_for_mode) layered on top: a transparency starts at 0, a negative at
        the flat 0.5, and DEFAULT_WORKSPACE_CONFIG only ever carries the latter."""
        return replace(config, exposure=mode_aware_exposure_reset(config.process.process_mode, config.exposure))

    def reset_settings(self) -> None:
        """Revert the current file to `_reset_frame`, as an ordinary undoable history step.

        A reset clears the sticky look. It keeps the scan-setup preferences, which describe
        the rig, and what the asset is: a composite's film process, a merge's seeded shadow
        lift and the triplet/stitch/bracket wiring."""
        idx = self.state.selected_file_idx
        asset = self.state.uploaded_files[idx] if 0 <= idx < len(self.state.uploaded_files) else {}
        self.update_config(self._reset_frame(asset), persist=True)

    @_records_batch(mark("Reset Frames"))
    def reset_roll(self, assets: List[Dict]) -> None:
        """`reset_settings`, applied to every one of *assets* at once. Each frame's reset
        is still an ordinary undo step; the active frame (if among them) re-renders via
        `update_config`, the rest are written straight to the DB with an external history
        step, the same split `_on_normalization_finished` uses for a roll-wide write.
        """
        self.commit_brush_size()
        changed_hashes: list[str] = []
        for f_info in assets:
            old_p = self.config_for_asset(f_info)
            self._note_card_locks(f_info)
            new_p = self._reset_frame(f_info)
            if f_info["hash"] == self.state.current_file_hash:
                self.update_config(new_p, persist=True)
                continue
            self.push_external_history(f_info["hash"], old_p, new_p)
            self.repo.save_file_settings(f_info["hash"], new_p, file_path=f_info["path"])
            changed_hashes.append(f_info["hash"])
        if changed_hashes:
            self.frames_edited_offscreen.emit(changed_hashes)

    def reset_section(self, section: str) -> None:
        """Reset a single feature section to its default config.

        Exposure/process/geometry reset to DEFAULT_WORKSPACE_CONFIG's section, which alone holds the shipped autocrop fields.
        Resetting Process can change process_mode, so exposure re-syncs to the mode's Cast Removal default.
        """
        from negpy.features.finish.models import FinishConfig
        from negpy.features.lab.models import LabConfig
        from negpy.features.local.models import LocalAdjustmentsConfig
        from negpy.features.retouch.models import RetouchConfig
        from negpy.features.altprocess.models import AltProcessConfig
        from negpy.features.toning.models import ToningConfig

        defaults = {
            "exposure": mode_aware_exposure_reset(self.state.config.process.process_mode, DEFAULT_WORKSPACE_CONFIG.exposure),
            "lab": LabConfig(),
            "local": LocalAdjustmentsConfig(),
            "altproc": AltProcessConfig(),
            "toning": ToningConfig(),
            "geometry": DEFAULT_WORKSPACE_CONFIG.geometry,
            "process": DEFAULT_WORKSPACE_CONFIG.process,
            "retouch": RetouchConfig(),
            "finish": FinishConfig(),
        }
        if section not in defaults:
            return
        new_config = replace(self.state.config, **{section: defaults[section]})
        if section == "process":
            new_config = replace(new_config, exposure=mode_aware_exposure_reset(new_config.process.process_mode, new_config.exposure))
        if section == "local":
            self.state.local_selected_mask = -1
        self.update_config(new_config, persist=True)

    def rotation_is_found(self, index: int, config: WorkspaceConfig) -> bool:
        """Whether *config* stands the way that Auto Orient found for the photo at *index*, untouched by hand."""
        files = self.state.uploaded_files
        return 0 <= index < len(files) and config.geometry.rotation != 0 and not turned_by_hand(config.geometry, files[index])

    def copy_settings(self, include_bounds: bool = False) -> None:
        import copy

        selected = self.state.selected_indices
        source, index = self.state.config, self.state.selected_file_idx
        if len(selected) == 1 and not self.selection_is_open_frame():
            index = selected[0]
            source = self.config_for_asset(self.state.uploaded_files[index])
        cfg = copy.deepcopy(source)
        if not include_bounds:
            cfg = replace(
                cfg,
                process=replace(
                    cfg.process,
                    local_floors=(0.0, 0.0, 0.0),
                    local_ceils=(0.0, 0.0, 0.0),
                    lock_bounds=False,
                ),
            )
        self.state.clipboard = cfg
        self.state.clipboard_rotation_found = self.rotation_is_found(index, cfg)
        self.state.clipboard_rows = None
        self.state.clipboard_whole_card = False
        self.state_changed.emit()
        self.settings_copied.emit()

    def copy_card_settings(self, rows, whole_card: bool = False) -> None:
        """Copy one card: the clipboard holds the config, and Paste writes only these rows."""
        self.copy_settings()
        self.state.clipboard_rows = list(rows)
        self.state.clipboard_whole_card = whole_card

    def copy_settings_with_bounds(self) -> None:
        self.copy_settings(include_bounds=True)

    def apply_pasted_fields(self, rows, include_bounds: bool = True) -> None:
        """Overlay the picked clipboard settings onto the active frame, or onto each selected frame.
        The per-frame bounds come along when the clipboard holds them and their row is on,
        written after the rows because a pasted bounds-input field invalidates them."""
        rows = list(rows)
        clip = self.state.clipboard
        if clip is None or not self.state.current_file_hash:
            return
        bounds = include_bounds and clip.process.is_local_initialized
        if not rows and not bounds:
            return

        def with_bounds(cfg: WorkspaceConfig) -> WorkspaceConfig:
            return replace(
                cfg,
                process=replace(
                    cfg.process,
                    local_floors=clip.process.local_floors,
                    local_ceils=clip.process.local_ceils,
                    lock_bounds=clip.process.lock_bounds,
                ),
            )

        if not self.selection_is_open_frame() and (indices := self._scope_indices("selection")):
            self._paste_white_balance(clip, rows, [self.state.uploaded_files[i] for i in indices])
            self.apply_preset_fields(clip, rows, "selection", finish=with_bounds if bounds else None, label=tr("Pasted"))
            self.state_changed.emit()
            return
        self._paste_white_balance(clip, rows, [a for a in self.state.uploaded_files if a.get("hash") == self.state.current_file_hash])
        before = self.state.config
        merged = apply_selected_fields(clip, before, rows)
        if bounds:
            merged = with_bounds(merged)
        self.update_config(merged, persist=True)
        self.relock_diverged_cards(before)
        self.settings_pasted.emit()

    def _paste_white_balance(self, clip: WorkspaceConfig, rows: list, assets: list) -> None:
        """A pasted White Balance becomes each target scan's own, so its Setup card shows it. The other
        loaded frames of those scans (a half, a fork) decode by it too; the paste itself writes *assets*."""
        if not any(r.id == WHITE_BALANCE_ROW_ID for r in rows):
            return
        linear_raw = clip.process.linear_raw
        keys: set[str] = set()
        for asset in assets:
            own = self.scan_setup_for(asset)
            if own.linear_raw != linear_raw:
                self.set_scan_setup([asset], replace(own, linear_raw=linear_raw, origin=scan_setups.ORIGIN_PICKED))
                keys.add(scan_setups.setup_key(asset["hash"]))
        pasted = {a.get("hash") for a in assets}

        def decoded(config: WorkspaceConfig) -> WorkspaceConfig:
            # The bounds were measured on the other decode.
            return replace(config, process=replace(config.process, linear_raw=linear_raw, **invalidate_local_bounds(config.process)))

        changed: list[str] = []
        for sibling in self.state.uploaded_files:
            file_hash = sibling.get("hash") or ""
            if file_hash in pasted or scan_setups.setup_key(file_hash) not in keys:
                continue
            if file_hash == self.state.current_file_hash:
                if self.state.config.process.linear_raw != linear_raw:
                    self.update_config(decoded(self.state.config), persist=True)
                continue
            saved = self.repo.load_file_settings(file_hash)
            if not isinstance(saved, WorkspaceConfig) or saved.process.linear_raw == linear_raw:
                continue
            updated = decoded(saved)
            self.push_external_history(file_hash, saved, updated)
            self.repo.save_file_settings(file_hash, updated, file_path=sibling["path"])
            changed.append(file_hash)
        if changed:
            self.frames_edited_offscreen.emit(changed)

    def persist_hidden_masks(self) -> None:
        """Writes the per-file mask hide-state through to settings so it survives restarts.
        Call after any change to local_hidden_masks_by_hash (the AppState setter keeps it
        free of empty sets; the `if s` filter here is just defensive)."""
        self.repo.save_global_setting(
            "hidden_masks_by_hash",
            {h: sorted(s) for h, s in self.state.local_hidden_masks_by_hash.items() if s},
        )

    def persist_session(self) -> None:
        """Write the open-file manifest now.

        Normally implicit — opening, adding or dropping a file all persist. A setting
        changed on an already-open composite has no such moment, and nothing saves the
        manifest on quit, so it would be lost.
        """
        self._persist_session()

    def _persist_session(self) -> None:
        """Saves the open-file manifest (paths + active) for restore on next launch."""
        paths = [f["path"] for f in self.state.uploaded_files]
        self.repo.save_global_setting("session_files", paths)
        self.repo.save_global_setting("session_active_path", self.state.current_file_path)
        self.repo.save_global_setting("session_active_roll", self.state.active_roll_id or "")
        # RGB-scan triplets keep their green and blue exposures here so restore can rebuild the
        # merged asset. Re-discovery from the red path alone cannot regroup it. A composite's pair
        # carries no member hashes: its own hash is not the red file's, and would refuse the restore.
        triplets = {
            f["path"]: [f["green_path"], f["blue_path"], bool(f.get("align", True))]
            if f.get("stitch_paths") or f.get("hdr_paths")
            else triplet_record(f)
            for f in self.state.uploaded_files
            if f.get("green_path") and f.get("blue_path")
        }
        self.repo.save_global_setting("session_triplets", triplets)
        self.repo.save_global_setting("session_half_frame", self.state.half_frame_loose)
        # Stitch and HDR membership is not part of the manifest: a composite outlives the
        # file list it was made in, so it is upserted into its own store instead.
        remember_composites(self.repo, self.state.uploaded_files)
        remember_triplets(self.repo, self.state.uploaded_files)

    def add_files(self, file_paths: List[str], validated_info: Optional[List[Dict]] = None) -> None:
        """
        Adds new files to the session.
        """
        import os

        from negpy.kernel.image.logic import file_hashes
        from negpy.kernel.system.logging import get_logger
        from negpy.services.assets.migrations.hash import migrate_asset_hash

        logger = get_logger(__name__)

        if validated_info:
            for info in validated_info:
                same_path_idx = next(
                    (
                        i
                        for i, existing in enumerate(self.state.uploaded_files)
                        # half-frame assets share a path, so match per half
                        if existing["path"] == info["path"] and existing.get("half") == info.get("half")
                    ),
                    None,
                )
                if same_path_idx is not None:
                    old = self.state.uploaded_files[same_path_idx]
                    self._drop_thumbnail(old)
                    self.state.uploaded_files[same_path_idx] = info
                    continue
                clash = next((f for f in self.state.uploaded_files if f["hash"] == info["hash"]), None)
                if clash is not None:
                    logger.info("Skipping %s: same content hash as %s", info["path"], clash["path"])
                    self.state.duplicate_paths.add(info["path"])
                    continue
                migrate_asset_hash(self.repo, info)
                self.state.uploaded_files.append(info)
        else:
            for path in file_paths:
                try:
                    f_hash, legacy = file_hashes(path)
                    if f_hash.startswith("err_"):
                        continue

                    clash = next((f for f in self.state.uploaded_files if f["hash"] == f_hash), None)
                    if clash is not None:
                        logger.info("Skipping %s: same content hash as %s", path, clash["path"])
                        self.state.duplicate_paths.add(path)
                        continue

                    info = {"name": os.path.basename(path), "path": path, "hash": f_hash, "legacy_hash": legacy}
                    migrate_asset_hash(self.repo, info)
                    self.state.uploaded_files.append(info)
                except Exception as e:
                    logger.error(f"Failed to add {path}: {e}")

        # Marks: the DB is the source of truth and toggles write through, so the unconditional
        # overlay cannot lose one. Keyed on the base hash, not a roll-forked variant: a
        # keep/reject is a judgement on the physical scan, shared by every roll it's in.
        marks = self.repo.load_file_marks()
        for f in self.state.uploaded_files:
            m = marks.get(unforked_hash(f["hash"]))
            f["keeper"] = m == "keeper"
            f["excluded"] = m == "excluded"
        self._stamp_scenes()
        self._stamp_averages()
        self._stamp_capture_modes()
        self._stamp_upright()
        self._stamp_auto_wb()

        self.asset_model.refresh()
        self.files_changed.emit()
        self._persist_session()

    def apply_composite(self, indices: List[int], composite: dict) -> None:
        """Replace the source assets with the composite built from them (inserted at the
        first source's position), then open it.

        Stitch parts, HDR bracket frames and triplet exposures all land here. Source edits stay in the DB
        under their own content hashes, so an unstitch or unmerge restores them intact.
        """
        valid = sorted({i for i in indices if 0 <= i < len(self.state.uploaded_files)})
        if not valid:
            return
        pos = valid[0]
        # Parts that Auto Orient turned the same way: their composite stands that way up too.
        (upright, *others) = {self.state.uploaded_files[i].get("upright") for i in valid}
        key = unforked_hash(composite["hash"])
        if upright is not None and not others and not self.repo.load_upright_turns([key]):
            self.repo.save_upright_turns({key: upright})
        for i in reversed(valid):
            self._drop_thumbnail(self.state.uploaded_files.pop(i))
        marks = self.repo.load_file_marks()
        m = marks.get(unforked_hash(composite["hash"]))
        composite = {**composite, "keeper": m == "keeper", "excluded": m == "excluded"}
        self.state.uploaded_files.insert(pos, composite)
        self._stamp_scenes()
        self._stamp_averages([composite["hash"]])
        self._stamp_upright()
        self._stamp_auto_wb()
        self.asset_model.refresh()
        self.files_changed.emit()
        self._persist_session()
        self.select_file(pos)

    def save_active_edit(self) -> None:
        """Write the open frame's unsaved edit, so a batch reading the DB sees it."""
        self.commit_brush_size()
        if self.state.current_file_hash and self._config_dirty:
            self.repo.save_file_settings(self.state.current_file_hash, self.state.config, file_path=self.state.current_file_path or "")
            self.settings_saved.emit()
            self._config_dirty = False

    def replace_assets(self, replacements: Dict[int, dict]) -> None:
        """Swap Film Strip entries in place ({index: new asset}) and reopen the active frame
        when it is one of them."""
        self.commit_brush_size()
        valid = {i: a for i, a in replacements.items() if 0 <= i < len(self.state.uploaded_files)}
        if not valid:
            return
        marks = self.repo.load_file_marks()
        for i, asset in valid.items():
            self._carry_thumbnail(self.state.uploaded_files[i], asset)
            self._drop_thumbnail(self.state.uploaded_files[i])
            m = marks.get(unforked_hash(asset["hash"]))
            self.state.uploaded_files[i] = {**asset, "keeper": m == "keeper", "excluded": m == "excluded"}
        self._stamp_scenes()
        self._stamp_averages()
        self._stamp_capture_modes()
        self._stamp_upright()
        self._stamp_auto_wb()
        self.asset_model.refresh()
        self.files_changed.emit()
        self._persist_session()
        if self.state.selected_file_idx in valid:
            self._config_dirty = False
            self.select_file(self.state.selected_file_idx, selection_override=list(self.state.selected_indices))

    def insert_assets(self, insertions: Dict[int, dict]) -> None:
        """Add Film Strip entries ({index: new asset}) just after the ones they came from,
        which stay. The selection does not move: the frame the user was on is still there."""
        valid = {i: a for i, a in insertions.items() if 0 <= i < len(self.state.uploaded_files)}
        if not valid:
            return
        marks = self.repo.load_file_marks()
        for i in sorted(valid, reverse=True):
            asset = valid[i]
            self._carry_thumbnail(self.state.uploaded_files[i], asset)
            m = marks.get(unforked_hash(asset["hash"]))
            self.state.uploaded_files.insert(i + 1, {**asset, "keeper": m == "keeper", "excluded": m == "excluded"})

        def shifted(idx: int) -> int:
            return idx + sum(1 for i in valid if i < idx)

        self.state.selected_file_idx = shifted(self.state.selected_file_idx)
        self.state.selected_indices = [shifted(i) for i in self.state.selected_indices]
        self._stamp_scenes()
        self._stamp_averages()
        self._stamp_capture_modes()
        self._stamp_upright()
        self._stamp_auto_wb()
        self.asset_model.refresh()
        self.files_changed.emit()
        self._persist_session()

    def _reset_active_image_state(self) -> None:
        """Clears everything tied to the previously displayed image after the session
        emptied, then announces it via `session_emptied` so the viewer blanks the
        stale frame instead of keeping an image that can no longer be removed."""
        self.end_frame_previews()
        self.commit_brush_size()
        self._pending_brush_before = None
        self.state.selected_file_idx = -1
        self.state.selected_indices = []
        self.state.current_file_path = None
        self.state.current_file_hash = None
        self._preview_history = None
        self.state.preview_raw = None
        self.state.preview_ir = None
        self.state.preview_ice = None
        self.state.ice_scan, self.state.ice_status = None, ""
        self.state.preview_detect = None
        self.state.preview_embedded = None
        self.state.peek_frame = None
        self.state.export_view = None
        self.state.has_ir = False
        self.state.config = self.carried_config()
        self._config_dirty = False
        with self.state.metrics_lock:
            self.state.last_metrics.clear()
        self.state.auto_meters.clear()
        self.session_emptied.emit()

    def clear_files(self) -> None:
        """
        Purges all loaded files from the session.
        """
        self.end_frame_previews()
        self.commit_brush_size()
        self.state.uploaded_files.clear()
        self.state.thumbnails.clear()
        self.state.rendered_thumbnails.clear()
        self.state.active_roll_id = None
        self.state.half_frame_loose = False
        self.state.stale_thumbnails.clear()
        self.state.duplicate_paths.clear()
        self.state.embeddings.clear()
        self._reset_active_image_state()

        self.asset_model.refresh()
        self.state_changed.emit()
        self._persist_session()

    def rehome_folder_paths(self, old_prefix: str, new_prefix: str) -> None:
        """After a folder roll's own folder is renamed on disk, repoint every loaded
        asset (and the active file) that lived under *old_prefix* to *new_prefix* --
        content hashes are unchanged, so edits and history still find their frame by
        hash alone; only the session's own path bookkeeping needs to catch up.
        """
        old_prefix = old_prefix.rstrip("/\\")

        def rehome(path: str) -> str:
            if path and (path == old_prefix or path.startswith(old_prefix + os.sep)):
                return new_prefix + path[len(old_prefix) :]
            return path

        changed = False
        for f in self.state.uploaded_files:
            for key in ("path", "green_path", "blue_path"):
                if f.get(key):
                    new_val = rehome(f[key])
                    if new_val != f[key]:
                        f[key] = new_val
                        changed = True
            for key in ("stitch_paths", "hdr_paths"):
                if f.get(key):
                    new_list = [rehome(p) for p in f[key]]
                    if new_list != f[key]:
                        f[key] = new_list
                        changed = True

        if self.state.current_file_path:
            new_current = rehome(self.state.current_file_path)
            if new_current != self.state.current_file_path:
                self.state.current_file_path = new_current
                changed = True

        if changed:
            self.asset_model.refresh()
            self._persist_session()

    def remove_current_file(self) -> None:
        """
        Removes the currently selected file from the session.
        """
        self.commit_brush_size()
        idx = self.state.selected_file_idx
        if 0 <= idx < len(self.state.uploaded_files):
            self._drop_thumbnail(self.state.uploaded_files.pop(idx))

            if not self.state.uploaded_files:
                self._reset_active_image_state()
            else:
                new_idx = min(idx, len(self.state.uploaded_files) - 1)
                self.select_file(new_idx)

            self.asset_model.refresh()
            self.state_changed.emit()
            self._persist_session()

    def remove_selected_files(self) -> None:
        """
        Removes all currently selected files from the session.
        """
        self.remove_files(self.state.selected_indices)

    def remove_files(self, indices: List[int]) -> None:
        """Removes the files at *indices* from the session."""
        self.commit_brush_size()
        indices = sorted(set(indices), reverse=True)
        if not indices:
            return

        for idx in indices:
            if 0 <= idx < len(self.state.uploaded_files):
                self._drop_thumbnail(self.state.uploaded_files.pop(idx))

        if not self.state.uploaded_files:
            self._reset_active_image_state()
        else:
            new_idx = min(min(indices), len(self.state.uploaded_files) - 1)
            self.select_file(new_idx)

        self.asset_model.refresh()
        self.state_changed.emit()
        self._persist_session()
