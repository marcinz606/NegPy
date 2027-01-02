from negpy.kernel.system.i18n import tr
import itertools
import math
import os
import time
from collections import Counter
from dataclasses import dataclass, fields, replace
from typing import Any, Callable, Collection, Dict, Iterable, List, NamedTuple, Optional, Set, Tuple, Union

import negpy_core
import numpy as np
from PyQt6.QtCore import Q_ARG, QMetaObject, QObject, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon, QPixmap, QTransform
from PyQt6.QtWidgets import QApplication, QDialog, QMessageBox

from negpy.kernel.system.memory import available_system_memory_bytes
from negpy.kernel.system.text import count_of, plural
from negpy.kernel.image.logic import apply_exif_orientation, apply_geometry_orientation
from negpy.desktop import new_roll
from negpy.desktop.auto_sliders import record_meters, shown_values
from negpy.desktop.converters import ImageConverter
from negpy.desktop.file_manager import move_to_trash
from negpy.desktop.proof_session import ProofSession
from negpy.desktop.render_memo import RenderMemo
from negpy.desktop.sticky import STICKY_CONFIG_KEY
from negpy.desktop.session import (
    AppState,
    DesktopSessionManager,
    FrameBatch,
    ToolMode,
    PRINT_ONLY_TOOLS,
    REVERTIBLE_TOOLS,
    UNCROPPED_PREVIEW_TOOLS,
    can_edit_triplet,
    composite_kind,
    is_plain_triplet,
    trichrome_doubt,
    trichrome_merge_indices,
    resolve_asset_hdr,
    resolve_asset_rgbscan,
    resolve_asset_stitch,
    resolve_asset_upright,
    rotated_config,
)
from negpy.desktop.sharp_viewer import SharpViewer
from negpy.desktop.workers.contact_sheet import ContactSheetPreview
from negpy.desktop.workers.export import (
    ContactSheetJob,
    ExportTask,
    ExportWorker,
    LinearOutputTask,
    find_export_conflicts,
    is_unset_output_path,
    resolve_output_dir,
)
from negpy.desktop.workers.fade_roll import FadeRollResult, FadeRollTask, FadeRollWorker
from negpy.services.export.launch_recipe import LaunchRecipe, apply_recipe, recipe_intent, recipe_key
import negpy.desktop.workers.render as _render_workers
from negpy.desktop.workers.render import (
    PREFETCH_WORKERS,
    AssetDiscoveryTask,
    AssetDiscoveryWorker,
    AutoDetectAllSplitsTask,
    rgb_grouping_notice,
    rgb_nothing_matched_message,
    BatchAutoCropInput,
    BatchAutoCropResult,
    BatchAutoCropTask,
    BatchAutoCropWorker,
    BatchOrientInput,
    BatchOrientResult,
    BatchOrientTask,
    BatchOrientWorker,
    NormalizationInput,
    NormalizationTask,
    NormalizationWorker,
    PreviewLoadTask,
    PreviewLoadState,
    _task_decode_sig,
    peek_preview_task,
    PreviewLoadWorker,
    RenderTask,
    RenderWorker,
    ProofTask,
    ThumbnailRenderInput,
    ThumbnailRenderTask,
    ThumbnailRenderWorker,
    ThumbnailUpdateTask,
    ThumbnailWorker,
)
from negpy.desktop.workers.embedding import EmbeddingWorker
from negpy.desktop.workers.export_view import ExportViewWorker
from negpy.desktop.workers.scan_worker import BatchRequest, MeterRequest, PrescanRequest, RollPreviewRequest, ScanRequest, ScanWorker
from negpy.desktop.workers.library import LibrarySearchTask, LibrarySearchWorker
from negpy.desktop.workers.hdr import HdrTask, HdrWorker
from negpy.desktop.workers.stitch import StitchTask, StitchWorker
from negpy.desktop.workers.triplet_probe import TripletProbeWorker
from negpy.desktop.workers.chart_fit import ChartSource
from negpy.desktop.workers.frame_merge import FrameMergeTask, FrameMergeWorker
from negpy.features.hdr.models import ANCHOR_EV_UNSET, hdr_frame_paths, hdr_hash, hdr_name
from negpy.features.process.capture_color import camera_to_working_matrix, lightbox_level, lightbox_view, wb_only_cam_xyz
from negpy.features.process.logic import (
    FilmReading,
    effective_highlight_reconstruction,
    effective_linear_raw,
    highlight_reconstruction_bakes_wb,
)
from negpy.features.stitch.models import stitch_hash, stitch_name
from negpy.desktop.workers.capture_worker import (
    CalibrationRequest,
    SensorResponseRequest,
    CaptureRequest,
    CaptureWorker,
    ExposureProbeRequest,
    LiveViewRequest,
)
from negpy.domain.models import (
    PROOF_INTENT_LABELS,
    ColorSpace,
    ExportConfig,
    ExportFormat,
    ExportPreset,
    ExportPresetOutputMode,
    ExportResolutionMode,
    ProofCondition,
    ProofIntent,
    WorkspaceConfig,
    canonical_crop_ratio,
    export_blocked,
    flat_export_config,
    flat_master_config,
    preset_from_export_config,
    resolve_preset_export,
)
from negpy.services.assets.capture_facts import record_capture_facts, scan_film, scan_process_mode
from negpy.services.assets.capture_modes import BLEND, SINGLE, record_capture_mode
from negpy.services.assets import scan_setup as scan_setups
from negpy.services.assets.composites import forget_composite, frame_count, part_paths, restore_maps, saved_composites, source_files
from negpy.services.assets.triplets import applied_triplets, forget_triplets, saved_triplets
from negpy.services.assets import rolls
from negpy.services.assets.rehome import (
    folder_roll_missing,
    gone_member_paths,
    member_folders,
    missing_member_folders,
    rehome_path_prefix,
    relink_folder_roll,
)
from negpy.services.assets.sensor import SensorProfiles
from negpy.services.export.contact_sheet_layout import ContactSheetSettings
from negpy.services.export.contact_sheet_roll import (
    FrameFacts,
    SheetFrame,
    name_order,
    infer_format,
    roll_label_text,
    sheet_look,
    straight_proof,
)
from negpy.services.assets.half_frame import (
    HalfGeometry,
    base_hash,
    diptych_configs,
    forget_split_scan,
    half_hash,
    half_of,
    is_composite,
    remap_workspace_config,
    remember_split_scans,
    saved_crop_rect,
    split_scans,
)
from negpy.services.export.templating import render_export_filename
from negpy.services.assets.sidecar import load_or_promote, promote_sidecars, sidecar_path_for, write_sidecar
from negpy.services.assets.frame_merge import carry_edit, carry_sidecar
from negpy.services.export.frame_merge import (
    MERGEABLE_KINDS,
    can_merge,
    describes_a_merge,
    frame_files,
    merged_ir_path,
    merged_path_for,
    needs_camera_matrix,
    part_files,
)
from negpy.features.exposure.auto_wb import auto_wb_sets_white, film_contrast, takes_auto_wb, with_auto_wb
from negpy.features.exposure.papers import MEDIUM_NAMES, profiles_for_mode
from negpy.features.exposure import models as exposure_models
from negpy.features.exposure.models import ExposureConfig, RenderIntent
from negpy.features.exposure.logic import (
    calculate_wb_shifts,
    calculate_wb_shifts_from_log,
    channel_density_ranges,
)
from negpy.features.transparency.logic import slide_pick_wb, transfer_total_contrast
from negpy.features.altprocess.models import AltProcess, AltProcessConfig
from negpy.features.finish.models import FinishConfig
from negpy.features.geometry.logic import (
    apply_fine_rotation,
    autocrop_detection_key,
    detect_closest_aspect_ratio,
    enforce_roi_aspect_ratio,
    flip_pixel_rect,
    has_manual_crop,
    match_orientation,
    rotate_geometry_and_analysis,
    same_warps,
    solve_keystone_from_edges,
    turn_pixel_rect,
    turned_crop,
    turns_found_crop,
)
from negpy.features.geometry.models import (
    FINE_ROTATION_LIMIT,
    AutocropMode,
    GeometryConfig,
    crops_frame,
    orients_on_arm,
    squares_on_arm,
    with_auto_crop,
)
from negpy.features.geometry.orient import (
    orient_model_available,
    orient_prediction_for_linear,
    orientation_key,
    upright_rotation,
)
from negpy.features.geometry.skew import squared_geometry
from negpy.features.geometry.processor import CropProcessor, GeometryProcessor
from negpy.domain.interfaces import PipelineContext
from negpy.features.lab.grain import holds_grain
from negpy.features.lab.models import LabConfig
from negpy.features.local.models import LocalAdjustmentsConfig
from negpy.features.process.fade_roll import ROLL_MIN_FRAMES
from negpy.features.process.path import RenderPath, is_mono, positive_decode, render_path
from negpy.infrastructure.display.icc_profile import is_gray_profile
from negpy.features.process.models import (
    SCAN_SETUP_PAPERS,
    ProcessConfig,
    ProcessMode,
    chroma_for_mono,
    invalidate_local_bounds,
    mode_aware_exposure_reset,
    scan_setup_values,
    with_film_fields,
    with_source_encoding,
    with_positive_source,
    with_slide_bw,
    with_process_mode,
)
from negpy.infrastructure.loaders.source_kind import with_scanner_positive_default
from negpy.desktop.settings_catalog import (
    AUTO_WB_FIELDS,
    ROLL_CARD_LABELS,
    BOUNDS_INPUT_FIELDS,
    changed_settings,
    meter_bakes,
    meter_inputs_key,
)
from negpy.services.assets.thumbnails import AS_THE_FILE_STANDS, asset_thumbnail_key, turn_placeholder, turned_image
from negpy.services.assets.thumbnail_fingerprint import (
    NON_PIXEL_SECTIONS,
    OUT_OF_DATE as THUMB_OUT_OF_DATE,
    UPRIGHT,
    is_current as thumbnail_is_current,
    is_quick as thumbnail_is_quick,
    placed_orientation,
    read_mark,
    standing,
    stands_as,
    thumbnail_fingerprint,
)
from negpy.services.assets import semantic_model
from negpy.services.assets.white_model import run_white_model_again, warm_white_model, white_model_ready, white_model_runs
from negpy.features.retouch.logic import ScratchLine, downsample_ir, refine_scratch, trace_scratch
from negpy.features.retouch.models import HEAL_REBUILD, HEAL_SIZE_MAX, HEAL_SIZE_MIN, RetouchConfig
from negpy.features.pickbetter.logic import (
    apply_pick,
    current_pair,
    effective_order,
    move_summary,
    reject_and_advance,
    shuffle_order,
    start_pick_better,
)
from negpy.features.pickbetter.models import PICK_PARAMS
from negpy.features.proof.logic import MEDIUM, PICK_SCALES, ProofCell, ProofKind, paper_cells, pick_cells, ring_cells, tone_cells
from negpy.features.toning.models import ToningConfig
from negpy.infrastructure.capture.settings import WhiteCaptureMode
from negpy.infrastructure.display.color_spaces import ColorSpaceRegistry
from negpy.infrastructure.filesystem.watcher import FolderWatchService
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUTexture
from negpy.infrastructure.storage.local_asset_store import LocalAssetStore
from negpy.kernel.system.config import APP_CONFIG, DEFAULT_WORKSPACE_CONFIG, render_scale_factor
from negpy.kernel.system.logging import get_logger
from negpy.services.rendering.prefetch_policy import MIN_RAM_RESERVE_BYTES
from negpy.services.rendering.preview_manager import PreviewManager
from negpy.infrastructure.loaders.constants import camera_ir_path
from negpy.services.rendering.camera_ir import camera_ir_token
from negpy.services.rendering.source_identity import source_token
from negpy.services.rendering.ice import ice_settings
from negpy.services.rendering.lens import flatfield_source, lens_decode_token, metadata_lens_corrections
from negpy.services.view.coordinate_mapping import CoordinateMapping

logger = get_logger(__name__)

# Busy toasts are cleared when the frame lands; the timeout is only a backstop for a
# render that dies without reaching _on_render_finished.
_BUSY_TOAST_MS = 30000
# Batch owners that share norm_thread (and its CPU) with the background thumbnail
# refresh — the only ones a running refresh actually needs to get out of the way of.
_NORM_THREAD_BATCH_OWNERS = frozenset({"autocrop", "normalization", "fade_roll", "orient"})


class BackgroundBaseline(NamedTuple):
    """A background Roll Average run: where it saves, which frames it pools and their meter inputs."""

    roll_id: str
    scene_id: Optional[str]
    hashes: Tuple[str, ...]
    inputs: Dict[str, str]
    remeasured: bool


# A keep_preview reload (same file, e.g. a mode switch) skips the spinner so a fast
# lens-correction toggle doesn't flicker — but then shows nothing while a slow decode
# runs. This backstop arms it late, only if that decode is still in flight by then.
_KEEP_PREVIEW_SPINNER_DELAY_MS = 400


@dataclass(frozen=True)
class _PendingCaptureImport:
    """Capture intent carried across asynchronous discovery and session hydration."""

    process_mode: Optional[ProcessMode] = None
    detect_mode: bool = False
    capture_roll: str = ""
    capture_frame: Optional[int] = None
    sensor_profile: str = ""
    sensor_matrix: Optional[tuple] = None
    linear_raw: Optional[bool] = None  # the rig's decode for this frame; None leaves the sticky default
    paper_profile: Optional[str] = None  # the light's print stock, applied under the Setup card's guard


def _rig_fields(light: str) -> dict:
    """The decode and print stock the scanning-setup rule gives a camera under `light`."""
    linear_raw, paper = scan_setup_values("camera", light)
    return {"linear_raw": linear_raw, "paper_profile": paper}


def _interactive_proxy(raw: Optional[Any]) -> Optional[Any]:
    """Preview-resolution stand-in for an HQ buffer; None when one is not needed.

    Every downstream cost scales with this buffer, so interactive frames render
    against it rather than the full-resolution original.
    """
    if not isinstance(raw, np.ndarray) or raw.ndim < 2:
        return None
    long_edge = max(raw.shape[:2])
    if long_edge <= APP_CONFIG.preview_render_size:
        return None
    scale = APP_CONFIG.preview_render_size / float(long_edge)
    w, h = max(1, round(raw.shape[1] * scale)), max(1, round(raw.shape[0] * scale))
    return negpy_core.resize_area(np.ascontiguousarray(raw, dtype=np.float32), (w, h))


def _interactive_ir_proxy(ir: Optional[Any], proxy: Optional[Any]) -> Optional[Any]:
    """IR plane matched to ``proxy``'s shape, or None when no proxy is in use.

    Not a plain resize: a defect is a *minimum* in IR transmittance, which area
    averaging removes.
    """
    if proxy is None or not isinstance(ir, np.ndarray):
        return None
    h, w = proxy.shape[:2]
    if ir.shape[:2] == (h, w):
        return ir
    return downsample_ir(ir, max(h, w), dims=(w, h))


def _capture_import_key(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _component_paths(files: List[Dict]) -> List[str]:
    """Every source file behind the loaded assets, composites decomposed into their parts.

    Re-discovery over an asset list that only saw primaries would drop the rest."""
    paths: List[str] = []
    for f in files:
        paths.append(f["path"])
        paths.extend(f[k] for k in ("green_path", "blue_path") if f.get(k))
        paths.extend(f.get("stitch_paths") or ())
        paths.extend(p for t in f.get("stitch_triplets") or () for p in t if p)
    return list(dict.fromkeys(paths))


def _in_strip_order(assets: List[dict], strip: List[dict]) -> List[dict]:
    """*assets* in *strip* order. Roll smoothing reads frames in scan order, and a selection comes in click order."""
    position = {asset.get("hash"): index for index, asset in enumerate(strip)}
    return sorted(assets, key=lambda asset: position.get(asset.get("hash"), len(position)))


def _found_upright(result: BatchOrientResult) -> int:
    """The stored rotation that shows the frame upright without mirrors: *result*'s turns are relative to how it stood."""
    rotation, flip_h, flip_v = result.orientation
    stood = GeometryConfig(rotation=rotation, flip_horizontal=flip_h, flip_vertical=flip_v)
    return upright_rotation(rotate_geometry_and_analysis(stood, None, int(result.turns_ccw) % 4)[0])


def _stood_upright(config: WorkspaceConfig, upright: int) -> Tuple[WorkspaceConfig, int]:
    """*config* turned to *upright* (see `_found_upright`), and the quarter-turns CCW that takes on screen."""
    turned = resolve_asset_upright(config, {"upright": upright})
    turns = (turned.geometry.rotation - config.geometry.rotation) % 4
    mirrored = config.geometry.flip_horizontal != config.geometry.flip_vertical
    return turned, -turns % 4 if mirrored else turns


def _autocrop_fingerprint(config: WorkspaceConfig, workspace_color_space: str) -> tuple:
    """Identity of every setting that changes detection pixels or crop coordinates."""
    geometry = config.geometry
    flatfield = config.flatfield
    rgbscan = config.rgbscan
    return (
        int(geometry.rotation),
        bool(geometry.rotated_by_hand),
        round(float(geometry.fine_rotation), 7),
        round(float(geometry.converge_v), 7),
        round(float(geometry.converge_h), 7),
        bool(geometry.autocrop_square),
        bool(geometry.autocrop_orient),
        bool(geometry.flip_horizontal),
        bool(geometry.flip_vertical),
        str(geometry.autocrop_mode),
        str(geometry.autocrop_ratio),
        int(geometry.autocrop_offset),
        round(float(geometry.autocrop_rebate_trim), 4),
        round(float(geometry.distortion_k1), 9),
        bool(geometry.lens_distortion_from_metadata),
        bool(geometry.lens_ca_from_metadata),
        bool(flatfield.apply),
        str(flatfield.profile_id),
        bool(config.process.linear_raw),
        bool(rgbscan.enabled),
        str(rgbscan.green_path),
        str(rgbscan.blue_path),
        bool(rgbscan.align),
        str(workspace_color_space),
    )


@dataclass(frozen=True)
class _DiscoveryRequest:
    paths: tuple[str, ...]
    auto_open: bool
    restore_triplets: Optional[dict]
    replace_existing: bool
    reselect_path: Optional[str]
    rgb_scan: bool
    half_frame: bool
    half_frame_paths: frozenset = frozenset()
    half_frame_profile: Optional[dict] = None  # {crop_rect, split_x, gutter_thickness}
    half_frame_overrides: Optional[dict] = None  # {base_hash: {crop_rect, split_x, gutter_thickness}}
    hot_folder: bool = False
    skip_paths: frozenset = frozenset()
    user_add: bool = False
    select_path: Optional[str] = None


# Sections a scan peek shows itself or that never reach the pixels; an edit to any other section ends the peek.
_PEEK_SHOWN_SECTIONS = NON_PIXEL_SECTIONS | {"geometry"}


def _peek_hidden_sections(config: WorkspaceConfig) -> tuple:
    return tuple(getattr(config, f.name) for f in fields(config) if f.name not in _PEEK_SHOWN_SECTIONS)


def _same_section(a: Any, b: Any) -> bool:
    """Identity first: a section that holds an array has no truth value for ==."""
    if a is b:
        return True
    try:
        return bool(a == b)
    except (ValueError, TypeError):
        return False


def baseline_compare_config(config: WorkspaceConfig) -> WorkspaceConfig:
    """
    The 'before' config for the before/after view: reset the creative sections to defaults
    while keeping process (mode + normalization bounds), geometry/crop, export and metadata,
    so it shows the un-graded auto conversion of the same framed image.

    The exposure reset is the one a fresh file gets (mode_aware_exposure_reset over the
    shipped defaults), or a transparency's 'before' would not be its as-captured render.
    """
    return replace(
        config,
        exposure=replace(
            mode_aware_exposure_reset(config.process.process_mode, DEFAULT_WORKSPACE_CONFIG.exposure),
            tone_version=config.exposure.tone_version,
        ),
        lab=LabConfig(),
        local=LocalAdjustmentsConfig(),
        altproc=AltProcessConfig(),
        toning=ToningConfig(),
        finish=FinishConfig(),
        retouch=RetouchConfig(),
    )


def reference_compare_config(reference: WorkspaceConfig, config: WorkspaceConfig) -> WorkspaceConfig:
    """
    The 'before' config for a split against a history step or work print: its look on the
    current framing, composite, flat field and output settings, so both halves line up.
    The preview source is not decoded again, so a step's other source settings take no effect.
    """
    return replace(
        reference,
        geometry=config.geometry,
        stitch=config.stitch,
        hdr=config.hdr,
        flatfield=config.flatfield,
        rgbscan=config.rgbscan,
        metadata=config.metadata,
        export=config.export,
    )


# Solved knee fields under their slider names (sidebar/tone.py).
_KNEE_LABELS = {
    "shadow_grade": tr("Shadows Grade"),
    "highlight_grade": tr("Highlights Grade"),
    "midtone_gamma": tr("Snap"),
}

# A background thumbnail refresh adds its own preview cache to the navigation and Auto-crop all
# frames caches, so under memory pressure it waits and retries.
_THUMBNAIL_REFRESH_MEMORY_RETRY_MS = 5000
# Mean decode seconds past which a refresh that decode dominates is read-bound.
_THUMBNAIL_READ_BOUND_DECODE_S = 3.0
# Frames checked per event-loop turn; each costs a config hydration.
_STALE_SEED_CHUNK = 16
# Placeholders straightened per turn; each that turned costs a JPEG write.
_STRAIGHTEN_CHUNK = 4


def thumbnail_refresh_progress_text(
    index: int,
    total: int,
    mean_decode_s: float,
    mean_render_s: float,
    *,
    in_flight: bool = False,
    frames_at_once: int = 1,
) -> str:
    """With ``in_flight`` the ``index``-th frame is still decoding; otherwise ``index`` frames are done.
    The time left divides by ``frames_at_once``, the frames the worker renders side by side."""
    text = tr("Thumbnails {index}/{total}", index=index, total=total)
    samples = index - 1 if in_flight else index
    left = total - samples if in_flight else total - index
    if samples >= 2 and left > 0:
        seconds = (mean_decode_s + mean_render_s) * left / frames_at_once
        left_text = (
            tr("~{value} min left", value=round(seconds / 60)) if seconds >= 60 else tr("~{value} s left", value=max(1, round(seconds)))
        )
        text += " · " + left_text
    if mean_decode_s > _THUMBNAIL_READ_BOUND_DECODE_S and mean_decode_s > 2 * mean_render_s:
        text += " · " + tr("reading {value:.0f} s/frame", value=mean_decode_s)
    return text


def history_step_label(prev: Optional[WorkspaceConfig], config: WorkspaceConfig) -> tuple[str, str]:
    """A History row's (name, detail): the cards a step changed, or one card and its controls."""
    if prev is None:
        return tr("As opened"), ""
    changed = changed_settings(prev, config)
    cards = list(dict.fromkeys(card for card, _control in changed))
    if not cards:
        return "—", ""
    if len(cards) > 1:
        return _first_two(cards), ""
    controls = list(dict.fromkeys(control for _card, control in changed if control and control != cards[0]))
    return tr(cards[0]), _first_two(controls)


def _first_two(names: List[str]) -> str:
    shown = ", ".join(tr(name) for name in names[:2])
    return shown if len(names) <= 2 else tr("{names} +{count}", names=shown, count=len(names) - 2)


_NOTHING_TO_APPLY = tr("Nothing to apply: every card already follows the roll")
_ROLL_FILM_SET = {
    ProcessMode.E6: tr("This looks like slide film. The roll was set to Slide."),
    ProcessMode.C41: tr("This looks like a color negative. The roll was set to Color."),
}
_FILM_SET = {
    ProcessMode.E6: tr("This looks like slide film. Film Mode was set to Slide."),
    ProcessMode.C41: tr("This looks like a color negative. Film Mode was set to Color."),
}
_FILM_SET_MS = 8000  # as long as Undo stands beside it
# One wording wherever a roll-only feature is reached with no roll open: a grayed panel's
# hint, a grayed menu's tooltip and a shortcut's status message.
ROLL_ANALYSIS_NEEDS_A_ROLL = tr("Open or save a roll to use Roll Analysis.")
SCENES_NEED_A_ROLL = tr("Open or save a roll to use scenes.")

_AVERAGE_FIELDS = ("use_luma_average", "use_color_average", "use_cast_average")


def _with_fresh_auto_wb(config: WorkspaceConfig, contrast: Optional[tuple]) -> WorkspaceConfig:
    """*config* as an ML AWB command leaves it: the model's white, with no color set by hand on top."""
    neutral = replace(config.exposure, wb_cyan=0.0, wb_magenta=0.0, wb_yellow=0.0)
    return replace(config, process=with_auto_wb(config.process, True, contrast), exposure=neutral)


def _kept_own_exposure(count: int) -> str:
    locked = count_of(count, "locked frame")
    return tr("{value} kept its own exposure", value=locked) if count == 1 else tr("{value} kept their own exposure", value=locked)


def _own_bounds(process: ProcessConfig) -> ProcessConfig:
    """*process* off its roll or scene baseline, its local bounds cleared for a fresh measure."""
    return replace(process, use_luma_average=False, use_color_average=False, use_cast_average=False, **invalidate_local_bounds(process))


# Process-wide, so a cleared last_metrics never reissues a serial a canvas cache still holds.
_RENDER_SERIALS = itertools.count(1)


def _stamp_render_serial(last_metrics: Dict[str, Any], metrics: Dict[str, Any]) -> None:
    """Caller holds metrics_lock. A GPU normalized log is one pooled texture, so its
    identity cannot tell one render's content from the next."""
    if "normalized_log" in metrics:
        last_metrics["render_serial"] = next(_RENDER_SERIALS)


#: The scope passes a drag frame runs for each Analysis tab. A tab not listed draws only the histograms.
_VIEW_SCOPES = {
    "waveform": frozenset({"hist", "waveform"}),
    "parade": frozenset({"hist", "waveform"}),
    "vectorscope": frozenset({"hist", "vectorscope"}),
}
_HIST_ONLY = frozenset({"hist"})

#: A Film Base patch whose log luminance varies more than this across its pixels is not flat film.
_FILM_BASE_FLAT_DECADES = 0.02


def _same_rect(a: Optional[Tuple[float, ...]], b: Optional[Tuple[float, ...]]) -> bool:
    """Equal but for the rounding that quarter-turns and mirrors add."""
    if a is None or b is None:
        return a is b
    return all(math.isclose(x, y, abs_tol=1e-9) for x, y in zip(a, b))


def _crop_kind(config: WorkspaceConfig) -> Tuple[bool, bool]:
    return config.geometry.crop_rect is None, config.geometry.crop_from_auto


def _reverted_tool_config(tool: ToolMode, current: WorkspaceConfig, entry: WorkspaceConfig) -> WorkspaceConfig:
    """*current* with the fields *tool* writes put back to *entry*, in *current*'s orientation;
    other edits made meanwhile stay, turns and flips included."""
    g, analysis_rect = match_orientation(entry.geometry, entry.process.analysis_rect, current.geometry)
    if tool == ToolMode.CROP_MANUAL:
        crop_rect = current.geometry.crop_rect if _same_rect(current.geometry.crop_rect, g.crop_rect) else g.crop_rect
        geo = replace(
            current.geometry,
            crop_rect=crop_rect,
            crop_from_auto=g.crop_from_auto,
            crop_detect_key=g.crop_detect_key,
            fine_rotation=g.fine_rotation,
        )
        return replace(current, geometry=geo)
    if _same_rect(current.process.analysis_rect, analysis_rect):
        return current
    proc = replace(current.process, analysis_rect=analysis_rect)
    return replace(current, process=replace(proc, **invalidate_local_bounds(proc)))


class AppController(QObject):
    """
    Main application orchestrator.
    Manages UI state synchronization, background workers, and render flow.
    """

    image_updated = pyqtSignal()
    rotation_live = pyqtSignal(object)  # the geometry under the hand, ahead of any render
    rotation_live_ended = pyqtSignal()
    render_starting = pyqtSignal()  # the canvas can turn the print on screen until the render lands
    film_moved = pyqtSignal()  # the whole film on screen has a new place: another angle, or the print it waits for
    roll_folder_missing = pyqtSignal(str)  # a roll was opened but its folder, or every folder of its frames, is gone
    preview_loaded = pyqtSignal()
    metrics_available = pyqtSignal(dict)
    loading_started = pyqtSignal()
    load_failed = pyqtSignal()
    # Emitted before the GPU engine frees its texture pool; the canvas samples a
    # pooled texture directly and must drop it first.
    gpu_textures_released = pyqtSignal(bool)  # True: the device failed or goes too
    export_finished = pyqtSignal(float, list, str)  # elapsed seconds, the failed files' messages, the one folder written to
    render_requested = pyqtSignal(RenderTask)
    preview_load_requested = pyqtSignal(PreviewLoadTask)
    prefetch_load_requested = pyqtSignal(PreviewLoadTask)
    normalization_requested = pyqtSignal(NormalizationTask)
    background_normalization_requested = pyqtSignal(NormalizationTask)
    fade_roll_requested = pyqtSignal(FadeRollTask)
    # The Fade card's hint after Estimate Roll, and the frame names its tooltip lists.
    fade_roll_hint = pyqtSignal(str, str, str)
    batch_autocrop_requested = pyqtSignal(BatchAutoCropTask)
    batch_orient_requested = pyqtSignal(BatchOrientTask)
    first_orient_requested = pyqtSignal(BatchOrientTask)
    # Auto Orient has no model yet. Carries what to run after the download, or None when new photos wait for it.
    orient_model_needed = pyqtSignal(object)
    white_model_needed = pyqtSignal(object)  # the same for ML AWB
    thumbnail_render_requested = pyqtSignal(ThumbnailRenderTask)
    thumbnail_refresh_state_changed = pyqtSignal(bool)  # a background refresh started/stopped running
    analysis_buffer_preview_requested = pyqtSignal(float)
    analysis_buffer_drag_changed = pyqtSignal(bool)
    rotation_guide_requested = pyqtSignal()
    rotation_guide_dropped = pyqtSignal()  # a drag was let go
    keystone_lines_cleared = pyqtSignal()
    crop_guide_changed = pyqtSignal()
    dust_overlay_changed = pyqtSignal()
    zones_overlay_changed = pyqtSignal(bool)
    clipping_overlay_changed = pyqtSignal(bool)
    zone_highlight_changed = pyqtSignal()
    zone_hover_highlight_changed = pyqtSignal(bool)
    grain_focuser_changed = pyqtSignal(bool)
    printing_notes_changed = pyqtSignal(bool)
    cursor_probe_changed = pyqtSignal(bool)
    zones_style_changed = pyqtSignal(str)
    canvas_info_changed = pyqtSignal(int)
    printing_notes_requested = pyqtSignal()  # the canvas holds the annotated pixels
    proof_requested = pyqtSignal(ProofTask)
    proof_changed = pyqtSignal()  # opened, closed, a new round or a new picture in a cell
    zone_pins_changed = pyqtSignal()
    rgb_scan_mode_changed = pyqtSignal(bool)  # the mode changed from somewhere other than its button
    half_frame_mode_changed = pyqtSignal(bool)  # a roll became active; each remembers its own toggle
    zone_arm_changed = pyqtSignal(object)  # armed zone, or None
    asset_discovery_requested = pyqtSignal(AssetDiscoveryTask)
    auto_detect_all_splits_requested = pyqtSignal(AutoDetectAllSplitsTask)
    library_search_requested = pyqtSignal(LibrarySearchTask)
    library_index_scan_requested = pyqtSignal(list)  # library_roots(), for whole-library indexing
    library_search_finished = pyqtSignal(int)  # frames found (0 = nothing matched)
    library_cleared = pyqtSignal()  # the library changed elsewhere; the panel re-reads it
    new_roll_changed = pyqtSignal()  # the New Roll plan was saved, dropped or given to a roll
    first_scene_created = pyqtSignal()  # the loaded roll's first scene: the Film Strip sorts by scene
    scenes_detected = pyqtSignal()  # Detect Scenes found groups: the Light Table shows them by scene
    stitch_requested = pyqtSignal(object)
    contact_sheet_requested = pyqtSignal(object)  # ContactSheetJob
    hdr_requested = pyqtSignal(object)
    frame_merge_requested = pyqtSignal(list)
    trichrome_merge_requested = pyqtSignal(object)  # the three paths
    thumbnail_requested = pyqtSignal(list)
    thumbnail_cancel_requested = pyqtSignal()
    thumbnail_update_requested = pyqtSignal(ThumbnailUpdateTask)
    embedding_requested = pyqtSignal(list)
    thumbnail_activity_changed = pyqtSignal(str)
    tool_sync_requested = pyqtSignal()
    config_updated = pyqtSignal()
    brush_size_changed = pyqtSignal(int)
    monitor_profile_changed = pyqtSignal()
    # The display transform moved: a soft proof setting or the display profile. Both ride the
    # display LUT, so the canvas repaints the frame it shows at once (see repaint_display).
    display_transform_changed = pyqtSignal()
    compare_changed = pyqtSignal(bool)
    compare_frame_ready = pyqtSignal()
    compare_render_starting = pyqtSignal(bool, bool)
    compare_before_staged = pyqtSignal(bool)  # True when a GPU compare render overwrote the shared pool texture
    compare_hold_changed = pyqtSignal(bool)
    flat_output_changed = pyqtSignal(bool)
    launch_recipe_changed = pyqtSignal()  # the open frame's command-line export recipe came or went
    launch_export_done = pyqtSignal(bool)  # --quit-after-export finished; True when that launch started NegPy
    linear_output_changed = pyqtSignal(bool)
    bake_on_export_changed = pyqtSignal(bool)
    flat_peek_changed = pyqtSignal(bool)
    negative_peek_changed = pyqtSignal(bool)
    average_peek_changed = pyqtSignal(bool)
    embedded_peek_changed = pyqtSignal(bool)
    flatfield_peek_changed = pyqtSignal(bool)
    export_size_view_changed = pyqtSignal(bool)
    # The open frame's export render landed in state.export_view.
    export_view_ready = pyqtSignal()
    _export_view_requested = pyqtSignal(object, object)  # key, ExportTask
    zoom_requested = pyqtSignal(float)
    zoom_changed = pyqtSignal(float)
    _render_cleanup_requested = pyqtSignal(object)  # texture to spare, or None
    _ir_token_changed = pyqtSignal(str)  # the infrared RAW beside the open frame
    status_message_requested = pyqtSignal(str, int, str)
    status_progress_requested = pyqtSignal(int, int)
    # "" when no refresh is running.
    thumbnail_refresh_progress = pyqtSignal(str)
    baseline_progress = pyqtSignal(str)
    batch_started = pyqtSignal(str, bool)  # title, abortable
    batch_progress = pyqtSignal(int, int, str)  # current, total, label
    batch_finished = pyqtSignal()
    pixel_readout_rgb = pyqtSignal(object)  # (r255, g255, b255) tuple or None
    pixel_readout = pyqtSignal(object)  # (nx, ny, (r, g, b)) content-normalized, display-encoded 0..1; or None
    densitometer_readout = pyqtSignal(object)  # DensitometerReading or None
    tone_drag_changed = pyqtSignal(str)  # exposure field being slider-dragged; "" = drag ended
    local_drag_changed = pyqtSignal(bool)  # a selected-mask slider is under the mouse
    scan_devices_requested = pyqtSignal()
    scan_backend_requested = pyqtSignal(str)
    scan_requested = pyqtSignal(ScanRequest)
    scan_devices_ready = pyqtSignal(list)
    scan_progress = pyqtSignal(float, str)  # progress, phase name
    scan_finished = pyqtSignal(str)
    scan_error = pyqtSignal(str)
    scan_started = pyqtSignal()
    scan_cancelled = pyqtSignal()
    scan_ejected = pyqtSignal(bool)
    scan_calibrated = pyqtSignal()
    scan_calibrate_error = pyqtSignal(str)
    scan_eject_error = pyqtSignal(str)
    scan_strip_returned = pyqtSignal(bool)  # whether the strip is back in the holder
    scan_frame_done = pyqtSignal(int, str)  # batch: frame number, rgb path
    scan_batch_finished = pyqtSignal(list)  # batch: all completed rgb paths
    scan_batch_requested = pyqtSignal(BatchRequest)
    scan_eject_requested = pyqtSignal(str)
    scan_calibrate_requested = pyqtSignal(str)
    scan_media_poll_requested = pyqtSignal(str)
    scan_media_polled = pyqtSignal(str, object)  # device id; True, False, or None where the backend cannot tell
    scan_button_poll_requested = pyqtSignal(str)
    scan_button_polled = pyqtSignal(str, bool)  # device id; whether a scanner button is held
    scan_roll_preview_requested = pyqtSignal(RollPreviewRequest)
    scan_roll_preview_ready = pyqtSignal(object)  # one RollPreview per strip slot
    scan_roll_preview_finished = pyqtSignal()
    scan_prescan_requested = pyqtSignal(PrescanRequest)
    scan_prescan_ready = pyqtSignal(object)  # ScanResult from a low-DPI full-window preview
    scan_prescan_error = pyqtSignal(str)
    scan_meter_requested = pyqtSignal(MeterRequest)
    scan_exposure_metered = pyqtSignal(object, int)  # per-channel exposures, the frame metered
    scan_meter_error = pyqtSignal(str)
    capture_light_requested = pyqtSignal(int, int, int, int, str)
    capture_requested = pyqtSignal(CaptureRequest)
    capture_eject_requested = pyqtSignal(str)  # light port
    capture_light_set = pyqtSignal(int, int, int, int)
    capture_progress = pyqtSignal(float)
    capture_countdown = pyqtSignal(int)  # seconds left of the Capture Delay; 0 when the shot starts
    capture_channel = pyqtSignal(str)  # "R"/"G"/"B" as each triplet channel starts
    capture_camera_setting_applied = pyqtSignal(str)  # a set_camera_setting call ran to completion
    capture_live_view_failed = pyqtSignal(str)  # preview thread died after retries; session dropped
    capture_live_view_unsupported = pyqtSignal(str)  # body advertises no preview; none was attempted
    capture_focus_magnifier_unavailable = pyqtSignal(str)  # reason
    capture_finished = pyqtSignal(list)
    capture_clipped = pyqtSignal(str, float)  # a single-file capture's path, share of its picture at saturation
    capture_cancelled = pyqtSignal()
    capture_error = pyqtSignal(str)
    capture_status = pyqtSignal(str)
    capture_strip_finished = pyqtSignal(int, bool)  # frames scanned, the strip ran to its end
    capture_scan_button_pressed = pyqtSignal()  # the light's own Scan button (the Lento Dock's S)
    live_view_requested = pyqtSignal(LiveViewRequest)
    live_view_stop_requested = pyqtSignal()
    camera_session_close_requested = pyqtSignal()
    live_view_focus_magnifier_requested = pyqtSignal(bool)
    live_view_focus_magnifier_pos_requested = pyqtSignal(int, int)
    live_view_camera_setting_requested = pyqtSignal(str, int, str)
    capture_live_view_started = pyqtSignal(str)
    calibration_requested = pyqtSignal(CalibrationRequest)
    capture_calibration_progress = pyqtSignal(float, str)
    capture_calibration_finished = pyqtSignal(object)
    capture_calibration_exposure = pyqtSignal(str)  # "over"/"under": target unreachable, aborted, no preset
    exposure_probe_requested = pyqtSignal(ExposureProbeRequest)
    capture_exposure_probe_finished = pyqtSignal(object)  # (session, MeterReading)
    capture_exposure_probe_failed = pyqtSignal(object)  # (session, reason, camera_lost)
    sensor_response_requested = pyqtSignal(SensorResponseRequest)
    capture_sensor_response_progress = pyqtSignal(float, str)
    capture_sensor_response_measured = pyqtSignal(object)  # 3x3 array: sensor channel rows, LED columns
    capture_sensor_response_failed = pyqtSignal(str)
    presence_poll_requested = pyqtSignal(str)  # light port
    capture_presence_polled = pyqtSignal(bool, bool)  # camera, Scanlight
    poll_connection_requested = pyqtSignal(str)  # light port (auto-poll)
    connection_polled = pyqtSignal(dict)  # {usb_ok, usb_model, light_ok, light_detail}
    poll_light_temp_requested = pyqtSignal(str)  # light port (temp-only poll, runs even mid-live-view)
    light_temp_polled = pyqtSignal(object)  # Scanlight LED temperature °C, or None

    def __init__(self, session_manager: DesktopSessionManager):
        super().__init__()
        self.session = session_manager
        self.state: AppState = session_manager.state
        self._thumb_config: Optional[WorkspaceConfig] = None
        # The compare reference and label a held card eye borrowed (begin_card_compare).
        self._card_compare_saved: Optional[Tuple[Optional[WorkspaceConfig], str]] = None
        self._in_flight_compare_key: str = ""
        self._compare_before_turn: tuple = ()  # _compare_turn() of the stashed baseline
        self._compare_before_config: Optional[WorkspaceConfig] = None  # what the stashed baseline was printed with
        self._active_diptych_memo: tuple[str, Optional[tuple[dict, tuple[WorkspaceConfig, WorkspaceConfig]]]] = ("", None)
        # Halves already known to hold a real edit; spares _may_persist_measured_bounds a
        # repeat lookup per render. Only ever grows, since a row is never deleted mid-session.
        self._measured_half_rows: set[str] = set()
        self._first_render_t0: Optional[float] = None
        self._export_start_time = 0.0
        self._export_errors: list[str] = []
        self._export_folder = ""
        # (roll id, pushing frame, pushed cards, their roll fields before the push)
        self._frame_merge_trash = True
        self._discovery_running = False
        self._auto_open_after_discovery = False
        self._select_after_discovery: Optional[str] = None
        self._launch_recipes: dict[str, tuple[LaunchRecipe, Optional[ExportPreset]]] = {}
        self._intent_before_recipe: Optional[tuple[bool, bool]] = None
        self._launch_quit_pending: Optional[bool] = None
        self._replace_after_discovery = False
        self._reselect_after_discovery: Optional[str] = None
        self._announce_rgb = False
        self._user_add_after_discovery = False
        self._extras_notice: Optional[str] = None
        self._pending_capture_imports: Dict[str, _PendingCaptureImport] = {}
        self._pending_asset_discoveries: List[_DiscoveryRequest] = []
        self._active_discovery_keys: frozenset[str] = frozenset()
        self._pending_scanned_file: Optional[str] = None
        self._scan_as_roll = False
        self._scan_roll_name = ""
        self._scan_film: tuple[str, Optional[str]] = ("", None)
        self._batch_frame_selected = False
        self._gpu_fallback_notified = False
        self._cleaned_up = False
        self._active_batch: Optional[str] = None
        self._active_batch_title = ""
        self._active_batch_abortable = False
        self._batch_serial = 0
        self._active_batch_token: Optional[int] = None
        self._normalization_scope: Optional[str] = None
        self._normalization_measured: Optional[Set[str]] = None
        self._scene_queue: List[str] = []
        # (roll id, scene id, frame hashes, their meter inputs, whether a baseline existed) of the
        # running background Roll Analysis.
        self._background_baseline: Optional[BackgroundBaseline] = None
        # Auto Orient looks at a photo once, when it is new: the loaded frames that still wait, the
        # background run's token, and the open photo's result until its preview lands.
        self._orient_unseen: set[str] = set()  # hashes of the frames that wait for their first look
        self._first_orient_token: Optional[int] = None
        self._first_look: Optional[Tuple[int, BatchOrientResult]] = None
        self._background_baseline_timer = QTimer(self)
        self._background_baseline_timer.setSingleShot(True)
        self._background_baseline_timer.setInterval(2000)
        self._background_baseline_timer.timeout.connect(self._run_background_passes)
        # Per frame hash, what the last background check read: (render path, waits for Auto Crop, meter inputs).
        self._baseline_seen: Dict[str, tuple] = {}
        # True while a hot-folder-triggered discovery owns the batch lane. Thumbnail
        # loading is an independent background queue and never owns this state.
        self._hot_folder_sequence_active = False
        self._autocrop_batch_token: Optional[int] = None
        self._autocrop_dispatched = 0
        self._autocrop_preflight_skipped = 0
        # Per frame hash: its resolved Auto Crop when the run started.
        self._autocrop_started_auto: Dict[str, bool] = {}
        # The roll the running Estimate Roll reads.
        self._fade_roll_target: Optional[str] = None
        self._autocrop_cancel_requested = False
        self._orient_batch_token: Optional[int] = None
        self._orient_cancel_requested = False
        # The analysis a run of Auto-crop all frames was started for, run when it finishes.
        self._analysis_after_crop: Optional[Callable[[], None]] = None
        # Background thumbnail refresh runs off the shared batch lane entirely — it must
        # never block Export or another user-triggered batch — so it tracks its own
        # generation instead of `_batch_serial`/`_active_batch_token`.
        self._thumbnail_render_generation = 0
        self._thumbnail_render_running = False
        # Hashes dispatched in the current generation with no `rendered` signal yet.
        self._thumbnail_render_pending: set[str] = set()
        # Hashes a pre-emption cut short, retried once the pre-empting batch is done.
        self._thumbnail_render_resume: set[str] = set()
        self._thumbnail_render_announced = True
        self._stale_seed_pending: list[dict] = []
        # Thumbnail keys of loaded frames that show a first preview: nothing has rendered them yet.
        self._first_previews: set[str] = set()
        self._straighten_pending: Dict[str, dict] = {}
        self._dotted_refresh_waiting = False
        # A stop holds for the first previews it left, until automatic updates ask for all of them again.
        self._first_previews_stopped = False
        # Thumbnail key to settings fingerprint of each background render that is being made into a thumbnail.
        self._renders_landing: Dict[str, str] = {}
        # True between cancel_thumbnail_refresh() and the worker's cancelled signal
        # landing — marks that cancellation as a user stop, not a pre-emption, so the
        # cancelled handler does not resume the frames still pending.
        self._thumbnail_render_user_cancelled = False
        # [decode seconds, render seconds, frames] of the running refresh.
        self._thumbnail_render_timing = [0.0, 0.0, 0]
        self.flush_export_settings: Optional[Callable[[], None]] = None
        # Thumbnails turned on disk before the film strip had them: the thumbnail worker may have
        # read the file before the turn, so the strip reads it again.
        self._thumbnails_turned_unshown: Set[str] = set()

        # Which caller owns the embedding batch currently running on the shared
        # EmbeddingWorker -- "embeddings" (in-session) or "library_index" (whole
        # library). Set right before each embedding_requested.emit.
        self._embedding_batch_owner = "embeddings"
        # Requested while index_library() was still walking/hashing -- before there is
        # any embedding batch for EmbeddingWorker.cancel() to actually stop.
        self._library_index_cancelled = False

        self.preview_service = PreviewManager()
        self.batch_autocrop_preview_service = PreviewManager()
        self.thumbnail_render_preview_service = PreviewManager()
        self.watcher = FolderWatchService()
        self.asset_store = LocalAssetStore(APP_CONFIG.cache_dir, APP_CONFIG.user_icc_dir)
        self.asset_store.initialize()
        # Lazy, UI-thread-only CLIP text tower for embedding search queries -- a
        # separate instance from EmbeddingWorker's, which runs on its own thread.
        self._search_clip_model: Optional[semantic_model.ClipModel] = None

        # Thread management
        self.render_thread = QThread()
        self.render_worker = RenderWorker()
        self.render_worker.moveToThread(self.render_thread)
        self.render_thread.start()

        self.export_thread = QThread()
        self.export_worker = ExportWorker()
        self.export_worker.moveToThread(self.export_thread)
        # Shares the export thread: the batch lane serializes them anyway.
        self.stitch_worker = StitchWorker()
        self.stitch_worker.moveToThread(self.export_thread)
        self.hdr_worker = HdrWorker()
        self.hdr_worker.moveToThread(self.export_thread)
        self.frame_merge_worker = FrameMergeWorker()
        self.frame_merge_worker.moveToThread(self.export_thread)
        self.triplet_probe_worker = TripletProbeWorker()
        self.triplet_probe_worker.moveToThread(self.export_thread)
        self.export_thread.start()

        self.thumb_thread = QThread()
        self.thumb_worker = ThumbnailWorker(self.asset_store)
        self.thumb_worker.moveToThread(self.thumb_thread)
        # Shares the thumbnail thread: same I/O/CPU profile, and embedding indexing
        # runs right after a thumbnail batch finishes, never alongside it.
        self.embedding_worker = EmbeddingWorker(self.asset_store, self.session.repo)
        self.embedding_worker.moveToThread(self.thumb_thread)
        self.thumb_thread.start()

        self.norm_thread = QThread()
        self.norm_worker = NormalizationWorker(self.preview_service)
        self.norm_worker.moveToThread(self.norm_thread)
        self.bg_norm_worker = NormalizationWorker(self.preview_service)
        self.bg_norm_worker.moveToThread(self.norm_thread)
        self.batch_autocrop_worker = BatchAutoCropWorker(self.batch_autocrop_preview_service)
        self.batch_autocrop_worker.moveToThread(self.norm_thread)
        self.batch_orient_worker = BatchOrientWorker(self.batch_autocrop_preview_service)
        self.batch_orient_worker.moveToThread(self.norm_thread)
        self.first_orient_worker = BatchOrientWorker(self.preview_service)
        self.first_orient_worker.moveToThread(self.norm_thread)
        self.thumbnail_render_worker = ThumbnailRenderWorker(self.thumbnail_render_preview_service, self.preview_service)
        self.thumbnail_render_worker.moveToThread(self.norm_thread)
        self.fade_roll_worker = FadeRollWorker(self.preview_service)
        self.fade_roll_worker.moveToThread(self.norm_thread)
        self.norm_thread.start()

        self.discovery_thread = QThread()
        self.discovery_worker = AssetDiscoveryWorker()
        self.discovery_worker.moveToThread(self.discovery_thread)
        # Shares the discovery thread: a library search ends in a discovery anyway,
        # and neither should ever run while the other is walking the disk.
        self.library_worker = LibrarySearchWorker()
        self.library_worker.moveToThread(self.discovery_thread)
        self.discovery_thread.start()

        self.preview_load_thread = QThread()
        self.preview_load_state = PreviewLoadState()
        self.preview_load_worker = PreviewLoadWorker(self.preview_service, state=self.preview_load_state)
        self.preview_load_worker.moveToThread(self.preview_load_thread)
        self.preview_load_thread.start()

        # Own thread: LibRaw cannot stop an unpack mid-read, and a click must not queue behind it.
        self.prefetch_load_thread = QThread()
        self.prefetch_load_worker = PreviewLoadWorker(self.preview_service, state=self.preview_load_state)
        self.prefetch_load_worker.moveToThread(self.prefetch_load_thread)
        self.prefetch_load_thread.start()

        self.scan_thread = QThread()
        self.scan_worker = ScanWorker()
        self.scan_worker.moveToThread(self.scan_thread)
        self.scan_thread.start()

        self.capture_thread = QThread()
        self.capture_worker = CaptureWorker()
        self.capture_worker.moveToThread(self.capture_thread)
        # Started lazily on first capture use (_ensure_capture_thread). A *running* QThread
        # aborts if destroyed without quit(), and controller unit tests never scan, so an
        # unstarted thread stays invisible to their teardown loops. The app starts it as
        # soon as the Camera Scanning tab polls or the user acts.
        self._capture_thread_started = False

        self.contact_sheet_preview = ContactSheetPreview()
        self._contact_sheet_pending: Optional[dict] = None
        self._contact_sheet_folder = ""

        self.canvas: Any = None
        # Set while a Fine Rotation handle is down: the photo, the edit it began from and _crop_before_turns of that,
        # and the geometry under the hand.
        self._turn_start: Optional[Tuple[Optional[str], GeometryConfig, GeometryConfig]] = None
        self.hand_geometry: Optional[GeometryConfig] = None
        self._warping: bool = False  # the handle of a slider that warps the frame is down
        self._unsettled: bool = False  # the edit's last frame is one of a drag
        # (buffer, _film_render_key, Fine Rotation) of the last render asked for, or None when that is not the whole film.
        self._film: Optional[tuple] = None
        self._other_view_runs: bool = False
        self.print_awaited: bool = False  # the last render asked for shows the edit's print
        # Per photo: the geometry with the crop as it was drawn or found, the one with that crop as the last turn left
        # it, and the shape of the preview it was turned on.
        self._crops_before_turns: Dict[Optional[str], Tuple[GeometryConfig, GeometryConfig, Tuple[int, ...]]] = {}
        # Per photo: the geometry before a turn that was made while the photo still loaded.
        self._turned_unseen: Dict[Optional[str], GeometryConfig] = {}
        self._is_rendering = False
        self._busy_toast = False
        self._pending_render_task: Any = None
        # Renders that never reach the screen (compare captures, proofs) but
        # overwrite the engine's output texture. Every RenderTask carries the count it started at.
        self._pool_overwrites = 0
        # The count of the edit render on screen, or None. The texture still holds that edit only
        # while the two counts agree.
        self._shown_pool_stamp: Optional[int] = None

        # Correction states share the bounded cache, so toggling back can paint immediately.
        self._render_memo = RenderMemo(keep_variants=True)
        # (source_hash, memo_key, content_rect) of the on-screen GPU render; load_file
        # files its texture under this on the way out.
        self._last_render_identity: Optional[tuple] = None
        self._expected_render_key = ""
        # The number of the proof round in force; frames of any other round are dropped.
        self._proof_request = 0
        # The Step each proof was left on.
        self._proof_steps: dict[ProofKind, int] = {}

        self._render_debounce = QTimer()
        self._render_debounce.setSingleShot(True)
        self._render_debounce.setInterval(50)
        self._render_debounce.timeout.connect(self.request_render)
        # The export render takes seconds, so it waits for an edit to settle.
        self._export_view_timer = QTimer()
        self._export_view_timer.setSingleShot(True)
        self._export_view_timer.setInterval(400)
        self._export_view_timer.timeout.connect(self._dispatch_export_view)
        self._export_view_thread: Optional[QThread] = None
        self._export_view_worker: Optional[ExportViewWorker] = None
        self._export_view_busy = False
        self._dispatched_render_state: Optional[tuple] = None  # _render_state() of the last plain render
        self._geometry_turn_gen: int = 0

        self._crop_bounds_dirty = False
        # (tool, file hash, config) when Crop or Draw Region opened: what Esc puts back.
        self._tool_entry: Optional[Tuple[ToolMode, Optional[str], WorkspaceConfig]] = None
        self._average_peek_hash: Optional[str] = None  # the frame the average peek prints; a plain render on another carries it
        self._peek_sections: Optional[tuple] = None  # _peek_hidden_sections() when a scan peek opened; a render of others ends it
        self._keystone_lines: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {}
        self._zone_preview_shown = False
        self._pin_dragging = False
        self._pin_solution: Optional[Any] = None

        self._cursor_readout_timer = QTimer()
        self._cursor_readout_timer.setSingleShot(True)
        self._cursor_readout_timer.setInterval(33)

        self._brush_size_accum: float = 0.0
        self._brush_size_dir: int = 0
        self._brush_persist_timer = QTimer()
        self._brush_persist_timer.setSingleShot(True)
        self._brush_persist_timer.setInterval(200)
        self._brush_persist_timer.timeout.connect(self._flush_brush_size)
        self._cursor_readout_timer.timeout.connect(self._emit_pixel_readout)
        self._pending_cursor_nx: Optional[float] = None
        self._pending_cursor_ny: Optional[float] = None
        self._prefetch_gen = 0
        self._decoded_source_token: Optional[str] = None
        self._previewed_meter_cards: set[str] = set()  # cards a slider tick moved a meter input on
        #: The texture the canvas is displaying, kept alive across back-to-back reloads.
        self._spared_texture: Optional[GPUTexture] = None
        self._preview_load_t0 = 0.0
        self._requested_file_path: str = ""
        self._foreground_preview_generation: Optional[int] = None
        self._whole_pair_load: Optional[tuple] = None  # (task, source token) of load_whole_pair
        self._neighbor_prefetch_generation: Optional[int] = None
        self._neighbor_prefetch_queue: list[PreviewLoadTask] = []
        self._prefetch_wave_tasks: list[tuple[PreviewLoadTask, bool]] = []
        # (generation, path, heavy) of every decode the prefetch worker still holds.
        self._prefetch_in_flight: list[tuple[int, str, bool]] = []
        self._thumbnail_queue_active = False
        # The frame copies the thumbnail queue was last sent, with their stamped film process.
        self._thumbnail_backlog: List[dict] = []
        self._thumbnails_paused_for_foreground = False
        self.sharp_viewer = SharpViewer(self)
        self.sharp_viewer.version_ready.connect(self.on_sharp_proof)

        self._connect_signals()

    def register_canvas(self, canvas: Any) -> None:
        """
        Registers the canvas and connects its signals.
        """
        self.canvas = canvas
        self.sharp_viewer.attach(canvas)
        self.zoom_requested.connect(self.canvas.set_zoom)
        self.canvas.zoom_changed.connect(self.zoom_changed.emit)
        self.canvas.cursor_position_changed.connect(self.on_cursor_moved)
        self.canvas.cursor_left_canvas.connect(self.on_cursor_left)

        from negpy.desktop.view.canvas.toolbar import CANVAS_COLORS

        idx = self.state.canvas_bg_index
        _, (r, g, b), _ = CANVAS_COLORS[idx]
        self.canvas.set_background_color(r, g, b)

    def on_cursor_moved(self, nx: float, ny: float) -> None:
        self._pending_cursor_nx = nx
        self._pending_cursor_ny = ny
        if not self._cursor_readout_timer.isActive():
            self._cursor_readout_timer.start()

    def on_cursor_left(self) -> None:
        self._pending_cursor_nx = None
        self._pending_cursor_ny = None
        self.pixel_readout_rgb.emit(None)
        self.pixel_readout.emit(None)
        self.densitometer_readout.emit(None)

    def _emit_pixel_readout(self) -> None:
        nx, ny = self._pending_cursor_nx, self._pending_cursor_ny
        if nx is None or ny is None or self.canvas is None:
            return
        rgb = self.canvas.get_pixel_rgb(nx, ny)
        if rgb is None:
            return
        r, g, b = rgb
        r255 = int(round(max(0.0, min(1.0, r)) * 255))
        g255 = int(round(max(0.0, min(1.0, g)) * 255))
        b255 = int(round(max(0.0, min(1.0, b)) * 255))
        self.pixel_readout_rgb.emit((r255, g255, b255))
        self.pixel_readout.emit((nx, ny, (r, g, b)))
        self.densitometer_readout.emit(self._compute_densitometer_reading(nx, ny, rgb))

    def _compute_densitometer_reading(self, nx: float, ny: float, display_rgb: tuple) -> Optional[Any]:
        """Probe the normalized-log frame under the cursor; None when unavailable."""
        from negpy.features.exposure.densitometer import compute_reading

        bounds = self.state.last_metrics.get("final_bounds") or self.state.last_metrics.get("log_bounds")
        if bounds is None:
            return None
        val = self._sample_normalized_log(nx, ny)
        if val is None:
            return None
        return compute_reading(val, bounds, display_rgb)

    def _sample_normalized_log(self, nx: float, ny: float, radius: int = 0) -> Optional[Tuple[float, float, float]]:
        """Mean of the (2·radius+1)² normalized-log patch at content-normalized nx,ny;
        None when no frame is probed. Shared by the hover probe (1×1) and zone pins."""
        patch = self._sample_normalized_patch(nx, ny, radius)
        if patch is None:
            return None
        val = patch.mean(axis=0)
        return (float(val[0]), float(val[1]), float(val[2]))

    def _sample_normalized_patch(self, nx: float, ny: float, radius: int = 0) -> Optional[np.ndarray]:
        """The (n, 3) normalized-log pixels of the patch at content-normalized nx,ny, or None."""
        from negpy.features.exposure.densitometer import map_display_to_norm

        metrics = self.state.last_metrics
        nl = metrics.get("normalized_log")
        if nl is None or self.canvas is None:
            return None
        disp = self.canvas.display_size()
        if disp is None:
            return None
        if isinstance(nl, np.ndarray):
            norm_h, norm_w = nl.shape[:2]
        else:
            norm_w, norm_h = nl.width, nl.height
        # nx,ny arrive content-normalized, because the overlay subtracts the border.
        # Passing content_rect here would compensate twice.
        pos = map_display_to_norm(
            nx,
            ny,
            disp[0],
            disp[1],
            None,
            metrics.get("active_roi"),
            bool(metrics.get("crop_preview_full")),
            norm_w,
            norm_h,
        )
        if pos is None:
            return None
        x, y = pos
        x0, x1 = max(0, x - radius), min(norm_w, x + radius + 1)
        y0, y1 = max(0, y - radius), min(norm_h, y + radius + 1)
        try:
            if isinstance(nl, np.ndarray):
                return np.asarray(nl[y0:y1, x0:x1], dtype=np.float32).reshape(-1, nl.shape[2])[:, :3]
            region = np.asarray(nl.readback_region(x0, y0, x1 - x0, y1 - y0), dtype=np.float32)
            return region[..., :3].reshape(-1, 3)
        except Exception:
            return None

    def set_status(self, message: str, timeout: int = 0, kind: str = "info") -> None:
        """kind: "info" | "warning" | "error" — the HUD colours the toast by it."""
        self.status_message_requested.emit(message, timeout, kind)

    def _flush_brush_size(self) -> None:
        """Persist a debounced wheel/pinch brush-size adjustment as one history and DB write."""
        self._brush_persist_timer.stop()
        self.session.commit_brush_size()

    def adjust_brush_size(self, delta: float) -> None:
        """Nudge the shared heal/scratch/exclusion brush diameter, clamped to its slider's
        range. The canvas routes here rather than to the widget: the slider is out of reach
        while an exclusion is painted with no tool active."""
        if not math.isfinite(delta) or delta == 0.0:
            return
        old_size = int(self.state.config.retouch.manual_dust_size)
        direction = 1 if delta > 0.0 else -1
        accum = delta + (self._brush_size_accum if direction == self._brush_size_dir else 0.0)
        self._brush_size_dir = direction
        step = round(accum)
        size = int(min(HEAL_SIZE_MAX, max(HEAL_SIZE_MIN, old_size + step)))
        # A step that reaches a limit drops the remainder, so the way back starts at once.
        at_limit = size in (int(HEAL_SIZE_MIN), int(HEAL_SIZE_MAX))
        self._brush_size_accum = 0.0 if step and at_limit else accum - step
        if size == old_size:
            return
        self.session.preview_brush_size(size)
        self._brush_persist_timer.start()
        if self.canvas is not None:
            self.canvas.overlay.refresh_brush_cursor(old_size)
        self.brush_size_changed.emit(size)
        self.set_status(tr("Brush Size {size} px", size=size), 1500)

    def _connect_signals(self) -> None:
        # A lock moves with an edit, a push, a paste or a reset; each ends in config_updated.
        self.config_updated.connect(self.session.refresh_own_marks)
        self.config_updated.connect(self._schedule_baseline_after_edit)
        self.render_requested.connect(self.render_worker.process)
        self.proof_requested.connect(self.render_worker.build_proof)
        self._render_cleanup_requested.connect(self.render_worker.cleanup)
        self._ir_token_changed.connect(self.render_worker.set_ir_token)
        self.render_worker.proof_frame.connect(self.on_proof_frame)
        self.render_worker.proof_failed.connect(self.on_proof_failed)
        self.render_worker.busy.connect(self._on_render_busy)
        self.render_worker.finished.connect(self._on_render_finished)
        self.render_worker.metrics_updated.connect(self._on_metrics_updated)
        self.render_worker.error.connect(self._on_render_error)

        self.export_worker.progress.connect(self._on_batch_progress)
        self.export_worker.batch_written.connect(self._on_export_batch_written)
        self.export_worker.finished.connect(self._on_export_finished)
        self.export_worker.cancelled.connect(self._on_export_batch_cancelled)
        self.export_worker.error.connect(self._on_export_task_error)
        self.export_worker.warning.connect(self._on_export_task_warning)
        self.export_worker.contact_sheet_written.connect(self._on_contact_sheet_written)
        self.contact_sheet_requested.connect(self.export_worker.run_contact_sheet)
        self.contact_sheet_preview.prepared.connect(self._on_contact_sheet_prepared)

        self.stitch_requested.connect(self.stitch_worker.run)
        self.stitch_worker.progress.connect(self._on_batch_progress)
        self.stitch_worker.registered.connect(self._on_stitch_registered)
        self.stitch_worker.cancelled.connect(self._on_stitch_cancelled)
        self.stitch_worker.error.connect(self._on_stitch_error)

        self.frame_merge_requested.connect(self.frame_merge_worker.run)
        self.frame_merge_worker.progress.connect(self._on_batch_progress)
        self.frame_merge_worker.finished.connect(self._on_frame_merge_finished)

        self.trichrome_merge_requested.connect(self.triplet_probe_worker.run)
        self.triplet_probe_worker.progress.connect(self._on_batch_progress)
        self.triplet_probe_worker.placed.connect(self._on_triplet_placed)

        self.hdr_requested.connect(self.hdr_worker.run)
        self.hdr_worker.progress.connect(self._on_batch_progress)
        self.hdr_worker.solved.connect(self._on_hdr_solved)
        self.hdr_worker.cancelled.connect(self._on_hdr_cancelled)
        self.hdr_worker.error.connect(self._on_hdr_error)

        self.thumbnail_requested.connect(self.thumb_worker.generate)
        self.thumbnail_cancel_requested.connect(self.thumb_worker.cancel)
        self.thumb_worker.activity.connect(self._on_thumbnail_activity)
        self.thumbnail_update_requested.connect(self.thumb_worker.update_rendered)
        self.thumb_worker.partial.connect(self._apply_thumbnails)
        self.thumb_worker.rendered_finished.connect(self._on_rendered_thumbnail)

        self.embedding_requested.connect(self.embedding_worker.generate)
        self.embedding_worker.progress.connect(self._on_embedding_progress)
        self.embedding_worker.partial.connect(self._apply_embeddings)
        self.embedding_worker.finished.connect(self._on_embeddings_finished)
        self.embedding_worker.error.connect(self._on_embedding_batch_error)

        self.normalization_requested.connect(self.norm_worker.process)
        self.norm_worker.progress.connect(self._on_normalization_progress)
        self.norm_worker.finished.connect(self._on_normalization_finished)
        self.norm_worker.detected.connect(self._on_scenes_detected)
        self.norm_worker.cancelled.connect(self._on_normalization_cancelled)
        self.norm_worker.error.connect(self._on_normalization_error)
        self.background_normalization_requested.connect(self.bg_norm_worker.process)
        self.fade_roll_requested.connect(self.fade_roll_worker.process)
        self.fade_roll_worker.progress.connect(self._on_fade_roll_progress)
        self.fade_roll_worker.finished.connect(self._on_fade_roll_finished)
        self.fade_roll_worker.cancelled.connect(lambda: self._on_batch_cancelled("fade_roll"))
        self.fade_roll_worker.error.connect(self._on_fade_roll_error)
        self.bg_norm_worker.finished.connect(self._on_background_baseline)
        self.bg_norm_worker.progress.connect(self._on_background_baseline_progress)
        self.bg_norm_worker.cancelled.connect(self._on_background_baseline_cancelled)
        self.bg_norm_worker.error.connect(self._on_background_baseline_failed)

        self.batch_autocrop_requested.connect(self.batch_autocrop_worker.process)
        self.batch_autocrop_worker.progress.connect(self._on_batch_autocrop_progress)
        self.batch_autocrop_worker.finished.connect(self._on_batch_autocrop_finished)
        self.batch_autocrop_worker.cancelled.connect(self._on_batch_autocrop_cancelled)
        self.batch_autocrop_worker.error.connect(self._on_batch_autocrop_error)

        self.batch_orient_requested.connect(self.batch_orient_worker.process)
        self.batch_orient_worker.progress.connect(self._on_batch_orient_progress)
        self.batch_orient_worker.finished.connect(self._on_batch_orient_finished)
        self.batch_orient_worker.cancelled.connect(self._on_batch_orient_cancelled)
        self.batch_orient_worker.error.connect(self._on_batch_orient_error)
        self.first_orient_requested.connect(self.first_orient_worker.process)
        self.first_orient_worker.finished.connect(self._on_first_orient_finished)
        self.first_orient_worker.cancelled.connect(self._on_first_orient_cancelled)
        self.first_orient_worker.error.connect(self._on_first_orient_error)
        self.bg_norm_worker.oriented.connect(self._turn_new_frames)

        self.thumbnail_render_requested.connect(self.thumbnail_render_worker.process)
        self.thumbnail_render_worker.frame_started.connect(self._on_thumbnail_render_frame_started)
        self.thumbnail_render_worker.progress.connect(self._on_thumbnail_render_progress)
        self.thumbnail_render_worker.rendered.connect(self._on_thumbnail_rendered)
        self.thumbnail_render_worker.finished.connect(self._on_thumbnail_render_finished)
        self.thumbnail_render_worker.cancelled.connect(self._on_thumbnail_render_cancelled)
        self.thumbnail_render_worker.error.connect(self._on_thumbnail_render_error)
        self.session.frames_edited_offscreen.connect(self._on_frames_edited_offscreen)
        self.session.carried_turn_changed.connect(lambda: self._straighten_thumbnails(self.state.uploaded_files))
        self.session.auto_thumbnail_refresh_changed.connect(self._on_auto_thumbnail_refresh_changed)
        self.session.auto_roll_average_changed.connect(self._on_auto_roll_average_changed)
        self.session.auto_orient_new_changed.connect(self._on_auto_orient_new_changed)
        self.session.auto_wb_new_changed.connect(lambda on: self.white_balance_new_frames())

        self.asset_discovery_requested.connect(self.discovery_worker.process)
        self.discovery_worker.progress.connect(self._on_discovery_progress)
        self.discovery_worker.finished.connect(self._on_discovery_finished)
        self.discovery_worker.error.connect(self._on_discovery_batch_error)
        self.discovery_worker.rgb_grouped.connect(self._on_rgb_grouped)
        self.auto_detect_all_splits_requested.connect(self.discovery_worker.process_auto_detect_all_splits)
        self.discovery_worker.splits_detected.connect(self._on_splits_detected)
        self.library_search_requested.connect(self.library_worker.search)
        self.library_worker.progress.connect(self._on_library_walk_progress)
        self.library_worker.finished.connect(self._on_library_search_finished)
        self.library_worker.error.connect(self._on_library_search_error)
        self.library_index_scan_requested.connect(self.library_worker.scan_for_indexing)
        self.library_worker.indexing_scanned.connect(self._on_library_index_scanned)

        self.preview_load_requested.connect(self.preview_load_worker.process)
        self.preview_load_worker.splash.connect(self._on_splash_preview)
        self.preview_load_worker.oriented.connect(self._on_first_look)
        self.preview_load_worker.finished.connect(self._on_preview_loaded)
        self.preview_load_worker.error.connect(self._on_preview_load_error)
        self.preview_load_worker.load_failed.connect(self._on_preview_load_failed)
        self.prefetch_load_requested.connect(self.prefetch_load_worker.enqueue_prefetch)
        self.prefetch_load_worker.prefetch_finished.connect(self._on_neighbor_prefetch_finished)

        self.scan_devices_requested.connect(self.scan_worker.list_devices)
        self.scan_backend_requested.connect(self.scan_worker.set_backend)
        self.scan_worker.devices_ready.connect(self.scan_devices_ready.emit)
        self.scan_worker.progress.connect(self.scan_progress.emit)
        self.scan_worker.finished.connect(self._on_scan_finished)
        self.scan_worker.error.connect(self.scan_error.emit)
        self.scan_requested.connect(self.scan_worker.run_scan)
        self.scan_batch_requested.connect(self.scan_worker.run_batch)
        self.scan_eject_requested.connect(self.scan_worker.eject)
        self.scan_calibrate_requested.connect(self.scan_worker.calibrate)
        self.scan_media_poll_requested.connect(self.scan_worker.poll_media)
        self.scan_worker.media_polled.connect(self.scan_media_polled.emit)
        self.scan_button_poll_requested.connect(self.scan_worker.poll_button)
        self.scan_worker.button_polled.connect(self.scan_button_polled.emit)
        self.scan_worker.cancelled.connect(self.scan_cancelled.emit)
        self.scan_worker.frame_done.connect(self._on_scan_frame_done)
        self.scan_worker.batch_finished.connect(self._on_scan_batch_finished)
        self.scan_worker.ejected.connect(self.scan_ejected.emit)
        self.scan_worker.eject_error.connect(self.scan_eject_error.emit)
        self.scan_worker.calibrated.connect(self.scan_calibrated.emit)
        self.scan_worker.calibrate_error.connect(self.scan_calibrate_error.emit)
        self.scan_worker.strip_returned.connect(self.scan_strip_returned.emit)
        self.scan_roll_preview_requested.connect(self.scan_worker.run_roll_preview)
        self.scan_worker.roll_preview_ready.connect(self.scan_roll_preview_ready.emit)
        self.scan_worker.roll_preview_finished.connect(self.scan_roll_preview_finished.emit)
        self.scan_prescan_requested.connect(self.scan_worker.run_prescan)
        self.scan_worker.prescan_ready.connect(self.scan_prescan_ready.emit)
        self.scan_worker.prescan_error.connect(self.scan_prescan_error.emit)
        self.scan_meter_requested.connect(self.scan_worker.run_meter)
        self.scan_worker.exposure_metered.connect(self.scan_exposure_metered.emit)
        self.scan_worker.meter_error.connect(self.scan_meter_error.emit)
        self.capture_light_requested.connect(self.capture_worker.set_light)
        self.capture_requested.connect(self.capture_worker.run_capture)
        self.capture_eject_requested.connect(self.capture_worker.eject_film)
        self.capture_worker.light_set.connect(self.capture_light_set.emit)
        self.capture_worker.progress.connect(self.capture_progress.emit)
        self.capture_worker.countdown.connect(self.capture_countdown.emit)
        self.capture_worker.channel.connect(self.capture_channel.emit)
        self.capture_worker.camera_setting_applied.connect(self.capture_camera_setting_applied.emit)
        self.capture_worker.live_view_failed.connect(self.capture_live_view_failed.emit)
        self.capture_worker.live_view_unsupported.connect(self.capture_live_view_unsupported.emit)
        self.capture_worker.focus_magnifier_unavailable.connect(self.capture_focus_magnifier_unavailable.emit)
        self.capture_worker.finished.connect(self._on_capture_finished)
        self.capture_worker.clipped.connect(self.capture_clipped.emit)
        self.capture_worker.cancelled.connect(self.capture_cancelled.emit)
        self.capture_worker.error.connect(self.capture_error.emit)
        self.capture_worker.status.connect(self.capture_status.emit)
        self.capture_worker.flat_captured.connect(self._on_capture_flat)
        self.capture_worker.strip_finished.connect(self.capture_strip_finished.emit)
        self.capture_worker.scan_button_pressed.connect(self.capture_scan_button_pressed.emit)
        self.live_view_requested.connect(self.capture_worker.start_live_view)
        self.live_view_stop_requested.connect(self.capture_worker.stop_live_view)
        self.camera_session_close_requested.connect(self.capture_worker.close_camera_session)
        self.live_view_focus_magnifier_requested.connect(self.capture_worker.set_focus_magnifier)
        self.live_view_focus_magnifier_pos_requested.connect(self.capture_worker.set_focus_magnifier_pos)
        self.live_view_camera_setting_requested.connect(self.capture_worker.set_camera_setting)
        self.capture_worker.live_view_started.connect(self.capture_live_view_started.emit)
        self.calibration_requested.connect(self.capture_worker.run_calibration)
        self.capture_worker.calibration_progress.connect(self.capture_calibration_progress.emit)
        self.capture_worker.calibration_finished.connect(self.capture_calibration_finished.emit)
        self.capture_worker.calibration_exposure.connect(self.capture_calibration_exposure.emit)
        self.exposure_probe_requested.connect(self.capture_worker.run_exposure_probe)
        self.capture_worker.exposure_probe_finished.connect(self.capture_exposure_probe_finished.emit)
        self.capture_worker.exposure_probe_failed.connect(self.capture_exposure_probe_failed.emit)
        self.sensor_response_requested.connect(self.capture_worker.measure_sensor_response)
        self.capture_worker.sensor_response_progress.connect(self.capture_sensor_response_progress.emit)
        self.capture_worker.sensor_response_measured.connect(self.capture_sensor_response_measured.emit)
        self.capture_worker.sensor_response_failed.connect(self.capture_sensor_response_failed.emit)
        self.presence_poll_requested.connect(self.capture_worker.poll_presence)
        self.capture_worker.presence_polled.connect(self.capture_presence_polled.emit)
        self.poll_connection_requested.connect(self.capture_worker.poll_connection)
        self.capture_worker.poll_status.connect(self.connection_polled.emit)
        self.poll_light_temp_requested.connect(self.capture_worker.poll_light_temp)
        self.capture_worker.light_temp_polled.connect(self.light_temp_polled.emit)

        self.session.active_file_changing.connect(self._flush_brush_size)
        self.session.active_file_changing.connect(self._update_thumbnail_from_state)
        self.session.frame_previews_ending.connect(self._previewed_meter_cards.clear)
        self.session.frame_previews_ending.connect(self._close_proof)
        # A step from elsewhere ends the preview that Esc in the proof view goes back to.
        self.session.history_changed.connect(self.keep_proof)
        self.session.session_emptied.connect(self.exit_compare)
        self.session.session_emptied.connect(self._render_memo.clear)
        self.session.session_emptied.connect(self._end_flat_scan)
        self.session.file_selected.connect(self._on_file_selected_load)
        self.session.state_changed.connect(self._forward_state_changed)
        self.session.state_changed.connect(self._render_if_state_moved)

    def _forward_state_changed(self) -> None:
        self._forwarding_state_changed = True
        try:
            self.config_updated.emit()
        finally:
            self._forwarding_state_changed = False

    def _render_state(self) -> tuple:
        return (self.state.config, self.state.preview_raw, self.state.gpu_enabled, self.state.preview_full)

    def _render_if_state_moved(self) -> None:
        """Renders after a session change unless it left every render input as last dispatched:
        a selection, a copy or a view preference changes no pixel."""
        if not self.state.gpu_enabled and isinstance(self.state.compare_before, GPUTexture):
            self._drop_compare_before()
            self.state.compare_before_rect = None
            self.state.compare_before_key = ""
        last = self._dispatched_render_state
        if last is not None and all(a is b for a, b in zip(self._render_state(), last)):
            return
        self._render_debounce.start()

    def generate_missing_thumbnails(self, *, reuse_stamps: bool = False) -> None:
        """Queues every frame without a thumbnail. *reuse_stamps* resends the last request's copies
        when they cover every missing frame: the open frame pauses the queue on each render."""
        missing = [f for f in self.state.uploaded_files if asset_thumbnail_key(f) not in self.state.thumbnails]
        if not missing:
            return
        self._thumbnail_queue_active = True
        self.thumb_worker.cancel_pending()
        keys = [asset_thumbnail_key(f) for f in missing]
        stamped = {asset_thumbnail_key(f): f for f in self._thumbnail_backlog} if reuse_stamps else {}
        if not all(k in stamped for k in keys):
            # Copies, carrying the film process each frame opens with: the source decode cannot
            # tell a slide from a negative reliably. They are copies because these dicts cross to a
            # worker thread and uploaded_files must not grow a stale mode.
            stamped = {}
            for k, f in zip(keys, missing):
                mode, orientation = self.session.stored_mode_and_orientation(f)
                stamped[k] = {**f, "process_mode": mode or self.session.opening_process_mode(f), "orientation": orientation}
        self._thumbnail_backlog = [stamped[k] for k in keys]
        self.thumbnail_requested.emit(list(self._thumbnail_backlog))

    def thumbnail_turn_snapshot(self, assets: Optional[List[dict]] = None) -> dict[str, Optional[bool]]:
        """Per selected frame, or per one of *assets*, but the active one: whether its stored thumbnail
        shows its settings, None for a quick or unfingerprinted one. Take it before a batch turn writes
        the geometry."""
        if assets is None:
            if self.session.selection_is_open_frame():
                return {}
            files = self.state.uploaded_files
            assets = [files[i] for i in self.state.selected_indices if 0 <= i < len(files)]
        result: dict[str, Optional[bool]] = {}
        for asset in assets:
            if asset.get("hash") == self.state.current_file_hash or self.diptych_pair(asset) is not None:
                continue
            key = asset_thumbnail_key(asset)
            stored = self.asset_store.get_thumbnail_fingerprint(key)
            if key in self.state.stale_thumbnails:
                result[key] = False
            elif stored is None or thumbnail_is_quick(stored):
                result[key] = None
            else:
                result[key] = self._thumbnail_matches(asset, stored)
        return result

    def _turned_fingerprint(self, asset: Optional[dict]) -> Optional[str]:
        """Fingerprint for a current thumbnail turned with its frame; call once the turn is saved."""
        if asset is None:
            return None
        return self.thumbnail_fingerprint_for(self._config_for_batch_asset(asset))

    def _turn_thumbnails(
        self, keys: list, qt_transform: QTransform, pil_transpose: Any, before: Optional[dict[str, Optional[bool]]] = None
    ) -> bool:
        """Turns each cached thumbnail in place by one step. Memory and disk turn from
        their OWN current content, never from each other: a frame that rendered on
        the canvas has a memory icon ahead of its disk JPEG (persisted lazily), and
        deriving one from the other would clobber whichever is more current. One whose mark says
        how it stands follows that instead, and one still to be made comes out turned (_apply_thumbnails)."""
        changed = False
        assets = {asset_thumbnail_key(a): a for a in self.state.uploaded_files}
        for key in keys:
            icon = self.state.thumbnails.get(key)
            sizes = icon.availableSizes() if icon is not None else []
            if sizes:
                self.state.thumbnails[key] = QIcon(icon.pixmap(sizes[0]).transformed(qt_transform))
                changed = True
            cached = self.asset_store.get_thumbnail(key)
            if cached is None:
                continue
            stamp, matched = read_mark(cached), before.get(key) if before is not None else None
            stood = self._stand_thumbnail(assets[key], key, cached, bool(matched)) if key in assets else cached
            quick = thumbnail_is_quick(stamp)
            if stands_as(stamp) is not None or stood is not cached:
                if sizes and key not in self.state.rendered_thumbnails:
                    self._set_thumbnail(key, stood)
            elif not quick or sizes:  # a quick one that does not say how it stands gets its mark as it is shown
                # Stale unless ``before`` shows it matched the old geometry; a quick one keeps its mark.
                fingerprint = stamp if quick else None
                if matched is not None and not quick:
                    fingerprint = self._turned_fingerprint(assets.get(key)) if matched else THUMB_OUT_OF_DATE
                self.asset_store.save_thumbnail(key, cached.transpose(pil_transpose), fingerprint=fingerprint)
                if not sizes:
                    self._thumbnails_turned_unshown.add(key)
        return changed

    def rotate_thumbnails(self, keys: list, direction: int, before: Optional[dict[str, Optional[bool]]] = None) -> None:
        """Turns each cached thumbnail in place by a quarter-turn, for a batch
        rotate on frames that are not the active one. One already turned by its render goes stale instead."""
        from PIL import Image

        turns = direction % 4
        if not turns or not keys:
            return
        keys, drawn = self._leave_turned_by_render(keys, before)
        pil_transpose = {1: Image.Transpose.ROTATE_90, 2: Image.Transpose.ROTATE_180, 3: Image.Transpose.ROTATE_270}[turns]
        qt_transform = QTransform().rotate(-90 * direction)
        changed = self._turn_thumbnails(keys, qt_transform, pil_transpose, before)
        # push_external_history flagged these stale for the bulk geometry write; the turn
        # above already brings the cached bitmap into agreement with it, so no render is owed.
        self._clear_turned_stale_flags(keys, before)
        self._show_turned_thumbnails(changed, drawn)

    def _leave_turned_by_render(self, keys: list, before: Optional[dict[str, Optional[bool]]]) -> Tuple[list, Set[str]]:
        """*keys* without the thumbnails that Orient After Crop turned as they were drawn, and those, which go stale."""
        stored = {k: self.asset_store.get_thumbnail_fingerprint(k) for k in keys if k in (before or {})}
        drawn = {k for k, mark in stored.items() if mark and mark.endswith(UPRIGHT)}
        self.state.stale_thumbnails |= drawn
        return [k for k in keys if k not in drawn], drawn

    def _show_turned_thumbnails(self, changed: bool, drawn: Set[str]) -> None:
        if changed or drawn:
            self.session.asset_model.refresh()
        self._render_dotted(drawn)

    def _render_dotted(self, keys: Iterable[str]) -> None:
        """With automatic updates on, renders those of *keys* that show a stale dot."""
        stale = self.state.stale_thumbnails.intersection(keys)
        if self.state.auto_thumbnail_refresh and stale:
            self.refresh_thumbnails_for([a["hash"] for a in self.state.uploaded_files if asset_thumbnail_key(a) in stale])

    def _clear_turned_stale_flags(self, keys: list, before: Optional[dict[str, Optional[bool]]]) -> None:
        """A thumbnail already stale before the turn stays flagged."""
        self.state.stale_thumbnails.difference_update(k for k in keys if before is None or before.get(k) is not False)
        self._render_dotted(keys)

    def flip_thumbnails(self, keys: list, horizontal: bool, before: Optional[dict[str, Optional[bool]]] = None) -> None:
        """Mirrors each cached thumbnail in place. See _turn_thumbnails for why
        memory and disk turn independently rather than one deriving from the other."""
        from PIL import Image

        if not keys:
            return
        pil_transpose = Image.Transpose.FLIP_LEFT_RIGHT if horizontal else Image.Transpose.FLIP_TOP_BOTTOM
        qt_transform = QTransform().scale(-1, 1) if horizontal else QTransform().scale(1, -1)
        # Mirrored top to bottom, a photo still gets its turn upright after the crop.
        keys, drawn = (keys, set()) if horizontal else self._leave_turned_by_render(keys, before)
        changed = self._turn_thumbnails(keys, qt_transform, pil_transpose, before)
        self._clear_turned_stale_flags(keys, before)
        self._show_turned_thumbnails(changed, drawn)

    def clear_thumbnail_cache(self) -> None:
        """Drops cached thumbnails on disk and in memory, then regenerates loaded ones."""
        self.thumb_worker.cancel_pending()
        self.thumbnail_cancel_requested.emit()
        self.asset_store.clear_thumbnails()
        # Must precede generate_missing_thumbnails: it only enqueues names absent here.
        self.state.thumbnails.clear()
        self.state.rendered_thumbnails.clear()
        self.state.stale_thumbnails.clear()
        self.session.asset_model.refresh()
        self.generate_missing_thumbnails()

    def _orientation_of(self, asset: dict) -> Tuple[int, bool, bool]:
        """How a placeholder of *asset* must stand. A diptych joins its halves, whatever the whole scan's own turn."""
        if self.diptych_pair(asset) is not None:
            return AS_THE_FILE_STANDS
        return orientation_key(self._config_for_batch_asset(asset).geometry)

    def _straighten_thumbnails(self, assets: List[dict]) -> None:
        """For frames that may stand another way than their thumbnails: after a reset, a synced rotation, or a
        mirror that carries from the open frame to frames with no edit. Runs a few at a time."""
        was_idle = not self._straighten_pending
        self._straighten_pending.update({a["hash"]: a for a in assets if a.get("hash")})
        if was_idle and self._straighten_pending:
            QTimer.singleShot(0, self._straighten_chunk)

    def _straighten_chunk(self) -> None:
        loaded = {a.get("hash") for a in self.state.uploaded_files}
        chunk = [self._straighten_pending.pop(h) for h in list(self._straighten_pending)[:_STRAIGHTEN_CHUNK]]
        turned = [asset_thumbnail_key(a) for a in chunk if a["hash"] in loaded and self._straighten_thumbnail(a)]
        if turned:
            self.session.asset_model.refresh_thumbnails(turned)
        if self._straighten_pending:
            QTimer.singleShot(0, self._straighten_chunk)

    def _straighten_thumbnail(self, asset: dict) -> bool:
        """Whether the strip changed. One it does not show yet comes out right in _apply_thumbnails."""
        key = asset_thumbnail_key(asset)
        if key not in self.state.thumbnails:
            return False
        stored = self.asset_store.get_thumbnail_fingerprint(key)
        if stored is None or stands_as(stored) == self._orientation_of(asset):
            return False
        # The strip may show a print that the store does not hold yet.
        if key in self.state.rendered_thumbnails and (thumbnail_is_quick(stored) or asset["hash"] == self.state.current_file_hash):
            return False
        cached = self.asset_store.get_thumbnail(key)
        stood = self._stand_thumbnail(asset, key, cached) if cached is not None else None
        return stood is not cached and self._set_thumbnail(key, stood)

    def _set_thumbnail(self, key: str, pil_img: Any) -> bool:
        """False when the image will not decode. PIL decodes lazily, so a truncated
        file raises here — on the UI thread — not in the worker that supplied it."""
        try:
            u8_arr = np.array(pil_img.convert("RGB"))
        except Exception as e:
            logger.warning(f"Unreadable thumbnail for {key}: {e}")
            return False
        self.state.thumbnails[key] = QIcon(QPixmap.fromImage(ImageConverter.to_qimage(u8_arr)))
        return True

    def _apply_thumbnails(self, new_thumbs: Dict[str, Any]) -> Set[str]:
        """Commit completed thumbnails to the filmstrip. Returns the
        keys whose image would not decode."""
        broken = set()
        loaded = {asset_thumbnail_key(f): f for f in self.state.uploaded_files}
        for key, pil_img in new_thumbs.items():
            # A frame that already rendered on the canvas has the correct inverted
            # thumbnail, so keep this batch from overwriting it with the placeholder.
            if pil_img and key in loaded and key not in self.state.rendered_thumbnails:
                if key in self._thumbnails_turned_unshown:
                    self._thumbnails_turned_unshown.discard(key)
                    pil_img = self.asset_store.get_thumbnail(key) or pil_img
                pil_img = self._stand_thumbnail(loaded[key], key, pil_img)  # turned while it was made, or since
                if not self._set_thumbnail(key, pil_img):
                    broken.add(key)
                elif thumbnail_is_quick(read_mark(pil_img)):
                    self._first_previews.add(key)
                    # Asked for again with each one: a new request ends the queue of the last, which uses this up.
                    self._dotted_refresh_waiting = True
        self.session.asset_model.refresh_thumbnails(new_thumbs.keys())
        return broken

    def _stand_thumbnail(self, asset: dict, key: str, img: Any, matched: bool = False) -> Any:
        """*img* turned to how its frame stands, and saved so. *matched*: it showed its frame's settings before the
        frame turned. One whose way nothing tells comes back as it is."""
        if self.diptych_pair(asset) is not None:
            return turn_placeholder(img, AS_THE_FILE_STANDS, self.asset_store, key)
        config = self._config_for_batch_asset(asset)
        stored, wanted = read_mark(img), orientation_key(config.geometry)
        if placed_orientation(stored) is not None:
            return turn_placeholder(img, wanted, self.asset_store, key)
        if stored is None or stored.endswith(UPRIGHT) or thumbnail_is_quick(stored):
            return img
        recorded = stands_as(stored)
        stands = recorded or self._older_thumbnail_stands(asset, stored)
        if stands is None or recorded == wanted:
            return img
        if not matched and self.session.repo.load_file_settings(asset["hash"]) is None:
            matched = thumbnail_is_current(stored, self._fingerprint_as_drawn(asset, stands))
        if matched:
            self.state.stale_thumbnails.discard(key)
        fingerprint = self.thumbnail_fingerprint_for(config) if matched else stored
        turned = turned_image(img, stands, wanted)
        self.asset_store.save_thumbnail(key, turned, fingerprint=standing(fingerprint, wanted))
        return turned

    def _older_thumbnail_stands(self, asset: dict, stored: str) -> Optional[Tuple[int, bool, bool]]:
        """How a rendered thumbnail stands whose mark does not say. An older NegPy knows no turn from Auto Orient, and
        draws a photo with no edit as scanned, with the mirrors carried to it then: those that its settings match,
        else today's. None for any other photo, and for a picture turned since it was drawn."""
        if stored == THUMB_OUT_OF_DATE or asset.get("upright") is None or self.session.repo.load_file_settings(asset["hash"]) is not None:
            return None
        now = orientation_key(self._config_for_batch_asset(asset).geometry)
        scanned = self.session.config_for_asset({**asset, "upright": None}).geometry.rotation
        guesses = [now, *((scanned, flip_h, flip_v) for flip_h in (False, True) for flip_v in (False, True))]
        return next((o for o in guesses if thumbnail_is_current(stored, self._fingerprint_as_drawn(asset, o))), (scanned, *now[1:]))

    def _fingerprint_as_drawn(self, asset: dict, stands: Tuple[int, bool, bool]) -> str:
        """The fingerprint of *asset*, a photo with no edit, drawn with today's settings but standing so."""
        config = self.session.config_for_asset({**asset, "upright": None})  # not the open photo's live one, which is turned
        rotation, flip_h, flip_v = stands
        turns = rotation - config.geometry.rotation
        geometry = replace(config.geometry, flip_horizontal=flip_h, flip_vertical=flip_v, autocrop_orient=False)
        config = replace(config, geometry=geometry)
        return self.thumbnail_fingerprint_for(rotated_config(config, turns if flip_h == flip_v else -turns) if turns else config)

    def _on_thumbnail_activity(self, key: str) -> None:
        was_active = self._thumbnail_queue_active
        self._thumbnail_queue_active = bool(key)
        self.thumbnail_activity_changed.emit(key)
        if was_active and not key and not self._thumbnails_paused_for_foreground:
            # Thumbnails first: each file's preview is on disk by now, so the embedding
            # pass reuses it instead of decoding the RAW a second time.
            self.generate_missing_embeddings()
            if self._dotted_refresh_waiting:
                self._refresh_dotted_thumbnails()

    def embed_search_query(self, text: str) -> Optional[np.ndarray]:
        """Embeds free text for search-by-meaning ranking. None if the model is not
        downloaded yet, so the caller falls back to the plain filter."""
        if not text or not semantic_model.clip_model_ready():
            return None
        if self._search_clip_model is None:
            self._search_clip_model = semantic_model.ClipModel()
        return self._search_clip_model.embed_text(text)

    def generate_missing_embeddings(self) -> None:
        """Indexes uploaded_files for search by meaning. Runs after thumbnails so each
        file's preview is already on disk (get_thumbnail_worker's own cache), avoiding a
        second RAW decode. No-op with the feature off or the model not yet downloaded."""
        if not self.state.semantic_search_enabled or not semantic_model.clip_model_ready():
            return
        hashes = [f["hash"] for f in self.state.uploaded_files]
        self.state.embeddings.update(self.session.repo.load_embeddings_for(hashes, semantic_model.MODEL_VERSION))
        # A live semantic filter excludes any file absent from state.embeddings, and an
        # already-indexed batch leaves `missing` empty, so nothing below refreshes it.
        self.session.asset_model.refresh()
        missing = [f for f in self.state.uploaded_files if f["hash"] not in self.state.embeddings]
        if not missing:
            return
        if self._begin_batch("embeddings", tr("Indexing for search by meaning"), abortable=False) is None:
            return
        self._embedding_batch_owner = "embeddings"
        self.set_status(tr("Indexing for search by meaning…"))
        self.embedding_requested.emit([{**f, "process_mode": self.session.opening_process_mode(f)} for f in missing])

    def index_library(self) -> None:
        """Indexes every file under library_roots() for search by meaning, not just
        the currently open roll -- an explicit, cancellable action (never automatic),
        since it means decoding and embedding every photo in the library once."""
        if not self.state.semantic_search_enabled or not semantic_model.clip_model_ready():
            self.set_status(tr("Turn on Search by meaning in Preferences first"), 4000, kind="warning")
            return
        roots = self.library_roots()
        if not roots:
            self.set_status(tr("Add a library folder first"), 4000)
            return
        if self._begin_batch("library_index", tr("Indexing library for search by meaning"), abortable=True) is None:
            return
        self._embedding_batch_owner = "library_index"
        self._library_index_cancelled = False
        self.set_status(tr("Scanning library…"))
        self.library_index_scan_requested.emit(roots)

    def _on_library_index_scanned(self, files: List[Dict[str, Any]]) -> None:
        """Every library file, hashed. Only the ones missing from image_embeddings
        under the current model go on to the expensive decode+embed pass -- indexing
        again after a cancel or a later import redoes none of the finished work."""
        if self._active_batch != "library_index":
            return  # a keyword search's own walk landed here; nothing to index
        if self._library_index_cancelled:
            self._end_batch("library_index")
            self.set_status(tr("Indexing canceled"), 3000)
            return
        hashes = [f["hash"] for f in files]
        cached = self.session.repo.load_embeddings_for(hashes, semantic_model.MODEL_VERSION)
        missing = [f for f in files if f["hash"] not in cached]
        if not missing:
            self._end_batch("library_index")
            self.set_status(tr("Library already indexed for search by meaning"), 4000)
            return
        self.embedding_requested.emit(missing)

    def request_library_semantic_search(self, query: str) -> None:
        """The whole-library counterpart to request_library_search: ranks every
        indexed file (image_embeddings, not just the open session) by meaning and
        opens the matches, exactly like the keyword search's own hand-off."""
        embedding = self.embed_search_query(query)
        if embedding is None:
            self.set_status(tr("Type a search first") if not query.strip() else tr("Search by meaning is not ready yet"), 3000)
            return
        candidates = self.session.repo.load_all_embeddings(semantic_model.MODEL_VERSION)
        # A whole-scan embedding holds both subjects unrotated, so it ranks worse than
        # either half and is never the frame shown. Both half hashes being embedded is
        # what proves it superseded; split_scans() is a roll-wide toggle, not a per-file
        # fact, so it cannot answer this.
        vectors = {
            file_hash: vec
            for file_hash, (path, vec) in candidates.items()
            if path and half_hash(file_hash, 1) not in candidates and half_hash(file_hash, 2) not in candidates
        }
        ranked_hashes = semantic_model.rank_by_similarity(embedding, vectors)
        paths = [candidates[file_hash][0] for file_hash in ranked_hashes]
        self.library_search_finished.emit(len(paths))
        if not paths:
            self.set_status(tr("No frames in the library match that search"), 4000)
            return
        self.set_status(tr("{value} {frame_word} found", value=len(paths), frame_word=plural(len(paths), "frame")), 3000)
        self.state.active_roll_id = None
        self._announce_roll_modes(None)
        # These paths are the filtered result. Re-running the outlier check over this
        # small, mutually-similar set has no background to stand out from and can exclude
        # every frame, and a stale text filter can empty the batch just as easily.
        self.session.asset_model.clear_filters()
        self.request_asset_discovery(paths, auto_open=True, replace_existing=True)

    def _on_embedding_progress(self, current: int, total: int, name: str) -> None:
        self.set_status(tr("Indexing {current}/{total}: {name}", current=current, total=total, name=name))
        self.status_progress_requested.emit(current, total)
        self.batch_progress.emit(current, total, name)

    def _apply_embeddings(self, new_embeddings: Dict[str, Any]) -> None:
        """Commit a batch (or a chunk of a running one) so an active search-by-meaning
        ranking improves mid-batch instead of waiting for the whole session to finish.
        Only writes into the live session cache for files actually loaded right now --
        a library-wide pass's results belong in the DB (already saved per file as they
        land), not in this in-memory dict."""
        live_hashes = {f["hash"] for f in self.state.uploaded_files}
        self.state.embeddings.update({h: v for h, v in new_embeddings.items() if h in live_hashes})
        self.session.asset_model.refresh()

    def _on_embeddings_finished(self, new_embeddings: Dict[str, Any]) -> None:
        self.status_progress_requested.emit(0, 0)
        self._end_batch(self._embedding_batch_owner)
        self._apply_embeddings(new_embeddings)

    def _on_embedding_batch_error(self, message: str) -> None:
        self._end_batch(self._embedding_batch_owner)
        self.status_progress_requested.emit(0, 0)
        logger.error(f"Embedding batch failed: {message}")
        self.set_status(tr("Indexing for search by meaning failed"), 4000, kind="warning")

    def _on_rendered_thumbnail(self, new_thumbs: Dict[str, Any]) -> None:
        """A canvas render produced a thumbnail — it supersedes any batch placeholder."""
        for key, pil_img in new_thumbs.items():
            if pil_img and self._set_thumbnail(key, pil_img):
                self.state.rendered_thumbnails.add(key)
                self.state.stale_thumbnails.discard(key)
                self._first_previews.discard(key)
                self._check_landed_render(key, self._renders_landing.pop(key, None))
        self.session.asset_model.refresh_thumbnails(new_thumbs.keys())
        if self.canvas is not None:
            # A GPU frame's zoom map is drawn from its thumbnail.
            self.canvas.refresh_navigator()
        self._resume_background_thumbnails()

    def _check_landed_render(self, key: str, fingerprint: Optional[str]) -> None:
        """Flags a background render whose frame was edited or turned while the thumbnail was being made."""
        asset = next((a for a in self.state.uploaded_files if asset_thumbnail_key(a) == key), None) if fingerprint else None
        if asset is None or asset["hash"] == self.state.current_file_hash:
            return
        if self.thumbnail_fingerprint_for(self._config_for_batch_asset(asset)) != fingerprint:
            self.state.stale_thumbnails.add(key)
            if self.state.auto_thumbnail_refresh:
                self.refresh_thumbnails_for([asset["hash"]])

    def _pause_background_thumbnails(self) -> None:
        """Give the selected frame exclusive access to native decode memory."""
        if not self._thumbnail_queue_active:
            return
        self._thumbnails_paused_for_foreground = True
        self.thumb_worker.cancel_pending()
        self.thumbnail_cancel_requested.emit()

    def _resume_background_thumbnails(self) -> None:
        if not getattr(self, "_thumbnails_paused_for_foreground", False):
            return
        if (
            getattr(self, "_foreground_preview_generation", None) is not None
            or getattr(self, "_is_rendering", False)
            or getattr(self, "_pending_render_task", None) is not None
        ):
            return
        self._thumbnails_paused_for_foreground = False
        self.generate_missing_thumbnails(reuse_stamps=True)
        if not self._thumbnail_queue_active:
            self.generate_missing_embeddings()
            if self._dotted_refresh_waiting:
                self._refresh_dotted_thumbnails()

    def _continue_background_work(self) -> None:
        """Resume deferred work after the selected frame becomes idle."""
        if AppController._foreground_work_active(self):
            return
        prefetch_generation = getattr(self, "_neighbor_prefetch_generation", None)
        if prefetch_generation is not None and prefetch_generation == getattr(self, "_prefetch_gen", None):
            self._neighbor_prefetch_generation = None
            self._schedule_prefetch_neighbors()
            return
        if self._neighbor_prefetch_queue or self._prefetch_wave_tasks or self._prefetch_in_flight:
            self._start_next_neighbor_prefetch()
            return
        AppController._resume_background_thumbnails(self)

    def _foreground_work_active(self) -> bool:
        return bool(
            getattr(self, "_foreground_preview_generation", None) is not None
            or getattr(self, "_is_rendering", False)
            or getattr(self, "_pending_render_task", None) is not None
            or getattr(self, "_active_batch", None) is not None
        )

    def _cancel_neighbor_prefetch(self) -> None:
        """Fire-and-forget: the decode cannot stop mid-read, so nothing waits for it."""
        self._neighbor_prefetch_generation = None
        self._neighbor_prefetch_queue.clear()
        self._prefetch_wave_tasks.clear()
        for generation in {generation for generation, _path, _heavy in self._prefetch_in_flight}:
            self.preview_load_state.cancel_prefetch(generation)

    # --- Batch progress popup -------------------------------------------------

    @property
    def hot_folder_sequence_active(self) -> bool:
        """True while the active discovery came from the Hot Folder poll."""
        return self._hot_folder_sequence_active

    def _begin_batch(self, owner: str, title: str, abortable: bool) -> Optional[int]:
        """Claim the shared batch lane and return its generation token."""
        if self._active_batch is not None:
            self.set_status(tr("{_active_batch_title} is already running", _active_batch_title=self._active_batch_title), 3000)
            return None
        if owner in _NORM_THREAD_BATCH_OWNERS:
            self._preempt_background_thumbnail_refresh()
        if self._background_baseline is not None:
            self.bg_norm_worker.cancel()
        self._cancel_first_orient()
        self._batch_serial += 1
        self._active_batch = owner
        self._active_batch_title = title
        self._active_batch_abortable = abortable
        self._active_batch_token = self._batch_serial
        worker = self._batch_worker(owner)
        if worker is not None:
            worker.arm()
        self.batch_started.emit(title, abortable)
        return self._active_batch_token

    def _batch_worker(self, owner: str) -> Any:
        return {
            "export": self.export_worker,
            "contact_sheet": self.export_worker,
            "normalization": self.norm_worker,
            "fade_roll": self.fade_roll_worker,
            "stitch": self.stitch_worker,
            "hdr": self.hdr_worker,
            "frame_merge": self.frame_merge_worker,
            "embeddings": self.embedding_worker,
            "library_index": self.embedding_worker,
        }.get(owner)

    def _batch_busy(self, requested: str) -> bool:
        if self._active_batch is None:
            return False
        self.set_status(
            tr(
                "Cannot start {requested} while {_active_batch_title} is running",
                requested=requested,
                _active_batch_title=self._active_batch_title,
            ),
            3000,
            kind="warning",
        )
        return True

    def _end_batch(self, owner: str, token: Optional[int] = None) -> bool:
        """Release only the batch generation that owns the progress lane."""
        if self._active_batch != owner:
            return False
        if token is not None and token != self._active_batch_token:
            return False
        self._active_batch = None
        self._active_batch_title = ""
        self._active_batch_abortable = False
        self._active_batch_token = None
        self.batch_finished.emit()
        if self._pending_asset_discoveries and not self._discovery_running:
            QTimer.singleShot(0, self._start_next_asset_discovery)
        self._background_baseline_timer.start()
        return True

    def _on_batch_progress(self, current: int, total: int, name: str) -> None:
        self.batch_progress.emit(current, total, name)

    def _on_batch_cancelled(self, owner: str) -> None:
        self.set_status(tr("Aborted"), 3000)
        self._end_batch(owner)

    def _on_export_batch_cancelled(self) -> None:
        owner = self._active_batch if self._active_batch in ("export", "contact_sheet") else "export"
        self._on_batch_cancelled(owner)

    def _on_discovery_batch_error(self, message: str) -> None:
        self._discovery_running = False
        self._hot_folder_sequence_active = False
        self._end_batch("discovery")
        self._report_worker_error(tr("Import"), message)

    def _on_normalization_cancelled(self) -> None:
        self._scene_queue = []
        self._on_batch_cancelled("normalization")

    def _on_normalization_error(self, message: str) -> None:
        self._scene_queue = []
        self._on_batch_error("normalization")
        self._report_worker_error(tr("Analysis"), message)

    def _on_batch_error(self, owner: str) -> None:
        self._end_batch(owner)

    def abort_active_batch(self) -> None:
        """Requests cancellation of the running abortable batch (export or analysis)."""
        if self._active_batch in ("export", "contact_sheet"):
            self.export_worker.cancel()
        elif self._active_batch == "normalization":
            self.norm_worker.cancel()
        elif self._active_batch == "fade_roll":
            self.fade_roll_worker.cancel()
        elif self._active_batch == "autocrop":
            self._autocrop_cancel_requested = True
            self.batch_autocrop_worker.cancel(self._autocrop_batch_token)
        elif self._active_batch == "orient":
            self._orient_cancel_requested = True
            self.batch_orient_worker.cancel(self._orient_batch_token)
        elif self._active_batch == "stitch":
            self.stitch_worker.cancel()
        elif self._active_batch == "hdr":
            self.hdr_worker.cancel()
        elif self._active_batch == "frame_merge":
            self.frame_merge_worker.cancel()
        elif self._active_batch == "library_index":
            self._library_index_cancelled = True
            self.embedding_worker.cancel()

    def saved_session_paths(self) -> List[str]:
        """Returns last session's file paths that still exist on disk."""
        paths = self.session.repo.get_global_setting("session_files", []) or []
        return [p for p in paths if os.path.exists(p)]

    def restore_session(self) -> None:
        """Re-loads the previous session's files and reselects the active one."""
        paths = self.saved_session_paths()
        if not paths:
            return
        active = self.session.repo.get_global_setting("session_active_path")
        self._pending_scanned_file = active if active in paths else paths[0]
        triplets = self.session.repo.get_global_setting("session_triplets", {}) or {}
        self.state.active_roll_id = self._restored_roll_id(paths)
        self.state.half_frame_loose = bool(self.session.repo.get_global_setting("session_half_frame", False))
        self._announce_roll_modes(self.state.active_roll_id)
        self.request_asset_discovery(paths, auto_open=True, restore_triplets=triplets)

    def _restored_roll_id(self, paths: List[str]) -> Optional[str]:
        """The roll the saved session had open, if it still exists. A session saved
        without that record falls back to the roll every restored path belongs to."""
        saved = self.session.repo.get_global_setting("session_active_roll")
        if not isinstance(saved, str):
            return self._roll_id_for_restored_paths(paths)
        repo = self.session.repo
        return saved if saved and rolls.roll_for_id(repo, saved) and not rolls.is_hidden(repo, saved) else None

    def _roll_id_for_restored_paths(self, paths: List[str]) -> Optional[str]:
        """The one roll every restored path agrees on, or None: the same "only when
        unambiguous" rule open_library_folders applies when several folders are opened at once."""
        candidates = set(rolls.rolls_containing_path(self.session.repo, paths[0]))
        for path in paths[1:]:
            candidates &= set(rolls.rolls_containing_path(self.session.repo, path))
            if not candidates:
                return None
        return next(iter(candidates)) if len(candidates) == 1 else None

    def request_asset_discovery(
        self,
        paths: List[str],
        auto_open: bool = False,
        restore_triplets: Optional[dict] = None,
        replace_existing: bool = False,
        reselect_path: Optional[str] = None,
        announce_rgb: bool = False,
        hot_folder: bool = False,
        user_add: bool = False,
        rgb_scan: Optional[bool] = None,
        select_path: Optional[str] = None,
    ) -> None:
        """
        Starts asynchronous discovery of supported assets. Requests during hashing queue in order.

        `replace_existing` rebuilds the asset list from the results and reselects `reselect_path`.
        `announce_rgb` allows the modal report when RGB Scan assembles nothing: set it only where the
        user just asked for this folder or turned the mode on, never on a restored session.
        `hot_folder` marks a Hot Folder poll and drives `hot_folder_sequence_active`.
        `user_add` marks Add Files, Add Folder and a drop: the files the open folder roll cannot hold
        are reported.
        `rgb_scan` False loads the files without Trichrome Mode grouping; None follows the roll's mode.
        `select_path` opens that file when the request finishes, even when another frame is open.
        """
        self.thumb_worker.cancel_pending()
        self.thumbnail_cancel_requested.emit()
        self._announce_rgb = announce_rgb
        active_roll_id = self.state.active_roll_id
        request = _DiscoveryRequest(
            paths=tuple(paths),
            auto_open=auto_open,
            restore_triplets=restore_triplets,
            replace_existing=replace_existing,
            reselect_path=reselect_path,
            rgb_scan=self._rgb_scan_mode_for_discovery(active_roll_id) if rgb_scan is None else rgb_scan,
            half_frame=self.half_frame_mode_for_roll(active_roll_id) if active_roll_id else False,
            half_frame_paths=frozenset() if active_roll_id else self._half_frame_paths(paths),
            half_frame_profile=self.half_frame_profile(),
            half_frame_overrides=self.half_frame_overrides(),
            hot_folder=hot_folder,
            skip_paths=rolls.excluded_paths(self.session.repo, [p for p in paths if os.path.isdir(p)]),
            user_add=user_add,
            select_path=select_path,
        )
        if self._discovery_running:
            self._pending_asset_discoveries.append(request)
            return

        if self._active_batch is not None:
            self._pending_asset_discoveries.append(request)
            self.set_status(
                tr("Queued asset discovery until {_active_batch_title} finishes", _active_batch_title=self._active_batch_title), 3000
            )
            return

        self._start_asset_discovery(request)

    def _start_asset_discovery(self, request: _DiscoveryRequest) -> None:
        """Start one request; callers ensure only one discovery is active."""

        from negpy.infrastructure.loaders.constants import SUPPORTED_RAW_EXTENSIONS

        # Must be set before _begin_batch: it emits batch_started synchronously, and
        # the view reads this to decide whether to suppress the popup for it.
        previous_hot_folder_sequence = self._hot_folder_sequence_active
        self._hot_folder_sequence_active = request.hot_folder
        if self._begin_batch("discovery", tr("Hashing files"), abortable=False) is None:
            self._hot_folder_sequence_active = previous_hot_folder_sequence
            self._pending_asset_discoveries.insert(0, request)
            return
        self._discovery_running = True
        self._auto_open_after_discovery = request.auto_open
        self._replace_after_discovery = request.replace_existing
        self._reselect_after_discovery = request.reselect_path
        self._user_add_after_discovery = request.user_add
        self._select_after_discovery = request.select_path
        self._active_discovery_keys = frozenset(_capture_import_key(path) for path in request.paths)
        self.set_status(tr("Scanning for assets…"))
        stitches, merges = restore_maps(self.session.repo)
        # Saved groupings skip the raw read. A requested one wins unless it names the same pair: the saved record carries the hashes
        # that catch a changed file, and the by-hand flag.
        saved = applied_triplets(self.session.repo, request.rgb_scan)
        requested = request.restore_triplets or {}
        restore_triplets = {
            **saved,
            **{red: rec for red, rec in requested.items() if list(saved.get(red, [None, None])[:2]) != list(rec[:2])},
        } or None
        task = AssetDiscoveryTask(
            paths=list(request.paths),
            supported_extensions=tuple(SUPPORTED_RAW_EXTENSIONS),
            rgb_scan=request.rgb_scan,
            restore_triplets=restore_triplets,
            half_frame=request.half_frame,
            half_frame_paths=request.half_frame_paths,
            # Read as the request starts, not as it was queued: a composite made while
            # a discovery waits its turn must still be re-attached when the queue gets to it.
            restore_stitches=stitches,
            restore_hdr=merges,
            half_frame_profile=request.half_frame_profile,
            half_frame_overrides=request.half_frame_overrides,
            skip_paths=request.skip_paths,
        )
        self.asset_discovery_requested.emit(task)

    _EXTRAS_NOTICED_KEY = "extra_paths_noticed_rolls"

    def _unnoticed_extras(self, roll_id: str, entry: dict) -> List[str]:
        """The files from other folders an older version kept in this folder roll, still on disk,
        when the user has not been told that the roll no longer holds them."""
        if roll_id in (self.session.repo.get_global_setting(self._EXTRAS_NOTICED_KEY, default=None) or []):
            return []
        return [p for p in entry.get("extra_paths", ()) if os.path.isfile(p)]

    def _show_extras_notice(self) -> None:
        """Once per roll: say that a folder roll no longer opens the files from other folders it
        held, and offer to load them for this session."""
        roll_id, self._extras_notice = self._extras_notice, None
        entry = rolls.roll_for_id(self.session.repo, roll_id) if roll_id else None
        extras = self._unnoticed_extras(roll_id, entry) if entry and roll_id == self.state.active_roll_id else []
        if not extras:
            return
        noticed = list(self.session.repo.get_global_setting(self._EXTRAS_NOTICED_KEY, default=None) or [])
        self.session.repo.save_global_setting(self._EXTRAS_NOTICED_KEY, [*noticed, roll_id])
        body = tr(
            "“{name}” held {value} from other folders. A folder roll now holds only the files in its folder, "
            "so they no longer open with it. Their edits are kept.",
            name=entry.get("name") or tr("this roll"),
            value=count_of(len(extras), "frame"),
        )
        box = QMessageBox(QMessageBox.Icon.Information, tr("Folder Roll"), body, QMessageBox.StandardButton.NoButton)
        load = box.addButton(tr("Load Them"), QMessageBox.ButtonRole.AcceptRole)
        close = box.addButton(QMessageBox.StandardButton.Close)
        box.setDefaultButton(close)
        box.exec()
        if box.clickedButton() is load:
            self.request_asset_discovery(extras, auto_open=True, user_add=True)

    def _folder_roll_add_note(self, roll_id: str, outside: List[str], returned: List[str]) -> str:
        """What an add did to the open folder roll, when it loaded files the roll cannot hold."""
        if not outside:
            return ""
        name = (rolls.roll_for_id(self.session.repo, roll_id) or {}).get("name") or tr("this roll")
        if returned:
            return tr(
                "Added {value} to “{name}”. Loaded {value1} from other folders for this session only. "
                "Use Save as Virtual Roll… to keep them in a new roll.",
                value=count_of(len(returned), "frame"),
                value1=count_of(len(outside), "frame"),
                name=name,
            )
        return tr(
            "Loaded {value} for this session only. The folder roll “{name}” holds only files from its own folder. "
            "Use Save as Virtual Roll… to keep them in a new roll.",
            value=count_of(len(outside), "frame"),
            name=name,
        )

    def _start_next_asset_discovery(self) -> None:
        if self._pending_asset_discoveries and not self._discovery_running and self._active_batch is None:
            self._start_asset_discovery(self._pending_asset_discoveries.pop(0))

    # --- Library (a library of Rolls) ------------------------------------------

    def library_roots(self) -> List[str]:
        """Top-level directories a library search walks. Maintained automatically by
        importing a roll (or a parent full of them) — not a user-visible list."""
        saved = self.session.repo.get_global_setting("library_roots", []) or []
        return [p for p in saved if isinstance(p, str)] if isinstance(saved, list) else []

    def _register_library_roots(self, paths: List[str]) -> None:
        roots = self.library_roots()
        new = [p for p in paths if p not in roots]
        if new:
            self.session.repo.save_global_setting("library_roots", [*roots, *new])

    def has_rolls(self) -> bool:
        return bool(rolls.all_rolls_sorted(self.session.repo))

    def import_subfolders_as_rolls(self, parent_path: str) -> List[str]:
        """Recognize every roll folder under *parent_path* as its own roll, and
        register it as a search root -- nothing is opened or loaded."""
        roll_ids = rolls.import_subfolders_as_rolls(self.session.repo, parent_path)
        if roll_ids:
            self._register_library_roots([parent_path])
        return roll_ids

    def recognize_library_folder(self, folder: str) -> str:
        """Recognize the folder as a roll without opening it; it is not an import source."""
        roll_id = rolls.recognize_folder(self.session.repo, folder)
        self._register_library_roots([folder])
        return roll_id

    def rediscover_rolls(self) -> tuple[int, int]:
        """Walk every Import Subfolders source again under the current discovery filters;
        returns (new rolls, rolls dropped by a filter)."""
        repo = self.session.repo
        dropped = rolls.prune_filtered_rolls(repo)
        before = {roll_id for roll_id, _entry in rolls.all_rolls_sorted(repo)}
        for source in rolls.import_sources(repo):
            rolls.import_subfolders_as_rolls(repo, source, skip_dismissed=True)
        listed = {roll_id for roll_id, _entry in rolls.all_rolls_sorted(repo)}
        if self.state.active_roll_id and self.state.active_roll_id not in listed:
            self._leave_open_roll()
        return len(listed - before), dropped

    def delete_rolls(self, roll_ids: List[str]) -> None:
        """Forget *roll_ids* with the edits made only in them. The open roll closes first, so no
        save of its frames writes a fork back."""
        if self.state.active_roll_id in roll_ids:
            self._leave_open_roll()
        for roll_id in roll_ids:
            for fork_hash in rolls.delete_roll(self.session.repo, roll_id):
                self.session.repo.delete_file_settings(fork_hash)

    def _leave_open_roll(self) -> None:
        """Close the open roll that the Library no longer lists. Its frames stay loaded, in no roll,
        on their shared edits."""
        self._save_active_edit()
        for asset in self.state.uploaded_files:
            if asset.get("hash"):
                asset["hash"] = rolls.unforked_hash(asset["hash"])
        self.state.active_roll_id = None
        self._announce_roll_modes(None)
        self.session.persist_session()
        self.session.asset_model.refresh()
        if self.state.current_file_hash:
            self._reselect_active_frame()
        self.config_updated.emit()

    def open_library_folder(self, folder: str, add_to_session: bool = False) -> None:
        self.open_library_folders([folder], add_to_session=add_to_session)

    def open_library_folders(self, folders: List[str], add_to_session: bool = False) -> None:
        """Recognize and load one or several folders as rolls. Replacing the session
        costs nothing — every edit lives in the database under its own content hash,
        not in the file list."""
        present = [f for f in folders if os.path.isdir(f)]
        if not present:
            self.set_status(tr("Folder is no longer on disk"), 3000)
            return
        if not add_to_session:
            # Recognizing every opened folder is independent of which one, if any,
            # becomes the active roll -- that only makes sense for a single one.
            recognized = [rolls.recognize_folder(self.session.repo, f) for f in present]
            self.state.active_roll_id = recognized[0] if len(recognized) == 1 else None
            self._announce_roll_modes(self.state.active_roll_id)
            self._register_library_roots(present)
        self.request_asset_discovery(
            present,
            auto_open=True,
            replace_existing=not add_to_session,
            reselect_path=self.state.current_file_path if add_to_session else None,
        )

    def open_roll(self, roll_id: str) -> None:
        """Open a roll (folder or virtual) by id: a folder roll's folder, or a virtual roll's members."""
        entry = rolls.roll_for_id(self.session.repo, roll_id)
        if entry is None:
            self.set_status(tr("That roll no longer exists"), 3000)
            return
        if entry["kind"] == "folder":
            if folder_roll_missing(self.session.repo, roll_id):
                self.roll_folder_missing.emit(roll_id)
                return
            # Opening the folder by hand shows a roll a Discovery Filter hides; Refresh hides it again.
            if rolls.is_hidden(self.session.repo, roll_id):
                rolls.recognize_folder(self.session.repo, entry["folder_path"])
                self.library_cleared.emit()
            paths = [entry["folder_path"]]
            self._extras_notice = roll_id if self._unnoticed_extras(roll_id, entry) else None
        else:
            paths = list(entry.get("member_paths", []))
            if paths and len(missing_member_folders(entry)) == len(member_folders(entry)):
                self.roll_folder_missing.emit(roll_id)
                return
        if not paths:
            self.set_status(tr("This roll has no frames"), 3000)
            return
        self.state.active_roll_id = roll_id
        self._announce_roll_modes(roll_id)
        self.request_asset_discovery(paths, auto_open=True, replace_existing=True)

    def create_roll_from_session(self, name: str) -> Optional[str]:
        """Save the frames currently in the Film Strip as a new virtual roll: a roll
        that is not a folder, e.g. a library search's results, kept and named."""
        paths = [f["path"] for f in self.state.uploaded_files if f.get("path")]
        if not paths:
            self.set_status(tr("Nothing loaded to save as a roll"), 3000)
            return None
        source = self.state.active_roll_id
        roll_id = rolls.create_virtual_roll(self.session.repo, name, paths)
        self._seed_roll_modes(roll_id, source)
        moved = (False, False)
        if source:
            hashes = {rolls.unforked_hash(f["hash"]) for f in self.state.uploaded_files if f.get("hash")}
            rolls.copy_roll_settings(self.session.repo, source, roll_id, hashes)
            moved = self._carry_roll_edits(roll_id)
        self.state.active_roll_id = roll_id
        self.session.persist_session()
        if moved[0]:
            self.session.asset_model.refresh()
        if moved[1]:
            self._reselect_active_frame()
        self._announce_roll_modes(roll_id)
        self.config_updated.emit()
        self.set_status(tr("Saved as virtual roll “{name}”", name=name), 3000)
        return roll_id

    def _seed_roll_modes(self, roll_id: str, source: Optional[str]) -> None:
        """Half Frame, RGB Scan and the film read for a new roll: the open roll's (copy_roll_settings has its film),
        or the no-roll ones without one, so the frames look the same once it becomes the open roll."""
        by_roll = dict(self.session.repo.get_global_setting(self._HALF_FRAME_MODE_BY_ROLL_KEY, default=None) or {})
        # With no roll open a frame splits by its own roll; one toggle fits the set only when
        # every frame that can split is a half.
        splittable = [f for f in self.state.uploaded_files if not is_composite(f)]
        by_roll[roll_id] = (
            self.half_frame_mode_for_roll(source)
            if source
            else self.state.half_frame_loose or bool(splittable) and all(f.get("half") for f in splittable)
        )
        self.session.repo.save_global_setting(self._HALF_FRAME_MODE_BY_ROLL_KEY, by_roll)
        self._save_rgb_scan_mode(self.rgb_scan_mode_for_roll(source), roll_id)
        marks = self.state.loose_film
        read = {marks[h] for f in self.state.uploaded_files if (h := f.get("hash")) in marks}
        if source is None and read:
            rolls.mark_film_read(self.session.repo, roll_id, read.pop() or "" if len(read) == 1 else "")

    def save_choice(self, roll_id: Optional[str] = None) -> tuple[str, str]:
        """Whether Save to Folder Roll applies to *roll_id* (default: the open roll, else the frames in
        no roll): "hidden", "ready", or "blocked" with the reason. It applies to frames or a virtual
        roll whose files all sit directly in one folder that has no folder roll."""
        choice, reason, _folder, _missing = self._folder_target(roll_id)
        return choice, reason

    def _folder_target(self, roll_id: Optional[str]) -> tuple[str, str, Optional[str], List[str]]:
        """save_choice, with the folder and the folder's files the roll would leave out."""
        roll_id = roll_id or self.state.active_roll_id
        if roll_id:
            entry = rolls.roll_for_id(self.session.repo, roll_id) or {}
            paths = self._virtual_roll_files(entry) if entry.get("kind") == "virtual" else []
        else:
            paths = self._loaded_source_paths() if self.state.uploaded_files else []
        if not paths:
            return "hidden", "", None, []
        folder, missing = rolls.folder_scope(paths)
        if folder is None:
            return "blocked", tr("Save to Folder Roll: the frames come from more than one folder."), None, []
        existing = rolls.folder_roll_id_for_path(self.session.repo, folder)
        if existing:
            name = (rolls.roll_for_id(self.session.repo, existing) or {}).get("name") or folder
            if rolls.is_hidden(self.session.repo, existing):
                return (
                    "blocked",
                    tr("“{name}” is a folder roll that Discovery Filters hide. Open its folder to show it.", name=name),
                    None,
                    [],
                )
            return "blocked", tr("“{name}” is already a folder roll, so open it from the Library.", name=name), None, []
        return "ready", "", folder, missing

    def _virtual_roll_files(self, entry: dict) -> List[str]:
        """A virtual roll's members on disk, with the parts of its composites and triplets."""
        members = [p for p in entry.get("member_paths", ()) if os.path.isfile(p)]
        held = set(members)
        parts = part_paths(c for primary, c in saved_composites(self.session.repo).items() if primary in held)
        parts.update(p for red, t in saved_triplets(self.session.repo).items() if red in held for p in t[:2] if p)
        return list(dict.fromkeys([*members, *sorted(parts)]))

    def _loaded_source_paths(self) -> List[str]:
        """Every file the Film Strip holds: composite parts, triplet exposures, and the duplicates it
        turned away from the same folders (one from elsewhere does not make the frames span folders)."""
        paths = [p for f in self.state.uploaded_files for p in source_files(f)]
        folders = {os.path.normcase(os.path.dirname(p)) for p in paths}
        duplicates = [p for p in sorted(self.state.duplicate_paths) if os.path.normcase(os.path.dirname(p)) in folders]
        return list(dict.fromkeys([*paths, *duplicates]))

    def save_to_folder_roll(self, roll_id: Optional[str] = None) -> Optional[str]:
        """Save the frames as the folder roll of their folder, leaving out the folder's files they do
        not hold; the roll becomes the open roll. A virtual roll (*roll_id*, default the open one)
        becomes that folder roll in place. Shows the reason when it cannot apply."""
        roll_id = roll_id or self.state.active_roll_id
        choice, reason, folder, missing = self._folder_target(roll_id)
        if choice != "ready" or folder is None:
            if reason:
                self.set_status(reason, 4000)
            return None
        if roll_id:
            return self._convert_to_folder_roll(roll_id, folder, missing)
        roll_id = rolls.create_folder_roll(self.session.repo, folder, missing)
        self._seed_roll_modes(roll_id, None)
        self.state.active_roll_id = roll_id
        self.invalidate_library_walk()
        self.session.persist_session()
        self._announce_roll_modes(roll_id)
        self.config_updated.emit()
        name = (rolls.roll_for_id(self.session.repo, roll_id) or {}).get("name") or folder
        self.set_status(tr("Saved as folder roll “{name}”", name=name), 3000)
        return roll_id

    def _convert_to_folder_roll(self, roll_id: str, folder: str, missing: List[str]) -> str:
        entry = rolls.roll_for_id(self.session.repo, roll_id) or {}
        old_name = entry.get("name") or tr("this roll")
        gone = sum(1 for p in entry.get("member_paths", ()) if not os.path.isfile(p))
        name = rolls.convert_to_folder_roll(self.session.repo, roll_id, folder, missing)
        self.invalidate_library_walk()
        if gone:
            message = tr(
                "“{old}” is now the folder roll “{name}”. {value} no longer on disk left the roll.",
                old=old_name,
                name=name,
                value=count_of(gone, "file"),
            )
        else:
            message = tr("“{old}” is now the folder roll “{name}”", old=old_name, name=name)
        self.set_status(message, 4000)
        return roll_id

    def _carry_roll_edits(self, roll_id: str) -> tuple[bool, bool]:
        """Give *roll_id* its own copy of each loaded frame's edit made only in the open roll,
        seeded from that edit as it stands, and point the frame at it. The open frame's unsaved
        change is saved to the open roll first, so both rolls keep it. Returns (any frame
        moved, the open frame moved)."""
        self._save_active_edit()
        current = self.state.current_file_hash
        any_moved = moved = False
        for asset in self.state.uploaded_files:
            forked = asset.get("hash") or ""
            from_hash = rolls.unforked_hash(forked)
            if from_hash == forked or not asset.get("path"):
                continue
            seed = self.state.config if forked == current else self.session.config_for_asset(asset)
            asset["hash"] = rolls.fork_edit(self.session.repo, roll_id, from_hash, asset["path"], seed)
            self._pass_on_first_look(forked, asset["hash"])
            any_moved = True
            moved = moved or forked == current
        return any_moved, moved

    def request_rename_roll(self, roll_id: str, new_name: str, rename_folder: bool) -> bool:
        """Rename a roll's display name, and -- only if asked -- its backing folder on
        disk too. All-or-nothing: if the disk rename fails (missing folder, a sibling
        already named that, no permission), the display name is left alone as well,
        so the two names can never end up telling different stories.
        """
        if rename_folder:
            entry = rolls.roll_for_id(self.session.repo, roll_id)
            old_path = entry.get("folder_path", "") if entry else ""
            new_path = rolls.rename_folder_roll_disk(self.session.repo, roll_id, new_name)
            if new_path is None:
                return False
            if old_path:
                rehome_path_prefix(self.session.repo, old_path, new_path)
                # The child rolls moved with the folder; their names follow it.
                rolls.rename_auto_named_rolls(self.session.repo, moved=(old_path, new_path))
                # Any open frame under the folder moved too: the roll itself, a child roll, a virtual roll's frame.
                self.session.rehome_folder_paths(old_path, new_path)
        rolls.rename_roll(self.session.repo, roll_id, new_name)
        return True

    def relink_roll(self, roll_id: str, new_path: str) -> str:
        """Point a folder roll at its renamed or moved folder. Returns "" or the reason it failed.
        The open roll keeps its frames, as a rename does; any other roll opens."""
        old_path, reason = relink_folder_roll(self.session.repo, roll_id, new_path)
        if old_path is None:
            return reason
        if roll_id == self.state.active_roll_id and self.state.uploaded_files:
            self.session.rehome_folder_paths(old_path, new_path)
        else:
            self.open_roll(roll_id)
        return ""

    def relink_member_folders(self, roll_id: str, moves: list[tuple[str, str]]) -> None:
        """Repoint a virtual roll's frames from each gone folder to the folder the user located, then open the roll."""
        # Deepest first: a move of a parent folder also carries every folder under it.
        for old_folder, new_folder in sorted(moves, key=lambda move: len(move[0]), reverse=True):
            rehome_path_prefix(self.session.repo, old_folder, new_folder)
        self.open_roll(roll_id)

    def invalidate_library_walk(self) -> None:
        """Drop the cached traversal so the next search re-reads the folders."""
        QMetaObject.invokeMethod(self.library_worker, "invalidate", Qt.ConnectionType.QueuedConnection)

    def request_library_search(self, query: str, rewalk: bool = False) -> None:
        """Search every library root, not just the loaded frames, and open the matches.

        Edit metadata joins onto unopened files by path, so a frame is findable by its
        film stock without being in the session — and without being hashed.
        """
        query = (query or "").strip()
        if not query:
            self.set_status(tr("Type a search first, e.g. film:portra"), 3000)
            return
        roots = self.library_roots()
        if not roots:
            self.set_status(tr("Add a library folder first"), 4000)
            return
        self.set_status(tr("Searching library…"))
        self.library_search_requested.emit(
            LibrarySearchTask(
                roots=roots,
                query=query,
                load_configs=self.session.repo.load_settings_by_path,
                load_marks=self.session.repo.load_file_marks_by_path,
                rewalk=rewalk,
            )
        )

    def _on_library_walk_progress(self, walked: int) -> None:
        if self._active_batch == "library_index":
            self.set_status(tr("Scanning library… {walked} files", walked=walked))
        else:
            self.set_status(tr("Searching library… {walked} files", walked=walked))

    def _on_library_search_finished(self, paths: List[str]) -> None:
        self.library_search_finished.emit(len(paths))
        if not paths:
            self.set_status(tr("No frames in the library match that search"), 4000)
            return
        self.set_status(tr("{value} {frame_word} found", value=len(paths), frame_word=plural(len(paths), "frame")), 3000)
        # An ad hoc result, not (yet) any roll: a save in the Film Strip turns it into one.
        self.state.active_roll_id = None
        self._announce_roll_modes(None)
        # The hand-off already is the filtered result -- a semantic query left over from
        # an earlier, unrelated search would otherwise re-rank this batch by an embedding
        # that has nothing to do with it, dropping every file with no cached vector yet.
        self.session.asset_model.clear_filters()
        self.request_asset_discovery(paths, auto_open=True, replace_existing=True)

    def set_rgb_scan_mode(self, enabled: bool) -> None:
        """Persist Trichrome Mode for the active roll and regroup the loaded files in place."""
        self._save_rgb_scan_mode(enabled, self.state.active_roll_id)
        files = self.session.state.uploaded_files
        if not files:
            return
        self.request_asset_discovery(
            _component_paths(files), replace_existing=True, reselect_path=self.state.current_file_path, announce_rgb=enabled
        )

    def apply_scan_setup(
        self,
        capture: Optional[str] = None,
        light: Optional[str] = None,
        linear_raw: Optional[bool] = None,
        *,
        whole_roll: bool = False,
    ) -> None:
        """Store a Setup card pick on the open frame, the selected frames or every loaded frame
        (*whole_roll*), and every loaded frame of the same scans. Only what was picked changes; each
        scan keeps the rest of its own record.
        A Capture or Light pick sets White Balance by the rig's rule, and a Color frame on a stock the
        rig picks prints on its light's stock. A picked light becomes the default for frames with no Setup yet."""
        if light is not None:
            self.session.repo.save_global_setting("scan_setup", {"light": light})
        if not self.state.current_file_hash:
            return
        files = self.state.uploaded_files
        indices = range(len(files)) if whole_roll else self.state.selected_indices or [self.state.selected_file_idx]
        picked = [files[i] for i in indices if 0 <= i < len(files)]
        keys = {scan_setups.setup_key(a["hash"]) for a in picked}
        targets = [a for a in files if scan_setups.setup_key(a["hash"]) in keys]
        setups: dict[str, scan_setups.ScanSetup] = {}
        by_setup: dict[scan_setups.ScanSetup, list[dict]] = {}
        for asset in targets:
            key = scan_setups.setup_key(asset["hash"])
            if key not in setups:
                own = self.session.scan_setup_for(asset)
                rig = scan_setups.rig(capture or own.capture, light or own.light, scan_setups.ORIGIN_PICKED)
                setups[key] = rig if linear_raw is None else replace(rig, linear_raw=bool(linear_raw))
            by_setup.setdefault(setups[key], []).append(asset)
        for setup, assets in by_setup.items():
            self.session.set_scan_setup(assets, setup)

        def with_rig(config: WorkspaceConfig, file_hash: str) -> WorkspaceConfig:
            rigged = scan_setups.with_setup(config, setups[scan_setups.setup_key(file_hash)])
            if rigged.process.linear_raw != config.process.linear_raw:
                # The bounds were measured on the other decode.
                rigged = replace(rigged, process=replace(rigged.process, **invalidate_local_bounds(config.process)))
            return rigged

        reload_needed = False
        open_picked = scan_setups.setup_key(self.state.current_file_hash) in keys
        if open_picked and (rigged := with_rig(self.state.config, self.state.current_file_hash)) != self.state.config:
            reload_needed = self.state.config.process.linear_raw != rigged.process.linear_raw
            # render=False when reloading: bounds must not be analysed on the stale decode.
            self.session.update_config(rigged, persist=True, render=not reload_needed)

        changed_hashes: list[str] = []
        for asset in targets:
            file_hash = asset["hash"]
            if file_hash == self.state.current_file_hash:
                continue
            # A frame with no saved edit decodes by its Setup when first hydrated.
            saved = self.session.repo.load_file_settings(file_hash)
            if saved is None or (updated := with_rig(saved, file_hash)) == saved:
                continue
            self.session.push_external_history(file_hash, saved, updated)
            self.session.repo.save_file_settings(file_hash, updated, file_path=asset["path"])
            changed_hashes.append(file_hash)

        if reload_needed and self.state.current_file_path:
            self.load_file(self.state.current_file_path)
        if changed_hashes:
            count = len(changed_hashes)
            self.session.settings_synced.emit(
                tr("Setup applied to {count} other {frame_word}", count=count, frame_word=plural(count, "frame"))
            )
            self.session.settings_saved.emit()
            self.session.frames_edited_offscreen.emit(changed_hashes)

    _HALF_FRAME_MODE_BY_ROLL_KEY = new_roll.HALF_FRAME_MODE_BY_ROLL_KEY
    _RGB_SCAN_MODE_BY_ROLL_KEY = "rgbscan_mode_by_roll"

    def _announce_roll_modes(self, roll_id: Optional[str]) -> None:
        self.half_frame_mode_changed.emit(self.half_frame_mode_for_roll(roll_id))
        self.rgb_scan_mode_changed.emit(self.rgb_scan_mode_for_roll(roll_id))

    def rgb_scan_mode_for_roll(self, roll_id: Optional[str]) -> bool:
        """A roll with no entry, or no roll, reads the mode last chosen anywhere."""
        if roll_id:
            by_roll = self.session.repo.get_global_setting(self._RGB_SCAN_MODE_BY_ROLL_KEY, default=None) or {}
            if roll_id in by_roll:
                return bool(by_roll[roll_id])
        return bool(self.session.repo.get_global_setting("rgbscan_mode", False))

    def _save_rgb_scan_mode(self, enabled: bool, roll_id: Optional[str]) -> None:
        self.session.repo.save_global_setting("rgbscan_mode", bool(enabled))
        if roll_id:
            by_roll = dict(self.session.repo.get_global_setting(self._RGB_SCAN_MODE_BY_ROLL_KEY, default=None) or {})
            by_roll[roll_id] = bool(enabled)
            self.session.repo.save_global_setting(self._RGB_SCAN_MODE_BY_ROLL_KEY, by_roll)

    def _rgb_scan_mode_for_discovery(self, roll_id: Optional[str]) -> bool:
        """The mode a discovery groups with; a roll's first discovery records it as the roll's own."""
        enabled = self.rgb_scan_mode_for_roll(roll_id)
        if roll_id:
            by_roll = dict(self.session.repo.get_global_setting(self._RGB_SCAN_MODE_BY_ROLL_KEY, default=None) or {})
            if roll_id not in by_roll:
                by_roll[roll_id] = enabled
                self.session.repo.save_global_setting(self._RGB_SCAN_MODE_BY_ROLL_KEY, by_roll)
        return enabled

    def half_frame_mode_for_roll(self, roll_id: Optional[str]) -> bool:
        """The half-frame toggle's state for *roll_id*: each roll remembers its own. With no
        roll it is this session's choice for frames in no roll, never one app-wide flag that
        would split the next unrelated files too."""
        if roll_id:
            by_roll = self.session.repo.get_global_setting(self._HALF_FRAME_MODE_BY_ROLL_KEY, default=None) or {}
            return bool(by_roll.get(roll_id, False))
        return self.state.half_frame_loose

    def _half_frame_paths(self, paths: List[str]) -> frozenset:
        """With no roll open, the requested paths to split: each follows its own roll's toggle,
        a search result's included, and a path in no roll follows this session's choice."""
        repo = self.session.repo
        by_roll = repo.get_global_setting(self._HALF_FRAME_MODE_BY_ROLL_KEY, default=None) or {}
        roll_of = rolls.home_roll_lookup(repo)
        split = set()
        for path in paths:
            roll_id = roll_of(path)
            if bool(by_roll.get(roll_id, False)) if roll_id else self.state.half_frame_loose:
                split.add(os.path.normcase(os.path.normpath(path)))
        return frozenset(split)

    def set_half_frame_mode(self, enabled: bool) -> None:
        """Save the half-frame toggle, per roll when one is open, else for this session's
        frames in no roll, and re-discover the loaded files so they split or join in place."""
        roll_id = self.state.active_roll_id
        if roll_id:
            by_roll = dict(self.session.repo.get_global_setting(self._HALF_FRAME_MODE_BY_ROLL_KEY, default=None) or {})
            by_roll[roll_id] = bool(enabled)
            self.session.repo.save_global_setting(self._HALF_FRAME_MODE_BY_ROLL_KEY, by_roll)
        else:
            self.state.half_frame_loose = bool(enabled)
            self.session.persist_session()
        self._active_diptych_memo = ("", None)
        files = self.session.state.uploaded_files
        if not files:
            return
        self.request_asset_discovery(_component_paths(files), replace_existing=True, reselect_path=self.state.current_file_path)

    # ── half-frame split & crop profile ─────────────────────────────────

    _HALF_FRAME_PROFILE_KEY = "half_frame_profile"
    _HALF_FRAME_OVERRIDES_KEY = "half_frame_overrides"

    def half_frame_profile(self) -> dict | None:
        """Saved ``(crop_rect, split_x, gutter_thickness)`` profile, shared across
        every half-frame split that has no override of its own. Scanner-independent —
        the same crop/split applies whether the scans came from a SANE scanner, a
        camera copy-stand, or a folder import."""
        return self.session.repo.get_global_setting(self._HALF_FRAME_PROFILE_KEY, default=None)

    def save_half_frame_profile(self, crop_rect, split_x: float, gutter_thickness: float, split_axis: str = "x") -> None:
        self.session.repo.save_global_setting(
            self._HALF_FRAME_PROFILE_KEY,
            {
                "crop_rect": [float(v) for v in crop_rect],
                "split_x": float(split_x),
                "gutter_thickness": float(gutter_thickness),
                "split_axis": str(split_axis),
            },
        )

    def half_frame_overrides(self) -> dict:
        """Per-file ``(crop_rect, split_x, gutter_thickness)`` overrides, keyed by
        base file hash — for the odd frame the roll-wide profile (auto-detected or
        fixed) still gets wrong."""
        return dict(self.session.repo.get_global_setting(self._HALF_FRAME_OVERRIDES_KEY, default=None) or {})

    def half_frame_override(self, file_hash: str) -> dict | None:
        return self.half_frame_overrides().get(file_hash)

    def save_half_frame_override(self, file_hash: str, crop_rect, split_x: float, gutter_thickness: float, split_axis: str = "x") -> None:
        overrides = self.half_frame_overrides()
        overrides[file_hash] = {
            "crop_rect": [float(v) for v in crop_rect],
            "split_x": float(split_x),
            "gutter_thickness": float(gutter_thickness),
            "split_axis": str(split_axis),
        }
        self.session.repo.save_global_setting(self._HALF_FRAME_OVERRIDES_KEY, overrides)

    def clear_half_frame_override(self, file_hash: str) -> None:
        overrides = self.half_frame_overrides()
        if file_hash in overrides:
            del overrides[file_hash]
            self.session.repo.save_global_setting(self._HALF_FRAME_OVERRIDES_KEY, overrides)

    def _path_for_base_hash(self, file_hash: str) -> str:
        return next((a["path"] for a in self.session.state.uploaded_files if base_hash(a.get("hash", "")) == file_hash), "")

    def current_base_file(self) -> tuple[Optional[str], Optional[str]]:
        """The current frame's (path, base hash), falling back to the first loaded file.

        Both halves of a half-frame asset share one path, so matching by path alone
        would always return whichever half comes first in the list — never the one
        actually active — and its own suffixed hash, which save_half_frame_override
        does not key by. base_hash() makes either mistake harmless.
        """
        current = self.state.current_file_path
        for f in self.session.state.uploaded_files:
            if f.get("path") == current:
                return f.get("path"), base_hash(f.get("hash"))
        if self.session.state.uploaded_files:
            f = self.session.state.uploaded_files[0]
            return f.get("path"), base_hash(f.get("hash"))
        return None, None

    def selected_base_hashes(self) -> list[str]:
        """Base hashes of the filmstrip selection, deduped (a half-frame asset's two
        halves can both be selected) and composites excluded."""
        files = self.session.state.uploaded_files
        seen: dict[str, None] = {}
        for i in self.session.state.selected_indices:
            if 0 <= i < len(files) and not is_composite(files[i]):
                h = base_hash(files[i]["hash"])
                if h:
                    seen.setdefault(h, None)
        return list(seen)

    def reload_after_half_frame_change(self) -> None:
        """Re-discover so a profile/override change takes effect immediately."""
        files = self.session.state.uploaded_files
        self.request_asset_discovery(
            [f["path"] for f in files if "path" in f],
            replace_existing=True,
            reselect_path=self.state.current_file_path,
        )

    def _saved_half_geometry(self, file_hash: str) -> Optional[HalfGeometry]:
        """This file's own override, else the roll's saved profile, else None."""
        saved = self.half_frame_override(file_hash) or self.half_frame_profile()
        if saved is None:
            return None
        return HalfGeometry(
            crop_rect=saved_crop_rect(saved.get("crop_rect")),
            split_x=float(saved.get("split_x") or 0.5),
            gutter_thickness=float(saved.get("gutter_thickness") or 0.0),
            split_axis=str(saved.get("split_axis") or "x"),
        )

    def _half_frame_geometry_for(self, file_hash: str, file_path: str = "") -> HalfGeometry:
        """This file's currently effective half geometry: its own override, else the
        roll's saved profile, else — with no profile yet — the same per-file
        auto-detect discovery falls back to."""
        saved = self._saved_half_geometry(file_hash)
        if saved is not None:
            return saved
        if file_path:
            from negpy.services.assets.half_frame import detect_split_axis_for_file

            split, axis = detect_split_axis_for_file(file_path)
            return HalfGeometry(split_x=split, split_axis=axis)
        return HalfGeometry()

    def _remap_half_frame_edits(self, file_hash: str, new_geom: HalfGeometry, old_geom: Optional[HalfGeometry] = None) -> None:
        """Re-anchor both halves' saved manual edits from ``old_geom`` (default: the file's effective
        geometry) to ``new_geom``, so they stay on the same film when the split or crop moves.
        The default may decode the scan, so it is resolved only for a file with saved half edits."""
        path = self._path_for_base_hash(file_hash)
        rows = [
            (half, h, saved)
            for half in (1, 2)
            for h in (half_hash(file_hash, half), *rolls.forked_edit_hashes(self.session.repo, half_hash(file_hash, half)))
            if (saved := self.session.repo.load_file_settings(h)) is not None
        ]
        if not rows:
            return
        if old_geom is None:
            old_geom = self._half_frame_geometry_for(file_hash, path)
        if old_geom == new_geom:
            return
        for half, h, saved in rows:
            updated = remap_workspace_config(saved, half, old_geom, new_geom)
            if updated == saved:
                continue
            self.session.push_external_history(h, saved, updated)
            self.session.repo.save_file_settings(h, updated, file_path=path)

    _HALF_FRAME_APPLY_SCOPE_KEY = "half_frame_apply_scope"

    def _half_frame_process_mode(self, file_path: str, file_hash: str) -> str:
        """The film process the split dialog previews with. The open frame's mode may be
        unsaved (autodetect), and a split scan saves its edits under each half's hash."""
        if file_path == self.state.current_file_path:
            return str(self.state.config.process.process_mode)
        scan = {"hash": file_hash, "path": file_path}
        half = {"hash": half_hash(file_hash, 1), "path": file_path, "half": 1}
        return self.session.stored_process_mode(scan) or self.session.opening_process_mode(half)

    def open_half_frame_dialog(
        self,
        file_path: str,
        file_hash: str,
        selected_hashes: Optional[List[str]] = None,
        initial_scope: Optional[str] = None,
    ) -> dict | None:
        """Open the half-frame split & crop editor on one scan, seeded from
        ``file_hash``'s own effective geometry; on Apply, save the result and
        return it, or None on cancel.

        The dialog's own Apply split-button picks what gets written: its current
        choice — ``"current"`` (``file_hash``'s own override), ``"selected"`` (the
        same override on every hash in ``selected_hashes``) or ``"all"`` (the
        roll-wide profile, which every file without its own override inherits) —
        is read back after Apply and remembered as the next default, unless
        ``initial_scope`` pins one (the per-frame context menu always starts at
        ``"current"``, regardless of what was last used elsewhere). Either way,
        each affected file's manual edits are re-anchored from its old effective
        geometry to the new one first, so they stay put across the change.
        """
        import numpy as np

        from negpy.desktop.view.widgets.half_frame_dialog import HalfFrameDialog
        from negpy.services.assets.thumbnails import decode_source_image

        try:
            img = decode_source_image(file_path)
            if img is None:
                return None
            buf = np.asarray(img)
        except Exception as e:
            self.set_status(tr("Could not load preview: {e}", e=e), kind="error")
            return None

        old_geom = self._half_frame_geometry_for(file_hash, file_path)
        saved_scope = initial_scope or self.session.repo.get_global_setting(self._HALF_FRAME_APPLY_SCOPE_KEY, "current")
        dialog = HalfFrameDialog(
            buf,
            initial_rect=old_geom.crop_rect,
            initial_split=old_geom.split_x,
            initial_gutter=old_geom.gutter_thickness,
            initial_axis=old_geom.split_axis,
            initial_scope=saved_scope,
            process_mode=self._half_frame_process_mode(file_path, file_hash),
            parent=None,
            repo=self.session.repo,
        )
        if not dialog.exec():
            return None

        scope = dialog.scope()
        self.session.repo.save_global_setting(self._HALF_FRAME_APPLY_SCOPE_KEY, scope)
        cx1, cy1, cx2, cy2 = dialog.crop_rect()
        result = {
            "crop_rect": [cx1, cy1, cx2, cy2],
            "split_x": dialog.split_x(),
            "gutter_thickness": dialog.gutter_thickness(),
            "split_axis": dialog.split_axis(),
        }
        new_geom = HalfGeometry((cx1, cy1, cx2, cy2), result["split_x"], result["gutter_thickness"], result["split_axis"])

        if scope == "all":
            overrides = self.half_frame_overrides()
            targets: set[str] = set()
            for a in self.session.state.uploaded_files:
                h = None if is_composite(a) else base_hash(a["hash"])
                if h and h not in overrides:
                    targets.add(h)
            for h in targets:
                self._remap_half_frame_edits(h, new_geom)
            self.save_half_frame_profile(result["crop_rect"], result["split_x"], result["gutter_thickness"], result["split_axis"])
        else:
            scoped_targets = selected_hashes if scope == "selected" and selected_hashes else [file_hash]
            for h in scoped_targets:
                self._remap_half_frame_edits(h, new_geom)
                self.save_half_frame_override(h, result["crop_rect"], result["split_x"], result["gutter_thickness"], result["split_axis"])
        return result

    def auto_detect_all_half_frame_splits(self) -> None:
        """Re-find the gutter on every loaded scan, off the GUI thread — a one-shot
        batch instead of adjusting each odd frame by hand. ``_on_splits_detected``
        saves the results once detection finishes."""
        targets: dict[str, str] = {}
        for a in self.session.state.uploaded_files:
            h = None if is_composite(a) else base_hash(a["hash"])
            if h:
                targets[h] = a["path"]
        paths = list(targets.values())
        if not paths:
            return
        self.set_status(tr("Auto-detecting the split on {value} {frame_word}…", value=len(paths), frame_word=plural(len(paths), "frame")))
        self.status_progress_requested.emit(0, len(paths))
        self.auto_detect_all_splits_requested.emit(AutoDetectAllSplitsTask(paths=paths))

    def _on_splits_detected(self, detected: dict[str, tuple[float, float, Optional[tuple[float, float, float, float]], str]]) -> None:
        """AutoDetectAllSplitsTask finished: save each file's own detected split,
        gutter thickness and outer film crop as its override, re-anchoring its manual
        edits from whatever geometry it used before. A file whose crop detection
        failed keeps the crop it already had -- only the split and thickness move
        for it."""
        self.status_progress_requested.emit(0, 0)
        seen: set[str] = set()
        for a in self.session.state.uploaded_files:
            if is_composite(a) or a.get("path") not in detected:
                continue
            file_hash = base_hash(a["hash"])
            if not file_hash or file_hash in seen:
                continue
            seen.add(file_hash)
            # No path: a crop with nothing saved is None either way, and the remap decodes only when it must.
            old_geom = self._half_frame_geometry_for(file_hash)
            split_x, gutter_thickness, crop_rect, split_axis = detected[a["path"]]
            new_geom = replace(
                old_geom,
                split_x=split_x,
                gutter_thickness=gutter_thickness,
                crop_rect=old_geom.crop_rect if crop_rect is None else crop_rect,
                split_axis=split_axis,
            )
            self._remap_half_frame_edits(file_hash, new_geom)
            self.save_half_frame_override(
                file_hash,
                new_geom.crop_rect or (0.0, 0.0, 1.0, 1.0),
                new_geom.split_x,
                new_geom.gutter_thickness,
                new_geom.split_axis,
            )
        if not seen:
            return
        self.set_status(tr("Auto-detected the split on {value} {frame_word}", value=len(seen), frame_word=plural(len(seen), "frame")))
        files = self.session.state.uploaded_files
        self.request_asset_discovery(
            [f["path"] for f in files if "path" in f], replace_existing=True, reselect_path=self.state.current_file_path
        )

    def _on_discovery_progress(self, current: int, total: int, name: str) -> None:
        self.set_status(tr("Hashing {current}/{total}: {name}", current=current, total=total, name=name))
        self.status_progress_requested.emit(current, total)
        self.batch_progress.emit(current, total, name)

    def _mark_diptychs(self, assets: List[Dict]) -> None:
        """Flag whole-frame scans the user split that already carry the two halves' edits.

        One query for the whole roll, at discovery, so every later reader — the filmstrip
        badge, the read-only panel, the exporter — finds the answer on the asset dict.
        """
        split = split_scans(self.session.repo)
        whole = []
        for a in assets:
            if a.get("half") or not a.get("hash"):
                continue
            if is_composite(a) or "#" in a["hash"] or a["hash"] not in split:
                a["diptych"] = False
                continue
            whole.append(a)
        if not whole:
            return
        found = self.session.repo.load_file_settings_many([half_hash(a["hash"], n) for a in whole for n in (1, 2)])
        for a in whole:
            a["diptych"] = half_hash(a["hash"], 1) in found or half_hash(a["hash"], 2) in found

    def _apply_roll_forks(self, assets: List[Dict]) -> None:
        """Rewrite an asset's hash to its roll-forked identity when the active roll has
        one for it, so every hash-keyed store (edits, history, thumbnails) resolves the
        fork automatically from here on -- the same trick half-frame splitting uses.

        Checked against the asset's own (pre-fork) hash, not its path: a half-frame
        scan's two halves have different hashes, so forking one never drags the other.
        """
        roll_id = self.state.active_roll_id
        if not roll_id:
            return
        entry = rolls.roll_for_id(self.session.repo, roll_id)
        forked = set(entry.get("forked_hashes", [])) if entry else set()
        for a in assets:
            if a.get("hash") in forked:
                a["hash"] = rolls.roll_edit_hash(a["hash"], roll_id)

    def _on_rgb_grouped(self, summary: dict) -> None:
        """Report what RGB Scan did with a folder it could not fully assemble.

        A partial result is a status line. Assembling nothing is a dead end the user
        cannot diagnose from a filmstrip of loose frames, so that is modal — but only
        when they just opened the folder or turned the mode on, never on a restore.
        """
        notice = rgb_grouping_notice(summary["made"], summary["loose"], summary["incomplete"], summary["mismatched"], summary["by_time"])
        if notice:
            self.set_status(notice, 12000)
        if summary["made"] or not self._announce_rgb:
            return
        if self.session.repo.get_global_setting("rgbscan_hide_empty_warning", False):
            return

        title, body = rgb_nothing_matched_message(summary)
        box = QMessageBox(QMessageBox.Icon.Information, title, body, QMessageBox.StandardButton.NoButton)
        if summary["narrowband"]:
            from negpy.desktop.view.styles.templates import box_toggle

            remember = box_toggle(tr("Do Not Show Again"))
            box.setCheckBox(remember)
            close_btn = box.addButton(QMessageBox.StandardButton.Ok)
            box.setDefaultButton(close_btn)
            box.exec()
            if remember.isChecked():
                self.session.repo.save_global_setting("rgbscan_hide_empty_warning", True)
            return

        turn_off = box.addButton(tr("Turn Off Trichrome Mode"), QMessageBox.ButtonRole.AcceptRole)
        keep = box.addButton(tr("Keep It On"), QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(turn_off)
        box.exec()
        if box.clickedButton() is turn_off:
            self.set_rgb_scan_mode(False)
            self.rgb_scan_mode_changed.emit(False)
        _ = keep

    def _forget_unloaded_frames(self) -> None:
        loaded = self.state.uploaded_files
        keys = {asset_thumbnail_key(f) for f in loaded}
        hashes = {f["hash"] for f in loaded}
        for key in set(self.state.thumbnails) - keys:
            del self.state.thumbnails[key]
        self.state.stale_thumbnails &= keys
        self._first_previews &= keys
        for h in set(self.state.embeddings) - hashes:
            del self.state.embeddings[h]
        for h in set(self.state.source_exif) - hashes:
            del self.state.source_exif[h]

    def _on_discovery_finished(self, valid_assets: List[Dict]) -> None:
        """
        Adds discovered assets to the session and starts thumbnail generation.
        """
        remember_split_scans(self.session.repo, {base_hash(a["hash"]) for a in valid_assets if a.get("half")})
        self._background_baseline_timer.start()
        self._mark_diptychs(valid_assets)
        self._apply_roll_forks(valid_assets)
        promote_sidecars(self.session.repo, valid_assets)
        # After the sidecars, whose edits it reads; before any thumbnail is checked.
        self.session.store_scan_setups(valid_assets)
        self._active_diptych_memo = ("", None)
        ended_batch = self._end_batch("discovery")
        self._hot_folder_sequence_active = False
        if not ended_batch and self._active_batch is None:
            # Preserve the completion signal for direct invocations and late
            # delivery without releasing a newer batch owner.
            self.batch_finished.emit()
        self.status_progress_requested.emit(0, 0)
        self._discovery_running = False
        auto_open = self._auto_open_after_discovery
        self._auto_open_after_discovery = False
        replace_existing = self._replace_after_discovery
        reselect_path = self._reselect_after_discovery
        self._replace_after_discovery = False
        self._reselect_after_discovery = None
        active_discovery_keys = self._active_discovery_keys
        self._active_discovery_keys = frozenset()

        user_add = self._user_add_after_discovery
        self._user_add_after_discovery = False
        select_path = self._select_after_discovery
        self._select_after_discovery = None

        # Files appended (not replaced) to an open virtual roll join it. A folder roll holds only
        # its folder's files: an appended one of them leaves excluded_paths, any other stays for this session.
        roll_note = ""
        if not replace_existing and self.state.active_roll_id:
            roll_id = self.state.active_roll_id
            loaded = {f.get("path") for f in self.state.uploaded_files}
            added = [a["path"] for a in valid_assets if a.get("path") and a["path"] not in loaded]
            returned = rolls.add_members(
                self.session.repo,
                roll_id,
                [a["path"] for a in valid_assets if a.get("path")],
                parts=[p for a in valid_assets for p in source_files(a)],
            )
            if user_add:
                roll_note = self._folder_roll_add_note(roll_id, rolls.outside_folder(self.session.repo, roll_id, added), returned)
        pending_scan = getattr(self, "_pending_scanned_file", None)

        if replace_existing and valid_assets:
            # Re-run over already-loaded files (e.g. RGB-scan toggle): rebuild the list
            # so dedup-by-hash doesn't drop a regrouped red, then reselect the active frame.
            self.session.state.uploaded_files.clear()
            self.session.state.rendered_thumbnails.clear()
            self.session.add_files([], validated_info=valid_assets)
            self._note_unseen_frames()
            self.white_balance_new_frames()
            self._forget_unloaded_frames()
            self.generate_missing_thumbnails()
            self._seed_stale_thumbnails(list(self.session.state.uploaded_files), restart=True)
            if not self._thumbnail_queue_active:
                # Nothing queued, so no idle transition will arrive to start the
                # embeddings pass (already-cached thumbnails are exactly what a
                # whole-library search's own matches already have).
                self.generate_missing_embeddings()
            idx = None
            if reselect_path:
                # Guard on a set path: `None in (path, green_path, blue_path)` matches any
                # non-RGB frame, whose green/blue paths are absent.
                idx = next(
                    (
                        i
                        for i, f in enumerate(self.session.state.uploaded_files)
                        if reselect_path in (f.get("path"), f.get("green_path"), f.get("blue_path"))
                    ),
                    None,
                )
            if idx is None:
                # No prior frame to restore (a fresh folder open): land on the first frame
                # in filmstrip (sorted/filtered) order, not discovery order.
                ordered = self.session.asset_model.visible_actual_indices_ordered()
                idx = ordered[0] if ordered else 0
            self.session.select_file(idx)
            self._start_next_asset_discovery()
            self._show_extras_notice()
            return

        selected_pending_scan = False
        if valid_assets:
            first_new_idx = len(self.session.state.uploaded_files)
            self.session.add_files([], validated_info=valid_assets)
            self._note_unseen_frames()
            self.white_balance_new_frames()
            if roll_note:
                self.set_status(roll_note, 6000)
            self.generate_missing_thumbnails()
            self._seed_stale_thumbnails(self.session.state.uploaded_files[first_new_idx:])
            if not self._thumbnail_queue_active:
                # Nothing queued, so no idle transition will arrive to start the
                # embeddings pass (already-cached thumbnails are exactly what a
                # whole-library search's own matches already have).
                self.generate_missing_embeddings()
            if pending_scan and self._select_file_by_path(pending_scan):
                selected_pending_scan = True
            elif select_path and self._select_file_by_source(select_path):
                pass
            elif auto_open and not self.state.current_file_path and len(self.session.state.uploaded_files) > first_new_idx:
                # Select the first newly-loaded frame in filmstrip order, not discovery
                # order, or the initial frame lands mid-strip.
                new_indices = set(range(first_new_idx, len(self.session.state.uploaded_files)))
                ordered = self.session.asset_model.visible_actual_indices_ordered()
                target = next((i for i in ordered if i in new_indices), first_new_idx)
                self.session.select_file(target)
        else:
            self.set_status(tr("No supported assets found"), 3000, kind="warning")
            self.status_progress_requested.emit(0, 0)
            self._hot_folder_sequence_active = False

        if pending_scan:
            pending_key = _capture_import_key(pending_scan)
            if selected_pending_scan:
                # select_file emits load_file synchronously in the real session. Pop again
                # as a fallback for alternate session implementations and tests.
                self._pending_capture_imports.pop(pending_key, None)
                self._pending_scanned_file = None
            elif pending_key in active_discovery_keys:
                # This request finished without the intended primary asset. Drop only its
                # metadata; a later capture may already be waiting in the FIFO queue.
                self._pending_capture_imports.pop(pending_key, None)
                self._pending_scanned_file = None
        self._start_next_asset_discovery()

    def _file_hash_for_path(self, file_path: str) -> Optional[str]:
        if self.state.current_file_path == file_path and self.state.current_file_hash:
            return self.state.current_file_hash
        for f in self.state.uploaded_files:
            if f.get("path") == file_path:
                return f.get("hash")
        return None

    def _half_slice_for_asset(
        self, path: Optional[str], file_hash: Optional[str]
    ) -> Optional[tuple[int, float, tuple[float, float, float, float] | None, float, str]]:
        """(half, split_x, crop_rect, gutter_thickness, split_axis) for the asset at path/hash, or None."""
        if not file_hash:
            return None
        for f in self.state.uploaded_files:
            if f.get("hash") == file_hash or (path and f.get("path") == path and f.get("hash") == file_hash):
                half = int(f.get("half") or 0)
                if not half:
                    return None
                cr = f.get("crop_rect")
                crop_rect: tuple[float, float, float, float] | None = None
                if isinstance(cr, (tuple, list)):
                    vals = tuple(float(v) for v in cr)
                    if len(vals) == 4:
                        crop_rect = vals  # type: ignore[assignment]
                return (
                    half,
                    float(f.get("split_x") or 0.5),
                    crop_rect,
                    float(f.get("gutter_thickness") or 0.0),
                    str(f.get("split_axis") or "x"),
                )
        return None

    @staticmethod
    def _half_slice_for_diptych(info: dict) -> tuple[int, float, tuple[float, float, float, float] | None, float, str]:
        """The whole-frame (half 0) slice of a diptych."""
        return (0, info["split_x"], info["crop_rect"], info["gutter_thickness"], str(info.get("split_axis") or "x"))

    def _preview_gain_slices(self, dip: Optional[tuple]) -> tuple:
        """The slice_half cuts the preview buffer took out of the decoded frame."""
        if dip is not None:
            return (self._half_slice_for_diptych(dip[0]),)
        half = self._active_half()
        return () if half is None else (half,)

    def _active_half(self) -> Optional[tuple[int, float, tuple[float, float, float, float] | None, float, str]]:
        """(half, split_x, crop_rect, gutter_thickness, split_axis) of the active asset, or None for whole-frame."""
        return self._half_slice_for_asset(self.state.current_file_path, self.state.current_file_hash)

    def active_diptych(self) -> Optional[tuple[dict, tuple[WorkspaceConfig, WorkspaceConfig]]]:
        """(asset with the split geometry, half configs) for the active scan, or None.

        Memoized per hash: it is read on every render, and the halves' edits can only
        change while half-frame mode is on, where the active asset is a half instead.
        """
        file_hash = self.state.current_file_hash or ""
        if self._active_diptych_memo[0] != file_hash:
            asset = next((a for a in self.state.uploaded_files if a.get("hash") == file_hash), None)
            resolved = None
            if asset is not None:
                info, pair = self._diptych_task(asset)
                resolved = (info, pair) if pair is not None else None
            self._active_diptych_memo = (file_hash, resolved)
        return self._active_diptych_memo[1]

    def diptych_pair(self, file_info: dict) -> Optional[tuple[WorkspaceConfig, WorkspaceConfig]]:
        """The two halves' saved edits for a whole-frame scan, or None.

        Half-frame mode being off is implied: with it on the assets already *are* halves,
        which `half` on the asset dict reports.
        """
        if file_info.get("half") or file_info.get("diptych") is False or is_composite(file_info):
            return None
        return diptych_configs(self.session.repo, file_info.get("hash"))

    def _diptych_task(self, file_info: dict) -> tuple[dict, Optional[tuple[WorkspaceConfig, WorkspaceConfig]]]:
        """(asset dict with the split geometry stamped on, half configs) for a diptych.

        A whole-frame asset never went through `_expand_half_frames`, so the split comes
        from this file's own effective geometry — its override if it has one, else the
        saved profile, else auto-detected — the same resolution the halves were cut with.
        """
        pair = self.diptych_pair(file_info)
        if pair is None:
            return file_info, None
        geom = self._half_frame_geometry_for(file_info.get("hash") or "", file_info.get("path", ""))
        return (
            {
                **file_info,
                "split_x": geom.split_x,
                "crop_rect": geom.crop_rect,
                "gutter_thickness": geom.gutter_thickness,
                "split_axis": geom.split_axis,
            },
            pair,
        )

    def _render_memo_key(self, config: Optional[WorkspaceConfig] = None) -> str:
        """Identity of everything that shapes the displayed render of the current
        config: the edit itself plus every display-path input. Any mismatch is a
        memo miss, so navigate-back only skips straight to pixels that would be
        reproduced exactly."""
        import hashlib
        import json

        config = self.state.config if config is None else config
        parts = (
            json.dumps(config.to_dict(), sort_keys=True, default=str),
            self.state.preview_full,
            self.state.workspace_color_space,
            self.state.gpu_enabled,
            self.state.soft_proof_enabled,
            # The whole condition, so every proof control is part of the identity. Naming
            # the profiles alone would memo-hit across a change of intent or paper white.
            self.proof_profiles(),
            self.state.proof_scopes,
            exposure_models.TARGETS_REVISION,
            hashlib.md5(self.state.monitor_icc_bytes).hexdigest() if self.state.monitor_icc_bytes else "",
            (white_model_runs(), white_model_ready())
            if auto_wb_sets_white(config.process) and not config.process.is_local_initialized
            else None,
        )
        return hashlib.md5(repr(parts).encode()).hexdigest()

    def _shared_texture_taken(self) -> None:
        """A render into the shared output texture replaces the frame on screen, which can then not be
        filed in the memo. An HQ frame has memory of its own."""
        shown = self.state.last_metrics.get("base_positive")
        if not isinstance(shown, GPUTexture) or shown.pooled:
            self._last_render_identity = None

    def _retain_displayed_texture(self) -> Optional[GPUTexture]:
        """Spare the on-screen GPU render from the cleanup, and file it in the memo if it can be.

        Two separate questions. Filing is refused mid-render: that render paints into the
        same pooled texture, so the pixels would stop matching the key they are filed under.
        Sparing is not — the canvas must go on showing what it has until a new render
        replaces it, or a reload with no splash behind it paints nothing at all.
        """
        identity = self._last_render_identity
        self._last_render_identity = None
        texture = self.state.last_metrics.get("base_positive")
        if not isinstance(texture, GPUTexture):
            # load_file pops base_positive, so a second reload arriving before a render
            # completes finds nothing here while the canvas still shows the texture spared
            # on the previous pass. Spare that one again: reporting nothing would tell the
            # canvas to let go of what it is displaying.
            texture = self._spared_texture
        if not isinstance(texture, GPUTexture):
            self._spared_texture = None
            return None
        self._spared_texture = texture
        # Sparing the texture and filing it in the memo are separate questions, and
        # conflating them blanks the canvas. Filing is refused mid-render: that render
        # paints into the same pooled texture, so the pixels would stop matching their key.
        # Sparing is still right, because the canvas keeps sampling what it already shows
        # until the new render replaces it. A reload with no splash behind it has nothing
        # else to show meanwhile.
        idle = not self._is_rendering and self._pending_render_task is None
        if identity is not None and (idle or not texture.pooled):
            source_hash, memo_key, content_rect = identity
            self._render_memo.store(
                source_hash,
                memo_key,
                {
                    "base_positive": texture,
                    "content_rect": content_rect,
                    "render_long_edge": self.state.last_metrics.get("render_long_edge", 0),
                },
            )
        return texture

    def _on_file_selected_load(self, file_path: str) -> None:
        """``session.file_selected`` handler: navigation honors the sticky-zoom preference."""
        self.load_file(file_path, preserve_zoom=self.state.sticky_zoom)

    def _arm_delayed_spinner(self, generation: int) -> None:
        QTimer.singleShot(_KEEP_PREVIEW_SPINNER_DELAY_MS, lambda: self._maybe_start_delayed_spinner(generation))

    def _maybe_start_delayed_spinner(self, generation: int) -> None:
        if self._foreground_preview_generation == generation:
            self.loading_started.emit()

    def _begin_preview_load(self, file_path: str) -> None:
        self._prefetch_gen += 1
        self.preview_load_state.expect_generation(self._prefetch_gen, file_path)
        self._cancel_neighbor_prefetch()
        self._foreground_preview_generation = self._prefetch_gen
        self._whole_pair_load = None
        self._pause_background_thumbnails()
        self._preview_load_t0 = time.perf_counter()

    def _drop_displayed_frame(self) -> None:
        """Free what the last render left behind, except the texture on the canvas."""
        self._geometry_turn_gen += 1  # the cleanup frees the texture of a render from before it
        self._thumb_config = None
        retained = self._retain_displayed_texture()
        # A retained texture outlives the pool, so the canvas keeps sampling it. Without
        # one it must let go before the engine frees what it is showing.
        if retained is None:
            self.gpu_textures_released.emit(False)
        self._render_cleanup_requested.emit(retained)
        # The cleanup destroys the GPU textures last_metrics still points at, so drop the
        # densitometer's probe sources. Hover readouts go quiet until the next render.
        self.state.last_metrics.pop("normalized_log", None)
        self.state.last_metrics.pop("base_positive", None)
        self.state.last_metrics.pop("thumbnail_source", None)
        self.state.last_metrics.pop("render_identity", None)
        self.state.last_metrics.pop("override_identity", None)
        # The left frame's geometry: a click before the new render maps nowhere, not into it.
        self.state.last_metrics.pop("uv_grid", None)
        self.state.last_metrics.pop("active_roi", None)
        # Which scopes the left frame's last drag skipped says nothing about the next frame.
        self.state.last_metrics.pop("scope_subset", None)
        self.state.last_metrics.pop("display_orient", None)

    def load_file(self, file_path: str, preserve_zoom: bool = False) -> None:
        """
        Dispatches RAW decode to a background worker to keep the UI thread free.
        """
        self._begin_preview_load(file_path)
        self.sharp_viewer.leave()
        keep_preview = preserve_zoom and self._requested_file_path == file_path
        self._requested_file_path = file_path
        self._sync_launch_recipe(file_path)
        # The memo fast path below repaints without request_render, so the state tied to the frame
        # the user leaves goes here: the proof view, zone pins, compare split, Keystone Lines.
        self._close_proof()
        self._drop_zone_pins()
        self.exit_compare()
        self._keystone_lines = {}
        self.keystone_lines_cleared.emit()
        if self.state.active_tool != ToolMode.NONE and self.active_diptych() is not None:
            self.set_active_tool(ToolMode.NONE)
        if not keep_preview:
            self.state.clone_source = None
            self.state.clone_offset = None

        # Navigate-back fast path: the frame's last render is memoized and nothing that
        # shaped it has changed, since select_file already hydrated its config. Paint it
        # now, with no spinner and no toasts, and let the real render refresh the metrics.
        target_hash = self._file_hash_for_path(file_path)
        # An uncropped-preview tool, the average peek and Flat Scan skip the memo: it holds the frame's own cropped print.
        plain = self.state.active_tool not in UNCROPPED_PREVIEW_TOOLS and not self.state.average_peek and not self.state.flat_peek
        dip = self.active_diptych() if self._active_half() is None else None
        stays_whole = dip is not None and keep_preview and self.state.preview_full
        memo = None
        # A pair opens with the small preview, unless its large print is kept.
        for full in (True,) if stays_whole else (False,) if dip is None else (True, False):
            self.state.preview_full = self._render_memo.large_entries = full
            self._expected_render_key = self._render_memo_key()
            memo = self._render_memo.get(target_hash, self._expected_render_key) if target_hash and plain else None
            if memo is not None:
                break

        if not preserve_zoom:
            self.zoom_requested.emit(1.0)
        if memo is None:
            if not keep_preview:
                self.loading_started.emit()
            else:
                self._arm_delayed_spinner(self._prefetch_gen)
        self._drop_displayed_frame()

        if memo is not None:
            with self.state.metrics_lock:
                self.state.last_metrics["base_positive"] = memo["base_positive"]
                self.state.last_metrics["content_rect"] = memo.get("content_rect")
                self.state.last_metrics["render_long_edge"] = memo.get("render_long_edge", 0)
                self.state.last_metrics["splash"] = False
                self.state.last_metrics["flat_intent"] = False
                self.state.last_metrics["proof"] = True
                # A crop preview is never memoized.
                self.state.last_metrics["crop_preview_full"] = False
                self.state.last_metrics["rotation_view"] = False
                # These pixels are this frame's own last render. Leaving the outgoing
                # frame's hash next to them would file them under it on the next
                # thumbnail refresh, which reads whatever last_metrics holds.
                self.state.last_metrics["source_hash"] = target_hash
                self.state.last_metrics["render_identity"] = (target_hash, self.state.config)
            self._shown_pool_stamp = self._pool_overwrites
            self.image_updated.emit()

        self.state.preview_raw = None
        self.state.preview_ir = None
        self.state.preview_ice = None
        self.state.ice_scan, self.state.ice_status = None, ""
        self.state.preview_detect = None
        self.state.preview_embedded = None
        self.state.peek_frame = None
        self.state.export_view = None
        self.state.has_ir = False
        self.state.original_res = (0, 0)
        if self.state.negative_peek:
            self.state.negative_peek = False
            self.negative_peek_changed.emit(False)
        if self.state.embedded_peek:
            self.state.embedded_peek = False
            self.embedded_peek_changed.emit(False)
        self._end_export_size_view()
        if self.state.flatfield_peek:
            self.state.flatfield_peek = False
            self.flatfield_peek_changed.emit(False)

        pending_import = self._pending_capture_imports.pop(_capture_import_key(file_path), None)
        if pending_import is not None and pending_import.process_mode is not None:
            self.state.config = with_process_mode(self.state.config, pending_import.process_mode)
            self.state.is_dirty = True
        if pending_import is not None and (pending_import.process_mode is not None or pending_import.detect_mode):
            self._end_film_reading()  # the scan was told its film, or reads it by its own rule
        if pending_import is not None and pending_import.linear_raw is not None:
            # The rig's decode for this capture, over the sticky default.
            self.state.config = replace(self.state.config, process=replace(self.state.config.process, linear_raw=pending_import.linear_raw))
            self.state.is_dirty = True
            self.session.relock_diverged_cards()  # a roll's Raw Decode default must not take it back on the next open
        if pending_import is not None and pending_import.paper_profile is not None:
            # The light's print stock, by the Setup card's rule: only over a stock that rule itself picks.
            exposure = self.state.config.exposure
            if self.state.config.process.process_mode == ProcessMode.C41 and exposure.paper_profile in SCAN_SETUP_PAPERS:
                self.state.config = replace(self.state.config, exposure=replace(exposure, paper_profile=pending_import.paper_profile))
                self.state.is_dirty = True
        if pending_import is not None and pending_import.sensor_matrix is not None:
            # The roll default covers a frame in a roll; this covers one scanned outside any.
            self.state.config = replace(
                self.state.config,
                process=replace(
                    self.state.config.process,
                    linear_raw=True,
                    sensor_profile=pending_import.sensor_profile,
                    sensor_matrix=pending_import.sensor_matrix,
                ),
            )
            self.state.is_dirty = True
        if pending_import is not None and (pending_import.capture_roll or pending_import.capture_frame is not None):
            meta = self.state.config.metadata
            self.state.config = replace(
                self.state.config,
                metadata=replace(
                    meta,
                    capture_roll=pending_import.capture_roll or meta.capture_roll,
                    capture_frame=(pending_import.capture_frame if pending_import.capture_frame is not None else meta.capture_frame),
                ),
            )
            self.state.is_dirty = True

        # A reload or memo hit keeps the rendered frame until its replacement is ready.
        fg_task = self._foreground_task(
            file_path,
            dip,
            self.state.preview_full,
            splash=memo is None and not keep_preview,
            detect_mode=pending_import is not None and pending_import.detect_mode,
        )
        self.sharp_viewer.load_task = fg_task
        self.preview_load_state.set_foreground_sig(self._prefetch_gen, _task_decode_sig(fg_task))
        self.preview_load_requested.emit(fg_task)
        process = self.state.config.process
        if auto_wb_sets_white(process) and not process.is_local_initialized:
            warm_white_model()

    def _foreground_task(
        self, file_path: str, dip: Optional[tuple], full_resolution: bool, splash: bool, detect_mode: bool = False
    ) -> PreviewLoadTask:
        rgbscan = self.state.config.rgbscan
        stitch = self.state.config.stitch
        hdr = self.state.config.hdr
        flatfield = self.state.config.flatfield
        half_info = self._active_half()
        if dip is not None:
            # half 0: cropped to the rect, still whole. The render worker splits it, so
            # both halves come off one decode.
            half_info = self._half_slice_for_diptych(dip[0])
        return PreviewLoadTask(
            file_path=file_path,
            workspace_color_space=self.state.workspace_color_space,
            use_camera_wb=not effective_linear_raw(self.state.config.process),
            generation=self._prefetch_gen,
            positive_decode=positive_decode(self.state.config.process),
            highlight_mode=effective_highlight_reconstruction(self.state.config.process),
            bake_camera_wb=highlight_reconstruction_bakes_wb(self.state.config.process),
            full_resolution=full_resolution,
            # The half suffix distinguishes the two halves' preview caches now
            # that the slice happens pre-downsample (each half is its own buffer).
            file_hash=self._file_hash_for_path(file_path),
            use_splash=splash,
            detect_mode=detect_mode,
            detect_source=self.state.config.process.source_color is None,
            detect_film=self._film_unread(),
            # Whole, not flattened: the worker gates on the same predicates the decode
            # paths use, so a disabled section needs no blanking here.
            rgbscan=rgbscan,
            stitch=stitch,
            hdr=hdr,
            flatfield_profile_id=flatfield.profile_id if (stitch.stitch_enabled and flatfield.apply) else "",
            half_slice=half_info,
            demosaic=self.state.config.process.demosaic_preview,
            lens_corrections=metadata_lens_corrections(self.state.config),
            lens_flatfield=self.state.config.flatfield,
            ice=ice_settings(self.state.config),
            orient=self._first_look_input(),
        )

    def load_whole_pair(self) -> None:
        """Load the open half-frame pair again with every pixel of its scan. Nobody asked for it, so the small print and
        all that belongs to it stay until that lands."""
        file_path, dip = self.state.current_file_path, self.active_diptych()
        if not file_path or dip is None:
            return
        self._begin_preview_load(file_path)
        task = self._foreground_task(file_path, dip, full_resolution=True, splash=False)
        self._whole_pair_load = task, source_token(self.state.config)
        self.preview_load_state.set_foreground_sig(self._prefetch_gen, _task_decode_sig(task))
        self.preview_load_requested.emit(task)

    def _loads_whole_pair(self) -> bool:
        return self._whole_pair_load is not None and self._whole_pair_load[0].generation == self._prefetch_gen

    def _take_whole_pair(self) -> bool:
        """Make room for the pair's whole scan. False where a render or a view that its render would end has started over
        the small print meanwhile: the viewer asks again after that."""
        assert self._whole_pair_load is not None
        (task, token), self._whole_pair_load = self._whole_pair_load, None
        if token != source_token(self.state.config) or not self.sharp_viewer.pair_is_soft():
            return False
        self._update_thumbnail_from_state()
        self.sharp_viewer.load_task = task
        self.state.preview_full = self._render_memo.large_entries = True
        self._expected_render_key = self._render_memo_key()
        self._drop_displayed_frame()
        return True

    def _is_stale_preview(self, generation: Optional[int]) -> bool:
        """A decode requested before the latest load_file. Both halves of a scan share a
        path, so the path alone cannot tell one half's decode from the other's."""
        return generation is not None and generation != self._prefetch_gen

    def _split_active_half(self, raw: Any, dims: Any) -> tuple[Any, Any]:
        """No-op: the half-frame slice now happens in PreviewManager before the
        preview downsample, so both splash and linear buffers arrive already
        sliced to the active half (and at the same pixels export analyzes).
        Kept as a passthrough for the splash/loaded handlers that still call it.
        """
        return raw, dims

    def _on_splash_preview(self, file_path: str, raw: Any, dims: Any, generation: Optional[int] = None) -> None:
        if self._requested_file_path != file_path or self._is_stale_preview(generation):
            return
        # A backlogged splash-decode worker can land after the real render for this same
        # file already has. Splash only ever bridges the gap before the real render
        # arrives, never replaces it once it has.
        target_hash = self._file_hash_for_path(file_path)
        with self.state.metrics_lock:
            if (
                target_hash is not None
                and self.state.last_metrics.get("splash") is False
                and self.state.last_metrics.get("source_hash") == target_hash
            ):
                return
        raw, dims = self._split_active_half(raw, dims)
        self.state.original_res = dims
        # Paint the embedded sRGB thumbnail directly, with no pipeline. The real render
        # replaces it.
        with self.state.metrics_lock:
            self.state.last_metrics["base_positive"] = raw
            self.state.last_metrics["render_long_edge"] = int(max(raw.shape[:2])) if isinstance(raw, np.ndarray) else 0
            self.state.last_metrics["splash"] = True
            self.state.last_metrics.pop("display_orient", None)
            # Every base_positive writer stamps this; the border gate reads it, not the live tool.
            self.state.last_metrics["crop_preview_full"] = self.state.active_tool in UNCROPPED_PREVIEW_TOOLS
            self.state.last_metrics["rotation_view"] = False
        self.image_updated.emit()

    def _on_preview_load_failed(self, file_path: str, message: str) -> None:
        if self._loads_whole_pair():
            return  # the small print of it is fine
        for f in self.state.uploaded_files:
            if f["path"] == file_path:
                f["decode_failed"] = message
                self.session.asset_model.refresh()
                return

    def _on_preview_loaded(
        self,
        file_path: str,
        raw: Any,
        dims: Any,
        source_cs: str,
        ir_preview: Any,
        detected_mode: str,
        cam_matrix: Any = None,
        detect_preview: Any = None,
        generation: Optional[int] = None,
        film: Optional[FilmReading] = None,
    ) -> None:
        for f in self.state.uploaded_files:
            if f["path"] == file_path and f.pop("decode_failed", None) is not None:
                self.session.asset_model.refresh()
        if self._requested_file_path != file_path or self._is_stale_preview(generation):
            return
        self._foreground_preview_generation = None
        decoded_lens_token = cam_matrix[3] if cam_matrix and len(cam_matrix) > 3 else ""
        if decoded_lens_token != lens_decode_token(metadata_lens_corrections(self.state.config), self.state.config.flatfield):
            return
        if self._loads_whole_pair() and not self._take_whole_pair():
            AppController._continue_background_work(self)
            self.sharp_viewer.refresh()
            return
        logger.info(
            "load-timing preview_e2e %.0fms (load request -> decoded buffer) %s",
            (time.perf_counter() - self._preview_load_t0) * 1000,
            file_path,
        )
        raw, dims = self._split_active_half(raw, dims)
        if ir_preview is not None:
            ir_preview, _ = self._split_active_half(ir_preview, None)
        self.state.preview_raw = raw
        self._film = None  # these can be the same pixels, but the frame on the canvas is gone
        self.state.preview_cam_xyz, self.state.preview_camera_wb = cam_matrix[:2] if cam_matrix else (None, None)
        self.state.preview_lens = cam_matrix[2] if cam_matrix and len(cam_matrix) > 2 else None
        self.state.preview_orientation = int(cam_matrix[4] or 1) if cam_matrix and len(cam_matrix) > 4 else 1
        self.state.preview_lens_path = file_path
        self.state.preview_lens_token = decoded_lens_token
        self._decoded_source_token = source_token(self.state.config)
        self.state.preview_proxy = _interactive_proxy(raw)
        self.state.preview_ir = ir_preview
        self._ir_token_changed.emit(camera_ir_token(file_path, *self.state.config.stitch.stitch_paths))
        self.state.preview_ir_proxy = _interactive_ir_proxy(ir_preview, self.state.preview_proxy)
        self.state.preview_detect = detect_preview
        self.state.preview_detect_proxy = _interactive_ir_proxy(detect_preview, self.state.preview_proxy)
        self.state.has_ir = ir_preview is not None
        ice = cam_matrix[5] if cam_matrix and len(cam_matrix) > 5 else (None, "", None, 0.0)
        self.state.ice_scan, self.state.ice_status, self.state.preview_ice, self.state.ice_share = ice
        if self.state.ice_status:
            self.state.ir_degenerate = False
        if not self.state.has_ir and self.state.dust_overlay_mode == "ir":
            self.state.dust_overlay_mode = "off"
        self.state.original_res = dims
        self.state.current_file_path = file_path
        self.state.source_cs = source_cs
        self._apply_detected_mode(detected_mode)
        self._store_film(film)
        self._turn_first_look(generation)
        self._fit_unseen_turn()
        self.preview_loaded.emit()
        self.config_updated.emit()
        self._first_render_t0 = time.perf_counter()
        if self.state.average_peek:
            self._carry_average_peek()
        else:
            self.request_render()
        self._neighbor_prefetch_generation = self._prefetch_gen

    def _schedule_prefetch_neighbors(self) -> None:
        generation = self._prefetch_gen
        QTimer.singleShot(50, lambda: self._prepare_neighbor_prefetch(generation))

    def _prepare_neighbor_prefetch(self, generation: int) -> None:
        from negpy.desktop.prefetch_logic import neighbor_assets

        if generation != self._prefetch_gen or self._foreground_work_active():
            return
        index = self.state.selected_file_idx
        files = self.state.uploaded_files
        if index < 0 or not files:
            AppController._resume_background_thumbnails(self)
            return

        display_order = self.session.asset_model.visible_actual_indices_ordered()
        selected_hash = files[index].get("hash")
        protected_file_hashes = [selected_hash] if selected_hash else []
        max_protected = max(1, APP_CONFIG.preview_cache_max_entries - 1)
        neighbor_budget = max(1, APP_CONFIG.preview_cache_max_entries - 2)
        candidates = neighbor_assets(files, display_order, index, max_distance=neighbor_budget)[:neighbor_budget]
        tasks = []
        for asset in candidates:
            task = self._neighbor_prefetch_task(asset, generation, tuple(protected_file_hashes))
            if task is None:
                continue
            tasks.append(task)
            if task.file_hash and len(protected_file_hashes) < max_protected:
                protected_file_hashes.append(task.file_hash)
        self._neighbor_prefetch_queue = [task for task in tasks if task is not None]
        self._prefetch_wave_tasks.clear()
        self._start_next_neighbor_prefetch()

    def _neighbor_prefetch_task(
        self,
        asset: dict,
        generation: int,
        protected_file_hashes: tuple[str, ...],
    ) -> Optional[PreviewLoadTask]:
        if asset.get("stitch_paths") or asset.get("hdr_paths"):
            return None
        file_hash = asset.get("hash")
        if not file_hash:
            return None
        try:
            integrated_gpu = bool(self.state.gpu_enabled and GPUDevice.get().is_integrated)
        except Exception:
            integrated_gpu = False
        half_slice = None if is_composite(asset) else self._half_slice_for_asset(asset["path"], file_hash)
        if half_slice is None and not is_composite(asset) and self.diptych_pair(asset) is not None:
            geom = self._saved_half_geometry(file_hash)
            if geom is None:
                # Without a saved split, finding one decodes the scan, and this runs on the UI thread.
                return None
            # The whole-frame (half 0) slice, as `_half_slice_for_diptych` cuts it.
            half_slice = (0, geom.split_x, geom.crop_rect, geom.gutter_thickness, geom.split_axis)
        config = self.session.config_for_asset(asset)
        if isinstance(config, WorkspaceConfig):
            effective_cfg: Optional[WorkspaceConfig] = config
        else:
            saved = self.session.repo.load_file_settings(file_hash)
            effective_cfg = saved if isinstance(saved, WorkspaceConfig) else None
        linear_raw = effective_linear_raw(effective_cfg.process) if effective_cfg is not None else False
        rgbscan = effective_cfg.rgbscan if effective_cfg is not None else WorkspaceConfig().rgbscan
        # The render reads the base only for a whole negative frame on a roll with no picked base.
        base_settings = None
        if half_slice is None and isinstance(config, WorkspaceConfig):
            if self.film_base_for(asset, config.process) is None and render_path(config.process) is RenderPath.PRINT:
                base_settings = config
        lens_source = effective_cfg if effective_cfg is not None else self.state.config
        return PreviewLoadTask(
            file_path=asset["path"],
            workspace_color_space=self.state.workspace_color_space,
            use_camera_wb=not linear_raw,
            generation=generation,
            positive_decode=positive_decode(effective_cfg.process) if effective_cfg is not None else "",
            highlight_mode=effective_highlight_reconstruction(effective_cfg.process) if effective_cfg is not None else 0,
            bake_camera_wb=(highlight_reconstruction_bakes_wb(effective_cfg.process) if effective_cfg is not None else False),
            full_resolution=False,
            file_hash=file_hash,
            use_splash=False,
            for_cache_warm=True,
            integrated_gpu=integrated_gpu,
            protected_file_hashes=protected_file_hashes,
            rgbscan=rgbscan,
            half_slice=half_slice,
            demosaic=(effective_cfg.process.demosaic_preview if effective_cfg is not None else self.state.config.process.demosaic_preview),
            lens_corrections=metadata_lens_corrections(lens_source),
            lens_flatfield=lens_source.flatfield,
            ice=ice_settings(lens_source),
            base_settings=base_settings,
        )

    def _is_neighbor_task_warm(self, task: PreviewLoadTask) -> bool:
        return peek_preview_task(self.preview_service, task) is not None

    def _prefetch_retries(self) -> list[PreviewLoadTask]:
        """The tasks of the finished wave that are still cold. Empty when the wave warmed nothing,
        because another try has no more memory than that one had."""
        progressed = False
        retry: list[PreviewLoadTask] = []
        for task, was_warm in self._prefetch_wave_tasks:
            if task.generation != self._prefetch_gen:
                continue
            if not AppController._is_neighbor_task_warm(self, task):
                retry.append(task)
            elif not was_warm:
                progressed = True
        self._prefetch_wave_tasks.clear()
        return retry if progressed else []

    def _start_next_neighbor_prefetch(self) -> None:
        """Fill the free prefetch slots. A full-resolution or trichrome decode runs alone, and one
        file never decodes twice at a time."""
        from negpy.features.rgbscan.models import is_rgb_triplet

        if self._foreground_work_active():
            return
        queue, in_flight = self._neighbor_prefetch_queue, self._prefetch_in_flight
        if not queue and not in_flight:
            queue.extend(AppController._prefetch_retries(self))
            if not queue:
                AppController._resume_background_thumbnails(self)
                return
        while queue and len(in_flight) < PREFETCH_WORKERS and not any(heavy for _gen, _path, heavy in in_flight):
            busy = {path for _gen, path, _heavy in in_flight}
            index = next((i for i, task in enumerate(queue) if task.file_path not in busy), None)
            if index is None:
                return
            heavy = bool(queue[index].full_resolution or is_rgb_triplet(queue[index].rgbscan))
            if heavy and in_flight:
                return
            task = queue.pop(index)
            in_flight.append((task.generation, task.file_path, heavy))
            if task.generation == self._prefetch_gen:
                self._prefetch_wave_tasks.append((task, AppController._is_neighbor_task_warm(self, task)))
            self.prefetch_load_requested.emit(task)

    def _on_neighbor_prefetch_finished(self, generation: int, file_path: str) -> None:
        done = next((entry for entry in self._prefetch_in_flight if entry[:2] == (generation, file_path)), None)
        if done is not None:
            self._prefetch_in_flight.remove(done)
        # No early return for a stale generation: a mid-decode click rebuilt the queue,
        # and only this finish frees the slot that queue waits for.
        if self._foreground_work_active():
            return
        self._start_next_neighbor_prefetch()

    def _apply_detected_mode(self, detected_mode: str) -> None:
        """
        Silently apply the process mode detected for a new white-light capture of unknown
        film. Never overrides a saved or user-edited mode (only that import asks for it).
        """
        if not detected_mode or detected_mode == self.state.config.process.process_mode:
            return
        path = self.state.current_file_path or ""
        self.state.config = with_scanner_positive_default(with_process_mode(self.state.config, detected_mode), path)
        self.state.is_dirty = True
        if positive_decode(self.state.config.process) and path:
            # The buffer was decoded for the transfer; a finished image's Positive decodes by its encoding.
            QTimer.singleShot(0, lambda: self._reload_if_open(path))

    def _reload_if_open(self, path: str) -> None:
        """A deferred reload that a frame change since has made stale does nothing."""
        if self.state.current_file_path == path:
            self.load_file(path, preserve_zoom=True)

    def _store_film(self, film: Optional[FilmReading]) -> None:
        """Store the measured film facts. The first sure reading of a new roll also sets its Film Mode."""
        if film is None:
            return
        process = self.state.config.process
        if process.source_color is None:
            self.state.config = replace(self.state.config, process=replace(process, source_color=film.source_color))
            self.state.is_dirty = True
        if film.sure and self._film_unread():
            self._read_roll_film(film.mode)

    def _film_unread(self) -> bool:
        """Whether a sure reading of the open frame may set a Film Mode. A roll takes only its first one, whether or
        not it agrees, so an Undo sticks and a roll of mixed films does not switch back and forth. A search result
        or a single file does not show the whole roll, so its frames are read once that is open."""
        state, roll_id, idx = self.state, self._open_frame_roll(), self.state.selected_file_idx
        asset = state.uploaded_files[idx] if state.current_file_hash and 0 <= idx < len(state.uploaded_files) else {}
        if not asset or asset.get("process_mode") or roll_id != state.active_roll_id or self._is_edited(asset):
            return False
        if roll_id is None:
            return state.loose_film.get(asset["hash"], "") is not None
        return rolls.film_read(self.session.repo, roll_id) is None

    def _is_edited(self, asset: dict) -> bool:
        """Whether *asset* has an edit by hand here, or one kept beside its file."""
        state, file_hash = self.state, asset["hash"]
        # The first step of the open frame is stored only when it is left.
        steps = state.max_history_index if file_hash == state.current_file_hash else self.session.repo.get_max_history_index(file_hash)
        return steps > 0 or os.path.exists(sidecar_path_for(asset["path"], half=int(asset.get("half") or 0)))

    def _loose_hashes(self) -> List[str]:
        repo, active = self.session.repo, self.state.active_roll_id
        return [f["hash"] for f in self.state.uploaded_files if rolls.frame_roll(repo, active, f) is None]

    def _end_film_reading(self) -> None:
        """The Film Mode is chosen: no later reading sets it on the open frame's roll, or on the frames in no roll beside it."""
        roll_id = self._open_frame_roll()
        if roll_id is not None:
            rolls.mark_film_read(self.session.repo, roll_id)
        else:
            self.state.loose_film |= dict.fromkeys(self._loose_hashes())

    def _read_roll_film(self, mode: ProcessMode) -> None:
        """Film Mode *mode* for the open frame's roll, unless somebody already chose one there or edited a frame."""
        roll_id, right = self._open_frame_roll(), mode == self.state.config.process.process_mode
        chosen = self._film_chosen(roll_id)
        if roll_id is not None:
            rolls.mark_film_read(self.session.repo, roll_id, mode if right and not chosen else "")
        if not right and not chosen:
            self._set_read_film(mode, roll_id)

    def _film_chosen(self, roll_id: Optional[str]) -> bool:
        """Whether the open frame, or its roll, has its Film Mode from more than the last roll."""
        repo, state = self.session.repo, self.state
        if scan_film(repo, state.current_file_path or "")[0] is not None:
            return True
        if roll_id is None:
            return False
        locked = rolls.frame_override_cards(repo, roll_id, rolls.unforked_hash(state.current_file_hash))
        return "film" in locked or "process_mode" in rolls.roll_defaults(repo, roll_id) or any(map(self._is_edited, state.uploaded_files))

    def _diptych_blocks_canvas(self) -> bool:
        """The diptych view shows both halves of a whole-frame scan, each with its own edit,
        so a canvas point names neither. Edits there are refused."""
        if self.active_diptych() is None:
            return False
        self.set_status(tr("Canvas tools edit one half: turn on Half Frame Mode to edit it"), 4000, "warning")
        return True

    def handle_canvas_clicked(self, nx: float, ny: float) -> None:
        if self._diptych_blocks_canvas():
            return
        if self.state.active_tool == ToolMode.WB_PICK:
            self._handle_wb_pick(nx, ny)
        elif self.state.active_tool == ToolMode.DUST_PICK:
            self._handle_dust_pick(nx, ny)
        elif self.state.active_tool == ToolMode.CLONE and self.state.clone_picking:
            self.set_clone_source(nx, ny)
        elif self.state.active_tool == ToolMode.CLONE:
            self.handle_clone_stroke_completed([(nx, ny)])
        elif self.state.active_tool == ToolMode.SCRATCH_LINE:
            self._handle_scratch_line_pick(nx, ny)
        elif self.state.active_tool == ToolMode.ZONE_PLACE:
            self._handle_zone_pin(nx, ny)
        elif self.state.active_tool == ToolMode.FILM_BASE:
            self._handle_film_base_pick(nx, ny)
        elif self.state.active_tool == ToolMode.DMIN_PICK:
            self._handle_bounds_pick(nx, ny, "manual_dmin")
        elif self.state.active_tool == ToolMode.DMAX_PICK:
            self._handle_bounds_pick(nx, ny, "manual_dmax")

    def _refuse_flat_scan(self) -> None:
        self.set_status(tr("Flat Scan is on. This tool changes only the print."), 4000, "warning")

    def set_active_tool(self, mode: ToolMode) -> None:
        if mode != ToolMode.NONE and self._diptych_blocks_canvas():
            self.tool_sync_requested.emit()
            return
        if mode != ToolMode.NONE:
            self.keep_proof()
        if mode in PRINT_ONLY_TOOLS and self.state.flat_peek:
            self._refuse_flat_scan()
            self.tool_sync_requested.emit()
            return
        if mode == ToolMode.CROP_MANUAL and self.state.active_tool != mode and self.refuse_crop_edit():
            self.tool_sync_requested.emit()
            return
        # UNCROPPED_PREVIEW_TOOLS show the full uncropped frame, and the crop tool shows it before the turn, so
        # entering or leaving either must re-render to swap the preview.
        before_and_after = (self.state.active_tool, mode)
        preview_mode_changed = mode != self.state.active_tool and (
            ToolMode.CROP_MANUAL in before_and_after or len({tool in UNCROPPED_PREVIEW_TOOLS for tool in before_and_after}) == 2
        )
        leaving_crop = self.state.active_tool == ToolMode.CROP_MANUAL and mode != ToolMode.CROP_MANUAL
        leaving_zone_place = self.state.active_tool == ToolMode.ZONE_PLACE and mode != ToolMode.ZONE_PLACE
        if mode != ToolMode.KEYSTONE_LINES:
            self._keystone_lines = {}
        if mode != self.state.active_tool:
            self._tool_entry = (mode, self.state.current_file_hash, self.state.config) if mode in REVERTIBLE_TOOLS else None
        self.state.active_tool = mode
        self.state.clone_picking = mode == ToolMode.CLONE and self.state.clone_source is None
        self.tool_sync_requested.emit()
        if leaving_zone_place:
            self.clear_zone_pins()
        if leaving_crop and self._crop_bounds_dirty:
            # Recompute bounds once now the final crop is committed.
            before = self.state.config
            new_proc = replace(self.state.config.process, **invalidate_local_bounds(self.state.config.process))
            self.session.update_config(replace(self.state.config, process=new_proc), render=False, record_history=False)
            self._crop_bounds_dirty = False
            self._carry_peek(before)
        if leaving_crop:
            self.end_rotation_drag()  # the tool can close under the hand
        if preview_mode_changed:
            if leaving_crop:
                # Same spinner treatment as an initial file load: the bounds recompute and
                # this render take a moment on a large HQ frame. image_updated dismisses it
                # when the render lands, which is guaranteed by the request_render() below.
                self.loading_started.emit()
            self.request_render()

    def cancel_active_tool(self) -> None:
        if self.state.active_tool != ToolMode.NONE:
            self.set_active_tool(ToolMode.NONE)

    def revert_active_tool(self) -> None:
        """What Esc does: leave the tool. Crop and Draw Region first put back what they changed
        since they opened, as one undo step; every other way out keeps the changes."""
        entry = self._tool_entry
        if entry is not None and entry[0] == self.state.active_tool and entry[1] == self.state.current_file_hash:
            restored = _reverted_tool_config(entry[0], self.state.config, entry[2])
            if entry[0] == ToolMode.CROP_MANUAL:  # the photo can be tilted since
                before = match_orientation(entry[2].geometry, None, restored.geometry)[0]
                restored = replace(restored, geometry=self._keep_warped_crop(restored.geometry, before))
            if restored != self.state.config:
                if entry[0] == ToolMode.CROP_MANUAL and _crop_kind(restored) != _crop_kind(self.state.config):
                    self._crop_bounds_dirty = True  # a crop cleared meanwhile left the bounds of the whole frame
                self._render_debounce.stop()
                self.session.update_config(restored, persist=True)
                self.request_render()
        self.cancel_active_tool()

    def show_rotation_guide(self) -> None:
        """Request the canvas show the fine-rotation alignment grid."""
        self.rotation_guide_requested.emit()

    def set_crop_guide(self, guide: str) -> None:
        self.session.set_crop_guide(guide)
        self.crop_guide_changed.emit()

    def cycle_crop_guide_orientation(self) -> None:
        self.session.set_crop_guide_orientation((self.state.crop_guide_orientation + 1) % 8)
        self.crop_guide_changed.emit()

    def set_dust_overlay(self, mode: str) -> None:
        """Dust-detection overlay: "off", "marked" or "ir". Repaint only — the data is
        already in state.last_metrics / state.preview_ir, no re-render needed."""
        self.state.dust_overlay_mode = mode
        self.dust_overlay_changed.emit()

    def toggle_zones_overlay(self, force: Optional[bool] = None) -> None:
        """Adams-zone box overlay. Repaint only — the boxes are carved from the frame
        the canvas already holds, so no re-render is needed."""
        if self.state.flat_peek and force is not False:
            return
        self.state.zones_overlay = (not self.state.zones_overlay) if force is None else bool(force)
        self.zones_overlay_changed.emit(self.state.zones_overlay)

    def set_zones_style(self, style: str) -> None:
        """Zone Overlay look, a ZONE_STYLES key. Repaint only."""
        self.state.zones_style = style
        self.session.repo.save_global_setting("zones_style", style)
        self.zones_style_changed.emit(style)

    def toggle_clipping_overlay(self, force: Optional[bool] = None) -> None:
        """Marks paper black and paper white on the frame. Repaint only."""
        if self.state.flat_peek and force is not False:
            return
        self.state.clipping_overlay = (not self.state.clipping_overlay) if force is None else bool(force)
        self.clipping_overlay_changed.emit(self.state.clipping_overlay)

    def toggle_zone_hover_highlight(self, force: Optional[bool] = None) -> None:
        on = (not self.state.zone_hover_highlight) if force is None else bool(force)
        self.state.zone_hover_highlight = on
        self.session.repo.save_global_setting("zone_hover_highlight", on)
        if not on:
            self.set_zone_highlight(None)
        self.zone_hover_highlight_changed.emit(on)

    def set_zone_highlight(self, zone: Optional[int]) -> None:
        """Shows one zone-strip cell's zone alone, if the strip's Zone Highlight is on; None
        clears. Repaint only."""
        if zone is not None and not self.state.zone_hover_highlight:
            return
        self.highlight_zone(zone)

    def highlight_zone(self, zone: Optional[int]) -> None:
        """Shows one zone alone, whatever the strip's setting; None clears. Repaint only."""
        if zone != self.state.zone_highlight:
            self.state.zone_highlight = zone
            self.zone_highlight_changed.emit()

    def toggle_grain_focuser(self, force: Optional[bool] = None) -> None:
        """Grain focuser loupe. It magnifies the export render, so turning it on starts one."""
        self.state.grain_focuser = (not self.state.grain_focuser) if force is None else bool(force)
        self.grain_focuser_changed.emit(self.state.grain_focuser)
        self._schedule_export_view()

    def toggle_cursor_probe(self, force: Optional[bool] = None) -> None:
        """Densitometer chip beside the pointer. Repaint only."""
        on = (not self.state.cursor_probe) if force is None else bool(force)
        self.state.cursor_probe = on
        self.session.repo.save_global_setting("cursor_probe", on)
        self.cursor_probe_changed.emit(on)

    def set_canvas_info_level(self, level: int) -> None:
        """Canvas corner pills: off, basic or full."""
        self.state.canvas_info_level = level % 3
        self.session.repo.save_global_setting("canvas_info_level", self.state.canvas_info_level)
        self.canvas_info_changed.emit(self.state.canvas_info_level)

    def cycle_canvas_info(self) -> None:
        from negpy.desktop.view.canvas.hud import INFO_LEVEL_LABELS

        self.set_canvas_info_level(self.state.canvas_info_level + 1)
        self.set_status(tr("Frame Info: {value}", value=INFO_LEVEL_LABELS[self.state.canvas_info_level]), 1500)

    def toggle_printing_notes(self, force: Optional[bool] = None) -> None:
        """Printing-notes overlay (dodge/burn map + print recipe). Repaint only — every
        number it shows is already in the config, so no re-render is needed."""
        self.state.printing_notes = (not self.state.printing_notes) if force is None else bool(force)
        self.printing_notes_changed.emit(self.state.printing_notes)

    def _set_alt_process(self, target: AltProcess, force: Optional[bool] = None) -> None:
        """B&W only — the stage is a no-op in any other mode. The processes are
        mutually exclusive, so selecting one clears the others."""
        cfg = self.state.config
        on = (cfg.altproc.alt_process != target) if force is None else bool(force)
        mode = target if on else AltProcess.NONE
        self.session.update_config(replace(cfg, altproc=replace(cfg.altproc, alt_process=mode)), persist=True)
        self.request_render()

    def toggle_lith(self, force: Optional[bool] = None) -> None:
        self._set_alt_process(AltProcess.LITH, force)

    def toggle_cyanotype(self, force: Optional[bool] = None) -> None:
        self._set_alt_process(AltProcess.CYANOTYPE, force)

    def toggle_sabattier(self, force: Optional[bool] = None) -> None:
        self._set_alt_process(AltProcess.SABATTIER, force)

    def request_printing_notes_export(self) -> None:
        """Save the marked-up work print as its own file. The annotated pixels live in the
        canvas, so the view answers the signal (the print itself is never touched)."""
        if not self.state.current_file_path:
            return
        self.printing_notes_requested.emit()

    def printing_notes_target_path(self, taken: Optional[str] = None) -> Optional[str]:
        """Next free `<stem>_notes.jpg` in the export folder. `taken`: a sheet that is not written yet."""
        export_path = self._ensure_valid_export_path()
        if export_path is None or not self.state.current_file_path:
            return None
        export_conf = replace(self.state.config.export, export_path=export_path)
        export_path = resolve_output_dir(
            self.state.current_file_path,
            preset_from_export_config(export_conf),
        )
        stem = os.path.splitext(os.path.basename(self.state.current_file_path))[0]
        os.makedirs(export_path, exist_ok=True)
        path = os.path.join(export_path, f"{stem}_notes.jpg")
        counter = 2
        while os.path.exists(path) or path == taken:
            path = os.path.join(export_path, f"{stem}_notes_{counter}.jpg")
            counter += 1
        return path

    def zone_placement_available(self) -> bool:
        """Placement inverts the print curve, so it needs a loaded frame on the print path."""
        return self.state.preview_raw is not None and not self._on_transfer_path()

    def arm_zone_target(self, zone: float) -> None:
        """Zone picked on the strip: the next canvas click prints that spot there.
        Picking the armed zone again disarms."""
        if not self.zone_placement_available():
            return
        if self.state.zone_arm_target == float(zone):
            self._disarm_zone_target()
            return
        # Same reason compare, the peek and the strip are exclusive: they all want the canvas.
        restore = self.state.flat_peek or self.state.proof is not None
        self.exit_compare()
        if self.state.flat_peek:
            self.state.flat_peek = False
            self.flat_peek_changed.emit(False)
        self._close_proof()
        if restore:
            self.request_render()
        self.state.zone_arm_target = float(zone)
        self.set_active_tool(ToolMode.ZONE_PLACE)
        self.zone_arm_changed.emit(self.state.zone_arm_target)

    def disarm_zone_target(self) -> None:
        """Drop a zone picked on the strip, as when the strip leaves the view."""
        self._disarm_zone_target()

    def _disarm_zone_target(self) -> None:
        """Drop the armed zone, and the tool with it when no pins remain."""
        armed = self.state.zone_arm_target is not None
        self.state.zone_arm_target = None
        if armed:
            self.zone_arm_changed.emit(None)
        if not self.state.zone_pins and self.state.active_tool == ToolMode.ZONE_PLACE:
            self.set_active_tool(ToolMode.NONE)

    def _handle_film_base_pick(self, nx: float, ny: float) -> None:
        """Set the roll's clear film base from the patch under the click, as a densitometer is
        zeroed on the rebate. The patch is read back through the frame's window and its crosstalk
        unmix, so the roll keeps a raw base that every render unmixes like the rebate reader's.
        One click: the tool disarms, and leaving it re-renders the roll's frame above the base."""
        from negpy.features.exposure.normalization import log_from_val
        from negpy.features.process.fade import render_white_space, fade_density

        bounds = self.state.last_metrics.get("final_bounds") or self.state.last_metrics.get("log_bounds")
        patch = self._sample_normalized_patch(nx, ny, radius=4)
        if bounds is None or patch is None:
            self.set_status(tr("Film Base: click the clear rebate once the frame has rendered"), 3000, "warning")
            return
        logs = np.asarray([log_from_val(tuple(px), bounds) for px in patch], dtype=np.float64)
        if float(logs.mean(axis=1).std()) > _FILM_BASE_FLAT_DECADES:
            # Edge print, a perforation's edge or bare light inside the patch: not the base.
            self.set_status(tr("Film Base: that spot is not flat film; click the clear rebate"), 4000, "warning")
            return
        base = logs.mean(axis=0)
        unmix = fade_density(
            self.state.config.process,
            self.state.config.process.process_mode,
            render_white_space(self.state.config.process, self.state.config.process.process_mode, *self._effective_cam_xyz()),
        ).matrix
        if unmix is not None:
            unmix = np.asarray(unmix, dtype=np.float64)
            if unmix.shape[1] == 4:
                base = base - unmix[:, 3]
            try:
                base = np.linalg.solve(unmix[:, :3], base)
            except np.linalg.LinAlgError:
                pass  # a singular matrix never reaches a render; the unmixed value is the best there is
        picked = tuple(float(v) for v in base)
        roll_id = self.state.active_roll_id
        if roll_id is None:
            # With no roll open the base is this frame's own, like its Analysis Region.
            self._set_frame_film_base(picked)
            self.set_status(tr("Film base set for this frame"), 3000)
        elif rolls.set_roll_film_base(self.session.repo, roll_id, picked):
            self.set_status(tr("Film base set for the roll"), 3000)
        else:
            self.set_status(tr("Film Base: this frame's roll is not in the library"), 4000, "warning")
        self.set_active_tool(ToolMode.NONE)  # leaving the uncropped tool view re-renders

    def _handle_bounds_pick(self, nx: float, ny: float, field: str) -> None:
        """Set one picked end (manual_dmin, the thin end, or manual_dmax, the dense end) from the
        patch median, read back through the window that rendered it, so it lands in the bounds'
        own unmixed log space. One click: the tool disarms."""
        from negpy.features.exposure.normalization import log_from_val

        bounds = self.state.last_metrics.get("final_bounds")
        patch = self._sample_normalized_patch(nx, ny, radius=4)
        if bounds is None or patch is None:
            self.set_status(tr("Pick by Hand: click once the frame has rendered"), 3000, "warning")
            return
        logs = np.asarray([log_from_val(tuple(px), bounds) for px in patch], dtype=np.float64)
        picked = tuple(float(v) for v in np.median(logs, axis=0))
        self._set_bounds_picks(**{field: picked, f"{field}_at": (float(nx), float(ny))})
        self.set_status(tr("Dmin set for this frame") if field == "manual_dmin" else tr("Dmax set for this frame"), 3000)
        self.set_active_tool(ToolMode.NONE)

    def _set_bounds_picks(self, **picks: Optional[tuple]) -> None:
        # The persisted base holds the picks once rendered, so it is measured again even under Lock Bounds.
        conf = self.state.config
        proc = replace(conf.process, **picks, local_floors=(0.0, 0.0, 0.0), local_ceils=(0.0, 0.0, 0.0))
        self.apply_config(replace(conf, process=proc), persist=True)

    def has_bounds_picks(self) -> bool:
        proc = self.state.config.process
        return proc.manual_dmin is not None or proc.manual_dmax is not None

    def clear_bounds_pick(self, field: str) -> None:
        if getattr(self.state.config.process, field) is None:
            return
        self._set_bounds_picks(**{field: None, f"{field}_at": None})
        self.tool_sync_requested.emit()

    def film_base_for(self, asset: dict, process: Any) -> Optional[tuple]:
        """The clear film base a frame's readouts measure from. In an open roll, the roll's
        picked base wins over the frame's own; with no roll open, the frame's own wins over
        its library roll's."""
        roll_base = rolls.roll_film_base(self.session.repo, rolls.frame_roll(self.session.repo, self.state.active_roll_id, asset))
        if self.state.active_roll_id:
            return roll_base or process.film_base
        return process.film_base or roll_base

    def film_base(self) -> Optional[tuple]:
        """The active frame's film base, or None."""
        idx = self.state.selected_file_idx
        files = self.state.uploaded_files
        asset = files[idx] if 0 <= idx < len(files) else {}
        return self.film_base_for(asset, self.state.config.process)

    def _set_frame_film_base(self, base: Optional[tuple]) -> None:
        conf = self.state.config
        self.apply_config(replace(conf, process=replace(conf.process, film_base=base)), persist=True)

    def clearable_film_base(self) -> bool:
        """Whether Clear has a base to forget: the open roll's or the frame's own. With no roll
        open only the frame's own, as a pick there only ever sets the frame's own."""
        if self.state.config.process.film_base is not None:
            return True
        roll_id = self.state.active_roll_id
        return bool(roll_id) and rolls.roll_film_base(self.session.repo, roll_id) is not None

    def clear_film_base(self) -> None:
        """Forget the film base the active frame uses: the open roll's if it has one, else the
        frame's own."""
        roll_id = self.state.active_roll_id
        if roll_id and rolls.roll_film_base(self.session.repo, roll_id) is not None:
            rolls.set_roll_film_base(self.session.repo, roll_id, None)
        elif self.state.config.process.film_base is not None:
            self._set_frame_film_base(None)
        else:
            return
        self.tool_sync_requested.emit()
        self.request_render()

    def _handle_zone_pin(self, nx: float, ny: float) -> None:
        """Armed: the pin takes the zone picked on the strip. Unarmed: it takes the zone
        it already reads, so a bare click meters without moving the print."""
        from negpy.domain.types import LUMA_B, LUMA_G, LUMA_R
        from negpy.features.exposure.placement import MAX_PINS, ZonePin

        val = self._sample_normalized_log(nx, ny, radius=2)
        if val is None:
            return
        armed = self.state.zone_arm_target
        val_luma = LUMA_R * val[0] + LUMA_G * val[1] + LUMA_B * val[2]
        target = armed if armed is not None else round(self._pin_zone(val_luma) * 3.0) / 3.0
        pin = ZonePin(
            nx=nx,
            ny=ny,
            val_rgb=val,
            val_luma=val_luma,
            target_zone=target,
            retargeted=armed is not None,
        )
        pins = self.state.zone_pins
        if len(pins) < MAX_PINS:
            pins.append(pin)
        else:
            nearest = min(range(len(pins)), key=lambda i: (pins[i].nx - nx) ** 2 + (pins[i].ny - ny) ** 2)
            pins[nearest] = pin
        if armed is not None:
            self.state.zone_arm_target = None
            self.zone_arm_changed.emit(None)
        self._refresh_pin_labels()
        self.zone_pins_changed.emit()
        if armed is not None:
            self._preview_zone_solution()

    def move_zone_pin(self, index: int, nx: float, ny: float, final: bool = False) -> None:
        """Drag a pin: re-samples the tone under it. An untargeted pin re-snaps to the
        new reading, a retargeted one keeps its zone, and the solve waits for `final`."""
        from negpy.domain.types import LUMA_B, LUMA_G, LUMA_R

        pins = self.state.zone_pins
        if not 0 <= index < len(pins):
            return
        self._pin_dragging = not final
        val = self._sample_normalized_log(nx, ny, radius=2)
        if val is not None:
            pin = pins[index]
            val_luma = LUMA_R * val[0] + LUMA_G * val[1] + LUMA_B * val[2]
            target = pin.target_zone if pin.retargeted else round(self._pin_zone(val_luma) * 3.0) / 3.0
            pins[index] = replace(pin, nx=nx, ny=ny, val_rgb=val, val_luma=val_luma, target_zone=target)
            self._refresh_pin_labels()
        self.zone_pins_changed.emit()
        if final and self._zone_preview_shown:
            self._preview_zone_solution()

    def _pin_zone(self, val_luma: float) -> float:
        from negpy.features.exposure.placement import predicted_zone

        return predicted_zone(
            self.state.config.exposure,
            self.state.config.process.process_mode,
            self.state.last_metrics,
            val_luma,
        )

    def _on_transfer_path(self) -> bool:
        """Placement inverts the print curve, which the transfer path never renders with."""
        return render_path(self.state.config.process) is not RenderPath.PRINT

    def _solve_zone_placement(self) -> Optional[Any]:
        from negpy.features.exposure.placement import solve_placement

        if not self.state.zone_pins or self._on_transfer_path():
            return None
        return solve_placement(
            self.state.config.exposure,
            self.state.config.process.process_mode,
            self.state.last_metrics,
            self.state.zone_pins,
        )

    def _refresh_pin_labels(self) -> None:
        """Re-read each pin's zone through the current curve. Called before every
        zone_pins_changed emit: the overlay and the sidebar repaint in connection
        order, so the label cannot be left to whichever runs first."""
        from negpy.features.exposure.densitometer import zone_roman

        pins = self.state.zone_pins
        for i, pin in enumerate(pins):
            label = zone_roman(self._pin_zone(pin.val_luma))
            if pin.label != label:
                pins[i] = replace(pin, label=label)

    def zone_pin_readouts(self) -> List[Tuple[int, str, float, Optional[str], bool]]:
        """Sidebar rows: (index, measured roman, target zone, achieved roman when the
        target is out of the paper's scale, solvable). Refreshes each pin's canvas label."""
        from negpy.features.exposure.densitometer import zone_roman

        pins = self.state.zone_pins
        if not pins:
            self._pin_solution = None
            return []
        self._refresh_pin_labels()
        # The two-pin nested bisection is too slow per mouse-move, so the last solve stands
        # in mid-drag and the drag's end recomputes it.
        if not self._pin_dragging:
            self._pin_solution = self._solve_zone_placement()
        sol = self._pin_solution
        rows = []
        for i, pin in enumerate(pins):
            achieved = zone_roman(sol.achieved[i]) if sol is not None and sol.clamped and i < len(sol.achieved) else None
            rows.append((i, pin.label, pin.target_zone, achieved, sol is not None))
        return rows

    def zone_solve_caption(self) -> str:
        """What the current pins are solving, named as the sliders name it. Reads the
        solution `zone_pin_readouts` cached — call it after, not before."""
        sol = self._pin_solution
        if sol is None or not self.state.zone_pins:
            return ""
        controls = [tr("Print Density")]
        if "grade" in sol.fields:
            controls.append(tr("ISO-R Grade"))
        if sol.knee:
            controls.append(_KNEE_LABELS[sol.knee])
        return tr("Solving {controls}", controls=" + ".join(controls))

    def set_zone_pin_target(self, index: int, zone: float) -> None:
        """Retarget one pin and preview the solved exposure without committing it."""
        pins = self.state.zone_pins
        if not 0 <= index < len(pins):
            return
        pins[index] = replace(pins[index], target_zone=min(max(float(zone), 0.0), 10.0), retargeted=True)
        self.zone_pins_changed.emit()
        self._preview_zone_solution()

    def _preview_zone_solution(self) -> None:
        sol = self._solve_zone_placement()
        if sol is None:
            return
        self._pin_solution = sol
        self._zone_preview_shown = True
        self.request_render(
            readback_metrics=False,
            config_override=replace(self.state.config, exposure=replace(self.state.config.exposure, **sol.fields)),
        )

    def apply_zone_placement(self) -> None:
        """Commit the solved Print Density (and Grade, and the knee control a third pin
        was solved on) and put the tool down. The autos it replaces go off: one left on
        would re-move the placed tones."""
        sol = self._solve_zone_placement()
        if sol is None:
            return
        self._zone_preview_shown = False
        self.session.update_config(
            replace(self.state.config, exposure=replace(self.state.config.exposure, **sol.fields)),
            persist=True,
        )
        self.set_active_tool(ToolMode.NONE)  # drops the pins; no preview left to restore
        self.request_render()

    def remove_zone_pin(self, index: int) -> None:
        """Drop one pin; what remains re-solves. Dropping the last one puts the committed
        print back and the tool down."""
        pins = self.state.zone_pins
        if not 0 <= index < len(pins):
            return
        pins.pop(index)
        self._pin_solution = None
        self._refresh_pin_labels()
        self.zone_pins_changed.emit()
        if not pins:
            self.set_active_tool(ToolMode.NONE)
        elif self._zone_preview_shown:
            self._preview_zone_solution()

    def clear_zone_pins(self) -> None:
        """Drop the pins; restores the committed edit if a preview was on the canvas."""
        restore = self._zone_preview_shown
        self._drop_zone_pins()
        if restore:
            self.request_render()

    def _drop_zone_pins(self) -> None:
        if self.state.zone_arm_target is not None:
            self.state.zone_arm_target = None
            self.zone_arm_changed.emit(None)
        if not self.state.zone_pins and not self._zone_preview_shown:
            return
        self.state.zone_pins.clear()
        self._zone_preview_shown = False
        self._pin_dragging = False
        self._pin_solution = None
        self.zone_pins_changed.emit()

    def toggle_test_strip(self, force: Optional[bool] = None) -> None:
        self.toggle_proof(ProofKind.TONE, force)

    def toggle_ring_around(self, force: Optional[bool] = None) -> None:
        self.toggle_proof(ProofKind.COLOR, force)

    def toggle_paper_strip(self, force: Optional[bool] = None) -> None:
        self.toggle_proof(ProofKind.PAPER, force)

    def toggle_pick_better(self, force: Optional[bool] = None) -> None:
        self.toggle_proof(ProofKind.PICK, force)

    def _paper_groups(self) -> list[tuple[str, list[tuple[str, str]]]]:
        """The print stocks in the Print stock list's groups and order, as (heading, [(key, name)])."""
        profiles = profiles_for_mode(self.state.config.process.process_mode)
        return [
            (tr(MEDIUM_NAMES[medium]), [(key, tr(profile.short)) for key, profile in members])
            for medium, members in itertools.groupby(profiles, key=lambda entry: entry[1].medium)
        ]

    def toggle_proof(self, kind: ProofKind, force: Optional[bool] = None) -> None:
        """Open the proof view on one kind of alternatives, or close it and keep its center."""
        showing = self.state.proof is not None and self.state.proof.kind == kind
        if showing if force is None else not force:
            self.keep_proof()
            return
        if self.state.flat_peek:
            self._refuse_flat_scan()
            self.proof_changed.emit()
            return
        if self.state.preview_raw is None:
            return
        # A slide or a Positive frame is rendered from the capture, so every paper would match.
        if kind is ProofKind.PAPER and render_path(self.state.config.process) is not RenderPath.PRINT:
            return
        # The proof replaces the frame, so a tool or the split has nothing left to work on.
        if self.state.active_tool != ToolMode.NONE:
            self.set_active_tool(ToolMode.NONE)
        self.exit_compare()
        self._close_proof()
        self.session._commit_preview()  # Esc returns to the edit as it is now

        proof = ProofSession(kind, step=self._proof_steps.get(kind, MEDIUM))
        if kind is ProofKind.COLOR:
            proof.region = self.state.filtration_region
        elif kind is ProofKind.PICK:
            proof.progress = start_pick_better(self.state.config)
        self.state.proof = proof
        self._print_proof()

    def _proof_cells(self, proof: ProofSession) -> list[ProofCell]:
        exposure = self.state.config.exposure
        if proof.kind is ProofKind.COLOR:
            return ring_cells(exposure, proof.step, proof.region)
        if proof.kind is ProofKind.PAPER:
            return paper_cells(exposure, self._paper_groups())
        if proof.progress is not None:
            left, right = current_pair(self.state.config, proof.progress, scale=PICK_SCALES[proof.step])
            return pick_cells(exposure, left.exposure, right.exposure)
        return tone_cells(exposure, proof.step)

    def _print_proof(self) -> None:
        """Lay out the round around the center and print the cells that have no picture yet."""
        proof = self.state.proof
        if proof is None:
            return
        shown = {cell.exposure for cell in proof.cells}
        proof.cells = self._proof_cells(proof)
        # The round before stays, so Undo and a step back need no new print.
        shown.update(cell.exposure for cell in proof.cells)
        proof.frames = {exposure: frame for exposure, frame in proof.frames.items() if exposure in shown}
        display = self.display_transform_params()
        if display != proof.display:
            proof.display, proof.frames = display, {}
        proof.sharp.intersection_update(proof.frames)
        if proof.progress is not None:
            param = PICK_PARAMS[effective_order(proof.progress)[proof.progress.param_index]]
            proof.title = tr("Round {round} · {name}", round=proof.progress.round_number, name=tr(param.name))
        self._start_proof_round()
        missing = tuple(cell.exposure for cell in proof.cells if cell.exposure not in proof.frames)
        if missing:
            cam_xyz, camera_wb = self._effective_cam_xyz()
            raw = self.state.preview_raw
            self._pool_overwrites += 1
            self._shared_texture_taken()
            self.proof_requested.emit(
                ProofTask(
                    buffer=raw,
                    config=self.state.config,
                    source_hash=self.state.current_file_hash or "preview",
                    # Never full size: a cell shows a fraction of the canvas, and every round prints several.
                    preview_size=float(APP_CONFIG.preview_render_size),
                    exposures=missing,
                    request=self._proof_request,
                    gpu_enabled=self.state.gpu_enabled,
                    ir_buffer=None if self.state.ice_status else self.state.preview_ir,
                    detect_buffer=self.state.preview_detect,
                    cam_xyz=cam_xyz,
                    camera_wb=camera_wb,
                    gain_slices=self._preview_gain_slices(self.active_diptych()),
                    source_orientation=self.state.preview_orientation,
                    full_size=raw is not None and holds_grain(raw.shape, self.state.original_res),
                    display=display,
                )
            )
        else:
            self._sharpen_proof()
        self.proof_changed.emit()

    def _start_proof_round(self) -> None:
        """The prints still on their way are for no one."""
        self._proof_request += 1
        self.render_worker.proof_request = self._proof_request
        self.sharp_viewer.drop_versions()

    def _sharpen_proof(self) -> None:
        """Once every version has a picture, print those of a cropped photo again, from the whole scan: the small
        preview has few pixels left for them."""
        proof, long_edge = self.state.proof, APP_CONFIG.preview_render_size
        if proof is None or self.sharp_viewer.whole_shape() is None or any(cell.exposure not in proof.frames for cell in proof.cells):
            return
        soft = tuple(cell.exposure for cell in proof.cells if cell.exposure not in proof.sharp)
        if not soft or proof.display is None:
            return
        picture = proof.frames[soft[0]][0]
        if max(picture.width(), picture.height()) < long_edge:
            self.sharp_viewer.print_versions(soft, long_edge, proof.display, self._proof_request)

    def on_sharp_proof(self, request: int, exposure: Any, frame: Any) -> None:
        proof = self.state.proof
        if proof is not None and request == self._proof_request:
            proof.frames[exposure] = frame
            proof.sharp.add(exposure)
            self.proof_changed.emit()

    def on_proof_frame(self, request: int, exposure: Any, frame: Any) -> None:
        proof = self.state.proof
        if proof is None or request != self._proof_request:
            return
        proof.frames[exposure] = frame
        self._sharpen_proof()
        self.proof_changed.emit()

    def on_proof_failed(self, request: int) -> None:
        if request == self._proof_request:
            self.keep_proof()

    def _set_proof_center(self, exposure: ExposureConfig) -> None:
        """The edit follows the center as an unsaved preview, so the cards show what the picks did."""
        self.session.update_config(replace(self.state.config, exposure=exposure), persist=False, render=False)
        self._print_proof()
        self.config_updated.emit()

    def pick_proof_cell(self, index: int) -> None:
        """Take a version as the new center. In Pick Better the center itself skips the round."""
        proof = self.state.proof
        if proof is None or proof.frame(index) is None:
            return
        if index == 0 and proof.progress is None:
            return
        before = self.state.config
        proof.picks.append((before.exposure, proof.progress))
        if proof.progress is not None:
            if index == 0:
                _, proof.progress = reject_and_advance(before, proof.progress)
                self._print_proof()
                return
            progress = proof.progress
            side = 0 if proof.cells[index].slot[0] < 0 else 1
            after, proof.progress = apply_pick(before, progress, side, scale=PICK_SCALES[proof.step])
            self.set_status(move_summary(before, after, progress), 3000)
        self._set_proof_center(proof.cells[index].exposure)

    def skip_proof_round(self) -> None:
        """Pick Better: go on to the next control with the edit as it is."""
        proof = self.state.proof
        if proof is not None and proof.progress is not None:
            self.pick_proof_cell(0)

    def undo_proof_pick(self) -> None:
        proof = self.state.proof
        if proof is None or not proof.picks:
            return
        exposure, proof.progress = proof.picks.pop()
        self._set_proof_center(exposure)

    def undo(self) -> None:
        """The last pick while the proof view has one, else the last edit."""
        if self.state.proof is not None and self.state.proof.picks:
            self.undo_proof_pick()
        else:
            self.session.undo()

    def set_proof_step(self, step: int) -> None:
        proof = self.state.proof
        if proof is not None and step != proof.step:
            proof.step = self._proof_steps[proof.kind] = step
            self._print_proof()

    def set_proof_region(self, region: int) -> None:
        proof = self.state.proof
        if proof is not None and region != proof.region:
            proof.region = region
            self._print_proof()

    def pick_better_route(self) -> tuple[tuple[int, ...], bool]:
        """The round order and the randomize choice, to seed the Custom Routing window."""
        progress = self.state.proof.progress if self.state.proof is not None else None
        if progress is None:
            return tuple(range(len(PICK_PARAMS))), False
        return progress.param_order, progress.randomize

    def pick_better_set_route(self, param_order: tuple[int, ...], randomize: bool) -> None:
        """Apply the Custom Routing window's route. Randomize shuffles a copy, so the route itself stays."""
        proof = self.state.proof
        if proof is None or proof.progress is None:
            return
        order = shuffle_order() if randomize else proof.progress.randomize_order
        proof.progress = replace(proof.progress, param_order=tuple(param_order), randomize=randomize, randomize_order=order)
        self._print_proof()

    def _close_proof(self, keep: bool = True) -> None:
        """Drop the view and the round in flight. The picks become one history step, or go."""
        if self.state.proof is None:
            return
        self.state.proof = None
        self._start_proof_round()
        if keep:
            self.session._commit_preview()
        else:
            self.session.discard_preview()
        self.proof_changed.emit()

    def _save_active_edit(self) -> None:
        """Write the open frame's edit, the picks of an open proof included, so a batch reading the DB sees it."""
        self.keep_proof()
        self.session.save_active_edit()

    def keep_proof(self) -> None:
        self._end_proof(keep=True)

    def cancel_proof(self) -> None:
        """Close the view and put back the edit it opened on."""
        self._end_proof(keep=False)

    def _end_proof(self, keep: bool) -> None:
        if self.state.proof is None:
            return
        self._close_proof(keep)
        self.config_updated.emit()
        self.request_render()

    def handle_crop_rect_changed(self, nx1: float, ny1: float, nx2: float, ny2: float, persist: bool) -> None:
        """Live-updates (persist=False) or commits (persist=True) the manual crop rect
        while the crop tool is open. The tool stays active afterwards — darktable-style
        continuous adjustment, not a one-shot drag-then-close."""
        if self.state.active_tool != ToolMode.CROP_MANUAL or self.crop_edits_blocked():
            return
        # A drag takes ownership of the rect, auto or not, so nothing re-detects over it.
        new_geo = replace(
            self.state.config.geometry,
            crop_rect=(
                min(nx1, nx2),
                min(ny1, ny2),
                max(nx1, nx2),
                max(ny1, ny2),
            ),
            crop_from_auto=False,
        )
        # Defer the bounds recompute to crop-tool close. Clearing here re-normalizes on
        # every drag step.
        self._crop_bounds_dirty = True
        self._render_debounce.stop()
        self.session.update_config(replace(self.state.config, geometry=new_geo), persist=persist, render=persist)
        if persist:
            self.reset_all_peeks()
            self.request_render()

    def keep_crop_on_photo(self, geometry: GeometryConfig, before: Optional[GeometryConfig] = None) -> GeometryConfig:
        """`geometry`, a turn of `before` (the edit), with its crop kept on the photo. Auto Crop looks once: a turn
        takes the crop it found along. Each turn starts from the crop as it was drawn or found, so turning back
        grows it again."""
        photo, raw, before = self.state.current_file_hash, self.state.preview_raw, before or self.state.config.geometry
        if geometry.crop_rect is None or (geometry.crop_from_auto and not turns_found_crop(before, geometry)):
            return geometry
        if raw is None:
            self._turned_unseen.setdefault(photo, before)
            return geometry
        start = self._crop_before_turns(before)
        kept = turned_crop(start, geometry, raw.shape)
        self._crops_before_turns[photo] = (start, kept, raw.shape)
        return kept

    def _crop_before_turns(self, geometry: GeometryConfig) -> GeometryConfig:
        """The geometry that the crop of `geometry`, an edit of the open photo, was drawn or found under."""
        raw, known = self.state.preview_raw, self._crops_before_turns.get(self.state.current_file_hash)
        if known is None or raw is None or geometry.crop_rect is None:
            return geometry
        start, kept = (match_orientation(g, None, geometry)[0] for g in known[:2])
        if start.crop_from_auto != geometry.crop_from_auto:
            return geometry
        if not (_same_rect(kept.crop_rect, geometry.crop_rect) and math.isclose(kept.fine_rotation, geometry.fine_rotation)):
            # An undo or Esc can go back to another angle: the crop is still ours when that angle moves it so,
            # on this preview or on the one of the last turn (full-size and small previews differ by a pixel or two).
            turns = (turned_crop(start, geometry, shape).crop_rect for shape in (raw.shape, known[2]))
            if not any(_same_rect(turn, geometry.crop_rect) for turn in turns):
                return geometry
        return start

    def _keep_warped_crop(self, geometry: GeometryConfig, before: Optional[GeometryConfig] = None) -> GeometryConfig:
        """keep_crop_on_photo, but a drawn crop stays as it is when it is new or when no warp changed."""
        before = before or self.state.config.geometry
        if not geometry.crop_from_auto and (same_warps(before, geometry) or not _same_rect(before.crop_rect, geometry.crop_rect)):
            return geometry
        return self.keep_crop_on_photo(geometry, before)

    def _fit_unseen_turn(self) -> None:
        """The photo is here: limit the crop of a turn that was made while it loaded."""
        config, before = self.state.config, self._turned_unseen.pop(self.state.current_file_hash, None)
        if before is None:
            return
        before = match_orientation(before, None, config.geometry)[0]
        if _same_rect(config.geometry.crop_rect, before.crop_rect):
            fitted = self.keep_crop_on_photo(config.geometry, before)
            self.session.update_config(replace(config, geometry=fitted), render=False, record_history=False)

    def handle_crop_rotation_changed(self, angle: float, persist: bool) -> None:
        """Live-updates (persist=False) or commits (persist=True) fine rotation from the
        crop tool's edge rotation handles. Writes the same geometry.fine_rotation the
        sidebar slider drives, so handle drag and slider fine-tuning compose; the crop
        rect is display-space: the image rotates under it, and it only shrinks to stay
        on the photo."""
        if self.state.active_tool != ToolMode.CROP_MANUAL:
            return
        if persist:
            self.end_rotation_drag()
        else:
            self.move_rotation(angle)
        new_geo = self.keep_crop_on_photo(replace(self.state.config.geometry, fine_rotation=angle))
        # A turn keeps the exposure, as the Fine Rotation slider does: only a new crop marks the bounds dirty.
        self.session.update_config(replace(self.state.config, geometry=new_geo), persist=persist)
        (self.rotation_guide_dropped if persist else self.rotation_guide_requested).emit()
        if persist:
            self.reset_all_peeks()
            self.request_render()
        else:
            self._render_debounce.start()

    def handle_straighten_completed(self, delta_deg: float) -> None:
        """Applies the straighten tool's measured correction on top of the current
        fine rotation and closes the tool (one-shot, like a Lightroom straighten
        line). ``delta_deg`` is stored-convention (positive = CCW on screen) and
        display-space, so it composes additively under flips/90° turns."""
        if self.state.active_tool != ToolMode.STRAIGHTEN:
            return
        current = self.state.config.geometry.fine_rotation
        new_angle = float(np.clip(current + delta_deg, -FINE_ROTATION_LIMIT, FINE_ROTATION_LIMIT))
        new_geo = self.keep_crop_on_photo(replace(self.state.config.geometry, fine_rotation=new_angle))
        self.session.update_config(replace(self.state.config, geometry=new_geo), persist=True)
        self.rotation_guide_requested.emit()
        self.set_active_tool(ToolMode.NONE)
        self.reset_all_peeks()
        self.request_render()

    def auto_skew_frame(self) -> None:
        """Set Fine Rotation, and Tilt and Swing where measured, from the frame's own edges."""
        raw = self.state.preview_raw
        if raw is None:
            return
        config = self.state.config
        geo = config.geometry
        # Every detection path reads the flat-fielded source.
        source = flatfield_source(raw, config, self._preview_gain_slices(self.active_diptych()), orientation=self.state.preview_orientation)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            fit = squared_geometry(source, geo, config.process.process_mode)
        except Exception:
            logger.exception("Auto Skew failed on %s", self.state.current_file_path)
            self.set_status(tr("Square to Film failed; see the log"), 3000, "warning")
            return
        finally:
            QApplication.restoreOverrideCursor()
        if fit is None:
            self.set_status(tr("Square to Film could not read the frame edges clearly enough"), 3000, "warning")
            return
        new_geo, skew = fit
        # Under the sliders' step, the frame is already square.
        if (
            abs(new_geo.fine_rotation - geo.fine_rotation) < 0.05
            and abs(new_geo.converge_v - geo.converge_v) < 0.05
            and abs(new_geo.converge_h - geo.converge_h) < 0.05
        ):
            self.set_status(tr("Square to Film: the frame is already square"), 3000)
            return
        if not new_geo.crop_from_auto:  # the frame is square now, so Auto Crop finds its edges again
            new_geo = self.keep_crop_on_photo(new_geo)
        self._crop_bounds_dirty = True
        self.session.update_config(replace(config, geometry=new_geo), persist=True)
        self.rotation_guide_requested.emit()
        # The slider shows rotation clockwise-positive; the stored value is counter-clockwise.
        parts = [tr("Fine Rotation {value:+.2f}°", value=-new_geo.fine_rotation)]
        if skew.converge_v is not None:
            parts.append(tr("Tilt {value:+.1f}%", value=new_geo.converge_v))
        if skew.converge_h is not None:
            parts.append(tr("Swing {value:+.1f}%", value=new_geo.converge_h))
        self.set_status(tr("Square to Film: {changes}", changes=", ".join(parts)), 4000)
        self.request_render()

    def auto_orient_selection(self) -> None:
        """Turns the frames that Rotate would: the open one, or the selection once it is anything else."""
        if self.session.selection_is_open_frame():
            self.auto_orient_frame()
            return
        files = self.state.uploaded_files
        self.request_batch_auto_orient(assets=[files[i] for i in self.state.selected_indices if 0 <= i < len(files)])

    def auto_orient_frame(self) -> None:
        """Turn the open frame upright in 90-degree steps from its picture content."""
        raw = self.state.preview_raw
        if raw is None or self._diptych_blocks_canvas():
            return
        if not orient_model_available():
            self.orient_model_needed.emit(self.auto_orient_frame)
            return
        config = self.state.config
        source = flatfield_source(raw, config, self._preview_gain_slices(None), orientation=self.state.preview_orientation)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            pred = orient_prediction_for_linear(source, config.geometry, config.process.process_mode)
        finally:
            QApplication.restoreOverrideCursor()
        if pred is None:
            self.set_status(tr("Auto Orient failed; see the log"), 5000, kind="error")
            return
        file_hash = self.state.current_file_hash or ""
        self._orient_unseen.discard(file_hash)
        if pred.unsure:
            self.session.store_upright({file_hash: None})
            self.set_status(tr("Auto Orient cannot tell which way is up; turn the frame by hand"), 4000)
            self.session.refresh_unsure_frames()
            return
        turns = pred.turns_ccw
        new_config = rotated_config(config, turns)
        self.session.store_upright({file_hash: upright_rotation(new_config.geometry)})
        if not turns:
            self.set_status(tr("Auto Orient: the frame is already upright"), 3000)
            self.session.refresh_unsure_frames()
            return
        self.session.update_config(new_config, persist=True, render=False)
        self._turn_open_photo(turns)
        labels = {1: tr("90° CCW"), 2: tr("180°"), 3: tr("90° CW")}
        self.set_status(tr("Auto Orient: rotated {value}", value=labels[turns]), 3000)
        self.config_updated.emit()
        self.rerender_active_view()
        self.session.refresh_unsure_frames()

    def request_batch_auto_orient(self, *, assets: Optional[List[dict]] = None) -> bool:
        """Orient the selected frames, or every open frame when *assets* is None."""
        if self._batch_busy(tr("Auto Orient")):
            return False
        targets = self.state.uploaded_files if assets is None else _in_strip_order(assets, self.state.uploaded_files)
        if not targets:
            self.set_status(tr("No frames to orient"), 3000)
            return False
        if not orient_model_available():
            self.orient_model_needed.emit(lambda: self.request_batch_auto_orient(assets=assets))
            return False
        seen_hashes: set[str] = set()
        frames: list[BatchOrientInput] = []
        for asset in targets:
            h = asset.get("hash") or ""
            if not h or h in seen_hashes:
                continue
            seen_hashes.add(h)
            if self.diptych_pair(asset) is not None:  # its halves turn, in Half Frame Mode
                continue
            frames.append(BatchOrientInput(file_info=asset, config=self._config_for_batch_asset(asset)))
        if not frames:
            self.set_status(tr("No frames to orient"), 3000)
            return False
        token = self._begin_batch("orient", tr("Auto-orienting frames"), abortable=True)
        if token is None:
            return False
        self._orient_batch_token = token
        self._orient_cancel_requested = False
        self.set_status(tr("Auto orienting {value}…", value=count_of(len(frames), "frame")))
        self.batch_orient_requested.emit(
            BatchOrientTask(frames=frames, workspace_color_space=self.state.workspace_color_space, generation=token)
        )
        return True

    def _on_batch_orient_progress(self, current: int, total: int, name: str) -> None:
        self.set_status(tr("Auto Orient {current}/{total}: {name}", current=current, total=total, name=name))
        self.status_progress_requested.emit(current, total)
        self.batch_progress.emit(current, total, name)

    def _on_batch_orient_finished(self, results: list[BatchOrientResult]) -> None:
        token = self._orient_batch_token
        if self._active_batch != "orient" or token is None or token != self._active_batch_token:
            return
        if self._orient_cancel_requested:
            self._on_batch_orient_cancelled()
            return
        try:
            counts = self._write_orient_results(results)
        finally:
            self._end_batch("orient", token)
            self._orient_batch_token = None
            self._orient_cancel_requested = False
            self.status_progress_requested.emit(0, 0)
        self.set_status(
            tr(
                "Auto Orient: rotated {rotated}, upright {upright}, not sure {unsure}, kept {kept}, failed {failed}",
                **counts,
            )
            if counts["failed"]
            else tr("Auto Orient: rotated {rotated}, upright {upright}, not sure {unsure}, kept {kept}", **counts),
            5000,
            kind="warning" if counts["failed"] else "info",
        )

    def _write_orient_results(self, results: list[BatchOrientResult], background: bool = False) -> Dict[str, int]:
        """Turn each frame its result and remember the way up it found. A frame with no saved edit stays
        without one: it opens that way up (resolve_asset_upright). A *background* turn is no undo step
        (stand_upright). Returns how many of the loaded frames had each outcome."""
        counts = dict.fromkeys(("rotated", "upright", "unsure", "kept", "failed"), 0)
        found: Dict[str, Optional[int]] = {}
        turned: Dict[int, List[str]] = {1: [], 2: [], 3: []}
        loaded = {f.get("hash"): f for f in self.state.uploaded_files}
        before = self.thumbnail_turn_snapshot([loaded[r.file_info["hash"]] for r in results if r.file_info["hash"] in loaded])
        repo = self.session.repo
        active_changed = saved = False
        for res in results:
            file_hash = res.file_info["hash"]
            asset = loaded.get(file_hash)
            self._orient_unseen -= {file_hash, rolls.unforked_hash(file_hash)} if background else {file_hash}
            if res.failed or res.unsure:
                if asset is not None:
                    counts["failed" if res.failed else "unsure"] += 1
                if not res.failed:
                    found[file_hash] = None
                continue
            upright = _found_upright(res)
            edit = repo.load_file_settings(file_hash)
            latest = edit if asset is None else self._config_for_batch_asset(asset)
            if not background and edit is not None and latest.geometry.rotation != res.orientation[0]:  # turned during the run
                counts["kept"] += asset is not None
                continue
            found[file_hash] = upright
            if asset is None:  # closed since; it opens upright next time
                if edit is not None:
                    self.session.stand_upright(file_hash, upright)
                continue
            updated, turns = _stood_upright(latest, upright)
            if not turns:
                counts["upright"] += 1
                continue
            counts["rotated"] += 1
            is_open = file_hash == self.state.current_file_hash
            shown = self.state.config
            if background:
                self.session.stand_upright(file_hash, upright)
                saved = saved or edit is not None
            elif is_open:
                self.session.store_upright({file_hash: upright})  # first, or the saved turn counts as one by hand
                self.session.persist_active_batch_config(updated)
            elif edit is not None:
                self.session.push_external_history(file_hash, latest, updated)
                repo.save_file_settings(file_hash, updated, file_path=asset["path"])
                saved = True
            if is_open:
                self._carry_peek(shown)
                self._turn_open_photo(turns)
                active_changed = True
            else:
                turned[turns].append(asset_thumbnail_key(asset))
                if not self._thumbnail_render_user_cancelled:  # it draws the unturned photo
                    self._thumbnail_render_resume |= {file_hash} & self._thumbnail_render_pending
        self.session.store_upright(found)
        for turns, keys in turned.items():
            self.rotate_thumbnails(keys, turns, before)
        # One that needs no turn may still have a picture from before a mirror was carried to it.
        self._straighten_thumbnails([loaded[file_hash] for file_hash in found if file_hash in loaded])
        if saved:
            self.session.settings_saved.emit()
        if active_changed:
            self.config_updated.emit()
            if background and self.state.proof is not None:  # nobody asked for this turn, so the view stays open
                self.state.proof.frames.clear()
                self._print_proof()
            else:
                self.rerender_active_view()
        self.session.refresh_unsure_frames()
        return counts

    def _on_batch_orient_cancelled(self) -> None:
        token = self._orient_batch_token
        if token is None:
            return
        self._end_batch("orient", token)
        self._orient_batch_token = None
        self._orient_cancel_requested = False
        self.status_progress_requested.emit(0, 0)
        self.set_status(tr("Auto Orient aborted; no frames were rotated"), 4000)

    def _on_batch_orient_error(self, message: str) -> None:
        token = self._orient_batch_token
        if token is None:
            return
        self._end_batch("orient", token)
        self._orient_batch_token = None
        self._orient_cancel_requested = False
        self.status_progress_requested.emit(0, 0)
        logger.error("Batch Auto Orient failed: %s", message)
        self.set_status(tr("Auto Orient failed: {message}", message=message), 5000, kind="error")

    def handle_keystone_line_marked(self, edge: str, nx1: float, ny1: float, nx2: float, ny2: float) -> None:
        if self.state.active_tool != ToolMode.KEYSTONE_LINES:
            return
        self._keystone_lines[edge] = ((nx1, ny1), (nx2, ny2))
        if not all(name in self._keystone_lines for name in ("left", "right", "top", "bottom")):
            return
        img = self.state.preview_raw
        if img is None:
            return
        geo = self.state.config.geometry
        height, width = img.shape[:2]
        try:
            converge_v, converge_h = solve_keystone_from_edges(
                self._keystone_lines,
                (height, width),
                initial_converge_v=geo.converge_v,
                initial_converge_h=geo.converge_h,
                rotation_k=geo.rotation,
                fine_rotation=geo.fine_rotation,
                flip_horizontal=geo.flip_horizontal,
                flip_vertical=geo.flip_vertical,
                distortion_k1=geo.distortion_k1,
            )
        except ValueError as exc:
            self.set_status(str(exc), 3000, "warning")
            return
        new_geo = self._keep_warped_crop(replace(geo, converge_v=converge_v, converge_h=converge_h))
        self._crop_bounds_dirty = True
        self.session.update_config(replace(self.state.config, geometry=new_geo), persist=True)
        self._keystone_lines = {}
        self.keystone_lines_cleared.emit()
        self.rotation_guide_requested.emit()
        self.reset_all_peeks()
        self.request_render()

    def reset_all_peeks(self) -> None:
        """End the peeks that show something other than the edit. Flat Scan shows the edit, so it stays."""
        if self.state.average_peek:
            self.state.average_peek = False
            self.average_peek_changed.emit(False)
        if self.state.negative_peek:
            self.state.negative_peek = False
            self.negative_peek_changed.emit(False)
        if self.state.embedded_peek:
            self.state.embedded_peek = False
            self.embedded_peek_changed.emit(False)
        self._end_export_size_view()
        if self.state.flatfield_peek:
            self.state.flatfield_peek = False
            self.flatfield_peek_changed.emit(False)

    def confirm_manual_crop(self) -> None:
        """Close the crop tool (committing the current rect) — invoked by a double-click
        inside the crop box so the user needn't return to the Crop button."""
        if self.state.active_tool == ToolMode.CROP_MANUAL:
            self.set_active_tool(ToolMode.NONE)

    def _with_crop_ratio(self, config: WorkspaceConfig, ratio: str) -> WorkspaceConfig:
        """*config* with the Crop card's ratio set to *ratio*, and a drawn crop box
        reshaped to it in place: same center, shrunk to fit its current footprint."""
        geom = config.geometry
        new_geo = replace(geom, autocrop_ratio=ratio)

        # An auto rect re-detects under the new ratio (it is in the detection key); the
        # frame Auto finds at 5:4 is not the 3:2 frame shrunk to fit.
        rect = None if geom.crop_from_auto else geom.crop_rect
        img = self.state.preview_raw
        if rect is not None and img is not None:
            h, w = img.shape[:2]
            if geom.rotation in (1, 3):
                h, w = w, h
            nx1, ny1, nx2, ny2 = rect
            roi_px = (round(ny1 * h), round(ny2 * h), round(nx1 * w), round(nx2 * w))
            y1, y2, x1, x2 = enforce_roi_aspect_ratio(roi_px, h, w, ratio)
            new_geo = replace(new_geo, crop_rect=(x1 / w, y1 / h, x2 / w, y2 / h))
        return replace(config, geometry=new_geo)

    def set_crop_ratio(self, ratio: str) -> None:
        """Sets the Crop card's target ratio. If a manual crop box is already drawn, reshapes it to the new ratio in place — same center, shrunk
        to fit within its current footprint (enforce_roi_aspect_ratio, the same
        centered-reshape auto-crop uses) — instead of leaving the box visually
        stale until the user redrags it.

        Deliberately does NOT invalidate the metering bounds, unlike the other crop
        entry points. Those clear them because the crop decides whether the film
        rebate is inside the metered region (resolve_analysis_region meters within
        context.active_roi), and letting clear base into the meter wrecks the
        bounds. A ratio change can't do that: both this reshape and autocrop's
        _enforce_ratio_by_occupancy only ever shrink the box inside a footprint
        that already excludes the rebate, so the new ROI is a subset of the old
        one. Re-metering there can only drift the per-channel floors/ceils — i.e.
        a visible color shift from what is supposed to be a pure reframe."""
        if ratio == self.state.config.geometry.autocrop_ratio:
            return
        if self.refuse_crop_edit():
            return
        self.session.update_config(self._with_crop_ratio(self.state.config, ratio), persist=True)
        self._render_crop_change()

    def handle_analysis_rect_changed(self, nx1: float, ny1: float, nx2: float, ny2: float, persist: bool) -> None:
        """Live-update (persist=False) or commit (persist=True) the freehand analysis
        region while the tool is open. Setting a region re-meters the frame, so a commit
        clears the per-file bounds (unless bounds are locked) and re-renders."""
        if self.state.active_tool != ToolMode.ANALYSIS_DRAW:
            return
        rect = (min(nx1, nx2), min(ny1, ny2), max(nx1, nx2), max(ny1, ny2))
        proc = replace(self.state.config.process, analysis_rect=rect)
        if persist:
            proc = replace(proc, **invalidate_local_bounds(proc))
        self.session.update_config(replace(self.state.config, process=proc), persist=persist)
        if persist:
            self.request_render()
        else:
            self._render_debounce.start()

    def clear_analysis_region(self) -> None:
        """Drop the freehand analysis region; metering falls back to the Analysis Buffer slider."""
        if self.state.config.process.analysis_rect is None:
            return
        proc = replace(self.state.config.process, analysis_rect=None)
        proc = replace(proc, **invalidate_local_bounds(proc))
        self.session.update_config(replace(self.state.config, process=proc), persist=True)
        self.request_render()

    def confirm_analysis_region(self) -> None:
        """Close the analysis-region tool (double-click inside the region)."""
        if self.state.active_tool == ToolMode.ANALYSIS_DRAW:
            self.set_active_tool(ToolMode.NONE)

    def crop_edits_blocked(self) -> bool:
        """Auto-crop all frames reads and writes every frame's crop, so crop edits wait for it."""
        return self._active_batch == "autocrop"

    def refuse_crop_edit(self) -> bool:
        """True, with a status, while crop edits are blocked. config_updated puts back any
        control that changed before the refusal (a toggle, a shortcut)."""
        if not self.crop_edits_blocked():
            return False
        self.set_status(tr("Crop is locked while Auto Crop runs"), 3000, kind="warning")
        self.config_updated.emit()
        return True

    def reset_crop(self, **settings: Any) -> None:
        """Auto Crop off and the crop cleared, with *settings* (Crop card fields) in the same step."""
        if self.refuse_crop_edit():
            return
        self._crop_bounds_dirty = False
        if has_manual_crop(self.state.config.geometry):
            # Clearing one frame's hand-drawn crop is no choice about auto-crop for later scans.
            with self.session.carried_crop_kept():
                self._set_auto_crop(False, **settings)
        else:
            self._set_auto_crop(False, **settings)

    def _render_crop_change(self) -> None:
        """Render a crop edit under the load spinner: the base stage and the bounds re-run.
        The finished render takes the spinner down, so with no frame loaded it never starts."""
        if self.state.preview_raw is not None:
            self.loading_started.emit()
        self.request_render()

    def apply_auto_crop(self) -> None:
        """Arm Auto Crop: clear the rect and let the next render detect one.

        _on_render_finished freezes the rect that render found into the edit, so the
        exported crop is the one on screen."""
        # Autocrop supersedes a manual crop in progress: leave the tool.
        if self.refuse_crop_edit():
            return
        if self.state.active_tool == ToolMode.CROP_MANUAL:
            self.state.active_tool = ToolMode.NONE
            self.end_rotation_drag()
            self.tool_sync_requested.emit()
        self._crop_bounds_dirty = False
        self._set_auto_crop(True)

    def _set_auto_crop(self, on: bool, **settings: Any) -> None:
        """Persisted with no frame loaded too: the carried settings are what a fresh frame,
        such as the next scan, starts from."""
        before = self.state.config
        config = replace(before, geometry=replace(before.geometry, **settings)) if settings else before
        self.session.update_config(with_auto_crop(config, on), persist=True)
        self._carry_peek(before)
        self._render_crop_change()

    def _config_for_batch_asset(self, asset: dict) -> WorkspaceConfig:
        """Resolve per-asset settings, including unsaved edits on the active frame."""
        if asset.get("hash") == self.state.current_file_hash:
            return resolve_asset_hdr(resolve_asset_stitch(resolve_asset_rgbscan(self.state.config, asset), asset), asset)
        return self.session.config_for_asset(asset)

    def request_batch_auto_crop(self, *, assets: Optional[List[dict]] = None) -> bool:
        """Analyze the Film Strip's frames together, filtered out or not, or only *assets*, and
        persist the crops. A hand-drawn crop stays. True when the run started."""
        if self._batch_busy(tr("Auto Crop")):
            return False
        if not self.state.uploaded_files:
            self.set_status(tr("No frames to auto-crop"), 3000)
            return False

        frames: list[BatchAutoCropInput] = []
        preflight_skipped = 0
        for asset in self.state.uploaded_files if assets is None else _in_strip_order(assets, self.state.uploaded_files):
            config = self._config_for_batch_asset(asset)
            if has_manual_crop(config.geometry) or config.geometry.autocrop_mode != AutocropMode.IMAGE:
                preflight_skipped += 1
                continue
            frames.append(
                BatchAutoCropInput(
                    file_info=asset,
                    config=config,
                    fingerprint=_autocrop_fingerprint(config, self.state.workspace_color_space),
                )
            )

        if not frames:
            self.set_status(tr("Auto Crop kept {value}; nothing to analyze", value=count_of(preflight_skipped, "frame")), 4000)
            return False

        token = self._begin_batch("autocrop", tr("Auto-cropping frames"), abortable=True)
        if token is None:
            return False
        self._autocrop_batch_token = token
        if self.state.active_tool == ToolMode.CROP_MANUAL:
            self.set_active_tool(ToolMode.NONE)
        self._autocrop_started_auto = {frame.file_info["hash"]: frame.config.geometry.crop_from_auto for frame in frames}
        self._autocrop_dispatched = len(frames)
        self._autocrop_preflight_skipped = preflight_skipped
        self._autocrop_cancel_requested = False
        self.set_status(tr("Auto cropping {value}…", value=count_of(len(frames), "frame")))
        self.batch_autocrop_requested.emit(
            BatchAutoCropTask(
                frames=frames,
                workspace_color_space=self.state.workspace_color_space,
                generation=token,
            )
        )
        return True

    def _waits_for_auto_crop(self, asset: dict, config: Optional[WorkspaceConfig] = None) -> bool:
        """Auto Crop is on, and no crop was found under the current settings (_resolve_armed_autocrop)."""
        geometry = (config or self._config_for_batch_asset(asset)).geometry
        found = geometry.crop_rect is not None and geometry.crop_detect_key == autocrop_detection_key(geometry)
        return geometry.crop_from_auto and geometry.autocrop_mode == AutocropMode.IMAGE and not found

    def _on_batch_autocrop_progress(self, current: int, total: int, name: str) -> None:
        self.set_status(tr("Auto Crop {current}/{total}: {name}", current=current, total=total, name=name))
        self.status_progress_requested.emit(current, total)
        self.batch_progress.emit(current, total, name)

    def _on_batch_autocrop_finished(self, results: list[BatchAutoCropResult]) -> None:
        token = self._autocrop_batch_token
        if self._active_batch != "autocrop" or token is None or token != self._active_batch_token:
            return  # stale completion from an older generation
        if self._autocrop_cancel_requested:
            self._on_batch_autocrop_cancelled()
            return

        saved = 0
        conflicted = 0
        failed = 0
        active_changed = False
        changed_hashes: list[str] = []
        turned: Dict[str, int] = {}
        try:
            for result in results:
                asset = result.file_info
                try:
                    latest = self._config_for_batch_asset(asset)
                    if has_manual_crop(latest.geometry):
                        conflicted += 1
                        continue
                    if _autocrop_fingerprint(latest, self.state.workspace_color_space) != result.fingerprint:
                        conflicted += 1
                        continue
                    # Auto Crop turned on or off for this frame mid-run. An unsaved frame resolves
                    # through the carried setting, which another frame's wand moves, so it is skipped.
                    started = self._autocrop_started_auto.get(asset["hash"])
                    saved_now = self.session.repo.load_file_settings(asset["hash"]) is not None
                    if started is not None and saved_now and latest.geometry.crop_from_auto != started:
                        conflicted += 1
                        continue

                    rect = result.crop_rect
                    if len(rect) != 4 or not (0.0 <= rect[0] < rect[2] <= 1.0 and 0.0 <= rect[1] < rect[3] <= 1.0):
                        conflicted += 1
                        continue
                    base_geometry = latest.geometry
                    if result.keystone is not None:
                        base_geometry = replace(
                            base_geometry, converge_v=result.keystone[0], converge_h=result.keystone[1], autocrop_squared=True
                        )
                    fine_rotation = base_geometry.fine_rotation + result.correction_angle
                    if not np.isfinite(fine_rotation) or abs(fine_rotation) > FINE_ROTATION_LIMIT:
                        conflicted += 1
                        continue

                    new_geometry = replace(base_geometry, fine_rotation=float(fine_rotation))
                    if result.oriented:
                        new_geometry = replace(new_geometry, autocrop_oriented=True)
                    # Kept auto under the key it was found for, so a later Crop-card change re-detects it.
                    new_geometry = replace(
                        new_geometry,
                        crop_rect=tuple(float(value) for value in rect),
                        crop_from_auto=True,
                        crop_detect_key=autocrop_detection_key(new_geometry),
                    )
                    new_process = replace(latest.process, **invalidate_local_bounds(latest.process))
                    if result.oriented and result.orient_turns:
                        new_geometry, new_analysis = rotate_geometry_and_analysis(
                            new_geometry, new_process.analysis_rect, result.orient_turns
                        )
                        new_geometry = replace(new_geometry, crop_detect_key=autocrop_detection_key(new_geometry))
                        if new_process.analysis_rect is not None:
                            new_process = replace(new_process, analysis_rect=new_analysis)
                    updated = replace(latest, geometry=new_geometry, process=new_process)
                    upright = {asset["hash"]: upright_rotation(new_geometry)} if result.oriented and result.orient_turns else {}
                    if asset.get("hash") == self.state.current_file_hash:
                        before = self.state.config
                        self._store_crop_turns(upright)
                        self.session.persist_active_batch_config(updated)
                        self._carry_peek(before)
                        active_changed = True
                    else:
                        self.session.repo.save_file_settings(asset["hash"], updated, file_path=asset["path"])
                        self.session.push_external_history(asset["hash"], latest, updated)
                        changed_hashes.append(asset["hash"])
                    turned |= upright
                    saved += 1
                except Exception:
                    failed += 1
                    logger.exception("Auto-crop all frames could not persist %s", asset.get("path", asset.get("hash", "frame")))
        finally:
            self._end_batch("autocrop", token)
            self._autocrop_batch_token = None
            self._autocrop_cancel_requested = False
            self.status_progress_requested.emit(0, 0)

        self._store_crop_turns(turned)
        if changed_hashes:
            self.session.frames_edited_offscreen.emit(changed_hashes)

        unresolved = max(0, self._autocrop_dispatched - len(results))
        preserved = self._autocrop_preflight_skipped + conflicted
        self.set_status(
            tr(
                "Auto Crop: saved {saved}, kept {preserved}, unchanged {unresolved}, failed {failed}",
                saved=saved,
                preserved=preserved,
                unresolved=unresolved,
                failed=failed,
            )
            if failed
            else tr(
                "Auto Crop: saved {saved}, kept {preserved}, unchanged {unresolved}",
                saved=saved,
                preserved=preserved,
                unresolved=unresolved,
            ),
            5000,
        )
        if active_changed:
            self.config_updated.emit()
            self.request_render()
        if turned:
            self.session.refresh_unsure_frames()
        then, self._analysis_after_crop = self._analysis_after_crop, None
        if then is not None:
            then()

    def _on_batch_autocrop_cancelled(self) -> None:
        token = self._autocrop_batch_token
        if token is None:
            return
        self._analysis_after_crop = None
        self._end_batch("autocrop", token)
        self._autocrop_batch_token = None
        self._autocrop_cancel_requested = False
        self.status_progress_requested.emit(0, 0)
        self.set_status(tr("Auto Crop aborted; no crops were saved"), 4000)

    def _on_batch_autocrop_error(self, message: str) -> None:
        token = self._autocrop_batch_token
        if token is None:
            return
        self._analysis_after_crop = None
        self._end_batch("autocrop", token)
        self._autocrop_batch_token = None
        self._autocrop_cancel_requested = False
        self.status_progress_requested.emit(0, 0)
        logger.error("Auto-crop all frames failed: %s", message)
        self.set_status(tr("Auto Crop failed: {message}", message=message), 5000, kind="error")

    @property
    def thumbnail_refresh_running(self) -> bool:
        return self._thumbnail_render_running

    def _preempt_background_thumbnail_refresh(self) -> None:
        """Give real batch work immediate use of `norm_thread` and its CPU: the
        background refresh checks for a cancel between every frame, so it yields
        within one frame's processing time instead of finishing the whole roll first."""
        if self._thumbnail_render_running:
            self.thumbnail_render_worker.cancel(self._thumbnail_render_generation)

    def cancel_thumbnail_refresh(self) -> None:
        """Stop a thumbnail refresh outright — the user's own escape hatch for one
        started on too large a folder by mistake. Unlike a real batch's pre-emption,
        this discards the backlog instead of resuming it once norm_thread is free."""
        self._thumbnail_render_resume.clear()
        self._first_previews_stopped = True
        if self._thumbnail_render_running:
            self._thumbnail_render_user_cancelled = True
            self.thumbnail_render_worker.cancel(self._thumbnail_render_generation)

    def request_thumbnail_refresh(self, scope: str) -> None:
        """User-triggered escape hatch for stale thumbnails: the same background pass
        a bulk edit dispatches automatically, run on demand over ``scope`` ("selection"
        or "roll") — for staleness an automatic trigger missed, or predates one."""
        if scope == "roll":
            indices = self.session.asset_model.visible_actual_indices_ordered()
        else:
            indices = [
                i for i in (self.state.selected_indices or [self.state.selected_file_idx]) if 0 <= i < len(self.state.uploaded_files)
            ]
        assets = [self.state.uploaded_files[i] for i in indices]
        if not assets:
            self.set_status(tr("Nothing to update"), 2000)
            return
        if scope == "roll":
            assets = [a for a in assets if self.thumbnail_is_stale(a)]
            if not assets:
                self.set_status(tr("All thumbnails are up to date"), 2500)
                return
        self.refresh_thumbnails_for([a["hash"] for a in assets])

    def thumbnail_fingerprint_for(self, config: WorkspaceConfig) -> str:
        geometry = config.geometry
        if geometry.autocrop_orient and not (geometry.crop_from_auto and orients_on_arm(geometry) and orient_model_available()):
            # It turns nothing as it draws.
            config = replace(config, geometry=replace(geometry, autocrop_orient=False))
        process = config.process
        if process.auto_wb and not (process.is_local_initialized or (auto_wb_sets_white(process) and white_model_ready())):
            default = DEFAULT_WORKSPACE_CONFIG.process
            config = replace(config, process=replace(process, **{f: getattr(default, f) for f in AUTO_WB_FIELDS}))
        return thumbnail_fingerprint(
            config,
            workspace_color_space=self.state.workspace_color_space,
            input_icc_path=self.effective_input_icc(),
        )

    def thumbnail_is_stale(self, asset: dict) -> bool:
        """Never true for the active frame: the live render owns its thumbnail."""
        if asset.get("hash") == self.state.current_file_hash:
            return False
        # A diptych thumbnail joins two halves; no single config describes it.
        if self.diptych_pair(asset) is not None:
            return False
        key = asset_thumbnail_key(asset)
        if key in self.state.stale_thumbnails:
            return True
        stored = self.asset_store.get_thumbnail_fingerprint(key)
        if stored is None or thumbnail_is_quick(stored):
            return True
        return not self._thumbnail_matches(asset, stored)

    def _thumbnail_matches(self, asset: dict, stored: str) -> bool:
        config = self._config_for_batch_asset(asset)
        return thumbnail_is_current(stored, self.thumbnail_fingerprint_for(config))

    def _seed_stale_thumbnails(self, assets: list[dict], *, restart: bool = False) -> None:
        """Flag real fingerprint mismatches only: a quick or unfingerprinted thumbnail gets no stale dot."""
        was_idle = not self._stale_seed_pending
        if restart:
            self._stale_seed_pending = []
        self._stale_seed_pending.extend(assets)
        if was_idle or restart:
            QTimer.singleShot(0, self._seed_stale_chunk)

    def _seed_stale_chunk(self) -> None:
        chunk = self._stale_seed_pending[:_STALE_SEED_CHUNK]
        del self._stale_seed_pending[:_STALE_SEED_CHUNK]
        loaded = {a.get("hash") for a in self.state.uploaded_files}
        flagged = False
        for asset in chunk:
            asset_hash = asset.get("hash")
            if asset_hash not in loaded or asset_hash == self.state.current_file_hash:
                continue
            if self.diptych_pair(asset) is not None:
                continue
            key = asset_thumbnail_key(asset)
            if key in self.state.stale_thumbnails:
                continue
            stored = self.asset_store.get_thumbnail_fingerprint(key)
            if stored is None or thumbnail_is_quick(stored):
                continue
            if not self._thumbnail_matches(asset, stored):
                self.state.stale_thumbnails.add(key)
                flagged = True
        if flagged:
            self.session.asset_model.refresh()
        if self._stale_seed_pending:
            QTimer.singleShot(0, self._seed_stale_chunk)
        elif self.state.auto_thumbnail_refresh:
            self._refresh_dotted_thumbnails()

    def _on_auto_thumbnail_refresh_changed(self, on: bool) -> None:
        if on:
            self._refresh_dotted_thumbnails()
        else:
            self.cancel_thumbnail_refresh()

    def _refresh_dotted_thumbnails(self) -> None:
        """With automatic updates on, renders every loaded frame that shows a stale dot or a first preview,
        except frames already in flight. Waits for the first-thumbnail queue to go idle, so a roll's load
        decodes come first."""
        if not self.state.auto_thumbnail_refresh:
            return
        if self._thumbnail_queue_active:
            self._dotted_refresh_waiting = True
            return
        self._dotted_refresh_waiting = False
        self._first_previews_stopped = False
        wanted = self.state.stale_thumbnails | self._first_previews
        # After a stop, the frames still pending come back without a picture.
        ending = not self._thumbnail_render_running or self._thumbnail_render_user_cancelled
        in_flight = set() if ending else self._thumbnail_render_pending
        hashes = [a["hash"] for a in self.state.uploaded_files if asset_thumbnail_key(a) in wanted and a["hash"] not in in_flight]
        if hashes:
            self.refresh_thumbnails_for(hashes)

    def _on_frames_edited_offscreen(self, hashes: list[str]) -> None:
        self.session.refresh_average_marks(set(hashes))
        wanted = set(hashes)
        self._straighten_thumbnails([a for a in self.state.uploaded_files if a.get("hash") in wanted])
        if self.state.auto_thumbnail_refresh:
            self.refresh_thumbnails_for(hashes)
            return
        # refresh_thumbnails_for skips the active frame and diptychs, so a dot on them would never clear.
        keys = {
            asset_thumbnail_key(a)
            for a in self.state.uploaded_files
            if a.get("hash") in wanted and a.get("hash") != self.state.current_file_hash and self.diptych_pair(a) is None
        }
        if keys:
            self.state.stale_thumbnails |= keys
            self.session.asset_model.refresh_thumbnails(keys)

    def refresh_thumbnails_for(self, hashes: list[str], announce: bool = True) -> None:
        """Re-render the filmstrip thumbnails of frames a bulk settings write touched
        without opening them. Runs off the shared batch lane so it never blocks Export
        or another user-triggered batch, and never pops the batch progress dialog for
        what felt like an instant settings change. A request that arrives while a
        generation is already using `norm_thread` is folded into the resume backlog
        instead of being dropped — otherwise a bulk write landing during, say, Batch
        Analysis's own pre-emption window would be lost outright. A request under system
        memory pressure is retried later instead of growing this refresh's own preview
        cache on top of it. *announce* False leaves the message of the change that asked for it."""
        wanted = set(hashes)
        if not wanted:
            return
        if self._thumbnail_render_running:
            self._thumbnail_render_resume |= wanted
            self._thumbnail_render_announced &= announce
            return
        available = available_system_memory_bytes()
        if available is not None and available < MIN_RAM_RESERVE_BYTES:
            QTimer.singleShot(_THUMBNAIL_REFRESH_MEMORY_RETRY_MS, lambda: self.refresh_thumbnails_for(list(wanted), announce))
            return
        seen_keys: set[str] = set()
        frames: list[ThumbnailRenderInput] = []
        for asset in self.state.uploaded_files:
            asset_hash = asset.get("hash")
            if asset_hash not in wanted or asset_hash == self.state.current_file_hash:
                continue
            # A diptych row's canvas render joins two half configs; a whole-frame
            # render would not reproduce it, and a bulk apply writes the whole-scan
            # hash the diptych render does not read.
            if self.diptych_pair(asset) is not None:
                continue
            key = asset_thumbnail_key(asset)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            config = self._config_for_batch_asset(asset)
            frames.append(
                ThumbnailRenderInput(
                    file_info=asset,
                    config=config,
                    thumbnail_key=key,
                    icc_input_active=bool(self.effective_input_icc()),
                )
            )

        if not frames:
            return
        if any(auto_wb_sets_white(f.config.process) for f in frames):
            warm_white_model()

        self._thumbnail_render_generation += 1
        self._thumbnail_render_running = True
        self._thumbnail_render_announced = announce
        self._thumbnail_render_timing = [0.0, 0.0, 0]
        self._thumbnail_render_pending = {f.file_info.get("hash") for f in frames}
        self.thumbnail_refresh_state_changed.emit(True)
        if announce:
            self.set_status(tr("Updating {value}…", value=count_of(len(frames), "thumbnail")))
        self.status_progress_requested.emit(0, len(frames))
        self.thumbnail_render_requested.emit(
            ThumbnailRenderTask(
                frames=frames,
                workspace_color_space=self.state.workspace_color_space,
                generation=self._thumbnail_render_generation,
            )
        )

    def _thumbnail_render_means(self) -> tuple[float, float]:
        decode_s, render_s, count = self._thumbnail_render_timing
        return (decode_s / count, render_s / count) if count else (0.0, 0.0)

    def _on_thumbnail_render_frame_started(self, index: int, total: int, name: str) -> None:
        if not self._thumbnail_render_running:
            return
        self.thumbnail_refresh_progress.emit(
            thumbnail_refresh_progress_text(
                index, total, *self._thumbnail_render_means(), in_flight=True, frames_at_once=_render_workers._THUMBNAIL_WORKERS
            )
        )

    def _on_thumbnail_render_progress(self, current: int, total: int, name: str, decode_s: float, render_s: float) -> None:
        if not self._thumbnail_render_running:
            return
        timing = self._thumbnail_render_timing
        timing[0] += decode_s
        timing[1] += render_s
        timing[2] += 1
        self.status_progress_requested.emit(current, total)
        self.thumbnail_refresh_progress.emit(
            thumbnail_refresh_progress_text(
                current, total, *self._thumbnail_render_means(), frames_at_once=_render_workers._THUMBNAIL_WORKERS
            )
        )

    def _on_thumbnail_rendered(self, frame: ThumbnailRenderInput, buffer: np.ndarray) -> None:
        if not self._thumbnail_render_running:
            return  # late frame from an already-finished or pre-empted generation
        asset_hash = frame.file_info.get("hash")
        self._thumbnail_render_pending.discard(asset_hash)
        if asset_hash == self.state.current_file_hash:
            return  # opened since dispatch — the live render already owns its thumbnail
        asset = next((a for a in self.state.uploaded_files if a.get("hash") == asset_hash), None)
        if asset is None:
            # Removed, or its roll was left: the run starts again with the frames that are loaded now.
            self._preempt_background_thumbnail_refresh()
            return
        fingerprint = self.thumbnail_fingerprint_for(frame.config)
        if self.thumbnail_fingerprint_for(self._config_for_batch_asset(asset)) != fingerprint:
            # Edited since dispatch. A first preview has no dot to bring it back, and an edit that new frames
            # take over changes the rest of the run too, so the run restarts with the current settings.
            waits = self.state.auto_thumbnail_refresh and not self._thumbnail_render_user_cancelled
            if waits and frame.thumbnail_key in self._first_previews:
                self._thumbnail_render_resume.add(asset_hash)
                self._preempt_background_thumbnail_refresh()
            return
        self._first_previews.discard(frame.thumbnail_key)
        self._renders_landing[frame.thumbnail_key] = fingerprint
        cs, monitor_bytes, proof = self.display_transform_params()
        self.thumbnail_update_requested.emit(
            ThumbnailUpdateTask(
                file_hash=frame.thumbnail_key,
                buffer=buffer,
                color_space=cs,
                monitor_icc_bytes=monitor_bytes,
                proof=proof,
                persist=True,
                fingerprint=fingerprint,
            )
        )

    def _on_thumbnail_render_finished(self, count: int) -> None:
        if not self._thumbnail_render_running:
            return  # stale completion from an already-cleared generation
        # What is left gave no picture: a first preview is tried again only when its roll next opens.
        failed = self._thumbnail_render_pending
        self._first_previews -= {asset_thumbnail_key(a) for a in self.state.uploaded_files if a.get("hash") in failed}
        if self._thumbnail_render_announced:
            self.set_status(tr("Updated {value}", value=count_of(count, "thumbnail")), 3000)
        self._finish_thumbnail_render_generation()
        if self._thumbnail_render_running or self._first_previews_stopped or not self.state.auto_thumbnail_refresh:
            return
        # Opened when its render came in, and left before the canvas had one.
        passed = [a["hash"] for a in self.state.uploaded_files if asset_thumbnail_key(a) in self._first_previews]
        if self._thumbnail_queue_active:
            self._dotted_refresh_waiting |= bool(passed)
        else:
            self.refresh_thumbnails_for(passed)

    def _on_thumbnail_render_cancelled(self) -> None:
        if self._thumbnail_render_user_cancelled:
            # Stopped outright, not pre-empted: no resume of what is pending, and say so,
            # because this one the user did ask for. A backlog now is newer than the stop, which
            # discarded the one it found.
            self.set_status(tr("Thumbnail update canceled"), 3000)
            self._finish_thumbnail_render_generation()
            return
        # Fires whenever real batch work pre-empts a running refresh, which is routine
        # rather than something the user asked for, so no status message here — the
        # resume dispatch below, if any, sets its own "Updating N thumbnails..." right
        # after this returns, which is the accurate, visible one.
        self._thumbnail_render_resume |= self._thumbnail_render_pending
        self._finish_thumbnail_render_generation()

    def _on_thumbnail_render_error(self, message: str) -> None:
        if not self._thumbnail_render_running:
            return
        logger.error("Background thumbnail refresh failed: %s", message)
        self.set_status(tr("Thumbnail update failed: {message}", message=message), 5000, kind="error")
        self._finish_thumbnail_render_generation()

    def _finish_thumbnail_render_generation(self) -> None:
        """Ends the current generation and, if anything is backlogged, immediately
        redispatches it. Safe only because every `norm_thread` batch's own dispatch —
        `_begin_batch` plus its `*_requested.emit(...)` — runs in one straight line with
        no return to the event loop in between; that ordering is what keeps this
        redispatch queued behind, never ahead of, the batch that pre-empted it."""
        self._thumbnail_render_running = False
        self._thumbnail_render_user_cancelled = False
        self._thumbnail_render_pending = set()
        self.status_progress_requested.emit(0, 0)
        self.thumbnail_refresh_progress.emit("")
        self.thumbnail_refresh_state_changed.emit(False)
        if self._thumbnail_render_resume:
            leftover = list(self._thumbnail_render_resume)
            self._thumbnail_render_resume.clear()
            self.refresh_thumbnails_for(leftover, self._thumbnail_render_announced)

    def detect_aspect_ratio(self) -> None:
        if self.refuse_crop_edit():
            return
        img = self.state.preview_raw
        if img is None:
            return

        geom = self.state.config.geometry
        transformed = apply_geometry_orientation(img, geom.rotation, geom.flip_horizontal, geom.flip_vertical)
        if geom.fine_rotation != 0.0:
            transformed = apply_fine_rotation(transformed, geom.fine_rotation)

        # Detection can match a portrait frame to a portrait-only AspectRatio the picker
        # does not display, so canonicalize to an entry it can show (see
        # domain.models.CROP_RATIO_CHOICES). The crop tool auto-orients either way.
        new_ratio = canonical_crop_ratio(detect_closest_aspect_ratio(transformed, fallback=geom.autocrop_ratio))
        if new_ratio == geom.autocrop_ratio:
            return

        before = self.state.config
        new_proc = replace(self.state.config.process, **invalidate_local_bounds(self.state.config.process))
        self.session.update_config(
            replace(
                self.state.config,
                geometry=replace(geom, autocrop_ratio=new_ratio),
                process=new_proc,
            ),
            persist=True,
            render=False,
        )
        self._carry_peek(before)
        # Emit manually so UI syncs (combo dropdown updates), but without triggering
        # a render via the state_changed debounce.
        self.config_updated.emit()
        if geom.crop_from_auto:
            self.request_render()

    def clear_retouch(self) -> None:
        from negpy.desktop.view.confirm import confirm_clear_heals

        conf = self.state.config.retouch
        count = len(conf.manual_dust_spots) + len(conf.manual_heal_strokes) + len(conf.scratch_lines)
        if count == 0:
            return
        if not confirm_clear_heals(None, count):
            return
        self.session.update_config(
            replace(
                self.state.config,
                retouch=replace(self.state.config.retouch, manual_dust_spots=[], manual_heal_strokes=[], scratch_lines=[]),
            ),
            persist=True,
        )
        self.request_render()

    def delete_heal(self, kind: str, index: int) -> None:
        """Removes one placed heal by identity ("stroke"/"spot", index) — lets the
        user pick off a bad patch directly instead of unwinding newer heals first."""
        strokes = list(self.state.config.retouch.manual_heal_strokes)
        spots = list(self.state.config.retouch.manual_dust_spots)
        lines = list(self.state.config.retouch.scratch_lines)
        if kind == "stroke" and 0 <= index < len(strokes):
            strokes.pop(index)
        elif kind == "spot" and 0 <= index < len(spots):
            spots.pop(index)
        elif kind == "line" and 0 <= index < len(lines):
            lines.pop(index)
        else:
            return
        self.session.update_config(
            replace(
                self.state.config,
                retouch=replace(self.state.config.retouch, manual_dust_spots=spots, manual_heal_strokes=strokes, scratch_lines=lines),
            ),
            persist=True,
        )
        self.request_render()

    def _undo_if_previous_step_matches(self, *targets: RetouchConfig) -> bool:
        """Step history back when the previous step holds the repairs of one of *targets*, so
        sidebar and context-menu Undo leave Redo available. Only the repair goes: a render, a
        preference or a reopened frame changes other settings without a history step."""
        import json

        self.session._commit_preview()
        if self.state.undo_index <= 0 or not self.state.current_file_hash:
            return False
        prev = self.session.repo.load_history_step(self.state.current_file_hash, self.state.undo_index - 1)
        if not isinstance(prev, WorkspaceConfig):
            return False

        def repairs(conf: RetouchConfig) -> str:
            # JSON, because a loaded step has lists where the live config has tuples.
            return json.dumps([conf.manual_heal_strokes, conf.scratch_lines, conf.manual_dust_spots, conf.clone_strokes], default=str)

        target = next((t for t in targets if repairs(t) == repairs(prev.retouch)), None)
        if target is None:
            return False
        self.session.step_back_to(replace(self.state.config, retouch=target))
        return True

    def undo_last_retouch(self) -> None:
        """Remove the most recent manual repair, stepping history back when it was the last edit."""
        conf = self.state.config.retouch
        by_stroke = replace(conf, manual_heal_strokes=list(conf.manual_heal_strokes[:-1])) if conf.manual_heal_strokes else None
        by_line = replace(conf, scratch_lines=list(conf.scratch_lines[:-1])) if conf.scratch_lines else None
        by_spot = replace(conf, manual_dust_spots=list(conf.manual_dust_spots[:-1])) if conf.manual_dust_spots else None
        ordered = (by_line, by_stroke, by_spot) if self.state.active_tool == ToolMode.SCRATCH_LINE else (by_stroke, by_line, by_spot)
        candidates = [c for c in ordered if c is not None]
        if not candidates:
            return
        if self._undo_if_previous_step_matches(*candidates):
            return
        self.session.update_config(replace(self.state.config, retouch=candidates[0]), persist=True)
        self.request_render()

    def _handle_dust_pick(self, nx: float, ny: float) -> None:
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        if uv_grid is None:
            return
        rx, ry = CoordinateMapping.map_click_to_raw(nx, ny, uv_grid)
        self._commit_heal_stroke([(rx, ry)])

    def find_scratch(self, rx: float, ry: float, clicked: bool = False) -> Optional[ScratchLine]:
        """The transport scratch at a place of the photo, or None. It is found on the preview, and traced on the whole
        scan where the sharp view holds it: a pixel of the preview is wider than a thin scratch. A click also looks there
        for one that the preview does not show."""
        st = self.state
        if st.preview_raw is None:
            return None
        bar, size = st.config.retouch.scratch_threshold, st.original_res
        line, scan = trace_scratch(st.preview_raw, rx, ry, bar, size), self.sharp_viewer.scan()
        if scan is None or (line is None and not clicked):
            return line
        return refine_scratch(scan, line, rx, ry, bar, size, reach=2.0 * max(size) / max(st.preview_raw.shape[:2]))

    def _handle_scratch_line_pick(self, nx: float, ny: float) -> None:
        """One click near a transport scratch: trace the whole line and commit it.

        The render re-measures the scratch at its own resolution. A click that finds nothing says so rather than
        committing a line that would repair nothing.
        """
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        if uv_grid is None or self.state.preview_raw is None:
            return
        line = self.find_scratch(*CoordinateMapping.map_click_to_raw(nx, ny, uv_grid), clicked=True)
        if line is None:
            self.set_status(tr("No scratch found there. Click right on the line."), 3000, kind="warning")
            return
        retouch = self.state.config.retouch
        lines = list(retouch.scratch_lines) + [line]
        self.session.update_config(replace(self.state.config, retouch=replace(retouch, scratch_lines=lines)), persist=True)
        self.request_render()

    def set_clone_source(self, nx: float, ny: float) -> None:
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        if uv_grid is None:
            return
        self.state.clone_source = CoordinateMapping.map_click_to_raw(nx, ny, uv_grid)
        self.state.clone_offset = None
        self.state.clone_picking = False
        self.config_updated.emit()

    def arm_clone_source(self, armed: bool) -> None:
        if armed and self.state.active_tool != ToolMode.CLONE:
            self.set_active_tool(ToolMode.CLONE)
        self.state.clone_picking = armed
        self.config_updated.emit()

    def handle_clone_stroke_completed(self, viewport_pts: list) -> None:
        """The first stroke after Set Source fixes the offset; later strokes reuse it."""
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        if uv_grid is None or not viewport_pts:
            return
        if self.state.clone_picking:
            self.set_clone_source(*viewport_pts[0])
            return
        raw_pts = [CoordinateMapping.map_click_to_raw(nx, ny, uv_grid) for nx, ny in viewport_pts]
        if self.state.clone_offset is None:
            if self.state.clone_source is None:
                self.arm_clone_source(True)
                self.set_status(tr("Click the photo to pick the area to copy from first"), 3000, kind="warning")
                return
            sx, sy = self.state.clone_source
            self.state.clone_offset = (sx - raw_pts[0][0], sy - raw_pts[0][1])
        dx, dy = self.state.clone_offset
        conf = self.state.config.retouch
        stroke = (
            [[rx, ry] for rx, ry in raw_pts],
            float(conf.manual_dust_size),
            float(dx),
            float(dy),
            float(conf.clone_strength),
            float(conf.clone_feather),
            bool(conf.clone_match_tone),
        )
        self.session.update_config(
            replace(self.state.config, retouch=replace(conf, clone_strokes=list(conf.clone_strokes) + [stroke])),
            persist=True,
        )
        self.request_render()

    def _set_clone_strokes(self, strokes: list) -> None:
        self.session.update_config(
            replace(self.state.config, retouch=replace(self.state.config.retouch, clone_strokes=strokes)),
            persist=True,
        )
        self.request_render()

    def undo_last_clone(self) -> None:
        strokes = list(self.state.config.retouch.clone_strokes)
        if not strokes:
            return
        target = replace(self.state.config.retouch, clone_strokes=strokes[:-1])
        if self._undo_if_previous_step_matches(target):
            return
        self._set_clone_strokes(strokes[:-1])

    def delete_clone(self, index: int) -> None:
        strokes = list(self.state.config.retouch.clone_strokes)
        if 0 <= index < len(strokes):
            strokes.pop(index)
            self._set_clone_strokes(strokes)

    def clear_clones(self) -> None:
        from negpy.desktop.view.confirm import confirm_clear_clones

        count = len(self.state.config.retouch.clone_strokes)
        if count == 0 or not confirm_clear_clones(None, count):
            return
        self._set_clone_strokes([])

    def handle_heal_stroke_completed(self, viewport_pts: list) -> None:
        """Commits a scratch-tool polyline (viewport-normalized points)."""
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        if uv_grid is None or not viewport_pts:
            return
        raw_pts = [CoordinateMapping.map_click_to_raw(nx, ny, uv_grid) for nx, ny in viewport_pts]
        self._commit_heal_stroke(raw_pts)

    def _commit_heal_stroke(self, raw_pts: list) -> None:
        conf = self.state.config.retouch
        size = float(conf.manual_dust_size)
        # Brush size is a diameter at HEAL_SIZE_REF scale, like the pipeline radius and the
        # overlay cursor. The zeroes hold the place of the clone-source offset in stored edits.
        stroke = ([[rx, ry] for rx, ry in raw_pts], size, 0.0, 0.0, HEAL_REBUILD)
        self.session.update_config(
            replace(
                self.state.config,
                retouch=replace(self.state.config.retouch, manual_heal_strokes=conf.manual_heal_strokes + [stroke]),
            ),
            persist=True,
        )
        self.request_render()

    def handle_dust_exclusion_painted(self, viewport_pts: list) -> None:
        """Commits a right-painted stroke (viewport-normalized points) the optical detector
        must leave alone. One stroke, so the whole path it swept is released as a band."""
        if not viewport_pts:
            return
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        if uv_grid is None:
            return
        conf = self.state.config.retouch
        raw_pts = [CoordinateMapping.map_click_to_raw(nx, ny, uv_grid) for nx, ny in viewport_pts]
        stroke = ([[rx, ry] for rx, ry in raw_pts], float(conf.manual_dust_size))
        self.session.update_config(
            replace(
                self.state.config,
                retouch=replace(conf, dust_exclusion_strokes=list(conf.dust_exclusion_strokes) + [stroke]),
            ),
            persist=True,
        )
        self.request_render()

    def handle_local_mask_created(self, shape: str, viewport_vertices: list) -> None:
        if self._diptych_blocks_canvas():
            return
        from negpy.features.local.logic import min_points
        from negpy.features.local.models import LocalMask, MaskShape

        mask_shape = MaskShape(shape)
        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        if uv_grid is None or len(viewport_vertices) < min_points(mask_shape):
            return

        raw_vertices = tuple(CoordinateMapping.map_click_to_raw(nx, ny, uv_grid) for nx, ny in viewport_vertices)

        mask = LocalMask(vertices=raw_vertices, shape=mask_shape)
        local = self.state.config.local
        new_masks = local.masks + (mask,)
        new_local = replace(local, masks=new_masks)
        self.session.update_config(replace(self.state.config, local=new_local), persist=True)
        self.state.local_selected_mask = len(new_masks) - 1
        self.set_active_tool(ToolMode.NONE)  # auto-exit draw mode once the polygon closes
        self.config_updated.emit()
        self.request_render()

    def handle_local_mask_edited(self, index: int, viewport_vertices: list) -> None:
        """Replace a mask's vertices after an on-canvas drag/add edit (persist on release)."""
        if self._diptych_blocks_canvas():
            return
        from negpy.features.local.logic import min_points

        with self.state.metrics_lock:
            uv_grid = self.state.last_metrics.get("uv_grid")
        local = self.state.config.local
        if uv_grid is None or not (0 <= index < len(local.masks)):
            return
        if len(viewport_vertices) < min_points(local.masks[index].shape):
            return
        raw_vertices = tuple(CoordinateMapping.map_click_to_raw(nx, ny, uv_grid) for nx, ny in viewport_vertices)
        masks = list(local.masks)
        masks[index] = replace(masks[index], vertices=raw_vertices)
        new_local = replace(local, masks=tuple(masks))
        self.session.update_config(replace(self.state.config, local=new_local), persist=True)
        self.config_updated.emit()
        self.request_render()

    def delete_local_vertex(self, index: int, vertex_index: int) -> None:
        """Remove one vertex from a polygon mask. Keep a minimum of 3 vertices."""
        from negpy.features.local.models import MaskShape

        local = self.state.config.local
        if not (0 <= index < len(local.masks)):
            return
        mask = local.masks[index]
        if mask.shape != MaskShape.POLYGON:
            return
        if len(mask.vertices) <= 3 or not (0 <= vertex_index < len(mask.vertices)):
            return
        verts = mask.vertices[:vertex_index] + mask.vertices[vertex_index + 1 :]
        masks = list(local.masks)
        masks[index] = replace(mask, vertices=verts)
        new_local = replace(local, masks=tuple(masks))
        self.session.update_config(replace(self.state.config, local=new_local), persist=True)
        self.config_updated.emit()
        self.request_render()

    def select_local_mask(self, index: int) -> None:
        self.session.slider_values_due.emit()
        self.state.local_selected_mask = index
        self.config_updated.emit()

    def set_local_mask_visible(self, index: int, visible: bool) -> None:
        """Show/hide one mask's outline on the canvas (view-only; no re-render)."""
        if not (0 <= index < len(self.state.config.local.masks)):
            return
        hidden = set(self.state.local_hidden_masks)
        if visible:
            hidden.discard(index)
        else:
            hidden.add(index)
        self.state.local_hidden_masks = hidden
        self.session.persist_hidden_masks()
        if self.canvas:
            self.canvas.overlay.update()

    def set_local_mask_enabled(self, index: int, enabled: bool) -> None:
        """Suppress or restore one mask's effect on the render, independent of selection."""
        self._update_local_mask(index, enabled=enabled)

    def set_local_mask_inverted(self, index: int, inverted: bool) -> None:
        """Invert one mask, independent of selection."""
        self._update_local_mask(index, invert=inverted)

    def _update_local_mask(self, index: int, **changes) -> None:
        local = self.state.config.local
        if not (0 <= index < len(local.masks)):
            return
        masks = list(local.masks)
        masks[index] = replace(masks[index], **changes)
        new_local = replace(local, masks=tuple(masks))
        self.session.update_config(replace(self.state.config, local=new_local), persist=True)
        self.config_updated.emit()
        self.request_render()

    def delete_local_mask(self, index: int) -> None:
        local = self.state.config.local
        if not (0 <= index < len(local.masks)):
            return
        from negpy.desktop.view.confirm import confirm_delete_mask

        if not confirm_delete_mask(None):
            return
        # Read before the config shrinks: the getter drops indices past the new mask count.
        hidden = self.state.local_hidden_masks
        new_masks = local.masks[:index] + local.masks[index + 1 :]
        new_local = replace(local, masks=new_masks)
        self.session.update_config(replace(self.state.config, local=new_local), persist=True)

        sel = self.state.local_selected_mask
        self.state.local_selected_mask = -1 if sel == index else (sel - 1 if sel > index else sel)
        self.state.local_hidden_masks = {j - 1 if j > index else j for j in hidden if j != index}
        self.session.persist_hidden_masks()

        self.config_updated.emit()
        self.request_render()

    def update_selected_local_mask(self, persist: bool = True, readback_metrics: bool = True, **changes) -> None:
        local = self.state.config.local
        idx = self.state.local_selected_mask
        if not (0 <= idx < len(local.masks)):
            return
        masks = list(local.masks)
        masks[idx] = replace(masks[idx], **changes)
        new_local = replace(local, masks=tuple(masks))
        self.session.update_config(replace(self.state.config, local=new_local), persist=persist)
        self.request_render(readback_metrics=readback_metrics)

    def _handle_wb_pick(self, nx: float, ny: float) -> None:
        """
        Samples color from viewport coordinates and updates WB shifts to neutralize.
        """
        with self.state.metrics_lock:
            metrics = dict(self.state.last_metrics)

        if metrics.get("display_orient"):
            return

        img = metrics.get("normalized_log")
        is_log = True
        if img is None:
            img = metrics.get("base_positive")
            is_log = False

        if img is None:
            return

        roi = metrics.get("active_roi")
        radius = 4

        if isinstance(img, GPUTexture):
            h, w = img.height, img.width
            if roi and is_log:
                ry1, ry2, rx1, rx2 = roi
                center_y = int(np.clip(ry1 + ny * (ry2 - ry1), 0, h - 1))
                center_x = int(np.clip(rx1 + nx * (rx2 - rx1), 0, w - 1))
            else:
                center_y = int(np.clip(ny * h, 0, h - 1))
                center_x = int(np.clip(nx * w, 0, w - 1))
            x0 = max(center_x - radius, 0)
            y0 = max(center_y - radius, 0)
            rw = min(center_x + radius, w) - x0
            rh = min(center_y + radius, h) - y0
            sampled = img.readback_region(x0, y0, rw, rh).mean(axis=(0, 1))
        elif isinstance(img, np.ndarray):
            h, w = img.shape[:2]
            if roi and is_log:
                ry1, ry2, rx1, rx2 = roi
                center_y = int(np.clip(ry1 + ny * (ry2 - ry1), 0, h - 1))
                center_x = int(np.clip(rx1 + nx * (rx2 - rx1), 0, w - 1))
            else:
                center_y = int(np.clip(ny * h, 0, h - 1))
                center_x = int(np.clip(nx * w, 0, w - 1))
            y0 = max(center_y - radius, 0)
            y1_ = min(center_y + radius, h)
            x0 = max(center_x - radius, 0)
            x1_ = min(center_x + radius, w)
            sampled = img[y0:y1_, x0:x1_].mean(axis=(0, 1))
        else:
            return

        exp = self.state.config.exposure
        bounds = metrics.get("final_bounds") or metrics.get("log_bounds")  # CPU/GPU key names
        slide_pick = is_log and render_path(self.state.config.process) is not RenderPath.PRINT
        if slide_pick:
            new_c, new_m, new_y = slide_pick_wb(sampled[:3], channel_density_ranges(bounds), transfer_total_contrast(exp, metrics))
        elif is_log:
            new_m, new_y = calculate_wb_shifts_from_log(sampled[:3], bounds)
        else:
            delta_m, delta_y = calculate_wb_shifts(sampled[:3])
            damping = 0.4
            new_m = exp.wb_magenta + delta_m * damping
            new_y = exp.wb_yellow + delta_y * damping

        region = self.state.wb_pick_region
        if region == 0:
            new_exp = replace(
                exp,
                wb_cyan=float(np.clip(new_c, -1.0, 1.0)) if slide_pick else 0.0,
                wb_magenta=float(np.clip(new_m, -1.0, 1.0)),
                wb_yellow=float(np.clip(new_y, -1.0, 1.0)),
            )
        else:
            # Store the residual over the global pair in the region's fields. Filtration
            # offsets are range-normalized and regional ones are absolute density, so
            # convert by the stretch range. Assumes the picked patch sits in its region.
            c_field, m_field, y_field = (
                ("shadow_cyan", "shadow_magenta", "shadow_yellow"),
                ("highlight_cyan", "highlight_magenta", "highlight_yellow"),
            )[region - 1]
            rng_m = rng_y = 1.0
            if is_log and bounds is not None and not slide_pick:
                rng_m = max(abs(bounds.ceils[1] - bounds.floors[1]), 1e-6)
                rng_y = max(abs(bounds.ceils[2] - bounds.floors[2]), 1e-6)
            dm = (new_m - exp.wb_magenta) / rng_m
            dy = (new_y - exp.wb_yellow) / rng_y
            dc = (new_c - exp.wb_cyan) if slide_pick else 0.0
            new_exp = replace(
                exp,
                **{
                    c_field: float(np.clip(dc, -1.0, 1.0)),
                    m_field: float(np.clip(dm, -1.0, 1.0)),
                    y_field: float(np.clip(dy, -1.0, 1.0)),
                },
            )
        self.session.update_config(replace(self.state.config, exposure=new_exp), persist=True, record_history=True)
        self.request_render()

    def _normalization_targets(self, scene_id: Optional[str]) -> List[dict]:
        """Loaded frames a baseline is written onto: one scene's members, or for the roll
        every frame outside a scene, since a scene's baseline replaces the roll's."""
        by_hash = rolls.scene_by_hash(self.session.repo, self.state.active_roll_id)
        return [f for f in self.state.uploaded_files if by_hash.get(rolls.unforked_hash(f["hash"]), (0, None))[1] == scene_id]

    def _confirm_normalization(self, frames: List[dict], title: str, filtered: bool) -> bool:
        total = len(frames)
        cropped = 0
        for f in frames:
            p = self.session.repo.load_file_settings(f["hash"])
            if p and (p.geometry.crop_rect or p.geometry.crop_from_auto):
                cropped += 1

        if cropped == 0:
            crop_status = tr("Crop status: 0 of {total} files are cropped.", total=total)
            crop_warning = tr(
                "Strongly recommended: crop all images before you run the analysis. Without a crop, the small centered "
                "margin of the Analysis Buffer cannot exclude the sprocket holes and the empty space outside the frame. "
                "That region then goes into the luma and color average, and every file gets a less accurate result."
            )
        elif cropped < total:
            crop_status = tr("Crop status: {cropped} of {total} files are cropped.", cropped=cropped, total=total)
            crop_warning = tr(
                "Strongly recommended: crop the remaining {value} before you run the analysis. Uncropped files use the "
                "small centered margin of the Analysis Buffer, which cannot exclude the sprocket holes and the empty space "
                "outside the frame. That region then goes into the luma and color average, and every file gets a less "
                "accurate result.",
                value=count_of(total - cropped, "file"),
            )
        else:
            crop_status = tr("Crop status: all {total} files are cropped.", total=total)
            crop_warning = tr("The analysis reads the cropped negative area of each file.")

        sheet_note = ""
        if filtered and self.session.asset_model.sheet_filter != "all":
            sheet_note = tr("Note: the Sheet filter is on, so the analysis reads only the {value}.", value=count_of(total, "visible frame"))
            sheet_note += "\n\n"
        if title == tr("Roll Analysis"):
            summary = tr(
                "Roll Analysis measures the exposure bounds of every file outside a scene and "
                "applies their average to those files, so they share a consistent baseline."
            )
        else:
            summary = tr("Scene Analysis measures the exposure bounds of each scene's files and applies their average to that scene alone.")

        reply = QMessageBox.question(
            None,
            title,
            tr(
                "{sheet_note}{crop_status}\n{crop_warning}\n\n{summary} A frame whose color is far from the rest keeps its own exposure and color.\n\nEach frame is measured with its own Metering settings, as the roll average is measured in the background.\n\nContinue?",
                sheet_note=sheet_note,
                crop_status=crop_status,
                crop_warning=crop_warning,
                summary=summary,
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _dispatch_normalization(self, scene_id: Optional[str], frames: List[dict], detect: bool = False) -> None:
        self._normalization_scope = scene_id
        # Only the frames measured take the result: a frame the Sheet filter hid stays as it was.
        self._normalization_measured = {f["hash"] for f in frames}
        task = NormalizationTask(
            frames=[NormalizationInput(file_info=a, config=self._config_for_batch_asset(a)) for a in frames],
            workspace_color_space=self.state.workspace_color_space,
            detect=detect,
        )
        self.normalization_requested.emit(task)

    def _scene_name(self, scene_id: str) -> str:
        entry = dict(rolls.roll_scenes(self.session.repo, self.state.active_roll_id)).get(scene_id)
        return entry["name"] if entry else ""

    def _roll_needed(self, message: str) -> bool:
        """True, after saying *message*, when no roll is open for a roll-only feature."""
        if self.state.active_roll_id:
            return False
        self.set_status(message, 3000)
        return True

    def request_batch_normalization(self) -> None:
        """Roll Analysis: the visible frames outside every scene."""
        if not self._roll_needed(ROLL_ANALYSIS_NEEDS_A_ROLL):
            self._request_normalization(None)

    def request_scene_analysis(self, scene_id: str) -> None:
        """Scene Analysis: one scene's loaded members, whatever the sheet filter shows."""
        if not self._roll_needed(SCENES_NEED_A_ROLL):
            self._request_normalization(scene_id)

    def _request_normalization(self, scene_id: Optional[str], *, cropped: bool = False, detect: bool = False) -> None:
        """A frame still waiting for Auto Crop would meter its film border, so those are cropped
        first and the analysis follows the crop run (cropped=True), without asking again.
        Detect Scenes (detect=True) only proposes groups, so it does not ask at all."""
        title = tr("Detect Scenes") if detect else tr("Roll Analysis") if scene_id is None else tr("Scene Analysis")
        if self._batch_busy(title):
            return
        frames = self._roll_analysis_frames() if scene_id is None else self._normalization_targets(scene_id)
        if not frames:
            return
        if detect:
            # Detection reads the scan order, so the current sort (Scene, Date) must not reorder it.
            frames = sorted(frames, key=lambda f: f["name"].lower())
        if not cropped and not detect and not self._confirm_normalization(frames, title, filtered=scene_id is None):
            return
        waiting = [] if cropped else [f for f in frames if self._waits_for_auto_crop(f)]
        if waiting and self.request_batch_auto_crop(assets=waiting):
            self._analysis_after_crop = lambda: self._request_normalization(scene_id, cropped=True, detect=detect)
            return
        if detect:
            batch_title = tr("Detecting scenes")
        elif scene_id is None:
            batch_title = tr("Analyzing roll")
        else:
            batch_title = tr("Analyzing scene “{name}”", name=self._scene_name(scene_id))
        if self._begin_batch("normalization", batch_title, abortable=True) is None:
            return
        self._scene_queue = []
        self.set_status(tr("Starting {title}…", title=title))
        self._dispatch_normalization(scene_id, frames, detect=detect)

    def request_analyze_all_scenes(self) -> None:
        """Scene Analysis for every scene of the active roll with a loaded frame, one after another."""
        if self._roll_needed(SCENES_NEED_A_ROLL) or self._batch_busy(tr("Scene Analysis")):
            return
        queue = [
            (sid, frames)
            for sid, _entry in rolls.roll_scenes(self.session.repo, self.state.active_roll_id)
            if (frames := self._normalization_targets(sid))
        ]
        if not queue:
            self.set_status(tr("No scene has a loaded frame"), 3000)
            return
        if not self._confirm_normalization([f for _sid, frames in queue for f in frames], tr("Scene Analysis"), filtered=False):
            return
        self._analyze_scene_queue(queue)

    def _analyze_scene_queue(self, queue: List[Tuple[str, List[dict]]]) -> None:
        """Scene Analysis on each (scene id, loaded members) in turn, as one batch."""
        if not queue or self._begin_batch("normalization", tr("Analyzing scenes"), abortable=True) is None:
            return
        self._scene_queue = [sid for sid, _frames in queue[1:]]
        self._dispatch_normalization(*queue[0])

    def _roll_analysis_frames(self) -> List[dict]:
        """The frames Roll Analysis reads: the visible ones outside every scene."""
        in_scene = set(rolls.scene_by_hash(self.session.repo, self.state.active_roll_id))
        visible = [self.state.uploaded_files[i] for i in self.session.asset_model.visible_actual_indices_ordered()]
        return [f for f in visible if rolls.unforked_hash(f["hash"]) not in in_scene]

    def _reanalyze_targets(self) -> List[dict]:
        state = self.state
        return [
            state.uploaded_files[i] for i in (state.selected_indices or [state.selected_file_idx]) if 0 <= i < len(state.uploaded_files)
        ]

    def reanalyze_selection(self) -> None:
        """Measures each selected frame (else the open one) again on its own bounds, off its
        roll or scene baseline. A frame with Lock Bounds is skipped."""
        frames = [f for f in self._reanalyze_targets() if not self._config_for_batch_asset(f).process.lock_bounds]
        if frames:
            self._clear_local_bounds(frames)
            self.set_status(tr("{value} measured again", value=count_of(len(frames), "frame")), 3000)

    def _clear_local_bounds(self, frames: List[dict]) -> None:
        """Puts each of *frames* on fresh own bounds: the open one measures at its next render,
        the others at their thumbnail refresh."""
        changed: List[str] = []
        for f in frames:
            if f["hash"] == self.state.current_file_hash:
                before = self.state.config
                self.session.update_config(replace(before, process=_own_bounds(before.process)), persist=True)
                self._lock_roll_card("baseline", before)
                self.request_render()
                continue
            p = self.session.repo.load_file_settings(f["hash"]) or self.session.config_for_asset(f)
            new_p = replace(p, process=_own_bounds(p.process))
            self.session.push_external_history(f["hash"], p, new_p)
            self.session.repo.save_file_settings(f["hash"], new_p, file_path=f["path"])
            self._lock_roll_card_for(f, f["hash"], new_p, "baseline", p)
            changed.append(f["hash"])
        if changed:
            self.session.frames_edited_offscreen.emit(changed)

    def request_detect_scenes(self) -> None:
        """Detect Scenes: measure the visible frames outside every scene and find the groups under
        another light than the roll's. The groups wait as found scenes for Accept or Discard."""
        if not self._roll_needed(SCENES_NEED_A_ROLL):
            self._request_normalization(None, detect=True)

    def _on_scenes_detected(self, groups: list) -> None:
        self._end_batch("normalization")
        self.status_progress_requested.emit(0, 0)
        roll_id = self.state.active_roll_id
        names = rolls.next_scene_names(self.session.repo, roll_id, len(groups))
        self.state.found_scenes = [{"roll": roll_id, "name": name, "hashes": list(g)} for name, g in zip(names, groups)]
        self.session.refresh_scene_marks()
        if not groups:
            self.set_status(tr("No frames under another light: the roll baseline fits every frame"), 4000)
            return
        self.set_status(tr("{value} found: name and accept them in Roll Analysis", value=count_of(len(groups), "scene")), 5000)
        self.scenes_detected.emit()

    def accept_found_scenes(self, names: Dict[int, str]) -> None:
        """Accept: each found scene, by index, becomes a scene under its name, and Scene Analysis
        runs on it at once. Its frames were cropped before detection, so nothing asks again."""
        found = self.state.found_scenes
        picked = [(found[i], name) for i, name in sorted(names.items()) if 0 <= i < len(found)]
        if not picked:
            return
        first = not rolls.roll_scenes(self.session.repo, self.state.active_roll_id)
        self.state.found_scenes = [s for i, s in enumerate(found) if i not in names]

        def create(roll_id: str) -> List[Optional[str]]:
            return [
                rolls.create_scene(self.session.repo, roll_id, name, [rolls.unforked_hash(h) for h in s["hashes"]]) for s, name in picked
            ]

        ids = self._edit_scenes(create)
        if ids is None:
            self.state.found_scenes = found
            return
        if first:
            self.first_scene_created.emit()
        self._analyze_scene_queue([(sid, frames) for sid in ids if sid and (frames := self._normalization_targets(sid))])

    def add_to_found_scene(self, index: int) -> None:
        """The selected frames join the found scene at *index* and leave any other one."""
        found = self.state.found_scenes
        hashes = self._selected_frame_hashes()
        if not 0 <= index < len(found) or not hashes:
            return
        moving = set(hashes)
        for k, scene in enumerate(found):
            kept = [h for h in scene["hashes"] if h not in moving]
            scene["hashes"] = [*kept, *hashes] if k == index else kept
        self._settle_found_scenes()

    def remove_from_found_scene(self) -> None:
        """The selected frames leave their found scene and stay with the roll baseline."""
        leaving = set(self._selected_frame_hashes())
        for scene in self.state.found_scenes:
            scene["hashes"] = [h for h in scene["hashes"] if h not in leaving]
        self._settle_found_scenes()

    def _settle_found_scenes(self) -> None:
        self.state.found_scenes = [s for s in self.state.found_scenes if s["hashes"]]
        self.session.refresh_scene_marks()

    def discard_found_scenes(self, indices: List[int]) -> None:
        """Discard: the found scenes at *indices* are forgotten; their frames stay with the roll."""
        drop = set(indices)
        self.state.found_scenes = [s for i, s in enumerate(self.state.found_scenes) if i not in drop]
        self.session.refresh_scene_marks()

    def rename_found_scene(self, index: int, name: str) -> None:
        if 0 <= index < len(self.state.found_scenes) and name:
            self.state.found_scenes[index]["name"] = name
            self.session.refresh_scene_marks()

    def _on_normalization_progress(self, current: int, total: int, name: str, has_crop: bool) -> None:
        """
        Updates UI status during Roll or Scene Analysis.
        """
        marker = tr("cropped") if has_crop else tr("full frame")
        self.set_status(tr("Analyzing {current}/{total}: {name} [{marker}]…", current=current, total=total, name=name, marker=marker))
        self.status_progress_requested.emit(current, total)
        self.batch_progress.emit(current, total, f"{name} [{marker}]")

    def _push_bounds(
        self,
        targets: List[dict],
        floors: tuple,
        ceils: tuple,
        roll_name: Optional[str],
        source: str,
        outliers: Collection[str] = (),
        axis: Optional[tuple] = None,
    ) -> int:
        """Writes a baseline onto *targets*, riding every average axis (cast only with a pooled
        *axis*), except that a frame in *outliers* keeps its own bounds and cast. A frame with
        Lock Bounds on keeps its own exposure. Returns how many locked frames were skipped."""
        locked_skipped = 0
        changed_hashes: list[str] = []
        current = self.state.current_file_hash
        for f_info in targets:
            p = self.session.repo.load_file_settings(f_info["hash"]) or self.session.config_for_asset(f_info)
            if p.process.lock_bounds:
                locked_skipped += 1
                continue
            rides = f_info["hash"] not in outliers
            new_process = replace(
                p.process,
                use_luma_average=rides,
                use_color_average=rides,
                use_cast_average=rides and axis is not None,
                locked_floors=floors,
                locked_ceils=ceils,
                locked_neutral_axis=axis,
                roll_name=roll_name,
                baseline_source=source,
            )
            new_p = replace(p, process=new_process)
            # The active file records its step via update_config(persist=True) below.
            if f_info["hash"] != current:
                self.session.push_external_history(f_info["hash"], p, new_p)
                changed_hashes.append(f_info["hash"])
            self.session.repo.save_file_settings(f_info["hash"], new_p, file_path=f_info["path"])

        if changed_hashes:
            self.session.frames_edited_offscreen.emit(changed_hashes)

        if any(f["hash"] == current for f in targets) and not self.state.config.process.lock_bounds:
            rides = current not in outliers
            new_process = replace(
                self.state.config.process,
                use_luma_average=rides,
                use_color_average=rides,
                use_cast_average=rides and axis is not None,
                locked_floors=floors,
                locked_ceils=ceils,
                locked_neutral_axis=axis,
                roll_name=roll_name,
                baseline_source=source,
            )
            self.session.update_config(replace(self.state.config, process=new_process), persist=True)
        return locked_skipped

    def _roll_rides_its_average(self, roll_id: str, targets: List[dict], outliers: set, cast: bool) -> None:
        """Roll Analysis makes Use Average the roll's own value, so a frame added later follows it.
        An outlier or a Lock Bounds frame keeps its own measurement: its Roll Analysis card locks."""
        repo = self.session.repo
        rolls.set_roll_defaults(repo, roll_id, use_luma_average=True, use_color_average=True, use_cast_average=cast)
        for f in targets:
            config = self.state.config if f["hash"] == self.state.current_file_hash else repo.load_file_settings(f["hash"])
            own = f["hash"] in outliers or bool(config and config.process.lock_bounds)
            rolls.set_frame_override(repo, roll_id, rolls.unforked_hash(f["hash"]), "baseline", own)
        self.config_updated.emit()

    def _on_normalization_finished(
        self, locked_floors: tuple, locked_ceils: tuple, outlier_hashes: list, axis: Optional[tuple] = None
    ) -> None:
        """
        Applies the pooled baseline to the analyzed scope and records it on the roll
        (rolls.set_roll_normalization) or the scene (rolls.set_scene_normalization).
        *outlier_hashes* are frames whose color is far from the pool: they keep their own
        bounds, now and on every later apply of this baseline.
        """
        scene_id = self._normalization_scope
        roll_id = self.state.active_roll_id
        source = f"scene:{scene_id}" if scene_id else (f"roll:{roll_id}" if roll_id else "")
        outliers = tuple(outlier_hashes)
        measured = self._normalization_measured
        targets = [f for f in self._normalization_targets(scene_id) if measured is None or f["hash"] in measured]
        locked_skipped = self._push_bounds(targets, locked_floors, locked_ceils, None, source, outliers, axis)

        known = tuple(f["hash"] for f in targets)
        inputs = self._meter_inputs(targets)
        if scene_id is None:
            if roll_id is not None:
                rolls.set_roll_normalization(
                    self.session.repo, roll_id, locked_floors, locked_ceils, outliers=outliers, axis=axis, frames=known, inputs=inputs
                )
                self._roll_rides_its_average(roll_id, targets, set(outliers), axis is not None)
            message = tr("Roll analysis complete")
        else:
            rolls.set_scene_normalization(
                self.session.repo, roll_id, scene_id, locked_floors, locked_ceils, outliers=outliers, axis=axis, frames=known, inputs=inputs
            )
            self.session.refresh_scene_marks()
            message = tr("Scene “{value}” analyzed", value=self._scene_name(scene_id))

        names_by_hash = {f["hash"]: f["name"] for f in self.state.uploaded_files}
        outlier_names = [names_by_hash.get(h, h) for h in outliers]
        timeout = 3000
        sentences = [message]
        if locked_skipped:
            sentences.append(_kept_own_exposure(locked_skipped))
        if outlier_names:
            n = len(outlier_names)
            shown = ", ".join(outlier_names[:3])
            if n > 3:
                shown += " " + tr("+{value} more", value=n - 3)
            values = {"value": count_of(n, "frame"), "names": shown}
            if scene_id is None and n == 1:
                sentences.append(tr("{value} far from the roll color keeps its own exposure and color: {names}", **values))
            elif scene_id is None:
                sentences.append(tr("{value} far from the roll color keep their own exposure and color: {names}", **values))
            elif n == 1:
                sentences.append(tr("{value} far from the scene color keeps its own exposure and color: {names}", **values))
            else:
                sentences.append(tr("{value} far from the scene color keep their own exposure and color: {names}", **values))
            timeout = 8000
        self.set_status(". ".join(sentences), timeout=timeout)

        while self._scene_queue:
            next_id = self._scene_queue.pop(0)
            frames = self._normalization_targets(next_id)
            if frames:
                self._dispatch_normalization(next_id, frames)
                self.request_render()
                return
        self._end_batch("normalization")
        self.status_progress_requested.emit(0, 0)
        self.request_render()

    def _note_unseen_frames(self) -> None:
        """Queue every loaded frame that Auto Orient never looked at and that has no saved edit, and a trichrome
        that it only knows as an unclear red exposure. The open frame reads its own (_first_look_input), and the
        background takes the rest. A frame closed before its look still waits when it comes back, edited or not."""
        repo = self.session.repo
        loaded = {f["hash"]: f for f in self._frames_to_orient() if f.get("hash") and self.diptych_pair(f) is None}
        if not loaded:
            return
        known = repo.saved_hashes(list(loaded))
        looked = repo.load_upright_turns([key for h in loaded for key in (rolls.unforked_hash(h), trichrome_doubt(rolls.unforked_hash(h)))])
        for file_hash, asset in loaded.items():
            key = rolls.unforked_hash(file_hash)
            if key not in looked:
                new = file_hash not in known
            else:
                new = looked[key] is None and is_plain_triplet(asset) and trichrome_doubt(key) not in looked
            if new:
                self._orient_unseen.add(file_hash)
        # New Roll asks for the model itself, and a No here turns the preference off, not the roll's choice.
        if self.state.auto_orient_new and self._orient_unseen & loaded.keys() and not orient_model_available():
            self.orient_model_needed.emit(None)

    def _frames_to_orient(self) -> List[dict]:
        """The loaded frames whose roll takes Auto Orient: the choice New Roll started it with, else the preference."""
        repo, wanted = self.session.repo, {}

        def wants(asset: dict) -> bool:
            roll_id = rolls.frame_roll(repo, self.state.active_roll_id, asset)
            if roll_id not in wanted:
                plan = new_roll.started_plan(repo, roll_id)
                wanted[roll_id] = self.state.auto_orient_new if plan is None else plan.settings.auto_orient
            return wanted[roll_id]

        return [f for f in self.state.uploaded_files if wants(f)]

    def _waiting_frames(self) -> set[str]:
        """The loaded frames that get their first look now. One turned by hand gets none, unless Undo takes that turn back."""
        files = self.state.uploaded_files
        loaded = {f["hash"] for f in files if f.get("hash") in self._orient_unseen and self.diptych_pair(f) is None}
        edits = self.session.repo.load_file_settings_many(list(loaded))
        edits[self.state.current_file_hash or ""] = self.state.config  # Undo saves later
        return loaded - {file_hash for file_hash, config in edits.items() if config.geometry.rotated_by_hand}

    def _pass_on_first_look(self, old_hash: str, new_hash: str) -> None:
        """A waiting frame got an edit of its own for one roll. The old hash waits on, for when it shows again."""
        if old_hash in self._orient_unseen:
            self._orient_unseen.add(new_hash)

    def _on_auto_orient_new_changed(self, *_args) -> None:
        """The preference, or the open roll's own choice, changed."""
        wanted = {f.get("hash") for f in self._frames_to_orient()}
        # While the preference is on, a closed frame of another roll waits on.
        asked = {f.get("hash") for f in self.state.uploaded_files} if self.state.auto_orient_new else self._orient_unseen
        if dropped := (self._orient_unseen & asked) - wanted:
            self._orient_unseen -= dropped
            self._cancel_first_orient()
        if wanted:
            self._note_unseen_frames()
            self._background_baseline_timer.start()

    def _first_look_input(self) -> Optional[BatchOrientInput]:
        """What the open photo's load reads for Auto Orient, or None when it is not new."""
        idx = self.state.selected_file_idx
        if self.state.current_file_hash not in self._orient_unseen or self.state.config.geometry.rotated_by_hand:
            return None
        if not orient_model_available():
            return None
        if not 0 <= idx < len(self.state.uploaded_files) or self.active_diptych() is not None:
            return None
        return BatchOrientInput(file_info=self.state.uploaded_files[idx], config=self.state.config)

    def _on_first_look(self, result: BatchOrientResult, generation: int) -> None:
        self._first_look = (generation, result)

    def _turn_first_look(self, generation: Optional[int]) -> None:
        """Turn a photo opened for the first time before its first render. Like the film check it is no
        edit: Undo has no step for it. When it could not tell, the frame waits for the rest of its roll."""
        look, self._first_look = self._first_look, None
        if look is None or look[0] != generation:
            return
        result = look[1]
        file_hash = result.file_info["hash"]
        config = self.state.config
        if result.failed or file_hash != self.state.current_file_hash or file_hash not in self._orient_unseen:
            return
        if config.geometry.rotated_by_hand:  # while it loaded
            return
        if self._active_batch == "autocrop":  # it drops the crop of a frame that turned meanwhile
            return
        if result.unsure:
            self.session.store_upright({file_hash: None})
            return
        self._orient_unseen -= {file_hash, rolls.unforked_hash(file_hash)}
        upright = _found_upright(result)
        _turned, turns = _stood_upright(config, upright)
        if turns:
            self.session.stand_upright(file_hash, upright)
            self._transform_active_thumbnail(QTransform().rotate(-90 * turns))
        self.session.store_upright({file_hash: upright})

    def _run_background_passes(self) -> None:
        """The roll average first: it decodes the roll, and Auto Orient reads the new frames off that."""
        self._run_background_baseline()
        if self._background_baseline is None:
            self._run_first_orient()

    def look_at_new_frames(self) -> None:
        """The Auto Orient model just arrived: turn the photos that waited for it."""
        self._background_baseline_timer.stop()
        self._run_background_passes()

    def _run_first_orient(self) -> None:
        """Auto Orient over the new frames the roll average did not decode, without a dialog or progress bar."""
        if self._active_batch is not None or self._first_orient_token is not None or not orient_model_available():
            return
        waiting = self._waiting_frames()
        frames = [
            BatchOrientInput(file_info=f, config=self._config_for_batch_asset(f))
            for f in self.state.uploaded_files
            if f.get("hash") in waiting
        ]
        if not frames:
            return
        self._preempt_background_thumbnail_refresh()  # its pictures then come out upright
        self._batch_serial += 1
        self._first_orient_token = self._batch_serial
        self.first_orient_requested.emit(
            BatchOrientTask(
                frames=frames, workspace_color_space=self.state.workspace_color_space, generation=self._first_orient_token, background=True
            )
        )

    def _cancel_first_orient(self) -> None:
        if self._first_orient_token is not None:
            self.first_orient_worker.cancel(self._first_orient_token)

    def _on_first_orient_finished(self, results: list[BatchOrientResult]) -> None:
        self._first_orient_token = None
        self._turn_new_frames(results)
        if self._orient_unseen:  # frames that arrived during the run
            self._background_baseline_timer.start()

    def _on_first_orient_cancelled(self) -> None:
        self._first_orient_token = None
        self._resume_first_orient()

    def _resume_first_orient(self) -> None:
        """After a cancelled run: a new one waits for it to end, so the batch's own restart can come too early."""
        if self._orient_unseen:
            self._background_baseline_timer.start()

    def _on_first_orient_error(self, _message: str) -> None:
        self._first_orient_token = None

    def _turn_new_frames(self, results: list[BatchOrientResult]) -> None:
        """A background look at new frames landed: those turned by hand or by a button since keep theirs."""
        if self._active_batch == "autocrop":  # as in _turn_first_look; the look after the run turns them
            return
        settled = {f.get("hash") for f in self.state.uploaded_files} - self._waiting_frames()
        counts = self._write_orient_results([r for r in results if r.file_info["hash"] not in settled], background=True)
        turned, unsure = count_of(counts["rotated"], "new frame"), counts["unsure"]
        if counts["rotated"] and unsure:
            text = tr(
                "Auto Orient turned {value} upright and is not sure about {unsure}; see the Sheet filter", value=turned, unsure=unsure
            )
            self.set_status(text, 6000)
        elif unsure:
            self.set_status(tr("Auto Orient is not sure about {value}; see the Sheet filter", value=count_of(unsure, "new frame")), 6000)
        elif counts["rotated"]:
            self.set_status(tr("Auto Orient turned {value} upright", value=turned), 4000)

    def _run_background_baseline(self) -> None:
        """Measures the roll baseline, then each scene's, one per run, without a dialog or
        progress bar and without turning any frame's Use Average on. A scope runs while one of its
        frames is missing from its saved baseline; a baseline saved before frames were recorded
        stays until Roll or Scene Analysis runs. A slide never prints on an average, so the run
        leaves slide frames out."""
        roll_id = self.state.active_roll_id
        if roll_id is None or not self.state.auto_roll_average or self._active_batch is not None or self._background_baseline is not None:
            return
        repo = self.session.repo
        for scene_id in [None, *(sid for sid, _entry in rolls.roll_scenes(repo, roll_id))]:
            candidates = self._normalization_targets(scene_id)
            configs = {f["hash"]: self._config_for_batch_asset(f) for f in candidates}
            seen = {f["hash"]: self._baseline_inputs(f, configs[f["hash"]]) for f in candidates}
            self._baseline_seen.update(seen)
            frames = [f for f in candidates if not seen[f["hash"]][1] and seen[f["hash"]][0] is RenderPath.PRINT]
            hashes = tuple(f["hash"] for f in frames)
            saved = rolls.scene_normalization(repo, roll_id, scene_id) if scene_id else rolls.roll_normalization(repo, roll_id)
            if len(frames) < 2 or (saved and saved["frames"] is None):
                continue
            inputs = {h: seen[h][2] for h in hashes}
            if not saved or not set(hashes) <= set(saved["frames"]) or self._inputs_changed(saved, inputs):
                break
        else:
            return
        self._preempt_background_thumbnail_refresh()
        self._background_baseline = BackgroundBaseline(roll_id, scene_id, hashes, inputs, saved is not None)
        self._on_background_baseline_progress(0, len(frames))
        self.bg_norm_worker.arm()
        self.background_normalization_requested.emit(
            NormalizationTask(
                frames=[NormalizationInput(file_info=f, config=configs[f["hash"]]) for f in frames],
                workspace_color_space=self.state.workspace_color_space,
                background=True,
                orient=frozenset(self._waiting_frames() & set(hashes)) if orient_model_available() else frozenset(),
            )
        )
        self.config_updated.emit()

    def _effective_meter_inputs_key(self, config: WorkspaceConfig) -> str:
        if config.process.auto_wb and not white_model_ready():
            config = replace(config, process=with_auto_wb(config.process, False))
        return meter_inputs_key(config)

    def _baseline_inputs(self, asset: dict, config: WorkspaceConfig) -> tuple:
        """What the background check reads from a frame: render path, whether it waits for Auto Crop, meter inputs."""
        return render_path(config.process), self._waits_for_auto_crop(asset, config=config), self._effective_meter_inputs_key(config)

    def _schedule_baseline_after_edit(self) -> None:
        """Schedules the background check when an edit can have moved a frame it reads: the open or
        a written frame's inputs differ from the last check's, or a setting hydration reads changed.
        The sticky snapshot copies the open frame, and only Restore Session reads the session_* keys."""
        repo = self.session.repo
        edits = set(repo.take_edit_writes())
        settings = {k for k in repo.take_setting_writes() if k != STICKY_CONFIG_KEY and not k.startswith("session_")}
        if "*" in edits or settings:
            self._background_baseline_timer.start()
            return
        edits.add(self.state.current_file_hash or "")
        frames = (f for f in self.state.uploaded_files if f.get("hash") in edits)
        if any(self._baseline_seen.get(f["hash"]) != self._baseline_inputs(f, self._config_for_batch_asset(f)) for f in frames):
            self._background_baseline_timer.start()
        elif self._orient_unseen & edits and orient_model_available() and self._waiting_frames() & edits:  # Undo took a turn by hand back
            self._background_baseline_timer.start()

    def _on_auto_roll_average_changed(self, on: bool) -> None:
        if on:
            self._background_baseline_timer.start()

    def _meter_inputs(self, frames: List[dict]) -> Dict[str, str]:
        return {f["hash"]: self._effective_meter_inputs_key(self._config_for_batch_asset(f)) for f in frames}

    @staticmethod
    def _inputs_changed(saved: dict, inputs: Dict[str, str]) -> bool:
        """A frame whose crop or Metering changed since the average measured it. A baseline saved
        before inputs were recorded cannot tell, and stays."""
        recorded = saved.get("inputs")
        return recorded is not None and any(recorded.get(h) not in (None, key) for h, key in inputs.items())

    def measuring_baseline(self) -> bool:
        return self._background_baseline is not None

    def _on_background_baseline(self, floors: tuple, ceils: tuple, outlier_hashes: list, axis: Optional[tuple] = None) -> None:
        """Saves the measured baseline on the roll or scene and moves the frames that already ride it."""
        if self._background_baseline is None:
            return
        roll_id, scene_id, hashes, inputs, remeasured = self._background_baseline
        outliers = tuple(outlier_hashes)
        repo = self.session.repo
        if scene_id:
            rolls.set_scene_normalization(
                repo, roll_id, scene_id, floors, ceils, outliers=outliers, axis=axis, frames=hashes, inputs=inputs
            )
        else:
            rolls.set_roll_normalization(repo, roll_id, floors, ceils, outliers=outliers, axis=axis, frames=hashes, inputs=inputs)
        if roll_id == self.state.active_roll_id:
            moved = self._refresh_riding_frames(scene_id, floors, ceils, axis)
            if remeasured and moved:
                message = (
                    tr("Scene average measured again: {value} took the new average", value=count_of(moved, "frame"))
                    if scene_id
                    else tr("Roll average measured again: {value} took the new average", value=count_of(moved, "frame"))
                )
                self.set_status(message, 4000)
            # Outliers moved with the new pool.
            self.session.refresh_average_marks()
        self._on_background_baseline_ended()
        # Frames that arrived during the run.
        self._background_baseline_timer.start()

    def _shares_progress_bar(self) -> bool:
        """The canvas bar belongs to a batch or a thumbnail refresh first; the background run only borrows it."""
        return self._active_batch is None and not self._thumbnail_render_running

    def _on_background_baseline_progress(self, done: int, total: int, *_args) -> None:
        if self._background_baseline is None:
            return
        if self._background_baseline.scene_id:
            text = tr("Scene average {index}/{total}", index=done, total=total)
        else:
            text = tr("Roll average {index}/{total}", index=done, total=total)
        self.baseline_progress.emit(text)
        if self._shares_progress_bar():
            self.status_progress_requested.emit(done, total)

    def _on_background_baseline_ended(self, *_args) -> None:
        self._background_baseline = None
        self.baseline_progress.emit("")
        if self._shares_progress_bar():
            self.status_progress_requested.emit(0, 0)
        self.config_updated.emit()

    def _on_background_baseline_cancelled(self) -> None:
        self._on_background_baseline_ended()
        self._resume_first_orient()

    def _on_background_baseline_failed(self, message: str) -> None:
        self._on_background_baseline_ended()
        self._run_first_orient()  # its new frames still wait

    def _refresh_riding_frames(self, scene_id: Optional[str], floors: tuple, ceils: tuple, axis: Optional[tuple]) -> int:
        """A frame that rides Use Average on this scene's or the roll's baseline, or on none yet
        while it belongs here, takes the new numbers; its Use Average choices stay. Returns how
        many frames moved."""
        source = f"scene:{scene_id}" if scene_id else f"roll:{self.state.active_roll_id}"
        own = {f["hash"] for f in self._normalization_targets(scene_id)}

        values = {"locked_floors": floors, "locked_ceils": ceils, "locked_neutral_axis": axis, "baseline_source": source}

        def rides(p, file_hash: str) -> bool:
            """A riding frame that already holds these numbers does not move, so its thumbnail stays."""
            if p.lock_bounds or not (p.use_luma_average or p.use_color_average or p.use_cast_average):
                return False
            if replace(p, **values) == p:
                return False
            return p.baseline_source == source or (file_hash in own and not (p.baseline_source or p.is_locked_initialized))

        current = self.state.current_file_hash
        changed: List[str] = []
        for f in self.state.uploaded_files:
            if f["hash"] == current:
                continue
            p = self.session.repo.load_file_settings(f["hash"]) or self.session.config_for_asset(f)
            if not rides(p.process, f["hash"]):
                continue
            new_p = replace(p, process=replace(p.process, **values))
            self.session.push_external_history(f["hash"], p, new_p)
            self.session.repo.save_file_settings(f["hash"], new_p, file_path=f["path"])
            self.session.follow_last_batch(f["hash"], new_p, values)
            changed.append(f["hash"])
        if changed:
            self.session.frames_edited_offscreen.emit(changed)
        moved = len(changed)
        if current and rides(self.state.config.process, current):
            self.session.update_config(replace(self.state.config, process=replace(self.state.config.process, **values)), persist=True)
            self.request_render()
            moved += 1
        return moved

    def set_roll_average(self, scope: Optional[str] = None, **axis: bool) -> None:
        """Use Average on the active frame alone. An axis turned on takes the current scene or
        roll baseline (the roll's with *scope* ``"roll"``), unless the frame carries one taken
        from another frame."""
        process = self.state.config.process
        changes: dict = dict(axis)
        if "use_luma_average" in axis or "use_color_average" in axis:
            # The other axis re-derives per frame; roll_name drops since a picked baseline no longer applies whole.
            changes.update(roll_name=None, **invalidate_local_bounds(process))
        if any(axis.values()):
            changes.update(self._saved_baseline_fields(process, scope=scope))
        self.set_roll_default("baseline", **changes)

    def average_scopes(self) -> Dict[str, str]:
        """``{"scene": label, "roll": label}`` while the open frame is in a measured scene and the
        roll is measured too, so it can choose either average; else empty."""
        roll_id, file_hash = self.state.active_roll_id, self.state.current_file_hash
        if not roll_id or not file_hash:
            return {}
        repo = self.session.repo
        scene = rolls.scene_by_hash(repo, roll_id).get(rolls.unforked_hash(file_hash))
        if not scene or not rolls.scene_normalization(repo, roll_id, scene[1]) or not rolls.roll_normalization(repo, roll_id):
            return {}
        return {"scene": rolls.source_label(repo, f"scene:{scene[1]}"), "roll": rolls.source_label(repo, f"roll:{roll_id}")}

    def _saved_baseline_fields(self, process, file_hash: Optional[str] = None, scope: Optional[str] = None) -> dict:
        """The scene or roll baseline a frame's Use Average reads (the active frame's by default), as
        process fields; none for a frame with Lock Bounds or a baseline taken from another frame.
        *scope* ``"roll"`` or ``"scene"`` overrides the frame's own choice."""
        file_hash = file_hash or self.state.current_file_hash
        kind = process.baseline_source.partition(":")[0]
        if process.lock_bounds or kind not in ("", "roll", "scene") or not file_hash:
            return {}
        scope = scope or rolls.average_scope(process)
        found = rolls.frame_saved_baseline(self.session.repo, self.state.active_roll_id, file_hash, scope)
        if found is None:
            return {}
        saved, source = found
        return {
            "locked_floors": saved["floors"],
            "locked_ceils": saved["ceils"],
            "locked_neutral_axis": saved["axis"],
            "baseline_source": source,
        }

    def set_selection_average(self, on: bool) -> None:
        """Use Average (on: Luma, Color and, where it applies, Cast) or Use Own Measurement
        (off) on each selected frame, else the open one. A frame with no baseline yet stays."""
        current = self.state.current_file_hash
        changed: List[str] = []
        skipped = 0
        for f in self._reanalyze_targets():
            config = (
                self.state.config
                if f["hash"] == current
                else self.session.repo.load_file_settings(f["hash"]) or self.session.config_for_asset(f)
            )
            baseline = self._saved_baseline_fields(config.process, f["hash"]) if on else {}
            if on and not baseline:
                skipped += 1
                continue
            cast = on and config.process.process_mode == ProcessMode.C41 and baseline.get("locked_neutral_axis") is not None
            axes = {"use_luma_average": on, "use_color_average": on, "use_cast_average": cast}
            if f["hash"] == current:
                self.set_roll_average(**axes)
                continue
            process = replace(config.process, **axes, roll_name=None, **invalidate_local_bounds(config.process), **baseline)
            new_config = replace(config, process=process)
            self.session.push_external_history(f["hash"], config, new_config)
            self.session.repo.save_file_settings(f["hash"], new_config, file_path=f["path"])
            self._lock_roll_card_for(f, f["hash"], new_config, "baseline", config)
            changed.append(f["hash"])
        if changed:
            self.session.frames_edited_offscreen.emit(changed)
        if skipped:
            self.set_status(tr("{value} without an average yet kept their own measurement", value=count_of(skipped, "frame")), 4000)

    def toggle_average_peek(self, force: Optional[bool] = None) -> None:
        """Print the frame on the roll average without changing the edit. Opens with the frame's
        own averages, or Luma and Color (and Cast where it applies) when it uses none."""
        if self.state.preview_raw is None:
            return
        target = (not self.state.average_peek) if force is None else force
        if target == self.state.average_peek:
            return
        process = self.state.config.process
        if target:
            if not self._saved_baseline_fields(process):
                self.set_status(tr("No average for this frame yet"), 3000)
                self.average_peek_changed.emit(False)
                return
            self.exit_compare()
            self.reset_all_peeks()
            self._end_flat_scan()
            self._close_proof()
            axes = {f: bool(getattr(process, f)) for f in _AVERAGE_FIELDS}
            if not any(axes.values()):
                axes = {"use_luma_average": True, "use_color_average": True, "use_cast_average": self._cast_average_applies()}
            self.state.average_peek_axes = axes
            self.state.average_peek_scope = rolls.average_scope(process)
        self.state.average_peek = target
        self._average_peek_hash = self.state.current_file_hash
        self.average_peek_changed.emit(target)
        if target:
            self._render_average_peek()
        else:
            self.request_render()

    def _carry_average_peek(self) -> None:
        """The peek follows the user to the next frame with the same averages on, so a roll
        can be checked frame by frame. A frame with no average yet ends it."""
        process = self.state.config.process
        self._average_peek_hash = self.state.current_file_hash
        if not self._saved_baseline_fields(process):
            self.state.average_peek = False
            self.average_peek_changed.emit(False)
            self.set_status(tr("No average for this frame yet"), 3000)
            self.request_render()
            return
        self.state.average_peek_scope = rolls.average_scope(process)
        self.average_peek_changed.emit(True)
        self._render_average_peek()

    def _cast_average_applies(self) -> bool:
        process = self.state.config.process
        return process.process_mode == ProcessMode.C41 and self._saved_baseline_fields(process).get("locked_neutral_axis") is not None

    def set_average_peek_axes(self, **axes: bool) -> None:
        if not self.state.average_peek:
            return
        self.state.average_peek_axes = {**self.state.average_peek_axes, **axes}
        self.average_peek_changed.emit(True)
        self._render_average_peek()

    def set_average_peek_scope(self, scope: Optional[str]) -> None:
        if not self.state.average_peek:
            return
        self.state.average_peek_scope = scope
        self.average_peek_changed.emit(True)
        self._render_average_peek()

    def _render_average_peek(self) -> None:
        process = self.state.config.process
        axes = self.state.average_peek_axes
        fields = self._saved_baseline_fields(process, scope=self.state.average_peek_scope or "scene") if any(axes.values()) else {}
        peek = replace(process, **axes, **fields)
        self.request_render(readback_metrics=False, config_override=replace(self.state.config, process=peek))

    def keep_average_peek(self) -> None:
        """Apply: the peek's averages become the frame's, as one edit."""
        if not self.state.average_peek:
            return
        axes = dict(self.state.average_peek_axes)
        self.state.average_peek = False
        self.average_peek_changed.emit(False)
        self.set_roll_average(scope=self.state.average_peek_scope or "scene", **axes)

    def request_reset_roll(self) -> None:
        """Reset every visible frame to its own bare defaults -- Reset Settings, applied
        to the whole roll at once."""
        visible = [self.state.uploaded_files[i] for i in self.session.asset_model.visible_actual_indices_ordered()]
        if not visible:
            return
        self.session.reset_roll(visible)
        self.set_status(tr("Reset {value} to defaults", value=count_of(len(visible), "frame")), timeout=3000)
        self.request_render()

    def reset_open_roll(self) -> None:
        """Reset Roll: the open roll loses its own values, card locks, baseline, film base and
        scenes, and every loaded frame resets, as one batch for undo_last_batch."""
        if self._roll_needed(tr("Open a roll to reset it.")) or self._batch_busy(tr("Reset Roll")):
            return
        roll_id = self.state.active_roll_id
        frames = list(self.state.uploaded_files)
        with self.session.recording_batch(tr("Reset Roll")) as batch:
            # Before the frames: a frame's reset starts from the roll's values.
            dropped = rolls.reset_roll_settings(self.session.repo, roll_id)
            self.session.reset_roll(frames)
            batch.roll_undo = lambda: self._roll_settings_replaced(roll_id, restore=dropped)
        self._roll_settings_replaced(roll_id)
        self.set_status(tr("Reset the roll and {value}", value=count_of(len(frames), "frame")), timeout=3000)
        self.request_render()

    def _roll_settings_replaced(self, roll_id: str, restore: Optional[dict] = None) -> None:
        if restore is not None:
            rolls.restore_roll_settings(self.session.repo, roll_id, restore)
        if roll_id == self.state.active_roll_id:
            self.session.refresh_scene_marks()
            self._roll_defaults_changed(roll_id, set(rolls.ROLL_DEFAULT_FIELDS))

    def set_roll_baseline_from_frame(self, roll_id: str) -> None:
        """Save the active frame's own measurement as the roll's baseline, then push it out the
        way a Roll Analysis result is pushed. Its own, not what it renders: a frame on the
        average renders the average. A frame loaded later reads the same baseline."""
        process = self.state.config.process
        if not process.is_local_initialized:
            self.set_status(tr("Measure this frame on its own first: click Measure Alone."), 4000)
            return
        floors, ceils = process.local_floors, process.local_ceils
        rolls.set_roll_normalization(self.session.repo, roll_id, floors, ceils)
        self.apply_normalization_roll(roll_id)

    def apply_normalization_roll(self, roll_id: str) -> None:
        """
        Loads a roll's saved Roll Analysis baseline onto every loaded frame outside a
        scene that has not locked its own bounds. No-op if that roll has never been analyzed.
        """
        data = rolls.roll_normalization(self.session.repo, roll_id)
        if not data:
            return
        entry = rolls.roll_for_id(self.session.repo, roll_id)
        name = entry["name"] if entry else roll_id
        locked_floors, locked_ceils = data["floors"], data["ceils"]

        locked_skipped = self._push_bounds(
            self._normalization_targets(None),
            locked_floors,
            locked_ceils,
            name,
            f"roll:{roll_id}",
            data.get("outliers", ()),
            data.get("axis"),
        )

        message = tr('Applied "{name}"\'s baseline', name=name)
        if locked_skipped:
            message = ". ".join((message, _kept_own_exposure(locked_skipped)))
        self.set_status(message, 2000)
        self.request_render()

    def _selected_frame_hashes(self) -> List[str]:
        files = self.state.uploaded_files
        targets = [i for i in (self.state.selected_indices or [self.state.selected_file_idx]) if 0 <= i < len(files)]
        return [files[i]["hash"] for i in targets]

    def _selected_scene_hashes(self) -> List[str]:
        return [rolls.unforked_hash(h) for h in self._selected_frame_hashes()]

    def _edit_scenes(self, edit: Callable[[str], Any]) -> Any:
        if self._roll_needed(SCENES_NEED_A_ROLL):
            return None
        result = edit(self.state.active_roll_id)
        self.session.refresh_scene_marks()
        self._background_baseline_timer.start()
        return result

    def request_group_as_scene(self, name: str) -> Optional[str]:
        hashes = self._selected_scene_hashes()
        if not hashes:
            return None
        first = not rolls.roll_scenes(self.session.repo, self.state.active_roll_id)
        scene_id = self._edit_scenes(lambda roll_id: rolls.create_scene(self.session.repo, roll_id, name, hashes))
        if scene_id and first:
            self.first_scene_created.emit()
        return scene_id

    def request_add_to_scene(self, scene_id: str) -> None:
        hashes = self._selected_scene_hashes()
        self._edit_scenes(lambda roll_id: rolls.add_to_scene(self.session.repo, roll_id, scene_id, hashes))

    def request_remove_from_scene(self) -> None:
        hashes = self._selected_scene_hashes()
        self._edit_scenes(lambda roll_id: rolls.remove_from_scenes(self.session.repo, roll_id, hashes))

    def request_rename_scene(self, scene_id: str, name: str) -> None:
        self._edit_scenes(lambda roll_id: rolls.rename_scene(self.session.repo, roll_id, scene_id, name))

    def request_delete_scene(self, scene_id: str) -> None:
        """Forgets the grouping only; members keep the baseline they last took."""
        self._edit_scenes(lambda roll_id: rolls.delete_scene(self.session.repo, roll_id, scene_id))

    def select_scene_frames(self, scene_id: str) -> None:
        members = {f["hash"] for f in self._normalization_targets(scene_id)}
        indices = [i for i, f in enumerate(self.state.uploaded_files) if f["hash"] in members]
        if not indices:
            return
        if self.state.selected_file_idx in indices:
            self.session.update_selection(indices)
        else:
            self.session.select_file(indices[0], selection_override=indices)

    _ROLL_CARDS = (
        "film",
        "sensor",
        "fade",
        "process",
        "baseline",
        "demosaic",
        "lens",
        "flatfield",
        "metadata_gear",
        "metadata_capture",
        "metadata_process",
        "metadata_scanning",
        "metadata_exposure",
    )
    _ROLL_CARD_LABELS = ROLL_CARD_LABELS
    METADATA_CARDS = ("metadata_gear", "metadata_capture", "metadata_process", "metadata_scanning", "metadata_exposure")

    @staticmethod
    def _card_values(config, card_key: str) -> dict:
        """What *card_key* currently holds on *config*, ready to freeze or push."""
        section, fields = rolls.ROLL_DEFAULT_FIELDS[card_key]
        return {name: getattr(getattr(config, section), name) for name in fields}

    @staticmethod
    def _with_card_values(config, card_key: str, values: dict):
        """*config* with *card_key*'s section carrying *values*. A real change to a meter input drops
        the cached bounds; re-freezing a card on its own values must not."""
        section, _fields = rolls.ROLL_DEFAULT_FIELDS[card_key]
        current = getattr(config, section)
        remeter = any(name in BOUNDS_INPUT_FIELDS and value != getattr(current, name) for name, value in values.items())
        config = replace(config, **{section: replace(current, **values)})
        if remeter:
            config = replace(config, process=replace(config.process, **invalidate_local_bounds(config.process)))
        return config

    def _set_roll_cards(self, roll_id: str, config, **values) -> None:
        """Writes *values* into the roll as whole cards: a field of a touched card the roll lacks
        takes *config*'s value, because a card with an unset field never matches the roll again."""
        repo = self.session.repo
        defaults = rolls.roll_defaults(repo, roll_id)
        wanted = {}
        for card_key, (_section, names) in rolls.ROLL_DEFAULT_FIELDS.items():
            if any(name in values for name in names):
                wanted.update(self._roll_baseline(config, card_key, defaults))
        wanted.update(values)
        if not all(n in defaults and rolls.same_value(v, defaults[n]) for n, v in wanted.items()):
            rolls.set_roll_defaults(repo, roll_id, **wanted)

    def locked_roll_cards(self) -> set:
        """The Roll-tab cards the active frame has locked to its own value, within the
        active roll. Empty with no active roll. Keyed on the unforked hash, like the lock
        itself: it is about this physical frame, not its current edit identity, and must
        read the same locked or not whether or not it is forked."""
        roll_id = self.state.active_roll_id
        if roll_id is None or not self.state.current_file_hash:
            return set()
        return set(rolls.frame_override_cards(self.session.repo, roll_id, rolls.unforked_hash(self.state.current_file_hash)))

    def roll_card_locked(self, card_key: str) -> bool:
        return card_key in self.locked_roll_cards()

    def _open_frame_roll(self) -> Optional[str]:
        """The roll the open frame takes its defaults from, None with no frame or no roll."""
        if not self.state.current_file_hash:
            return None
        idx = self.state.selected_file_idx
        files = self.state.uploaded_files
        asset = files[idx] if 0 <= idx < len(files) else {}
        return rolls.frame_roll(self.session.repo, self.state.active_roll_id, asset)

    def roll_crossover_table(self) -> Optional[tuple]:
        """The crossover table the active frame's roll holds, None with no roll or no table."""
        roll_id = self._open_frame_roll()
        table = None if roll_id is None else rolls.roll_defaults(self.session.repo, roll_id).get("fade_crossover_table")
        return None if table is None else tuple(table)

    def roll_crossover_source(self) -> str:
        """The frame Share Crossover took the roll's crossover table from, "" when none or since replaced."""
        roll_id = self._open_frame_roll()
        return "" if roll_id is None else rolls.roll_crossover_source(self.session.repo, roll_id, self.roll_crossover_table())

    def diverged_roll_cards(self) -> List[str]:
        """Every Roll-tab card locked away from the roll on the active frame -- what
        Apply to Whole Roll / Apply to Selected Frames act on."""
        locked = self.locked_roll_cards()
        return [key for key in self._ROLL_CARDS if key in locked]

    def _lock_roll_card(self, card_key: str, before: Optional[WorkspaceConfig] = None) -> None:
        """Lock *card_key* only while the active frame's value differs from the roll's: a value
        edited back to the roll's is no divergence. Written in the roll the frame resolves
        through (rolls.frame_roll). No-op with no frame, or a frame in no roll."""
        if not self.state.current_file_hash:
            return
        idx = self.state.selected_file_idx
        files = self.state.uploaded_files
        asset = files[idx] if 0 <= idx < len(files) else {}
        self._lock_roll_card_for(asset, self.state.current_file_hash, self.state.config, card_key, before)

    def _lock_roll_card_for(
        self, asset: dict, file_hash: str, config: WorkspaceConfig, card_key: str, before: Optional[WorkspaceConfig] = None
    ) -> None:
        """_lock_roll_card for any frame, given its config and, for an edit, the config before it."""
        repo = self.session.repo
        roll_id = rolls.frame_roll(repo, self.state.active_roll_id, asset)
        if roll_id is None:
            return
        old = None if before is None else self._card_values(before, card_key)
        rolls.settle_card_lock(
            repo, roll_id, rolls.unforked_hash(file_hash), card_key, self._card_values(config, card_key), old, process=config.process
        )

    def _roll_baseline(self, config: WorkspaceConfig, card_key: str, defaults: dict) -> dict:
        """*card_key*'s values on *config* for the fields the roll has no value for."""
        return {name: value for name, value in self._card_values(config, card_key).items() if name not in defaults}

    def set_process_mode(self, mode: str) -> None:
        """Switches Film Mode for the active frame, locking the "film" card away from
        the roll the instant it changes and was not already -- same as any other
        Roll-tab card (set_roll_default). Apply to Whole Roll pushes it out. A switch to
        Slide starts a scanner file Positive."""
        config = with_process_mode(self.state.config, mode)
        if config.process.process_mode != self.state.config.process.process_mode:
            config = with_scanner_positive_default(config, self.state.current_file_path or "")
            self._end_film_reading()
        before = self.state.config
        self.apply_config(config, persist=True)
        self._lock_roll_card("film", before)

    def _set_read_film(self, mode: ProcessMode, roll_id: Optional[str]) -> None:
        """Film Mode *mode* for *roll_id*, or for the open frame in no roll and those beside it with no edit that no
        reading set before. It changes no saved edit and not the settings that a new frame starts from."""
        state, earlier = self.state, self.session.last_batch
        config = with_scanner_positive_default(with_process_mode(state.config, mode), state.current_file_path or "")
        with self.session.recording_batch(tr("Film Mode")) as batch:
            if roll_id is None:
                self._set_loose_film(mode, batch)
                state.config = config
            else:
                state.config = config
                self._push_cards_to_roll(["film"])
                self._keep_film_read(mode, roll_id, batch)
            batch.automatic, batch.earlier = True, earlier
        self._redraw_dotted_thumbnails()
        self._thumbnail_render_announced = False  # it would replace the message, which Undo stands beside
        self.set_status((_FILM_SET if roll_id is None else _ROLL_FILM_SET)[mode], _FILM_SET_MS)

    def _keep_film_read(self, mode: ProcessMode, roll_id: str, batch: FrameBatch) -> None:
        """Reset Roll drops the Film Mode that *batch* gave *roll_id*. Its frames then start from the reading, until Undo."""
        repo, undo_push = self.session.repo, batch.roll_undo
        rolls.mark_film_read(repo, roll_id, mode)

        def undo() -> None:
            rolls.mark_film_read(repo, roll_id)
            if undo_push is not None:
                undo_push()

        batch.roll_undo = undo

    def _set_loose_film(self, mode: ProcessMode, batch: FrameBatch) -> None:
        """Film Mode *mode* for the frames in no roll, as _set_read_film says; none has a saved edit but the open one."""
        repo, state, config_for = self.session.repo, self.state, self.session.config_for_asset
        beside = self._loose_hashes()
        saved = repo.load_file_settings_many(beside)
        fresh = [f for f in state.uploaded_files if f["hash"] in beside and f["hash"] not in {*saved, *state.loose_film}]
        before = {f["hash"]: config_for(f) for f in fresh}
        state.loose_film |= dict.fromkeys(before, mode)
        state.is_dirty |= state.current_file_hash in saved  # that one starts from its edit
        batch.followers = {f["hash"]: (before[f["hash"]], config_for(f)) for f in fresh if f["hash"] != state.current_file_hash}

        def undo() -> None:
            state.loose_film |= dict.fromkeys(beside)
            if state.current_file_hash in beside and (roll_id := self._open_frame_roll()) is not None:
                rolls.mark_film_read(repo, roll_id)  # the roll they were saved as since
            self.session.frames_edited_offscreen.emit(list(batch.followers))

        batch.roll_undo = undo
        self.session.frames_edited_offscreen.emit(list(batch.followers))

    def _redraw_dotted_thumbnails(self) -> None:
        """Draws every thumbnail with a stale dot again; Update Thumbnails Automatically already does when it is on."""
        if not self.state.auto_thumbnail_refresh:
            dotted = self.state.stale_thumbnails
            self.refresh_thumbnails_for([f["hash"] for f in self.state.uploaded_files if asset_thumbnail_key(f) in dotted], announce=False)

    def set_positive_source(self, checked: bool) -> None:
        """Toggles Positive for the active frame, locking the "film" card away from
        the roll the instant it changes and was not already -- same treatment as
        Film Mode, since both live on that one card."""
        if self.state.config.process.process_mode != ProcessMode.E6:
            # The shortcut still reaches the hidden button.
            return
        before = self.state.config
        self.apply_config(with_positive_source(before, checked), persist=True)
        self._lock_roll_card("film", before)

    def set_slide_bw(self, checked: bool) -> None:
        """Toggles B&W for the active Slide, locking the "film" card away from the roll like Positive."""
        if self.state.config.process.process_mode != ProcessMode.E6:
            # The shortcut still reaches the hidden button.
            return
        before = self.state.config
        self.apply_config(with_slide_bw(before, checked), persist=True)
        self._lock_roll_card("film", before)

    def set_source_encoding(self, encoding: str) -> None:
        """Sets the active frame's Source Encoding, locking the "film" card away from the roll
        like Positive: one scanner and one workflow usually make a whole roll."""
        if str(self.state.config.process.source_encoding) == encoding:
            return
        before = self.state.config
        self.apply_config(with_source_encoding(before, encoding), persist=True)
        self._lock_roll_card("film", before)

    def set_roll_default(self, card_key: str, persist: bool = True, readback_metrics: bool = True, **changes) -> None:
        """Edits *card_key* for the active frame alone. A saved edit locks the card while
        the frame differs from the roll and unlocks it when the frame matches it again
        (rolls.settle_card_lock). Only the card's Roll button pushes the value to the roll.

        persist=False (a slider mid-drag) previews on the active frame only; the lock
        follows the saved value, not each intermediate tick.
        """
        before = self.state.config
        self._edit_card(card_key, rolls.ROLL_DEFAULT_FIELDS[card_key][0], persist, readback_metrics, changes)
        if persist:
            self._lock_roll_card(card_key, before)

    def set_fade_white(self, **white) -> None:
        """Store a camera RAW's fade white on the active frame. It is a reading of this frame's
        decode, which no roll holds, so it locks no card."""
        self._edit_card("fade", "process", True, True, white)

    def set_auto_wb(self, on: bool) -> None:
        """The ML AWB switch on the open frame. On is the ML AWB Frame command, off keeps the color sliders."""
        if not on:
            self._edit_card("auto_wb", "process", True, True, {"auto_wb": False})
            return
        if self._auto_wb_can_run([self.state.config], lambda: self.set_auto_wb(True)):
            self.run_auto_wb()
        if not self.state.config.process.auto_wb:
            self.config_updated.emit()  # the switch shows off again, for example until the model is here

    def run_auto_wb(self) -> None:
        """The ML AWB Frame command: the model reads the open frame now, also when ML AWB is on already."""
        config = self.state.config
        if not self.state.current_file_hash or config.process.process_mode != ProcessMode.C41:
            return
        if not self._auto_wb_can_run([config], self.run_auto_wb):
            return
        run_white_model_again()
        self.apply_config(_with_fresh_auto_wb(config, self._film_contrast()), persist=True)
        self.set_status(tr("ML AWB is on for {value}", value=count_of(1, "frame")), 4000)

    def set_auto_wb_strength(self, strength: float, persist: bool = True) -> None:
        unmeasured = invalidate_local_bounds(self.state.config.process)
        self._edit_card("auto_wb", "process", persist, persist, {"auto_wb_strength": strength, **unmeasured})

    def _film_contrast(self) -> Optional[tuple]:
        return film_contrast(self.session.repo.measured_color_bounds())

    def _auto_wb_can_run(self, configs: Iterable[WorkspaceConfig], then: Callable[[], Any]) -> bool:
        """Whether ML AWB can turn on for any of *configs* now. Without the model it offers the download, then runs *then*."""
        if not any(takes_auto_wb(config.process) for config in configs):
            self.set_status(tr("ML AWB can't change this: Lock, a picked Dmax or the roll's average color is on"), 5000)
            return False
        if not white_model_ready():
            self.white_model_needed.emit(then)
            return False
        return True

    def selection_has_color_negative(self) -> bool:
        """Whether ML AWB belongs in a menu for the selected frames, else the open one."""
        current, open_mode = self.state.current_file_hash, self.state.config.process.process_mode
        return any(
            (open_mode if f["hash"] == current else self.session.opening_process_mode(f)) == ProcessMode.C41
            for f in self._reanalyze_targets()
        )

    def selection_auto_wb(self) -> bool:
        """Whether every frame that set_selection_auto_wb acts on has ML AWB on."""
        targets = self._reanalyze_targets()
        edits = self.session.repo.load_file_settings_many([f["hash"] for f in targets])
        edits[self.state.current_file_hash or ""] = self.state.config
        marks = ((edits.get(f["hash"]), f.get("auto_wb")) for f in targets)
        return bool(targets) and all(edit.process.auto_wb if edit is not None else bool(mark and mark[0]) for edit, mark in marks)

    def set_selection_auto_wb(self, on: bool) -> None:
        """ML AWB on the selected frames, else the open one."""
        if not self.session.selection_is_open_frame():
            self.request_batch_auto_wb(on=on, assets=self._reanalyze_targets())
        elif on:
            self.run_auto_wb()
        else:
            self.set_auto_wb(False)

    def request_batch_auto_wb(self, *, on: bool = True, assets: Optional[List[dict]] = None) -> bool:
        """ML AWB off for *assets*, by default every loaded frame, or on: then the model reads every one of them
        again when it next renders, also those that have it on already. True when it did something."""
        frames = {f["hash"]: f for f in (self.state.uploaded_files if assets is None else assets) if f.get("hash")}
        # A split scan's own edit prints nothing; its halves are balanced in Half Frame Mode.
        configs = {h: self._config_for_batch_asset(f) for h, f in frames.items() if self.diptych_pair(f) is None}
        if on and not self._auto_wb_can_run(configs.values(), lambda: self.request_batch_auto_wb(assets=assets)):
            return False
        usable = {h: config for h, config in configs.items() if takes_auto_wb(config.process)}
        changes = [h for h, config in usable.items() if on or config.process.auto_wb]
        if not changes:
            self.set_status(tr("ML AWB is already off"), 3000)
            return False
        mark = (on, self._film_contrast() if on else None)
        if on:
            run_white_model_again()
        with self.session.recording_batch(tr("ML AWB")) as batch:
            before = self._write_auto_wb(dict.fromkeys(changes, mark), fresh=on)
            if before:
                batch.roll_undo = lambda: self._undo_auto_wb_marks(before)
        value, kept = count_of(len(usable), "frame"), len(configs) - len(usable)
        if not on:
            text = tr("ML AWB is off for {value}", value=value)
        elif kept:
            text = tr("ML AWB is on for {value}; {kept} stay as they are", value=value, kept=kept)
        else:
            text = tr("ML AWB is on for {value}", value=value)
        self.set_status(text, 4000)
        return True

    def _write_auto_wb(self, wanted: Dict[str, tuple], fresh: bool = False) -> Dict[str, Optional[tuple]]:
        """Write {hash of a loaded frame: (on, film contrast)}, *fresh* with the color sliders at neutral. A frame with
        no saved edit gets a mark, not an edit, so it still follows the defaults and its first load still checks its
        film. Returns the marks those had before."""
        repo, current = self.session.repo, self.state.current_file_hash
        frames = {f["hash"]: f for f in self.state.uploaded_files if f.get("hash") in wanted}
        configs = {h: self._config_for_batch_asset(f) for h, f in frames.items()}  # first: this can bring in a sidecar's edit
        saved = repo.saved_hashes(list(frames))
        if fresh:  # a color carried over from another photo is no edit yet, and only an edit takes it off
            saved |= {h for h, c in configs.items() if any((c.exposure.wb_cyan, c.exposure.wb_magenta, c.exposure.wb_yellow))}
        before = {h: f.get("auto_wb") for h, f in frames.items() if h != current and h not in saved}
        self.session.store_auto_wb({h: wanted[h] for h in before})
        for h, config in configs.items():
            if h in before:
                continue
            updated = (
                _with_fresh_auto_wb(config, wanted[h][1]) if fresh else replace(config, process=with_auto_wb(config.process, *wanted[h]))
            )
            if h == current:
                self.session.update_config(updated, persist=True)
                self.request_render()
                continue
            if updated == config:
                continue
            self.session.push_external_history(h, config, updated)
            repo.save_file_settings(h, updated, file_path=frames[h]["path"])
        offscreen = [h for h in frames if h != current]
        if offscreen:
            self.session.frames_edited_offscreen.emit(offscreen)
        return before

    def _undo_auto_wb_marks(self, before: Dict[str, Optional[tuple]]) -> int:
        """Undo on the frames that had no saved edit. One opened since has an edit now, so that goes back too."""
        self._write_auto_wb({h: mark or (False, None) for h, mark in before.items()})
        self.session.store_auto_wb(before)
        return len(before)

    def white_model_arrived(self) -> None:
        """The ML AWB model is now on disk: flag metered fallback thumbnails stale and refresh the open frame."""
        if files := list(self.state.uploaded_files):
            self._seed_stale_thumbnails(files, restart=True)
        if self.state.active_roll_id and self.state.auto_roll_average:
            self._background_baseline_timer.start()
        process = self.state.config.process
        if self.state.current_file_hash and process.auto_wb:
            self.config_updated.emit()
            if auto_wb_sets_white(process) and not process.is_local_initialized and self._expected_render_key != self._render_memo_key():
                self.request_render()

    def white_balance_new_frames(self) -> None:
        """With ML AWB New Photos on, turn it on for each loaded frame with no saved edit that has never
        had this done. That is no edit, so the frame still follows the defaults. Without the model the frames wait."""
        if not self.state.auto_wb_new:
            return
        repo = self.session.repo
        loaded = [f["hash"] for f in self.state.uploaded_files if f.get("hash")]
        known = repo.saved_hashes(loaded) | ({self.state.current_file_hash} if self.state.is_dirty else set())
        marked = repo.load_auto_wb_marks([rolls.unforked_hash(h) for h in loaded])
        new = [h for h in loaded if h not in known and rolls.unforked_hash(h) not in marked]
        if not new:
            return
        if not white_model_ready():
            self.white_model_needed.emit(None)
            return
        mark = (True, self._film_contrast())
        self.session.store_auto_wb(dict.fromkeys(new, mark))
        current, new_set = self.state.current_file_hash, set(new)
        self.session.refresh_average_marks(new_set)
        if offscreen := [f for f in self.state.uploaded_files if f.get("hash") in new_set and f.get("hash") != current]:
            self._seed_stale_thumbnails(offscreen)
        if self.state.active_roll_id and self.state.auto_roll_average:
            self._background_baseline_timer.start()
        if current in new_set:  # still loading: its first render would save it without
            config = self.state.config
            self.state.config = replace(config, process=with_auto_wb(config.process, *mark))
            self.config_updated.emit()
            self.request_render()

    def set_orient_after_crop(self, on: bool) -> None:
        if on and not orient_model_available():
            self.config_updated.emit()  # the toggle shows off until the model is here
            self.orient_model_needed.emit(lambda: self.set_crop_settings(autocrop_orient=True))
            return
        self.set_crop_settings(autocrop_orient=on)

    def set_crop_settings(self, persist: bool = True, readback_metrics: bool = True, **changes) -> None:
        """Auto Crop's detection settings on the active frame. A change re-detects the crop
        through its detection key."""
        if self.refuse_crop_edit():
            return
        self._edit_card("autocrop", "geometry", persist, readback_metrics, changes)

    def _edit_card(self, card_key: str, section_name: str, persist: bool, readback_metrics: bool, changes: dict) -> None:
        """A card edit on the active frame. Preview ticks (persist=False) keep the cached
        bounds; the settled value drops them once if any tick moved a meter input."""
        section = getattr(self.state.config, section_name)
        moves_meter = any(name in BOUNDS_INPUT_FIELDS and value != getattr(section, name) for name, value in changes.items())
        previewed = card_key in self._previewed_meter_cards
        if not persist and moves_meter:
            self._previewed_meter_cards.add(card_key)
        elif persist:
            self._previewed_meter_cards.discard(card_key)
        new_config = replace(self.state.config, **{section_name: replace(section, **changes)})
        if persist and (moves_meter or previewed):
            new_config = replace(new_config, process=replace(new_config.process, **invalidate_local_bounds(new_config.process)))
        self.apply_config(new_config, persist=persist, readback_metrics=readback_metrics)

    def apply_roll_card(self, card_key: str) -> int:
        """One card's Roll button: pushes just that card, leaving every other diverged
        card marked."""
        return self._push_cards_to_roll([card_key] if self.roll_card_locked(card_key) else [])

    def _push_cards_to_roll(self, pushed: List[str]) -> int:
        roll_id = self.state.active_roll_id
        if roll_id is None or not pushed:
            self.set_status(_NOTHING_TO_APPLY, 2500)
            return 0
        repo = self.session.repo
        frame_hash = rolls.unforked_hash(self.state.current_file_hash)
        # Only the fields this push writes, so an undo leaves every later roll default alone.
        names = {name for card in pushed for name in rolls.card_fields(card)}
        snapshot = rolls.roll_fields_snapshot(repo, roll_id, names)
        locked = rolls.frame_override_cards(repo, roll_id, frame_hash)
        baselines = {card: rolls.frame_baseline(repo, roll_id, frame_hash, card) if card in locked else None for card in pushed}
        film_before = self._film_followers(roll_id) if "film" in pushed else {}
        with self.session.recording_batch(tr("Apply to Roll")) as batch:
            for card_key in pushed:
                rolls.set_roll_defaults(repo, roll_id, **self._card_values(self.state.config, card_key))
                rolls.set_frame_override(repo, roll_id, frame_hash, card_key, False)
            batch.followers = {h: (was, self.session.config_for_asset(asset)) for h, (asset, was) in film_before.items()}
            self._restore_chroma_leaving_mono(film_before)
            batch.rows = repo.load_file_settings_many(list(film_before))
            batch.roll_undo = lambda: self._restore_roll_push(roll_id, frame_hash, baselines, snapshot)
        self._roll_defaults_changed(roll_id, set(pushed))
        self._report_roll_push(roll_id, set(pushed), self._roll_card_names(pushed))
        return len(set(pushed))

    def _film_followers(self, roll_id: str) -> Dict[str, tuple]:
        """hash -> (asset, effective config) for every loaded frame but the open one that follows *roll_id*'s film card."""
        repo, current = self.session.repo, self.state.current_file_hash
        return {
            f["hash"]: (f, self.session.config_for_asset(f))
            for f in self.state.uploaded_files
            if f["hash"] != current and "film" not in rolls.frame_override_cards(repo, roll_id, rolls.unforked_hash(f["hash"]))
        }

    def _restore_chroma_leaving_mono(self, before: Dict[str, tuple]) -> None:
        """chroma_for_mono on each frame a Film Mode push takes out of black and white. The push
        changes only the roll's default, so with_process_mode never runs on these frames.
        _roll_defaults_changed flags them for a new thumbnail."""
        for file_hash, (asset, was) in before.items():
            now = self.session.config_for_asset(asset)
            saturation = chroma_for_mono(is_mono(was.process), is_mono(now.process), now.lab.saturation)
            if saturation == now.lab.saturation:
                continue
            saved = self.session.repo.load_file_settings(file_hash) or now
            updated = replace(saved, lab=replace(saved.lab, saturation=saturation))
            self.session.push_external_history(file_hash, saved, updated)
            self.session.repo.save_file_settings(file_hash, updated, file_path=asset["path"])

    def _frames_keeping_own(self, roll_id: str, cards: set) -> int:
        """Loaded frames locked on any of *cards*: a push to the roll does not reach them."""
        entry = rolls.roll_for_id(self.session.repo, roll_id) or {}
        overrides = entry.get("frame_overrides", {})
        return sum(1 for f in self.state.uploaded_files if cards & set(overrides.get(rolls.unforked_hash(f["hash"]), ())))

    def _report_roll_push(self, roll_id: str, cards: set, names: str) -> None:
        message = tr("Applied to the roll: {value}", value=names)
        own = self._frames_keeping_own(roll_id, cards)
        if own:
            message = tr("{message}. Frames that keep their own value: {count}", message=message, count=own)
        self.set_status(message, 5000 if own else 3000)

    def _restore_roll_push(self, roll_id: str, frame_hash: str, baselines: dict, snapshot: dict) -> None:
        """Gives the roll back the values a push replaced; the frame that pushed keeps its own again.
        *baselines* maps each pushed card to the pre-lock values its lock held, or None where it had no lock."""
        repo = self.session.repo
        pushed = tuple(baselines)
        rolls.restore_roll_fields(repo, roll_id, snapshot)
        for card_key, baseline in baselines.items():
            rolls.set_frame_override(repo, roll_id, frame_hash, card_key, baseline is not None, baseline=baseline)
        self._roll_defaults_changed(roll_id, set(pushed))
        # The open frame follows the roll on these cards unless it is the one that pushed.
        idx = self.state.selected_file_idx
        if roll_id == self.state.active_roll_id and 0 <= idx < len(self.state.uploaded_files):
            if rolls.unforked_hash(self.state.current_file_hash) != frame_hash:
                self.apply_config(self.session.config_for_asset(self.state.uploaded_files[idx]), persist=False)

    def can_undo_batch(self) -> bool:
        return self.session.last_batch is not None

    def undo_last_batch(self) -> None:
        batch = self.session.last_batch
        if batch is None:
            self.set_status(tr("Nothing to undo: no change to several frames since your last edit."), 2500)
            return
        moved, kept = self.session.undo_last_batch()
        self.request_render()
        if batch.automatic:
            # A frame that follows moves without a write of its own.
            moved = len(batch.after) + sum(before.process != after.process for before, after in batch.followers.values()) - kept
            self._redraw_dotted_thumbnails()
        if kept:
            message = tr(
                "Undid {label}: {value}. Frames that keep a later change: {count}",
                label=batch.label,
                value=count_of(moved, "frame"),
                count=kept,
            )
            self.set_status(message, 5000)
        else:
            self.set_status(tr("Undid {label}: {value}", label=batch.label, value=count_of(moved, "frame")), 3000)

    def _roll_card_names(self, cards) -> str:
        return ", ".join(dict.fromkeys(self._ROLL_CARD_LABELS[k] for k in self._ROLL_CARDS if k in cards))

    def _roll_defaults_changed(self, roll_id: str, touched: set) -> None:
        """Every other frame that follows the roll on a touched card shows a new look."""
        # Metadata cards do not reach the pixels. A frame locked on every other touched
        # card keeps its own values, so its thumbnail holds.
        rendered = {k for k in touched if rolls.ROLL_DEFAULT_FIELDS[k][0] != "metadata"}
        active_hash = self.state.current_file_hash
        changed_hashes = []
        for f in self.state.uploaded_files:
            file_hash = f.get("hash")
            if file_hash == active_hash:
                continue
            if rendered <= rolls.frame_override_cards(self.session.repo, roll_id, rolls.unforked_hash(file_hash)):
                continue
            self.state.stale_thumbnails.add(asset_thumbnail_key(f))
            changed_hashes.append(file_hash)
        self.session.asset_model.refresh()
        self.config_updated.emit()
        if changed_hashes:
            self.session.frames_edited_offscreen.emit(changed_hashes)

    def _fade_roll_frames(self) -> List[dict]:
        """The slides Estimate Roll reads: the selected frames when more than one is selected, else every
        visible frame of the roll."""
        state = self.state
        picked = [state.uploaded_files[i] for i in state.selected_indices if 0 <= i < len(state.uploaded_files)]
        frames = picked if len(picked) > 1 else [state.uploaded_files[i] for i in self.session.asset_model.visible_actual_indices_ordered()]
        return [f for f in frames if self._is_slide(f)]

    def _is_slide(self, asset: dict) -> bool:
        return render_path(self._config_for_batch_asset(asset).process) is not RenderPath.PRINT

    def estimate_fade_roll(self) -> None:
        """Estimate Roll: reads each slide of the roll (or the selection), pools one set of fade values and
        gives them to the roll."""
        if self._roll_needed(tr("Open or save a roll to estimate it.")) or self._batch_busy(tr("Estimate Roll")):
            return
        conf = self.state.config.process
        if render_path(conf) is RenderPath.PRINT:
            return
        frames = self._fade_roll_frames()
        if len(frames) < ROLL_MIN_FRAMES:
            self.fade_roll_hint.emit(tr("Estimate Roll needs at least three slides."), "", "")
            return
        if self._begin_batch("fade_roll", tr("Estimating the roll"), abortable=True) is None:
            return
        self._fade_roll_target = self.state.active_roll_id
        self.fade_roll_requested.emit(
            FadeRollTask(
                frames=[(f, self._config_for_batch_asset(f)) for f in frames],
                workspace_color_space=self.state.workspace_color_space,
            )
        )

    def _on_fade_roll_progress(self, current: int, total: int, name: str) -> None:
        self.set_status(tr("Estimating {current}/{total}: {name}…", current=current, total=total, name=name))
        self.status_progress_requested.emit(current, total)
        self.batch_progress.emit(current, total, name)

    def _on_fade_roll_error(self, message: str) -> None:
        self._on_batch_error("fade_roll")
        self._report_worker_error(tr("Estimate Roll"), message)

    def _on_fade_roll_finished(self, result: FadeRollResult) -> None:
        # The result belongs to the roll it was read from.
        if self._fade_roll_target != self.state.active_roll_id:
            self._on_batch_cancelled("fade_roll")
            return
        self._end_batch("fade_roll")
        if not result.changes:
            self.fade_roll_hint.emit(result.reason, "", "")
            return
        hint = tr("Estimated from {counted} of {read} slides.", counted=result.counted, read=result.read + len(result.unread))
        details = []
        if result.outliers:
            hint += " " + tr("Left out: {count}.", count=len(result.outliers))
            details.append(tr("Left out: {names}.", names=", ".join(result.outliers)))
        if result.no_grays:
            hint += " " + tr("No clear grays: {count}.", count=len(result.no_grays))
            details.append(tr("No clear grays: {names}.", names=", ".join(result.no_grays)))
        if result.unread:
            hint += " " + tr("Not read: {count}.", count=len(result.unread))
            details.append(tr("Not read: {names}.", names=", ".join(result.unread)))
        if result.changes.get("fade_auto_red"):
            hint += " " + tr("Restore Range on.")
        pick = result.crossover
        suggestion = tr("Try the crossover from {name}.", name=pick.key) if pick is not None and pick.clear else ""
        self._apply_fade_roll(dict(result.changes), hint, suggestion, "\n".join(details))

    def roll_survivals(self) -> dict:
        """The survivals and shift the open frame's roll holds, {} for the fields it has none of."""
        roll_id = self._open_frame_roll()
        defaults = {} if roll_id is None else rolls.roll_defaults(self.session.repo, roll_id)
        names = ("fade_ratio_r", "fade_ratio_g", "fade_ratio_b", "fade_density_shift")
        return {n: defaults[n] for n in names if n in defaults}

    def share_crossover(self, table: tuple, space: str) -> None:
        """Gives the open frame and the roll *table*, measured on this frame, at the frame's Crossover
        strength. A frame locked on the Fade card keeps its own; one undo gives the roll its values back."""
        roll_id = self._open_frame_roll()
        conf = self.state.config.process
        idx = self.state.selected_file_idx
        if roll_id is None or not 0 <= idx < len(self.state.uploaded_files):
            self.set_status(_NOTHING_TO_APPLY, 2500)
            return
        repo = self.session.repo
        fields = {"fade_crossover_table": table, "fade_crossover": conf.fade_crossover, "fade_crossover_space": space}
        undo = self._fade_roll_undo(roll_id, set(fields))
        with self.session.recording_batch(tr("Share Crossover")) as batch:
            rolls.set_roll_defaults(repo, roll_id, **fields)
            rolls.set_roll_crossover_source(repo, roll_id, self.state.uploaded_files[idx].get("name", ""), table)
            self.set_roll_default("fade", **fields)
            batch.roll_undo = undo
        self._roll_defaults_changed(roll_id, {"fade"})
        self._report_roll_push(roll_id, {"fade"}, tr("Crossover"))

    def _fade_roll_undo(self, roll_id: str, names: set, clear_hint: bool = False) -> Callable[[], None]:
        """The undo of a write of the roll's *names* fields: the roll gets its values back. *clear_hint* also
        takes the roll hint off the card."""
        repo = self.session.repo
        snapshot = rolls.roll_fields_snapshot(repo, roll_id, names)

        def undo() -> None:
            rolls.restore_roll_fields(repo, roll_id, snapshot)
            self._roll_defaults_changed(roll_id, {"fade"})
            if clear_hint:
                self.fade_roll_hint.emit("", "", "")

        return undo

    def _apply_fade_roll(self, changes: dict, hint: str, suggestion: str = "", details: str = "") -> None:
        """Gives the roll and every slide on it *changes*, and only those: a frame locked on the Fade card
        takes them into its own edit, so its crossover and Gray Mix stay. One undo takes it all back."""
        roll_id = self.state.active_roll_id
        if roll_id is None:
            return
        repo = self.session.repo

        current = self.state.current_file_hash
        frames = [f for f in self.state.uploaded_files if rolls.frame_roll(repo, roll_id, f) == roll_id and self._is_slide(f)]
        others = [f for f in frames if f.get("hash") != current]
        undo = self._fade_roll_undo(roll_id, set(changes), clear_hint=True)
        with self.session.recording_batch(tr("Estimate Roll")) as batch:
            rolls.set_roll_defaults(repo, roll_id, **changes)
            if len(others) < len(frames):
                self.set_roll_default("fade", **changes)
            written = self.session.write_frame_fields(others, "process", changes)
            batch.roll_undo = undo
        self._roll_defaults_changed(roll_id, {"fade"})
        if written:
            self.session.frames_edited_offscreen.emit(written)
        self.fade_roll_hint.emit(hint, suggestion, details)

    def set_card_scope(self, card_key: Union[str, tuple], scope: str) -> None:
        """A Roll-tab card's scope pair: Roll gives the roll this frame's value for that
        card, Frame pins the card here. The one click each button performs. A tuple is
        one section driving several cards (Optics), pushed in one go."""
        keys = (card_key,) if isinstance(card_key, str) else card_key
        if scope == "roll":
            self._push_cards_to_roll([k for k in keys if self.roll_card_locked(k)])
        else:
            for key in keys:
                self.set_roll_card_locked(key, True)

    def sync_metadata_card_locks(self, before: Optional[WorkspaceConfig] = None) -> None:
        """Re-reads every Metadata card's lock after a write that touched several at once.
        The Metadata panel commits its fields in one go rather than control by control, so
        no single edit knows which cards it moved."""
        self.sync_roll_card_locks(self.METADATA_CARDS, before)

    def sync_roll_card_locks(self, card_keys: Collection[str], before: Optional[WorkspaceConfig] = None) -> None:
        """Locks each of *card_keys* where the active frame now differs from the roll, and
        unlocks it where it matches again. *before* is the config ahead of the write."""
        for card_key in card_keys:
            self._lock_roll_card(card_key, before)

    def roll_revert_cards(self, card_keys: Collection[str]) -> Set[str]:
        """Which of *card_keys* the active frame can reset to the roll: a Roll-tab card it has
        locked while the roll holds a value for it. Empty with no active roll."""
        roll_id = self.state.active_roll_id
        if roll_id is None or not self.state.current_file_hash:
            return set()
        defaults = rolls.roll_defaults(self.session.repo, roll_id)
        locked = self.locked_roll_cards()
        return {
            key
            for key in card_keys
            if key in rolls.ROLL_DEFAULT_FIELDS and key in locked and any(f in defaults for f in rolls.card_fields(key))
        }

    def revert_to_roll(self, card_keys: Collection[str]) -> int:
        """Resets *card_keys* on the active frame to the roll, as one edit and one undo
        step: each card rejoins the roll and takes its values. Returns how many cards moved."""
        available = self.roll_revert_cards(card_keys)
        cards = [k for k in dict.fromkeys(card_keys) if k in available]
        if not cards:
            return 0
        roll_id = self.state.active_roll_id
        file_hash = rolls.unforked_hash(self.state.current_file_hash)
        defaults = rolls.roll_defaults(self.session.repo, roll_id)
        config = self.state.config
        for key in cards:
            config = self._with_roll_card(config, key, defaults)
            rolls.set_frame_override(self.session.repo, roll_id, file_hash, key, False)
        if all(key in self.METADATA_CARDS for key in cards):
            # Metadata never reaches the pixels.
            self.session.update_config(config, persist=True, render=False)
        else:
            self.apply_config(config, persist=True)
        self.config_updated.emit()
        self.set_status(tr("Reset to the roll: {value}", value=self._roll_card_names(cards)), 3000)
        return len(cards)

    def can_revert_frame_to_roll(self) -> bool:
        return bool(self.roll_revert_cards(self._ROLL_CARDS))

    def revert_frame_to_roll(self) -> int:
        """Reset to Roll Settings: every card on the active frame that differs from the roll."""
        return self.revert_to_roll(self._ROLL_CARDS)

    def _with_roll_card(self, config: WorkspaceConfig, card_key: str, defaults: dict) -> WorkspaceConfig:
        """*config* with *card_key* holding the roll's value for every field the roll has
        set, through the side effects a hand edit of that card carries."""
        defaults = rolls.frame_roll_defaults(defaults, config.process)
        values = {f: rolls.config_value(defaults[f]) for f in rolls.card_fields(card_key) if f in defaults}
        if card_key == "film":
            return with_film_fields(config, values)
        config = self._with_card_values(config, card_key, values)
        if card_key == "baseline":
            file_hash = rolls.unforked_hash(self.state.current_file_hash)
            config = rolls.resolve_roll_baseline(self.session.repo, self.state.active_roll_id, file_hash, config)
        return config

    def set_roll_card_locked(self, card_key: str, locked: bool) -> None:
        """Lock or unlock one Roll-tab card for the active frame, within the active
        roll. Locking seeds the frame's own saved row with whatever is currently in
        effect (the roll's default, most likely), so nothing appears to jump the
        moment it stops following the roll; unlocking drops the flag and the roll's
        current value takes over immediately. No-op with no active roll."""
        roll_id = self.state.active_roll_id
        if roll_id is None or not self.state.current_file_hash:
            return
        baseline = {}
        if locked:
            frozen = self._card_values(self.state.config, card_key)
            self.session.update_config(self._with_card_values(self.state.config, card_key, frozen), persist=True, render=False)
            baseline = self._roll_baseline(self.state.config, card_key, rolls.roll_defaults(self.session.repo, roll_id))
        file_hash = rolls.unforked_hash(self.state.current_file_hash)
        rolls.set_frame_override(self.session.repo, roll_id, file_hash, card_key, locked, baseline=baseline)
        if not locked:
            asset = self.state.uploaded_files[self.state.selected_file_idx]
            self.apply_config(self.session.config_for_asset(asset), persist=False)

    def reanalyze_current_file(self) -> None:
        """
        Clears cached local floors and forces a fresh analysis render.
        """
        new_process = replace(
            self.state.config.process,
            **invalidate_local_bounds(self.state.config.process),
        )
        self.session.update_config(replace(self.state.config, process=new_process), record_history=False)
        self.request_render()

    def set_active_flatfield_profile(self, profile_id: str, remember: bool = False) -> None:
        """
        Sets the Flat Field card's profile on the current frame like any other roll card (an
        empty ``profile_id`` clears it), and makes it the profile a camera frame that names none
        takes. A film scanner frame leaves that one as it is, unless *remember* is set.
        """
        from negpy.services.assets.flatfield import FlatFieldProfiles

        if remember or not self.session.film_scanner_file(self.state.current_file_path or ""):
            self.session.repo.save_global_setting("flatfield_active_profile", profile_id or "")
        prof = FlatFieldProfiles.get(profile_id) if profile_id else None
        pid = prof.id if prof else ""
        self.set_roll_default("flatfield", profile_id=pid, apply=bool(pid))

    def save_flatfield_profile(self, name: str, path: str, remember: bool = False) -> None:
        """
        Bakes a reference image into a named flat-field profile and makes it active.
        """
        from negpy.services.assets.flatfield import FlatFieldProfiles

        from negpy.features.flatfield.logic import UNEVEN_LIMIT

        baked = FlatFieldProfiles.create_checked(name, path)
        if baked is None:
            self.set_status(tr("Flat Field: could not read that reference image"), 3000, kind="error")
            return
        profile_id, check = baked
        self.set_active_flatfield_profile(profile_id, remember=remember)
        if check.clipped:
            self.set_status(
                tr("Flat Field profile '{name}' saved, but the reference is clipped: shoot it darker to correct the falloff", name=name),
                8000,
                kind="warning",
            )
        elif check.spread > UNEVEN_LIMIT:
            self.set_status(
                tr(
                    "Flat Field profile '{name}' saved, but it corrects its own reference only to ±{spread:.0%}: look for a carrier edge, dust or a hot spot in the reference",
                    name=name,
                    spread=check.spread,
                ),
                8000,
                kind="warning",
            )
        else:
            self.set_status(tr("Flat Field profile '{name}' saved, even to ±{spread:.1%}", name=name, spread=check.spread), 3000)

    def delete_flatfield_profile(self, profile_id: str) -> None:
        """
        Removes a flat-field profile. The current frame, if it used it, takes the last chosen
        profile, as a frame loaded with a missing profile does.
        """
        from negpy.features.flatfield.logic import invalidate_gain
        from negpy.services.assets.flatfield import FlatFieldProfiles

        if not profile_id:
            return
        FlatFieldProfiles.delete(profile_id)
        invalidate_gain(profile_id)
        active = self.session.repo.get_global_setting("flatfield_active_profile") or ""
        if active == profile_id:
            self.set_active_flatfield_profile("", remember=True)
        elif self.state.config.flatfield.profile_id == profile_id:
            self.set_roll_default("flatfield", profile_id=active if active and FlatFieldProfiles.get(active) else "")

    def load_gear_library(self):
        from negpy.services.assets.gear import GearProfiles

        return GearProfiles.load_library()

    def save_gear_library(self, library) -> None:
        from negpy.services.assets.gear import GearProfiles

        GearProfiles.save_library(library)

    def set_flatfield_enabled(self, enabled: bool) -> None:
        """
        Toggles flat-field correction on the Flat Field card, locking it away from the
        roll the instant it diverges, like any other roll card.
        """
        self.set_roll_default("flatfield", apply=enabled)

    # ── Scanner integration ───────────────────────────────────────────

    def request_scan_devices(self) -> None:
        """Request device enumeration on the scan worker thread."""
        self.scan_devices_requested.emit()

    def set_scan_backend(self, backend_id: str) -> None:
        """Route the chosen scanner backend to the worker thread."""
        self.scan_backend_requested.emit(backend_id)

    def start_scan(self, req: ScanRequest) -> None:
        """Start a scan. The UI connects to scan signals for state updates."""
        self.scan_worker.prepare_scan()
        self._scan_as_roll = req.as_roll
        self._scan_roll_name = req.roll_name
        self._scan_film = (req.film_type, req.params.film_format)
        self.scan_started.emit()
        self.scan_requested.emit(req)

    def start_batch(self, req: BatchRequest) -> None:
        """Start a frame-range batch scan over a roll/strip feeder."""
        self.scan_worker.prepare_scan()
        self._scan_as_roll = req.as_roll
        self._scan_roll_name = req.roll_name
        self._scan_film = (req.film_type, req.params.film_format)
        self._batch_frame_selected = False
        self.scan_started.emit()
        self.scan_batch_requested.emit(req)

    def start_roll_preview(self, req: RollPreviewRequest) -> None:
        """Preview strip slots (results via scan_roll_preview_ready, then
        scan_roll_preview_finished). No scan_started — preview is dialog-local."""
        self.scan_worker.prepare_scan()
        self.scan_roll_preview_requested.emit(req)

    def start_prescan(self, req: PrescanRequest) -> None:
        """Low-DPI full-window colour preview for crop setup (dialog-local)."""
        self.scan_worker.prepare_scan()
        self.scan_prescan_requested.emit(req)

    def start_meter(self, req: MeterRequest) -> None:
        """Meter one frame for the exposure lock (results via scan_exposure_metered)."""
        self.scan_worker.prepare_scan()
        self.scan_meter_requested.emit(req)

    def eject_scanner(self, device_id: str) -> None:
        """Trigger the scanner's eject action on the worker thread."""
        self.scan_eject_requested.emit(device_id)

    def calibrate_scanner(self, device_id: str) -> None:
        """Measure the scanner's shading correction again on the worker thread."""
        self.scan_calibrate_requested.emit(device_id)

    def poll_scanner_media(self, device_id: str) -> None:
        """Ask on the worker thread whether film is loaded (result via scan_media_polled)."""
        self.scan_media_poll_requested.emit(device_id)

    def poll_scanner_button(self, device_id: str) -> None:
        """Ask on the worker thread whether a scanner button is held (result via scan_button_polled)."""
        self.scan_button_poll_requested.emit(device_id)

    def cancel_scan(self) -> None:
        self.scan_worker.cancel()

    def start_new_roll(self, plan: "new_roll.NewRollPlan") -> None:
        """Save *plan* for the roll the next scan creates, and empty the Film Strip. The open roll
        stays in the Library."""
        repo = self.session.repo
        new_roll.save_plan(repo, plan)
        repo.save_global_setting("scan_setup", {"light": plan.settings.light})
        self.session.save_open_frame()
        self.session.clear_files()
        self._announce_roll_modes(None)
        self.new_roll_changed.emit()
        self.config_updated.emit()

    def update_started_roll(self, roll_id: str, plan: "new_roll.NewRollPlan") -> None:
        """Give a roll that New Roll started changed choices. Film and metadata reach every frame that
        follows the roll; the frame seed reaches the frames with no saved edit. Opening a frame saves one."""
        repo = self.session.repo
        before = new_roll.current_plan(repo, roll_id)
        new_roll.save_settings(repo, plan.settings)
        repo.save_global_setting("scan_setup", {"light": plan.settings.light})
        self.session.save_open_frame()
        cards = new_roll.write_to_roll(repo, roll_id, plan, before)
        if roll_id == self.state.active_roll_id:
            # The frame seed changes the look of the unopened frames, which lock no card.
            self._roll_defaults_changed(roll_id, cards | {"film"})
            idx = self.state.selected_file_idx
            if self.state.current_file_hash and 0 <= idx < len(self.state.uploaded_files):
                # Opened again, not written: an unedited frame must stay without an edit of its own.
                self.session.select_file(idx, selection_override=list(self.state.selected_indices))
            self._on_auto_orient_new_changed()
        self.new_roll_changed.emit()
        self.config_updated.emit()

    def drop_new_roll_plan(self) -> None:
        new_roll.drop_plan(self.session.repo)
        self.new_roll_changed.emit()

    def _name_scan_setups(self, paths: List[str], setup: "scan_setups.ScanSetup") -> None:
        """Hold *setup* for *paths* until discovery hashes them and stores it."""
        for path in paths:
            self.session.pending_scan_setups[os.path.normcase(os.path.abspath(path))] = setup

    def _scanner_setup(self) -> "scan_setups.ScanSetup":
        return scan_setups.rig(scan_setups.SCANNER, scan_setups.default_light(self.session.repo), scan_setups.ORIGIN_SCAN)

    def _on_scan_finished(self, path: str) -> None:
        """Auto-add scanned file to NegPy file list and select it."""
        self.scan_finished.emit(path)
        self._name_scan_setups([path], self._scanner_setup())
        self._record_scan_facts(path, None)
        self._discover_scanned([path], path, self._scan_as_roll)

    def _on_scan_frame_done(self, frame: int, path: str) -> None:
        """Only a batch's first frame takes the selection."""
        self.scan_frame_done.emit(frame, path)
        self._name_scan_setups([path], self._scanner_setup())
        self._record_scan_facts(path, frame)
        self._discover_scanned([path], path, self._scan_as_roll, select=not self._batch_frame_selected)
        self._batch_frame_selected = True

    def _record_scan_facts(self, path: str, frame: Optional[int]) -> None:
        """Record what a scanned file's name does not carry. A One Roll frame takes the Library
        roll's name at export, so it records no roll name, and a rename still reaches it. A roll
        this scan creates takes the scan's film type; an existing roll keeps its Film card."""
        roll = "" if self._scan_as_roll else self._scan_roll_name
        film_type, film_format = self._scan_film
        record_capture_facts(self.session.repo, path, roll, frame, film_type, film_format)
        mode = scan_process_mode(film_type)
        folder = os.path.dirname(path)
        # A waiting New Roll plan holds the film, and _discover_scanned gives it to the roll this scan creates.
        waiting = new_roll.load_plan(self.session.repo) is not None
        if self._scan_as_roll and mode is not None and not waiting and rolls.folder_roll_id_for_path(self.session.repo, folder) is None:
            roll_id = rolls.recognize_folder(self.session.repo, folder)
            config = with_scanner_positive_default(with_process_mode(DEFAULT_WORKSPACE_CONFIG, mode), path)
            self._set_roll_cards(roll_id, config, process_mode=mode, positive_source=config.process.positive_source)

    def _on_scan_batch_finished(self, paths: list) -> None:
        self.scan_batch_finished.emit(paths)

    def _discover_scanned(
        self, paths: List[str], selected: str, as_roll: bool, triplet: Optional[dict] = None, select: bool = True
    ) -> None:
        """With *as_roll* the folder opens as a roll before discovery, which is when Half Frame splits.
        Without it, an open roll that *selected* is not in closes first: every loaded frame takes the
        open roll's settings, and a virtual roll gains the files added to it."""
        repo = self.session.repo
        open_roll = self.state.active_roll_id
        own_rolls = (rolls.folder_roll_id_for_path(repo, os.path.dirname(selected)), *rolls.rolls_containing_path(repo, selected))
        if not as_roll and open_roll and open_roll not in own_rolls:
            self.state.active_roll_id = None
            self._announce_roll_modes(None)
            self.request_asset_discovery(
                paths,
                auto_open=True,
                replace_existing=True,
                reselect_path=selected if select else self.state.current_file_path,
                restore_triplets=triplet,
            )
            return
        if as_roll:
            folder = os.path.dirname(selected)
            roll_id = new_roll.open_scan_roll(repo, folder, scan_setups.SCANNER)
            if roll_id != self.state.active_roll_id:
                self.new_roll_changed.emit()
                self.state.active_roll_id = roll_id
                self._announce_roll_modes(roll_id)
                self._register_library_roots([folder])
                self.library_cleared.emit()
                self.request_asset_discovery(
                    [folder],
                    auto_open=True,
                    replace_existing=True,
                    reselect_path=selected if select else self.state.current_file_path,
                    restore_triplets=triplet,
                )
                return
        if select:
            self._pending_scanned_file = selected
        self.request_asset_discovery(paths, restore_triplets=triplet)

    # ── Stitch (multi-part scan composite) ─────────────────────────────

    def request_stitch_selected(self) -> None:
        """Register the selected frames into one stitched composite asset."""
        if self._batch_busy(tr("Stitch")):
            return
        files = [self.state.uploaded_files[i] for i in sorted(set(self.state.selected_indices)) if 0 <= i < len(self.state.uploaded_files)]
        by_path = {f["path"]: f for f in files}  # half-frame assets share a path
        ordered = sorted(by_path.values(), key=lambda f: os.path.basename(f["path"]).lower())
        if len(ordered) < 2:
            self.set_status(tr("Select two or more frames to stitch"), 4000)
            return
        if any(f.get("stitch_paths") for f in ordered):
            self.set_status(tr("Stitching an already-stitched frame is not supported"), 4000)
            return
        if self._begin_batch("stitch", tr("Stitching frames"), abortable=True) is None:
            return
        self.stitch_requested.emit(
            StitchTask(
                files=tuple(dict(f) for f in ordered),
                params_by_path={f["path"]: self._batch_params_for(f) for f in ordered},
            )
        )

    def _on_stitch_registered(self, payload: dict) -> None:
        self._end_batch("stitch")
        files = payload["files"]
        part_paths = [f["path"] for f in files]
        triplets = tuple((f.get("green_path") or "", f.get("blue_path") or "") for f in files)
        composite = {
            "name": stitch_name(part_paths),
            "path": part_paths[0],
            "hash": stitch_hash([f["hash"] for f in files]),
            "stitch_paths": tuple(part_paths[1:]),
            "stitch_transforms": payload["transforms"],
            "stitch_canvas": payload["canvas"],
            "stitch_sizes": payload["sizes"],
            "stitch_triplets": triplets,
            "stitch_align": bool(files[0].get("align", True)),
            "stitch_k1": float(payload.get("k1", 0.0)),
            # Same inheritance as a merge: a composite's fresh hash would otherwise take
            # the stale sticky mode rather than the parts' own.
            "process_mode": self._composite_process_mode(files),
        }
        if all(triplets[0]):
            # Thumbnail decode and the sensor-unmix skip read the primary's pair from here.
            composite.update(green_path=triplets[0][0], blue_path=triplets[0][1], align=composite["stitch_align"])
        wanted = set(part_paths)
        indices = [i for i, f in enumerate(self.state.uploaded_files) if f["path"] in wanted]
        self.session.inherit_scan_setup(composite, files[0])
        self.session.apply_composite(indices, composite)
        self._queue_first_look()
        self.set_status(tr("Stitched {value}", value=count_of(len(files), "frame")), 4000)
        # The composite bypasses asset discovery, so nothing else queues its thumbnail.
        self.generate_missing_thumbnails()

    def _queue_first_look(self) -> None:
        """A new composite or an unsplit scan bypasses asset discovery, which would queue its first look."""
        self._note_unseen_frames()
        self.white_balance_new_frames()
        self._background_baseline_timer.start()

    def _on_stitch_cancelled(self) -> None:
        self._on_batch_cancelled("stitch")

    def _on_stitch_error(self, message: str) -> None:
        self._end_batch("stitch")
        self.set_status(message, 6000, kind="error")

    def frame_merge_plan(self, indices: Optional[list[int]] = None) -> tuple[list[int], list[str]]:
        """Film Strip indices Merge to TIFF Negative can merge, and a reason line per refused frame.
        None for *indices* means every frame."""
        scope = range(len(self.state.uploaded_files)) if indices is None else indices
        mergeable: list[int] = []
        skipped: list[str] = []
        for i in scope:
            if not (0 <= i < len(self.state.uploaded_files)):
                continue
            f = self.state.uploaded_files[i]
            kind = composite_kind(f)
            if not kind:
                continue
            # Before the kind test: a triplet half reads as "rgb", and two halves share one path.
            if f.get("half"):
                skipped.append(tr("{name}: a half-frame scan cannot merge", name=f["name"]))
            elif kind == "hdr":
                skipped.append(tr("{name}: a bracket would lose its shadow detail in a TIFF", name=f["name"]))
            elif kind not in MERGEABLE_KINDS:
                skipped.append(tr("{name}: a diptych cannot merge", name=f["name"]))
            elif not can_merge(f, kind):
                skipped.append(tr("{name}: a source file is missing or not a camera RAW", name=f["name"]))
            elif needs_camera_matrix(self._batch_params_for(f)):
                skipped.append(tr("{name}: a TIFF cannot carry a slide's camera color matrix", name=f["name"]))
            elif not describes_a_merge(f["path"], self._batch_params_for(f)):
                skipped.append(tr("{name}: this source format cannot merge", name=f["name"]))
            else:
                mergeable.append(i)
        return mergeable, skipped

    def move_frames_to_trash(self, indices: list[int]) -> None:
        """Move each plain frame's file, its sidecar and its infrared RAW to the Trash and unload it. A file the
        Trash refuses stays loaded. Edits stay in the database, so a restored file finds its edit."""
        frames = [(i, self.state.uploaded_files[i]) for i in indices if 0 <= i < len(self.state.uploaded_files)]
        if not frames or any(composite_kind(f) for _, f in frames):
            return
        self._save_active_edit()
        trashed: list[int] = []
        errors: list[str] = []
        for i, f in frames:
            path = f["path"]
            if os.path.exists(path) and (error := move_to_trash(path)):
                errors.append(error)
                logger.warning("Move to Trash could not move %s: %s", path, error)
                continue
            for companion in (sidecar_path_for(path), camera_ir_path(path)):
                if companion and os.path.exists(companion) and (error := move_to_trash(companion)):
                    errors.append(error)
                    logger.warning("Move to Trash could not move the companion %s: %s", companion, error)
            trashed.append(i)
        self.session.remove_files(trashed)
        if errors:
            message = tr("{value} could not go to the Trash: {value1}", value=count_of(len(errors), "file"), value1=errors[0])
            if trashed:
                message = tr("Moved {value} to the Trash, {message}", value=count_of(len(trashed), "frame"), message=message)
            self.set_status(message, 8000, kind="warning")
        else:
            self.set_status(tr("Moved {value} to the Trash", value=count_of(len(trashed), "frame")), 4000)

    def request_frame_merge(self, paths: list[str], trash: bool) -> None:
        """With *trash*, the sources go to the Trash once the edit has moved. Paths, not indices:
        a discovery during the confirm dialog can shift the indices."""
        if self._batch_busy(tr("Merge to TIFF Negative")):
            return
        self._save_active_edit()
        by_path = {f["path"]: f for f in self.state.uploaded_files}
        taken: set[str] = set()
        tasks = []
        for path in paths:
            f = by_path.get(path)
            if f is None:
                continue
            kind = composite_kind(f)
            out_path = merged_path_for(f["path"], kind, frozenset(taken))
            taken.add(out_path)
            tasks.append(
                FrameMergeTask(
                    asset=dict(f),
                    params=self._batch_params_for(f),
                    out_path=out_path,
                    compression=self.state.config.export.tiff_compression,
                    kind=kind,
                )
            )
        if not tasks or self._begin_batch("frame_merge", tr("Merging to TIFF negatives"), abortable=True) is None:
            return
        self._frame_merge_trash = trash
        self.frame_merge_requested.emit(tasks)

    def _already_merged_to(self, r) -> Optional[str]:
        """The earlier negative this frame merged to, if still on disk; the new duplicate is then deleted.
        A re-merge writes the same bytes, so it lands on the same content hash."""
        existing = self.session.repo.path_for_file_hash(r.new_hash)
        if not existing or existing == r.out_path or not os.path.exists(existing):
            return None
        for duplicate in (r.out_path, merged_ir_path(r.out_path)):
            try:
                if os.path.exists(duplicate):
                    os.remove(duplicate)
            except OSError as e:
                logger.warning("Merge to TIFF Negative could not remove the duplicate %s: %s", duplicate, e)
        return existing

    def _on_frame_merge_finished(self, results: list, aborted: bool) -> None:
        """Trashing the sources replaces the frame; keeping them adds the TIFF beside it.
        A frame whose edit did not move keeps its sources."""
        self._end_batch("frame_merge")
        self._save_active_edit()
        repo = self.session.repo
        index_by_path = {f["path"]: i for i, f in enumerate(self.state.uploaded_files) if composite_kind(f)}
        replacements: dict[int, dict] = {}
        unseen: set[str] = set()
        failed = 0
        kept = 0
        already: list[str] = []
        for r in results:
            if r.error:
                failed += 1
                logger.warning("Merge to TIFF Negative failed for %s: %s", r.asset["name"], r.error)
                continue
            existing = self._already_merged_to(r)
            if existing is not None:
                already.append(r.asset["name"])
                logger.info(
                    "Merge to TIFF Negative: %s is already merged to %s; delete it to merge again",
                    r.asset["name"],
                    os.path.basename(existing),
                )
                continue
            primary = r.asset["path"]
            parts = part_files(r.asset, r.kind)
            sidecars = [sidecar_path_for(p) for p in frame_files(r.asset, r.kind)]
            infrared = [ir for p in (primary, *parts) if (ir := camera_ir_path(p))]
            # A stitch's hash keeps its "#stitch" suffix; only a roll fork is stripped.
            old_hash = rolls.unforked_hash(r.asset["hash"])
            try:
                stands = {"hash": old_hash, "upright": repo.load_upright_turns([old_hash]).get(old_hash)}  # maybe found since
                config = repo.load_file_settings(old_hash) or self.session.config_for_asset({**r.asset, **stands})
                # Only a trashed source leaves its roll; a kept one is still a frame there.
                keep = not self._frame_merge_trash
                carry_edit(repo, old_hash, primary, r.new_hash, r.out_path, [] if keep else parts, config, r.kind, keep)
                carry_sidecar(primary, r.out_path, config, r.kind)
            except Exception as e:
                failed += 1
                logger.warning("Merge to TIFF Negative could not move the edit of %s: %s", r.asset["name"], e)
                continue
            if r.kind == "stitch" and self._frame_merge_trash:
                # Discovery re-attaches parts from this record, which outlives the file list.
                forget_composite(repo, primary)
            new_asset = {
                "name": os.path.basename(r.out_path),
                "path": r.out_path,
                "hash": r.new_hash,
                "legacy_hash": "",
                "mtime": os.path.getmtime(r.out_path),
                # The fresh hash would otherwise take the sticky mode.
                "process_mode": r.asset.get("process_mode", ""),
            }
            self._apply_roll_forks([new_asset])
            if primary in index_by_path:
                replacements[index_by_path[primary]] = new_asset
                if r.asset["hash"] in self._orient_unseen:  # the merge took over its unturned edit
                    unseen.add(new_asset["hash"])
            if self._frame_merge_trash:
                for path in (primary, *parts, *sidecars, *infrared):
                    if os.path.exists(path) and (error := move_to_trash(path)):
                        kept += 1
                        logger.warning("Merge to TIFF Negative could not move %s to the Trash: %s", path, error)
        if self._frame_merge_trash:
            self.session.replace_assets(replacements)
        else:
            self.session.insert_assets(replacements)
        self._orient_unseen |= unseen
        self.generate_missing_thumbnails()

        merged = len(results) - failed - len(already)
        parts_msg = [tr("Merged {value} to TIFF negatives", value=count_of(merged, "frame"))]
        if aborted:
            parts_msg.append(tr("aborted"))
        if already:
            one = already[0] if len(already) == 1 else ""
            parts_msg.append(tr("{value} already merged: delete the negative to merge again", value=one or count_of(len(already), "frame")))
        if failed:
            parts_msg.append(tr("{value} failed", value=failed))
        if kept:
            parts_msg.append(tr("{value} could not go to the Trash", value=count_of(kept, "file")))
        self.set_status(", ".join(parts_msg), 8000, kind="warning" if failed or kept or already else "info")

    def _drop_dissolved_composite(self, idx: int) -> None:
        """Takes the active composite off the Film Strip. Its parts are rediscovered and the
        first one selected, so until then no frame is active."""
        asset = self.state.uploaded_files.pop(idx)
        key = asset_thumbnail_key(asset)
        self.session.state.thumbnails.pop(key, None)
        self.session.state.rendered_thumbnails.discard(key)
        self.state.selected_file_idx = -1
        self.state.selected_indices = [i - (i > idx) for i in self.state.selected_indices if i != idx]
        self.session.asset_model.refresh()
        forget_composite(self.session.repo, asset["path"])

    def _discovery_busy(self) -> bool:
        """A loading run that ends after a triplet changes would load an absorbed exposure again."""
        if not (self._discovery_running or self._pending_asset_discoveries):
            return False
        self.set_status(tr("Wait until the files finish loading"), 4000, kind="warning")
        return True

    def set_triplet(self, red: str, green: str, blue: str, align: bool = True, index: Optional[int] = None) -> None:
        """Join three exposures into one triplet frame, made by hand.

        Every loaded frame that holds one of the three files gives way, as does *index*, the frame
        Edit Trichrome opened on. Their other files return as frames of their own."""
        from negpy.kernel.image.logic import calculate_file_hash

        files = self.state.uploaded_files
        wanted = {red, green, blue}
        if self._discovery_busy():
            return
        if not all(os.path.isfile(p) for p in wanted):
            self.set_status(tr("A file for red, green or blue does not exist"), 4000, kind="warning")
            return
        if len(wanted) != 3:
            self.set_status(tr("Pick three different files for red, green and blue"), 4000, kind="warning")
            return
        opened = files[index] if index is not None and 0 <= index < len(files) else None
        if opened is not None and not can_edit_triplet(opened):
            self.set_status(tr("Edit Trichrome does not work on a stitch, an HDR merge, a diptych or a half frame"), 4000, kind="warning")
            return
        if any(wanted & set(source_files(f)) for f in files if not can_edit_triplet(f)):
            self.set_status(tr("A file is already part of a stitch, an HDR merge, a diptych or a half frame"), 4000, kind="warning")
            return
        self._save_active_edit()
        indices = {i for i, f in enumerate(files) if wanted & set(source_files(f))}
        if opened is not None:
            indices.add(index)
        replaced = [files[i] for i in sorted(indices)]
        released = [p for f in replaced for p in source_files(f) if p not in wanted and os.path.exists(p)]
        # remember_triplets drops only a record that shares a file with the new one.
        forget_triplets(self.session.repo, [f["path"] for f in replaced if f.get("green_path") and f["path"] != red])
        known = {}
        for f in replaced:
            known.update({f.get("green_path"): f.get("green_hash"), f.get("blue_path"): f.get("blue_hash")})
            known[f["path"]] = rolls.unforked_hash(f["hash"])

        def file_hash(path: str) -> str:
            return known.get(path) or calculate_file_hash(path)

        red_entry = next((f for f in replaced if f["path"] == red), {})
        asset = {
            "name": os.path.splitext(os.path.basename(red))[0] + " (RGB)",
            "path": red,
            "hash": file_hash(red),
            "legacy_hash": red_entry.get("legacy_hash", ""),
            "mtime": red_entry.get("mtime") or os.path.getmtime(red),
            "green_path": green,
            "blue_path": blue,
            "green_hash": file_hash(green),
            "blue_hash": file_hash(blue),
            "align": bool(align),
            "triplet_by_hand": True,
        }
        self._apply_roll_forks([asset])
        if not indices:
            return
        self.session.apply_composite(sorted(indices), asset)
        self._queue_first_look()
        if released:
            self.request_asset_discovery(released, rgb_scan=False)
        self.generate_missing_thumbnails()

    def request_trichrome_merge(self) -> None:
        """Join the three selected frames into one triplet; a background read finds red, green and blue."""
        if self._batch_busy(tr("Merge Exposures (Trichrome)")) or self._discovery_busy():
            return
        files = self.state.uploaded_files
        indices = trichrome_merge_indices(files, self.state.selected_indices)
        if not indices:
            self.set_status(tr("Select three single frames to merge as a trichrome"), 4000)
            return
        if self._begin_batch("trichrome_merge", tr("Reading the three exposures"), abortable=False) is None:
            return
        self.trichrome_merge_requested.emit(tuple(files[i]["path"] for i in indices))

    def _on_triplet_placed(self, result: dict) -> None:
        self._end_batch("trichrome_merge")
        triplet = result["triplet"]
        if triplet is None:
            if result["reason"] == "picture":
                message = tr("The three frames do not seem to show the same picture. Use Edit Trichrome… to join them anyway.")
            else:
                message = tr("Could not tell red, green and blue apart. Use Edit Trichrome… to pick them by hand.")
            self.set_status(message, 8000, kind="warning")
            return
        # The selection can change during the read, so the frames are found again by path.
        loaded = {f["path"] for f in self.state.uploaded_files if not composite_kind(f)}
        if not set(result["paths"]) <= loaded:
            self.set_status(tr("A frame changed during the merge. Select the three frames again."), 4000, kind="warning")
            return
        self.set_triplet(triplet.red, triplet.green, triplet.blue)

    def request_split_triplet(self) -> None:
        """Turn the active triplet back into its three exposures. Each keeps its own edit; the red one
        keeps the triplet's, whose hash it shares."""
        idx = self.state.selected_file_idx
        if not (0 <= idx < len(self.state.uploaded_files)):
            return
        asset = self.state.uploaded_files[idx]
        if not is_plain_triplet(asset):
            return
        self._save_active_edit()
        paths = [p for p in (asset["path"], asset["green_path"], asset["blue_path"]) if os.path.exists(p)]
        forget_triplets(self.session.repo, [asset["path"]])
        self._drop_dissolved_composite(idx)
        self._pending_scanned_file = asset["path"]
        # Without grouping: Trichrome Mode would join the three again at once.
        self.request_asset_discovery(paths, rgb_scan=False)

    def request_unstitch(self) -> None:
        """Dissolve the active stitched composite back into its part frames.

        Part edits restore from the DB by content hash; the composite's edits stay
        keyed under its stitch hash for a future re-stitch of the same parts."""
        idx = self.state.selected_file_idx
        if not (0 <= idx < len(self.state.uploaded_files)):
            return
        asset = self.state.uploaded_files[idx]
        parts = asset.get("stitch_paths")
        if not parts:
            return
        paths = [asset["path"], *parts]
        # Triplet parts must come back as triplet assets, not as loose exposures.
        align = bool(asset.get("stitch_align", True))
        triplets = {path: [green, blue, align] for path, (green, blue) in zip(paths, asset.get("stitch_triplets") or ()) if green and blue}
        for green, blue, _ in triplets.values():
            paths.extend((green, blue))
        self._drop_dissolved_composite(idx)
        self._pending_scanned_file = paths[0]
        self.request_asset_discovery(paths, restore_triplets=triplets or None)

    def _composite_process_mode(self, files: list) -> str:
        """The film process a composite should inherit from its source frames.

        The most common mode among them, ties going to the first (the reference frame /
        primary part). Majority rather than just the primary's: a bracket's extreme
        exposures can autodetect differently — the frame that blows 46% of its area is
        not a reliable vote — while the frames of one physical slide always agree in fact.
        """
        modes = [str(self.session.config_for_asset(f).process.process_mode) for f in files]
        if not modes:
            return str(self.state.config.process.process_mode)
        counts = Counter(modes)
        top = max(counts.values())
        return next(m for m in modes if counts[m] == top)

    # ── HDR (bracketed-exposure merge) ─────────────────────────────────

    def request_hdr_merge_selected(self) -> None:
        """Solve the selected frames into one merged bracket asset."""
        if self._batch_busy(tr("HDR merge")):
            return
        files = [self.state.uploaded_files[i] for i in sorted(set(self.state.selected_indices)) if 0 <= i < len(self.state.uploaded_files)]
        by_path = {f["path"]: f for f in files}  # half-frame assets share a path
        ordered = sorted(by_path.values(), key=lambda f: os.path.basename(f["path"]).lower())
        if len(ordered) < 2:
            self.set_status(tr("Select two or more exposures of the same frame to merge"), 4000)
            return
        if any(f.get("hdr_paths") for f in ordered):
            self.set_status(tr("Merging an already-merged frame is not supported"), 4000)
            return
        # Both are multi-file source assembly and an asset carries one primary path. The
        # composition order is definable but not wired, so refuse instead of guessing.
        if any(f.get("stitch_paths") for f in ordered):
            self.set_status(tr("HDR merge of a stitched frame is not supported"), 4000)
            return
        if any(f.get("green_path") for f in ordered):
            self.set_status(tr("HDR merge of a Trichrome triplet is not supported"), 4000)
            return
        # Halves share a path, so by_path already dropped one of each pair and merging them
        # would produce a whole-frame composite. Every other assembly leaves half-frame
        # assets whole for the same reason (see _expand_half_frames).
        if any(f.get("half") for f in ordered):
            self.set_status(tr("HDR merge of a half-frame asset is not supported"), 4000)
            return
        if self._begin_batch("hdr", tr("Merging exposures"), abortable=True) is None:
            return
        self.hdr_requested.emit(
            HdrTask(
                files=tuple(dict(f) for f in ordered),
                params_by_path={f["path"]: self._batch_params_for(f) for f in ordered},
            )
        )

    def _on_hdr_solved(self, payload: dict) -> None:
        self._end_batch("hdr")
        files = payload["files"]
        reference = payload["reference"]
        # The reference frame becomes the composite's primary. It is the asset's own path
        # everywhere downstream, and the merge expresses radiance in its units.
        ordered = [files[reference], *[f for i, f in enumerate(files) if i != reference]]
        ratios = payload["ratios"]
        ordered_ratios = (ratios[reference], *[r for i, r in enumerate(ratios) if i != reference])
        frame_paths = [f["path"] for f in ordered]
        composite = {
            "name": hdr_name(frame_paths),
            "path": frame_paths[0],
            "hash": hdr_hash([f["hash"] for f in ordered]),
            "hdr_paths": tuple(frame_paths[1:]),
            "hdr_ratios": tuple(float(r) for r in ordered_ratios),
            "hdr_align": True,
            "hdr_anchor": "",  # bracket middle until the user nominates an exposure
            "hdr_anchor_ev": ANCHOR_EV_UNSET,
            "process_mode": self._composite_process_mode(ordered),
        }
        wanted = set(frame_paths)
        indices = [i for i, f in enumerate(self.state.uploaded_files) if f["path"] in wanted]
        self.session.inherit_scan_setup(composite, ordered[0])
        self.session.apply_composite(indices, composite)
        self._queue_first_look()
        stops = math.log2(max(ratios) / min(ratios)) if min(ratios) > 0 else 0.0
        self.set_status(tr("Merged {value} exposures spanning {stops:.1f} stops", value=len(files), stops=stops), 4000)
        # The composite bypasses asset discovery, so nothing else queues its thumbnail.
        self.generate_missing_thumbnails()

    def _on_hdr_cancelled(self) -> None:
        self._on_batch_cancelled("hdr")

    def _on_hdr_error(self, message: str) -> None:
        self._end_batch("hdr")
        self.set_status(message, 6000, kind="error")

    def apply_config(self, config: WorkspaceConfig, persist: bool = False, readback_metrics: bool = True) -> None:
        """Adopt `config` and repaint by whichever route the change actually needs.

        A change to a *source* input — a bracket, a triplet, a stitch, Linear RAW — cannot
        be honoured by re-running the pipeline: assembly happens while the source is
        decoded, so the buffer the pipeline starts from is already the wrong one. Compare
        `source_token` and re-decode when it moves.

        The alternative is every such control remembering to reload for itself, which is
        how the HDR render exposure shipped writing a value that never reached the canvas.
        """
        if config.geometry != self.state.config.geometry:
            config = replace(config, geometry=self._keep_warped_crop(config.geometry))
        # IR Removal is on no roll card, so no _edit_card drops the bounds measured without it.
        if meter_bakes(config) != meter_bakes(self.state.config):
            config = replace(config, process=replace(config.process, **invalidate_local_bounds(config.process)))
        needs_decode = source_token(config) != source_token(self.state.config)
        # render=False on the decode branch: state_changed would analyse bounds against
        # the stale pre-reload buffer.
        self.session.update_config(config, persist=persist, render=not needs_decode)
        if needs_decode and self.state.current_file_path:
            self.load_file(self.state.current_file_path, preserve_zoom=True)
        else:
            self.request_render(readback_metrics=readback_metrics)

    def set_hdr_anchor(self, path: str) -> None:
        """Render the active merge at `path`'s exposure ("" = the bracket's middle).

        Which frame looks right is intent, not a measurement: the exposure *reference* is
        the longest frame that does not clip, which on a slide is brighter than the capture
        the photographer metered — a slide's own brightest point is denser than clear film.
        Stored on the asset, like the rest of the bracket, so it survives re-hydration.
        """
        idx = self.state.selected_file_idx
        if not (0 <= idx < len(self.state.uploaded_files)):
            return
        asset = self.state.uploaded_files[idx]
        if not asset.get("hdr_paths") or str(asset.get("hdr_anchor", "") or "") == path:
            return
        asset["hdr_anchor"] = path
        asset["hdr_anchor_ev"] = ANCHOR_EV_UNSET  # a named frame supersedes a value
        # The asset dict is authoritative for the bracket, and only the manifest carries it
        # across a restart.
        self.session.persist_session()
        cfg = self.state.config
        self.set_status(
            tr("Rendering the merge as {value}", value=os.path.basename(path)) if path else tr("Rendering the merge at the bracket middle"),
            4000,
        )
        # apply_config re-decodes. The bracket is merged while the source is decoded, so the
        # scale lives in the buffer the pipeline starts from and a render alone would change
        # nothing.
        self.apply_config(replace(cfg, hdr=replace(cfg.hdr, hdr_anchor=path, hdr_anchor_ev=ANCHOR_EV_UNSET)))

    def set_hdr_anchor_ev(self, ev: float, persist: bool = True) -> None:
        """Render the active merge at `ev` stops below the reference, continuously.

        The menu can only offer exposures the bracket contains, so the render is otherwise
        quantised to the frames that happen to have been shot — and the one that looks right
        is rarely one of them exactly. Setting a value takes precedence over a named frame;
        `ANCHOR_EV_UNSET` hands it back to the menu.
        """
        idx = self.state.selected_file_idx
        if not (0 <= idx < len(self.state.uploaded_files)):
            return
        asset = self.state.uploaded_files[idx]
        if not asset.get("hdr_paths"):
            return
        asset["hdr_anchor_ev"] = float(ev)
        if float(ev) < ANCHOR_EV_UNSET:
            # A value and a frame are two answers to one question, so keep only the live one
            # and the menu's tick cannot disagree with the slider.
            asset["hdr_anchor"] = ""
        self.session.persist_session()
        cfg = self.state.config
        hdr = replace(cfg.hdr, hdr_anchor_ev=float(ev), hdr_anchor="" if float(ev) < ANCHOR_EV_UNSET else cfg.hdr.hdr_anchor)
        # apply_config re-decodes: the scale is applied while the bracket is merged, so a
        # re-render alone would run the pipeline over an already-scaled buffer.
        self.apply_config(replace(cfg, hdr=hdr), persist=persist)

    def request_unmerge_hdr(self) -> None:
        """Dissolve the active merged frame back into its exposures.

        Frame edits restore from the DB by content hash; the composite's edits stay keyed
        under its HDR hash for a future re-merge of the same bracket."""
        idx = self.state.selected_file_idx
        if not (0 <= idx < len(self.state.uploaded_files)):
            return
        asset = self.state.uploaded_files[idx]
        frames = asset.get("hdr_paths")
        if not frames:
            return
        paths = [asset["path"], *frames]
        self._drop_dissolved_composite(idx)
        self._pending_scanned_file = paths[0]
        self.request_asset_discovery(paths)

    def request_undiptych(self) -> None:
        """Turn the active diptych back into one plain scan, deleting both halves' edits.

        The scan leaves the split-scan set, so it stays a plain frame until it is split
        again. Exported ``.negpy`` half sidecars are left alone.
        """
        idx = self.state.selected_file_idx
        if not (0 <= idx < len(self.state.uploaded_files)):
            return
        asset = self.state.uploaded_files[idx]
        file_hash = asset.get("hash") or ""
        if not asset.get("diptych") or not file_hash:
            return
        forget_split_scan(self.session.repo, file_hash)
        for n in (1, 2):
            half = half_hash(file_hash, n)
            self.session.repo.delete_file_settings(half)
            self._measured_half_rows.discard(half)
        asset["diptych"] = False
        self._active_diptych_memo = ("", None)
        self._queue_first_look()
        self.session.asset_model.refresh()
        if file_hash == self.state.current_file_hash and asset.get("path"):
            self.load_file(asset["path"])
        self.set_status(tr("Diptych unsplit. The halves' edits are deleted."), 4000)

    def request_fork_edit_for_roll(self) -> None:
        """Give the active frame its own edit under the active roll, seeded from the
        shared edit as it stands right now, including any unsaved change on this frame.
        """
        idx = self.state.selected_file_idx
        if not (0 <= idx < len(self.state.uploaded_files)):
            return
        asset = self.state.uploaded_files[idx]
        roll_id, path, from_hash = self.state.active_roll_id, asset.get("path"), asset.get("hash")
        if not roll_id or not path or not from_hash or rolls.unforked_hash(from_hash) != from_hash:
            return
        is_active = from_hash == self.state.current_file_hash
        if is_active:
            self.session.end_frame_previews()
        seed = self.state.config if is_active else self.session.config_for_asset(asset)
        asset["hash"] = rolls.fork_edit(self.session.repo, roll_id, from_hash, path, seed)
        self._pass_on_first_look(from_hash, asset["hash"])
        self.session.asset_model.refresh()
        if is_active:
            self._reselect_active_frame()
        self.set_status(tr("This roll now has its own edit for this frame"), 3000)

    def request_unfork_edit_for_roll(self) -> None:
        """Undo `request_fork_edit_for_roll`: delete the active frame's roll-specific
        edit and go back to the shared one."""
        idx = self.state.selected_file_idx
        if not (0 <= idx < len(self.state.uploaded_files)):
            return
        asset = self.state.uploaded_files[idx]
        roll_id, path = self.state.active_roll_id, asset.get("path")
        forked_hash = asset.get("hash") or ""
        from_hash = rolls.unforked_hash(forked_hash)
        if not roll_id or not path or from_hash == forked_hash:
            return
        rolls.unfork_edit(self.session.repo, roll_id, from_hash)
        asset["hash"] = from_hash
        self.session.asset_model.refresh()
        if forked_hash == self.state.current_file_hash:
            self._reselect_active_frame()
        self.set_status(tr("Reverted to this roll's shared edit"), 3000)

    def roll_removal(self, indices: List[int]) -> List[int]:
        """Every loaded frame that goes when the frames at *indices* leave the roll: a
        composite's files and both halves of a half-frame scan go together."""
        files = self.state.uploaded_files
        picked = [files[i] for i in indices if 0 <= i < len(files)]
        gone = {p for a in picked for p in source_files(a)}
        return [i for i, a in enumerate(files) if a.get("path") in gone] if self.state.active_roll_id else []

    def removed_frame_count(self, roll_id: str) -> int:
        """How many frames Remove from Roll took out of a folder roll, of those still on disk."""
        paths = rolls.removed_paths(self.session.repo, roll_id)
        if not paths:
            return 0
        triplets = applied_triplets(self.session.repo, self.rgb_scan_mode_for_roll(roll_id))
        return frame_count(paths, saved_composites(self.session.repo), triplets)

    def restore_removed_frames(self, roll_id: str) -> None:
        """Bring back every frame Remove from Roll took out of a folder roll; the open roll loads them."""
        count = self.removed_frame_count(roll_id)
        paths = rolls.restore_removed(self.session.repo, roll_id)
        self.invalidate_library_walk()
        if paths and roll_id == self.state.active_roll_id:
            self.request_asset_discovery(paths)
        name = (rolls.roll_for_id(self.session.repo, roll_id) or {}).get("name") or tr("this roll")
        self.set_status(tr("Restored {value} to “{name}”", value=count_of(count, "frame"), name=name), 3000)

    def remove_missing_frames(self, roll_id: str) -> int:
        """Take a virtual roll's frames whose files are gone out of the roll, with their locks,
        scenes and forks in it. A gone file has no hash, so its saved rows give its hashes, halves and forks included;
        a frame never edited or marked keeps no record to find."""
        repo = self.session.repo
        paths = gone_member_paths(rolls.roll_for_id(repo, roll_id))
        if not paths:
            return 0
        hashes = list(dict.fromkeys(rolls.unforked_hash(h) for p in paths for h in repo.file_hashes_for_path(p)))
        for from_hash in rolls.remove_members(repo, roll_id, paths, hashes):
            repo.delete_file_settings(rolls.roll_edit_hash(from_hash, roll_id))
        self.set_status(tr("Removed {value} from the roll", value=count_of(len(paths), "frame")), 3000)
        return len(paths)

    def request_remove_from_roll(self, indices: List[int]) -> None:
        """Take the frames at *indices* out of the active roll and the Film Strip, with
        their locks, scenes and forks in that roll."""
        roll_id = self.state.active_roll_id
        drop = self.roll_removal(indices)
        if not roll_id or not drop:
            return
        frames = [self.state.uploaded_files[i] for i in drop]
        paths = list(dict.fromkeys(p for a in frames for p in source_files(a)))
        hashes = [rolls.unforked_hash(a["hash"]) for a in frames]
        forked = rolls.remove_members(self.session.repo, roll_id, paths, hashes)
        # After the unload: leaving the active frame saves its edit, which would write a fork back.
        self.session.remove_files(drop)
        for from_hash in forked:
            self.session.repo.delete_file_settings(rolls.roll_edit_hash(from_hash, roll_id))
        self.session.files_changed.emit()
        self.set_status(tr("Removed {value} from the roll", value=count_of(len(drop), "frame")), 3000)

    def _reselect_active_frame(self) -> None:
        """Re-enter the active frame after its hash changed, so edits save under the new
        hash. The unsaved change is already in the new row, so it is not saved to the old one."""
        self.state.is_dirty = False
        self.session.select_file(self.state.selected_file_idx, selection_override=list(self.state.selected_indices))

    def _select_file_by_source(self, path: str) -> bool:
        """Select the frame whose source file is ``path``, compared as the file system compares names."""
        key = os.path.normcase(os.path.abspath(path))
        for i, f_info in enumerate(self.session.state.uploaded_files):
            sources = (f_info.get("path"), f_info.get("green_path"), f_info.get("blue_path"))
            if any(p and os.path.normcase(os.path.abspath(p)) == key for p in sources):
                if i != self.state.selected_file_idx:
                    self.session.select_file(i)
                return True
        return False

    def open_launch_request(self, paths: List[str], recipe: Optional[LaunchRecipe] = None) -> None:
        """Open files named on the command line or handed over by a second launch, and open the first.
        Their exports follow ``recipe`` for this session; a folder's recipe covers every file under it."""
        found = [p for p in paths if p and os.path.exists(p)]
        for path in (p for p in paths if p not in found):
            logger.warning("Command-line path not found: %s", path)
        if not found:
            if paths:
                self.set_status(tr("File not found: {path}", path=paths[0]), 6000, kind="warning")
            return
        if recipe is not None:
            preset = None
            if recipe.preset:
                wanted = recipe.preset.strip().lower()
                preset = next((p for p in self.state.export_presets if p.name.strip().lower() == wanted), None)
                if preset is None:
                    logger.error("Command-line export preset not found: %s", recipe.preset)
            for path in found:
                self._launch_recipes[recipe_key(path)] = (recipe, preset)
            self._sync_launch_recipe()
        first_file = next((p for p in found if os.path.isfile(p)), None)
        self.request_asset_discovery(found, auto_open=True, select_path=first_file)

    def launch_recipe_for(self, path: Optional[str]) -> Optional[tuple[LaunchRecipe, Optional[ExportPreset]]]:
        """The command-line export recipe and its preset for one source file, if a launch opened it."""
        if not path or not self._launch_recipes:
            return None
        key = recipe_key(path)
        while True:
            if key in self._launch_recipes:
                return self._launch_recipes[key]
            parent = os.path.dirname(key)
            if parent == key:
                return None
            key = parent

    def current_launch_recipe(self) -> Optional[tuple[LaunchRecipe, Optional[ExportPreset]]]:
        return self.launch_recipe_for(self.state.current_file_path)

    def recipe_export_config(self) -> ExportConfig:
        """The open frame's export settings as its export will use them, recipe included."""
        conf = replace(self.state.config.export, icc_output_path=self.state.icc_output_path)
        return self._recipe_export(self.state.current_file_path, conf)

    def _recipe_export(self, path: Optional[str], conf: ExportConfig) -> ExportConfig:
        """``conf`` with the launch recipe of ``path`` on top, or unchanged."""
        found = self.launch_recipe_for(path)
        return apply_recipe(conf, *found) if found else conf

    def _recipe_flat(self, path: Optional[str]) -> bool:
        """Whether a print-or-flat export of ``path`` is flat: its recipe's intent, else the panel's."""
        found = self.launch_recipe_for(path)
        intent = recipe_intent(*found) if found else None
        return intent == "flat" if intent in ("print", "flat") else self.state.flat_output

    def _sync_launch_recipe(self, path: Optional[str] = None) -> None:
        """While a frame whose recipe sets the intent is open, the intent follows it unsaved, and
        the user's own intent comes back on a frame without one."""
        found = self.launch_recipe_for(path or self.state.current_file_path)
        intent = recipe_intent(*found) if found else None
        if intent is not None:
            if self._intent_before_recipe is None:
                self._intent_before_recipe = (self.state.flat_output, self.state.linear_output)
            self._set_intent_unsaved(intent == "flat", intent == "linear")
        elif self._intent_before_recipe is not None:
            flat, linear = self._intent_before_recipe
            self._intent_before_recipe = None
            self._set_intent_unsaved(flat, linear)
        self.launch_recipe_changed.emit()

    def _set_intent_unsaved(self, flat: bool, linear: bool) -> None:
        if (self.state.flat_output, self.state.linear_output) == (flat, linear):
            return
        self.state.flat_output, self.state.linear_output = flat, linear
        if not flat and self.state.flat_peek:
            self.toggle_flat_peek(force=False)
        self.flat_output_changed.emit(flat)
        self.linear_output_changed.emit(linear)

    def _arm_launch_quit(self, paths: List[str]) -> None:
        """Remember whether this export finishes a ``--quit-after-export`` launch."""
        recipes = [found[0] for found in map(self.launch_recipe_for, paths) if found]
        quitting = [r for r in recipes if r.quit_after_export]
        self._launch_quit_pending = any(r.started_app for r in quitting) if quitting else None

    def _select_file_by_path(self, path: str) -> bool:
        """Find a file by path in uploaded_files and select it."""
        for i, f_info in enumerate(self.session.state.uploaded_files):
            if f_info.get("path") == path:
                self.session.select_file(i)
                return True
        return False

    # ── Scanlight capture integration ─────────────────────────────────

    def _ensure_capture_thread(self) -> None:
        """Start the capture worker's thread on first use (lazy). Every capture entry point that
        emits to the worker calls this first, so the thread is running when the queued cross-thread
        signal is delivered. The live-view sub-controls and cancel skip it: they only run once a
        session is already up (started here) or touch the worker's thread-safe cancel Event."""
        if not self._capture_thread_started:
            self.capture_thread.start()
            self._capture_thread_started = True

    def set_scanlight_color(self, r: int, g: int, b: int, w: int = 0, port: str = "") -> None:
        """Live light control (no capture): RGB for preview, or white (w) for focus."""
        self._ensure_capture_thread()
        self.capture_light_requested.emit(r, g, b, w, port)

    def start_capture(self, req: CaptureRequest) -> None:
        """Start a capture; the Scanlight sidebar tracks state via signals."""
        self._ensure_capture_thread()
        self._last_capture_req = req
        self.capture_worker.arm()
        self.capture_requested.emit(req)

    def eject_film(self, port: str) -> None:
        """Move the strip out of a light with a film transport, on the capture thread."""
        self._ensure_capture_thread()
        self.capture_eject_requested.emit(port)

    def cancel_capture(self) -> None:
        self.capture_worker.cancel()

    def start_live_view(self, req: LiveViewRequest) -> None:
        self._ensure_capture_thread()
        self.live_view_requested.emit(req)

    def stop_live_view(self) -> None:
        self.live_view_stop_requested.emit()

    def close_camera_session(self) -> None:
        """Release the held PTP session. Call once neither the scan window nor the
        preset-calibration pop-up is open — some bodies (Fuji) get stuck in a
        tethered-capture state until the session is cleanly exited, and leaving it
        open past the last consuming window makes the next connection attempt hang."""
        if self._capture_thread_started:
            self.camera_session_close_requested.emit()

    def set_focus_magnifier(self, on: bool) -> None:
        self.live_view_focus_magnifier_requested.emit(on)

    def set_focus_magnifier_pos(self, x: int, y: int) -> None:
        self.live_view_focus_magnifier_pos_requested.emit(x, y)

    def set_camera_setting(self, which: str, raw: int, label: str = "") -> None:
        # Ensure the worker thread runs. The sidebar counts these writes and gates Scan until
        # each reports back, so a write queued to an unstarted thread gates forever.
        self._ensure_capture_thread()
        self.live_view_camera_setting_requested.emit(which, raw, label)

    def start_calibration(self, req: CalibrationRequest) -> None:
        self._ensure_capture_thread()
        self.capture_worker.arm()
        self.calibration_requested.emit(req)

    def start_exposure_probe(self, req: ExposureProbeRequest) -> None:
        self._ensure_capture_thread()
        self.exposure_probe_requested.emit(req)

    def start_sensor_response(self, req: SensorResponseRequest) -> None:
        self._ensure_capture_thread()
        self.sensor_response_requested.emit(req)

    def poll_capture_presence(self, port: str) -> None:
        self._ensure_capture_thread()
        self.presence_poll_requested.emit(port)

    def poll_connection(self, port: str) -> None:
        self._ensure_capture_thread()
        self.poll_connection_requested.emit(port)

    def poll_light_temp(self, port: str) -> None:
        self._ensure_capture_thread()
        self.poll_light_temp_requested.emit(port)

    def _set_roll_sensor_profile(self, roll_id: str, name: str, matrix: tuple) -> None:
        """Make a single-capture preset's sensor profile the roll's own. The unmix needs Linear RAW,
        which the capture's narrowband Setup gives each of its frames."""
        self._set_roll_cards(roll_id, self.state.config, sensor_profile=name, sensor_matrix=matrix)

    def _on_capture_flat(self, path: str) -> None:
        """A strip's bare-light reference: save it as the roll's Flat Field profile, which its frames take."""
        req = getattr(self, "_last_capture_req", None)
        roll = req.roll_name if req is not None else os.path.splitext(os.path.basename(path))[0]
        self.save_flatfield_profile(f"{roll} (Lento Dock)", path, remember=True)

    def _on_capture_finished(self, paths: list) -> None:
        """Feed the captured frame(s) into NegPy. An RGB triplet → RGB-Scan, C-41; a single-capture
        or Blend RGB frame → a single RAW, C-41; a white-light slide → E-6/positive; a normal camera scan →
        a single RAW, process left to NegPy."""
        self.capture_finished.emit(paths)
        if not paths:
            return
        req = getattr(self, "_last_capture_req", None)
        # An infrared exposure rides beside the frame's files; the frame's own files come first.
        main = [p for p in paths if not os.path.splitext(os.path.basename(p))[0].lower().endswith("_ir")] or list(paths)
        white = bool(req is not None and req.white_mode)
        rgb = bool(req is not None and getattr(req, "rgb_mode", True))
        # A Blend frame is one RAW lit by all three LEDs, so it enters as a single capture does.
        single = bool(req is not None and (getattr(req, "single_capture", False) or getattr(req, "blend_capture", False)))
        channels = tuple(getattr(req, "channels", ("R", "G", "B")) or ()) if req is not None else ("R", "G", "B")
        if req is None or white:
            light = scan_setups.WHITE
        elif rgb:
            light = scan_setups.NARROWBAND
        else:  # a light NegPy does not control: the Setup card or New Roll says which
            light = scan_setups.default_light(self.session.repo)
        self._name_scan_setups(main, scan_setups.rig(scan_setups.CAMERA, light, scan_setups.ORIGIN_CAPTURE))
        if rgb and not white and single:
            record_capture_mode(self.session.repo, main[0], BLEND if getattr(req, "blend_capture", False) else SINGLE)
        if bool(getattr(req, "as_roll", False)):
            new_roll.open_scan_roll(self.session.repo, os.path.dirname(paths[0]), scan_setups.CAMERA)
        if rgb and not white and not single and channels != ("R", "G", "B"):
            # A subset of the frame's exposures. Once the frame's three visible files exist it
            # re-enters discovery as one triplet, with its saved record dropped first: a re-shot
            # channel changes a member's hash on purpose, and the record's hashes would refuse it.
            # Short of that the files enter alone, and the roll keeps its modes and settings.
            base, ext = os.path.splitext(main[0])
            siblings = [f"{base.rsplit('_', 1)[0]}_{letter}{ext}" for letter in ("R", "G", "B")]
            as_roll = bool(getattr(req, "as_roll", False))
            if all(os.path.exists(p) for p in siblings):
                forget_triplets(self.session.repo, [siblings[0]])
                extra = [p for p in paths if p not in siblings]
                self._discover_scanned(siblings + extra, siblings[0], as_roll, {siblings[0]: siblings[1:]})
            else:
                self._discover_scanned(list(paths), main[0], as_roll, None, select=False)
            return
        # RGB-Scan (triplet merge) is on only for an RGB triplet. It belongs to the roll of the
        # folder the files land in, not to the open roll.
        as_roll = bool(getattr(req, "as_roll", False))
        folder = os.path.dirname(paths[0])
        target_roll = (
            rolls.recognize_folder(self.session.repo, folder) if as_roll else rolls.folder_roll_id_for_path(self.session.repo, folder)
        )
        self._save_rgb_scan_mode(rgb and not white and not single, target_roll)
        sensor_profile = getattr(req, "sensor_profile", "") if single else ""
        sensor_matrix = SensorProfiles.get_matrix(sensor_profile) if sensor_profile else None
        sensor_matrix = tuple(sensor_matrix) if sensor_matrix is not None else None
        if sensor_matrix is not None and target_roll:
            self._set_roll_sensor_profile(target_roll, sensor_profile, sensor_matrix)
        capture_roll = getattr(req, "roll_name", "") if req is not None else ""
        capture_frame = getattr(req, "frame_number", None) if req is not None else None
        # A New Roll plan sets the film and the print stock, so the capture brings only its decode.
        roll_decides = new_roll.started_plan(self.session.repo, target_roll) is not None

        def rig_fields(under: str) -> dict:
            return {**_rig_fields(under), **({"paper_profile": None} if roll_decides else {})}

        if white:  # slides / B&W negatives force a positive process
            mode = WhiteCaptureMode(req.white_process_mode)
            target = {WhiteCaptureMode.E6: ProcessMode.E6, WhiteCaptureMode.BW: ProcessMode.BW, WhiteCaptureMode.C41: ProcessMode.C41}.get(
                mode
            )
            self._pending_capture_imports[_capture_import_key(main[0])] = _PendingCaptureImport(
                process_mode=None if roll_decides else target,
                detect_mode=target is None and not roll_decides,
                capture_roll=capture_roll,
                capture_frame=capture_frame,
                **rig_fields("white"),
            )
        elif rgb:
            # Narrowband RGB exposures carry no broadband orange-mask signal for the classifier,
            # so they import as C-41 unless capture metadata says otherwise.
            self._pending_capture_imports[_capture_import_key(main[0])] = _PendingCaptureImport(
                process_mode=None if roll_decides else ProcessMode.C41,
                capture_roll=capture_roll,
                capture_frame=capture_frame,
                sensor_profile=sensor_profile if sensor_matrix is not None else "",
                sensor_matrix=sensor_matrix,
                **rig_fields("narrowband"),
            )
        elif req is not None:
            self._pending_capture_imports[_capture_import_key(main[0])] = _PendingCaptureImport(
                capture_roll=capture_roll,
                capture_frame=capture_frame,
                **rig_fields(light),
            )
        # The capture shot these three exposures for one frame, in red/green/blue order
        # (CaptureResult.paths), so hand discovery the triplet instead of asking it to
        # re-derive one it already knows. Deriving it can only refuse a frame it should
        # have kept: a blank or untextured frame gives the content test nothing to match.
        triplet = {main[0]: [main[1], main[2]]} if rgb and not white and len(main) == 3 else None
        self._discover_scanned(list(paths), main[0], as_roll, triplet)

    def effective_output_icc(self) -> Optional[str]:
        """Profile the *export* converts to and tags with: a custom override, else the
        profile for the selected export color space."""
        found = self.current_launch_recipe()
        if found and (found[0].color_space or found[0].profile or found[1] is not None):
            export = self._recipe_export(self.state.current_file_path, self.state.config.export)
            return export.icc_output_path or ColorSpaceRegistry.get_icc_path(export.export_color_space)
        return self.state.icc_output_path or ColorSpaceRegistry.get_icc_path(self.state.config.export.export_color_space)

    def effective_proof_icc(self) -> Optional[str]:
        """Profile the preview proofs through. Falls back to the export target, so the
        proof answers "what will the file look like" until a print is named explicitly."""
        return self.state.proof_icc_path or self.effective_output_icc()

    def effective_input_icc(self) -> Optional[str]:
        """Source profile for color management: the explicit Input ICC, else None."""
        return self.state.icc_input_path

    def _effective_cam_xyz(self) -> tuple[Optional[list], Optional[list]]:
        """(cam_xyz, camera_wb) for the transparency transfer. With an Input ICC active,
        `cam_xyz` is stood in for: the decode still needs the white-balance fold, but the
        camera's own primaries rotation would double up on the ICC's, see wb_only_cam_xyz."""
        cam_xyz = self.state.preview_cam_xyz
        if self.effective_input_icc():
            cam_xyz = wb_only_cam_xyz(cam_xyz)
        return cam_xyz, self.state.preview_camera_wb

    def chart_fit_source(self) -> Optional[ChartSource]:
        """The open frame as the preview renders it, for Measure from Chart; None with no frame or on a diptych."""
        raw = self.state.preview_proxy if self.state.preview_proxy is not None else self.state.preview_raw
        if raw is None or self.active_diptych() is not None:
            return None
        cam_xyz, camera_wb = self._effective_cam_xyz()
        return ChartSource(
            buffer=raw,
            config=self.state.config,
            source_hash=self.state.current_file_hash or "preview",
            cam_xyz=cam_xyz,
            camera_wb=camera_wb,
            gain_slices=self._preview_gain_slices(None),
            orientation=self.state.preview_orientation,
        )

    def display_transform_params(self, splash: bool = False, proofed: bool = True) -> tuple[str, Optional[bytes], Optional[tuple]]:
        """Everything the display transform needs for the current render, as
        ``(color_space, monitor_icc_bytes, proof)``.

        Single source of truth for every consumer of a rendered buffer — the canvas
        shader, the CPU overlay and the filmstrip thumbnail must agree, or the same
        frame shows two different colors. Renders arrive in the working space; a
        proof is *not* baked into them, it is folded into the display LUT here (see
        ``get_display_lut``), which is what lets a GPU texture go to the shader
        untouched. ``splash`` marks the embedded camera thumbnail, already sRGB.
        ``proofed`` is False for a working-space buffer that is not a print: the
        negative peek shows the scan, which a paper simulation would misdescribe.
        """
        if splash:
            return ColorSpace.SRGB.value, self.state.monitor_icc_bytes, None
        proof = self.proof_profiles() if proofed else None
        return self.state.workspace_color_space, self.state.monitor_icc_bytes, proof

    def proof_profiles(self) -> Optional[ProofCondition]:
        """The `ProofCondition` the preview simulates, or None when off."""
        if not self.state.soft_proof_enabled:
            return None
        icc_input = self.effective_input_icc()
        icc_output = self.effective_proof_icc()
        if not (icc_input or icc_output):
            return None
        st = self.state
        return ProofCondition(
            icc_input,
            icc_output,
            st.proof_intent,
            st.proof_black_point,
            st.proof_paper_white,
            st.proof_ink_black,
            # A warning drawn into the display LUT would describe a gamut nothing is being
            # proofed to when the output leg is absent.
            st.proof_gamut_warning and bool(icc_output),
        )

    def set_proof_field(self, name: str, value: Any) -> None:
        """Set one proof-condition field, persist it and re-render.

        One setter for all of them: each is an independent app-level preference that
        reaches the render only by changing the display LUT's cache key.
        """
        if getattr(self.state, name) == value:
            return
        setattr(self.state, name, value)
        self.session.save_icc_prefs()
        self.request_render()
        self.repaint_display()

    def save_proof_condition(self, name: str) -> None:
        """Store the current proof settings under `name`, replacing a condition of the
        same name."""
        entry = {
            "name": name,
            "icc": self.state.proof_icc_path,
            "intent": self.state.proof_intent,
            "black_point": self.state.proof_black_point,
            "paper_white": self.state.proof_paper_white,
            "ink_black": self.state.proof_ink_black,
        }
        others = [c for c in self.state.proof_conditions if c.get("name") != name]
        self.state.proof_conditions = sorted([*others, entry], key=lambda c: c["name"].lower())
        self.session.save_icc_prefs()
        self.config_updated.emit()

    def delete_proof_condition(self, name: str) -> None:
        self.state.proof_conditions = [c for c in self.state.proof_conditions if c.get("name") != name]
        self.session.save_icc_prefs()
        self.config_updated.emit()

    def reset_proof_condition(self) -> None:
        """The None preset: proof the export target, simulate nothing.

        Not "proofing off": the proof still runs, it just shows the export's own gamut
        rather than a sheet of paper's limits. Every named preset is a departure from this,
        and it is the state a frame should be judged in before a paper is chosen.
        """
        st = self.state
        st.soft_proof_enabled = True
        st.proof_icc_path = None
        # The intent is part of the baseline too, or None would not match itself and the
        # preset box would go blank the moment you picked it.
        st.proof_intent = ProofIntent.RELATIVE_COLORIMETRIC.value
        st.proof_black_point = False
        st.proof_paper_white = False
        st.proof_ink_black = False
        st.proof_gamut_warning = False
        self.session.save_icc_prefs()
        self.config_updated.emit()
        self.request_render()
        self.repaint_display()

    def apply_proof_condition(self, name: str) -> None:
        """Load a saved preset. The gamut warning is deliberately not part of one: it is
        a way of looking at the frame, not a property of the printer and paper."""
        entry = next((c for c in self.state.proof_conditions if c.get("name") == name), None)
        if entry is None:
            return
        st = self.state
        icc = entry.get("icc")
        st.proof_icc_path = icc if icc and os.path.exists(icc) else None
        st.proof_intent = entry.get("intent") if entry.get("intent") in PROOF_INTENT_LABELS else ProofIntent.RELATIVE_COLORIMETRIC.value
        st.proof_black_point = bool(entry.get("black_point", False))
        st.proof_paper_white = bool(entry.get("paper_white", False))
        st.proof_ink_black = bool(entry.get("ink_black", False))
        self.session.save_icc_prefs()
        self.config_updated.emit()
        self.request_render()
        self.repaint_display()

    def gray_proof_profile(self) -> str:
        """While a color frame previews through a gray profile: the proof profile's file name, or the
        export color space it follows. Else "". The export profile carries to every file."""
        if not self.proof_active() or is_mono(self.state.config.process):
            return ""
        icc = self.effective_proof_icc()
        if not icc or not is_gray_profile(icc):
            return ""
        if self.state.proof_icc_path:
            return os.path.splitext(os.path.basename(self.state.proof_icc_path))[0]
        return self.state.config.export.export_color_space

    def toggle_proof_scopes(self) -> None:
        """Proof Scopes reads the soft proof, so with the proof off the key changes nothing and says why."""
        if not self.state.soft_proof_enabled:
            self.set_status(tr("Proof Scopes needs Proof on Screen. Turn on the soft proof first."), 3000, "warning")
            return
        self.set_proof_field("proof_scopes", not self.state.proof_scopes)
        self.config_updated.emit()

    def scopes_proofed(self) -> bool:
        """True when the Analysis scopes read the proofed print: Proof Scopes is on and a proof runs on a print."""
        st = self.state
        return st.proof_scopes and not (st.negative_peek or st.flat_peek) and self.proof_profiles() is not None

    def scope_proof_lut(self) -> Optional[np.ndarray]:
        """The proof the scopes bin through, working space in and out; None when they read the render."""
        if not self.scopes_proofed():
            return None
        from negpy.infrastructure.display.color_mgmt import get_scope_proof_lut

        return get_scope_proof_lut(self.state.workspace_color_space, self.proof_profiles())

    def proof_active(self) -> bool:
        """True when the preview should soft-proof: the toggle is on and an input or
        output profile is available. Off → preview is the edit on the monitor."""
        return self.state.soft_proof_enabled and bool(self.state.icc_input_path or self.effective_proof_icc())

    def set_soft_proof(self, enabled: bool) -> None:
        """Toggle preview soft-proofing through the Output/Input ICC (preview only)."""
        if self.state.soft_proof_enabled == enabled:
            return
        self.state.soft_proof_enabled = enabled
        self.session.save_icc_prefs()
        self.config_updated.emit()
        self.request_render()
        self.repaint_display()

    def _pool_overwritten(self) -> bool:
        """True while the shared GPU output texture holds, or will hold, another render than the edit on screen."""
        return self._shown_pool_stamp != self._pool_overwrites

    def picture_is_whole(self) -> bool:
        """Whether the canvas can draw its picture again: no proof or compare render has its texture."""
        shown = self.state.canvas_value("base_positive")
        return not (isinstance(shown, GPUTexture) and shown.pooled and self._pool_overwritten())

    def repaint_display(self) -> None:
        """Repaint the frame on screen through the current display transform, before the render
        that follows lands. Skipped while the shared GPU output texture holds another render, and
        after a turn or flip, when base_positive is still the frame from before it."""
        proof = self.state.proof
        if proof is not None and proof.display != self.display_transform_params():
            self._print_proof()  # its pictures are in the old colors
        if self.state.last_metrics.get("display_orient") is None and self.picture_is_whole():
            self.display_transform_changed.emit()

    def _apply_monitor_profile(self) -> None:
        """Resolve the effective display profile (override else detected), push it to
        every preview path, and re-render. Display-only; export is unaffected."""
        from negpy.infrastructure.display.color_mgmt import icc_bytes_for_space

        override = self.state.monitor_profile_override
        effective = icc_bytes_for_space(override) if override else self.state.monitor_icc_detected_bytes
        self.state.monitor_icc_bytes = effective
        if self.canvas is not None:
            self.canvas.set_monitor_profile(effective)
        self.request_render()
        self.repaint_display()
        self.monitor_profile_changed.emit()

    def set_monitor_detected(self, detected_bytes: Optional[bytes]) -> None:
        """Record the auto-detected screen profile and re-resolve the effective one."""
        self.state.monitor_icc_detected_bytes = detected_bytes
        self._apply_monitor_profile()

    def set_monitor_override(self, cs_name: Optional[str]) -> None:
        """Set the manual display-profile override (None = use detected) and persist it."""
        self.state.monitor_profile_override = cs_name
        self.session.save_icc_prefs()
        self._apply_monitor_profile()

    def request_render(
        self,
        readback_metrics: bool = True,
        config_override: Optional[WorkspaceConfig] = None,
        ephemeral: bool = False,
        compare_capture: bool = False,
        *,
        keep_overlays: bool = False,
    ) -> None:
        """
        Dispatches a render task to the worker thread.
        Direct callers bypass the debounce; the timer is cancelled to avoid a duplicate.

        config_override renders an alternate config (e.g. the before/after baseline) without
        mutating session state; pass readback_metrics=False so it doesn't disturb
        histogram/bounds persistence.

        compare_capture marks the baseline render whose pixels are stashed for the
        before/after split instead of being displayed.
        """
        if config_override is None:
            self._render_debounce.stop()
        lens_token = lens_decode_token(metadata_lens_corrections(self.state.config), self.state.config.flatfield)
        if not ephemeral and self.state.current_file_path and lens_token != self.state.preview_lens_token:
            self.load_file(self.state.current_file_path, preserve_zoom=True)
            return
        # Undo, history and work prints restore a config without apply_config's decode check.
        if (
            not ephemeral
            and self.state.current_file_path
            and self._foreground_preview_generation is None
            and self._decoded_source_token is not None
            and source_token(self.state.config) != self._decoded_source_token
        ):
            self.load_file(self.state.current_file_path, preserve_zoom=True)
            return

        # The scan peeks repaint over a render, so only an edit since they opened ends them.
        plain = config_override is None
        ends_overlays = plain and not keep_overlays
        if ends_overlays and self.state.average_peek:
            if self._average_peek_hash != self.state.current_file_hash:
                self._carry_average_peek()
                return
            self.state.average_peek = False
            self.average_peek_changed.emit(False)
        if ends_overlays and (self.state.negative_peek or self.state.embedded_peek) and not self._peek_shows(self.state.config):
            self.reset_all_peeks()

        # The cells were printed from the config as it stood, so once the edit moves they prove
        # something else. Zone pins die the same way.
        if ends_overlays:
            self._close_proof()
            self._drop_zone_pins()

        # Flat Scan follows the edit. From here on an override is tested as config_override,
        # never as plain: a flat render filed under the print's memo key repaints as the print.
        flat_scan = plain and not ephemeral and self.state.flat_peek
        if flat_scan:
            config_override = flat_master_config(self.state.config)

        if self.state.preview_raw is None:
            return

        preview_raw = self.state.preview_raw
        if preview_raw is None:
            return

        # A drag passes readback_metrics=False, the release True. Interactive frames go
        # through the proxy, so full resolution arrives only once the gesture settles. The baseline
        # capture wants no metrics but full resolution: it is painted beside the edit, and a
        # proxy would show softer pixels on one side of the divider.
        interactive = not readback_metrics and not compare_capture
        ir_buffer = self.state.preview_ir
        detect_buffer = self.state.preview_detect
        rotation_view = config_override is None and not ephemeral and not compare_capture and self._shows_film(interactive)
        crop_preview_full = rotation_view or (self.state.active_tool in UNCROPPED_PREVIEW_TOOLS and not compare_capture)
        if (interactive or crop_preview_full) and self.state.preview_proxy is not None:
            preview_raw = self.state.preview_proxy
            # The IR and detection planes must follow the image they are read against.
            ir_buffer = self.state.preview_ir_proxy
            detect_buffer = self.state.preview_detect_proxy
        if self.state.ice_status:
            ir_buffer = None  # the decode already ran the chosen IR Removal
        hold_scopes = rotation_view and self.hand_geometry is not None
        if plain and not ephemeral:
            self._unsettled = interactive or hold_scopes
        film = (preview_raw, self._film_render_key(), self.state.config.geometry.fine_rotation) if rotation_view else None
        if film is not None and self._film is not None and film[0] is self._film[0] and film[1] == self._film[1]:
            if not hold_scopes or self.film_geometry() is not self.hand_geometry:
                self.film_moved.emit()  # the hand moves the film itself, but not for an undo under it
            if hold_scopes and self.state.peek_frame is None:
                self._dispatched_render_state = self._render_state()
                return
        after_film, self._film = self._film, film
        # Another view, or a tool that shows the uncropped scan, leaves the picture on screen in its place.
        if plain and not ephemeral and (rotation_view or not crop_preview_full):
            self.print_awaited = not rotation_view
            if self.print_awaited and after_film is not None and after_film[1][0] == self.state.current_file_hash:
                self.film_moved.emit()
            elif after_film is None:
                self.render_starting.emit()

        target_size = self.preview_long_edge(preview_raw)

        # Only a plain render of the saved edit is reproducible on navigate-back. Overrides,
        # splash and tool previews are not memoized. Interactive frames are excluded: a proxy
        # render filed under the full-resolution key would be painted back as the real one.
        memo_key = ""
        if config_override is None and not ephemeral and not crop_preview_full and not interactive:
            memo_key = self._render_memo_key()
        if not compare_capture:
            self._expected_render_key = memo_key
        compare_key = self._render_memo_key(config_override) if compare_capture and config_override is not None else ""

        dip = self.active_diptych()
        halves = dip[1] if dip is not None else None
        if halves is not None and flat_scan:
            halves = tuple(flat_master_config(half) for half in halves)
        cam_xyz, camera_wb = self._effective_cam_xyz()
        interactive_scopes = self._interactive_scopes() if interactive and config_override is None and not ephemeral else None
        task = RenderTask(
            buffer=preview_raw,
            config=config_override if config_override is not None else self.state.config,
            config_override=config_override is not None,
            source_hash=self.state.current_file_hash or "preview",
            preview_size=target_size,
            gpu_enabled=self.state.gpu_enabled,
            # A drag of the edit itself reads metrics back from the proxy, so the Analysis
            # panel tracks it. An override must not replace the edit's histograms.
            readback_metrics=readback_metrics
            or (interactive and config_override is None and not ephemeral and (not hold_scopes or self._overlays_follow_film())),
            ir_buffer=ir_buffer,
            detect_buffer=detect_buffer,
            crop_preview_full=crop_preview_full,
            rotation_view=rotation_view,
            hold_scopes=hold_scopes,
            hold_meter=interactive and plain and (self._warping or self.hand_geometry is not None),
            ephemeral=ephemeral,
            memo_key=memo_key,
            compare=compare_capture,
            compare_key=compare_key,
            interactive=interactive,
            # Mirrors should_update_thumb, minus its pending-task check.
            wants_thumbnail=(
                not interactive
                and not ephemeral
                and not crop_preview_full
                and config_override is None
                and self.state.config is not self._thumb_config
            ),
            cam_xyz=cam_xyz,
            camera_wb=camera_wb,
            diptych=halves,
            split_x=dip[0]["split_x"] if dip is not None else 0.5,
            gutter_thickness=dip[0]["gutter_thickness"] if dip is not None else 0.0,
            split_axis=str(dip[0].get("split_axis") or "x") if dip is not None else "x",
            gain_slices=self._preview_gain_slices(dip),
            source_orientation=self.state.preview_orientation,
            scan_size=self.state.original_res,
            full_size=not ephemeral and holds_grain(preview_raw.shape, self.state.original_res),
            film_base=self.film_base(),
            interactive_scopes=interactive_scopes,
            turn_gen=self._geometry_turn_gen,
            scope_lut=self.scope_proof_lut(),
            canvas_on_gpu=self.state.gpu_enabled and not self.state.gpu_viewport_failed,
        )

        self._cancel_neighbor_prefetch()
        if plain and not ephemeral:
            self._dispatched_render_state = self._render_state()

        if self._is_rendering:
            if compare_capture and self._pending_render_task is not None and not self._pending_render_task.compare:
                return
            self._pending_render_task = task
            return

        self._emit_render_task(task)

    def is_rendering_or_loading(self) -> bool:
        return (
            self._is_rendering
            or self._pending_render_task is not None
            or self._render_debounce.isActive()
            or self._foreground_preview_generation is not None
        )

    def _in_film_view(self) -> bool:
        """The crop tool or a drag has a film view up: the film, or a print in its place under the tool."""
        if self.state.active_tool == ToolMode.CROP_MANUAL and self.canvas is not None and self.canvas.film is not None:
            return True
        return bool(self.state.last_metrics.get("rotation_view")) and self.hand_geometry is not None

    def other_view_lands(self) -> bool:
        """The render that runs shows another view, or the uncropped scan of a tool."""
        return self._is_rendering and self._other_view_runs

    def _render_state_unchanged(self) -> bool:
        last = self._dispatched_render_state
        return not self._render_debounce.isActive() and last is not None and all(a is b for a, b in zip(self._render_state(), last))

    def _emit_render_task(self, task: RenderTask) -> None:
        if task.compare:
            self._in_flight_compare_key = task.compare_key
            if task.gpu_enabled and not self.state.gpu_viewport_failed:
                st = self.state
                can_keep = (
                    self._render_state_unchanged()
                    and st.peek_frame is None
                    and not st.flat_peek
                    and not st.average_peek
                    and st.proof is None
                    and st.last_metrics.get("render_identity") == (st.current_file_hash, st.config)
                    and not st.last_metrics.get("crop_preview_full")
                    and not st.last_metrics.get("splash")
                )
                can_clone = can_keep and not self._pool_overwritten()
                self.compare_render_starting.emit(can_clone, can_keep)
            if task.gpu_enabled:
                self._shared_texture_taken()
                self._pool_overwrites += 1
        self._is_rendering = True
        self._other_view_runs = not task.compare and (task.config_override or (task.crop_preview_full and not task.rotation_view))
        self._emit_render(task)

    def move_rotation(self, angle: float) -> None:
        """A Fine Rotation handle moved: turn the picture on screen now, and have the render that follows
        show the whole film."""
        if not self._turns_the_edit():
            edit = self.state.config.geometry
            self._turn_start = (self.state.current_file_hash, edit, self._crop_before_turns(edit))
        (_photo, edit, start), raw = self._turn_start, self.state.preview_raw
        turned = replace(edit, fine_rotation=angle)
        self.hand_geometry = turned_crop(start, turned, raw.shape) if raw is not None else turned
        self.rotation_live.emit(self.hand_geometry)

    def _turns_the_edit(self) -> bool:
        """False with no handle down, and after an undo, a quarter turn or another photo under the hand."""
        if self._turn_start is None:
            return False
        (photo, began, start), edit = self._turn_start, self.state.config.geometry
        moved = replace(began, fine_rotation=edit.fine_rotation, crop_detect_key=edit.crop_detect_key)
        if began.crop_from_auto:
            moved = replace(moved, crop_rect=edit.crop_rect)
        elif self.state.preview_raw is not None:
            moved = turned_crop(start, moved, self.state.preview_raw.shape)
        return photo == self.state.current_file_hash and moved == edit

    def end_rotation_drag(self) -> None:
        """Before the release commits, so its render is the print again."""
        self._turn_start = self.hand_geometry = None
        self.rotation_live_ended.emit()

    def film_geometry(self) -> GeometryConfig:
        """The geometry the canvas shows the whole film under: the hand's, then the edit's."""
        if self.hand_geometry is not None and self._turns_the_edit():
            return self.hand_geometry
        return self.state.config.geometry

    def begin_warp_drag(self) -> None:
        """A Fine Rotation, Tilt, Swing or distortion handle is down: its frames hold the meter."""
        self._warping = True

    def finish_warp_drag(self) -> None:
        """The handle is up. A drag back to where it began commits nothing, so the settled frame has to be asked for."""
        self.end_rotation_drag()
        self._warping = False
        self.rotation_guide_dropped.emit()
        if self._unsettled:
            self.request_render()

    def preview_long_edge(self, preview: np.ndarray) -> float:
        return float(max(preview.shape[:2]) if self.state.preview_full else APP_CONFIG.preview_render_size)

    def _shows_film(self, interactive: bool) -> bool:
        """The crop tool and a Fine Rotation drag show the whole film, turned by the canvas, except where
        something on the canvas is laid out for the print."""
        st = self.state
        turning = (
            interactive
            and self.hand_geometry is not None
            and st.active_tool not in UNCROPPED_PREVIEW_TOOLS
            and not st.zones_overlay
            and not st.last_metrics.get("gpu_fallback")
        )
        return (
            (turning or st.active_tool == ToolMode.CROP_MANUAL)
            and st.gpu_enabled
            and not st.gpu_viewport_failed
            and not (st.compare_mode or st.compare_hold or st.proof is not None or st.export_size_view)
            and not (st.flat_peek or st.average_peek or st.negative_peek or st.embedded_peek or st.flatfield_peek)
            and self.active_diptych() is None
        )

    def _film_render_key(self) -> tuple:
        """What a render of the whole film depends on, and whether it brings the metrics back. A turn and a crop are
        not in it: the canvas moves them."""
        config = self.state.config
        still = replace(config.geometry, fine_rotation=0.0, crop_rect=None, crop_detect_key="")
        return self.state.current_file_hash, replace(config, geometry=still), self._overlays_follow_film()

    def _overlays_follow_film(self) -> bool:
        """Something drawn on the canvas reads the frame's film coordinates, which come with the metrics."""
        st = self.state
        return bool(st.active_tool != ToolMode.NONE or st.dust_overlay_mode != "off" or (st.config.local.masks and st.local_masks_shown))

    def _emit_render(self, task: RenderTask) -> None:
        """Start *task*. The texture on screen is read here, at dispatch, because a queued task
        starts only after the frame before it is shown or dropped."""
        with self.state.metrics_lock:
            shown, identity = self.state.last_metrics.get("base_positive"), self.state.last_metrics.get("render_identity")
        shown = shown if isinstance(shown, GPUTexture) else None
        moved = bool(identity) and identity[1].geometry != task.config.geometry
        if (shown, moved, self._pool_overwrites) != (task.displayed_output, task.displayed_moved, task.pool_stamp):
            task = replace(task, displayed_output=shown, displayed_moved=moved, pool_stamp=self._pool_overwrites)
        self.render_requested.emit(task)

    def _interactive_scopes(self) -> frozenset[str]:
        """The scope passes a drag frame runs: those of the Analysis tab in front. The joint color
        histogram joins them while the gamut read-out has an output profile."""
        scopes = _VIEW_SCOPES.get(self.state.active_analysis_view, _HIST_ONLY)
        proof = self.proof_profiles()
        if proof is not None and proof.output_icc:
            scopes = scopes | {"color_hist"}
        return scopes

    def refresh_analysis_scopes(self) -> None:
        """Render again when the Analysis tab now in front needs a scope pass the last drag frame
        skipped. A gesture that ends without a commit leaves no full render behind it."""
        with self.state.metrics_lock:
            ran = self.state.last_metrics.get("scope_subset")
        if ran is None or self._interactive_scopes() <= ran:
            return
        st = self.state
        # A plain render ends these peeks, and they show no scopes of the print.
        if st.flat_peek or st.average_peek or st.negative_peek or st.embedded_peek or st.flatfield_peek:
            return
        self.request_render()

    def _baseline_compare_config(self) -> WorkspaceConfig:
        reference = self.state.compare_reference
        if reference is not None:
            return reference_compare_config(reference, self.state.config)
        return baseline_compare_config(self.state.config)

    def shown_baseline(self) -> Optional[WorkspaceConfig]:
        """The edit of the comparison's other print, or None until that is on the canvas. A film stock or a locked
        measurement starts no print, so that edit is not always the baseline of the current one."""
        before = self._compare_before_config
        if before is None or not isinstance(self.state.compare_before, GPUTexture) or before.geometry != self.state.config.geometry:
            return None
        return before if self.state.compare_before_key == self._render_memo_key(before) else None

    def _compare_before_key(self) -> str:
        """Identity of the stashed baseline frame. Creative edits leave it alone (they are
        reset in the baseline anyway); geometry, process and display changes invalidate it."""
        return self._render_memo_key(self._baseline_compare_config())

    def _compare_turn(self) -> Tuple[int, bool, bool]:
        """The quarter turns and flips of the current frame. A baseline from before one is
        squashed or mirrored beside the edit."""
        geo = self.state.config.geometry
        return geo.rotation, geo.flip_horizontal, geo.flip_vertical

    def _request_compare_baseline(self) -> None:
        if self.state.preview_raw is None:
            return
        if not self._is_rendering and self.state.last_metrics.get("display_orient") is not None:
            self.rerender_active_view()
            return
        self.request_render(readback_metrics=False, config_override=self._baseline_compare_config(), compare_capture=True)

    def _drop_compare_before(self, *, redraw: bool = True) -> None:
        prev = self.state.compare_before
        if prev is None:
            return
        self.state.compare_before = None
        if redraw:
            self.compare_frame_ready.emit()
        else:
            self.compare_before_staged.emit(False)
        if isinstance(prev, GPUTexture):
            prev.destroy()

    def _capture_compare_before(self, metrics: Dict[str, Any]) -> None:
        """Keep the baseline render's pixels for the split. The GPU pool overwrites its
        textures on the next frame, so clone in VRAM (or read back on CPU path) now. An HQ
        frame has memory of its own, which is kept as it is."""
        buffer = metrics.get("base_positive")
        was_gpu_pool = isinstance(buffer, GPUTexture)
        if was_gpu_pool:
            assert isinstance(buffer, GPUTexture)
            on_gpu = self.state.gpu_enabled and not self.state.gpu_viewport_failed
            last = self.state.last_metrics  # a print from the CPU gets its baseline from there too, but Flat Scan is no print
            if on_gpu and (last.get("flat_intent") or not isinstance(last.get("base_positive"), np.ndarray)):
                try:
                    cloned = buffer.clone_gpu() if buffer.pooled else buffer
                    prev = self.state.compare_before
                    self.state.compare_before = cloned
                    self.state.compare_before_rect = metrics.get("content_rect")
                    self._compare_before_config = self._baseline_compare_config()
                    self.state.compare_before_key = self._render_memo_key(self._compare_before_config)
                    self._compare_before_turn = self._compare_turn()
                    # The compare render overwrote the pool texture the canvas samples: a hold presents
                    # the baseline at once, a split waits for the next edit render.
                    self.compare_before_staged.emit(True)
                    if isinstance(prev, GPUTexture):
                        prev.destroy()
                    return
                except Exception:
                    logger.exception("Failed to clone before/after baseline in VRAM; falling back to readback")
            try:
                readback = buffer.readback()
            except Exception:
                logger.exception("Failed to read back the before/after baseline frame")
                self.compare_before_staged.emit(True)
                return
            buffer = np.ascontiguousarray(readback[:, :, :3]) if readback.ndim == 3 and readback.shape[2] >= 3 else readback
        if not isinstance(buffer, np.ndarray):
            return
        prev = self.state.compare_before
        self.state.compare_before = buffer
        self.state.compare_before_rect = metrics.get("content_rect")
        self._compare_before_config = self._baseline_compare_config()
        self.state.compare_before_key = self._render_memo_key(self._compare_before_config)
        self._compare_before_turn = self._compare_turn()
        if was_gpu_pool:
            self.compare_before_staged.emit(True)
        self.compare_frame_ready.emit()
        if isinstance(prev, GPUTexture):
            prev.destroy()

    def exit_compare(self) -> None:
        """Leave the before/after split and drop the stashed baseline frame."""
        prev = self.state.compare_before
        was_mode = self.state.compare_mode
        was_hold = self.state.compare_hold
        self._card_compare_saved = None
        self.state.compare_before = None
        self.state.compare_before_rect = None
        self.state.compare_before_key = ""
        self.state.compare_reference = None
        self.state.compare_reference_label = ""
        self.state.compare_mode = False
        self.state.compare_hold = False
        if was_mode:
            self.compare_changed.emit(False)
        if was_hold:
            self.compare_hold_changed.emit(False)
        if prev is not None and not was_mode and not was_hold:
            self.compare_before_staged.emit(False)
        if isinstance(prev, GPUTexture):
            prev.destroy()

    def close_compare(self) -> None:
        """Turn the split off. The crop tool shows the print under a split, and the whole film without one."""
        self.exit_compare()
        if self._shows_film(interactive=False):
            self.request_render(keep_overlays=True)

    def compare_with_history_step(self, index: int) -> None:
        """Open the split against a history step instead of the default conversion."""
        file_hash = self.state.current_file_hash
        if not file_hash:
            return
        # The live top step may not be persisted yet: it lives in state.config.
        config = self.state.config if index == self.state.undo_index else self.session.repo.load_history_step(file_hash, index)
        self._compare_with(config, tr("STEP {number}", number=index))

    def compare_with_work_print(self, name: str) -> None:
        """Open the split against a work print instead of the default conversion."""
        file_hash = self.state.current_file_hash
        if not file_hash:
            return
        self._compare_with(self.session.repo.load_work_print(file_hash, name), name.upper())

    def _compare_with(self, config: Optional[WorkspaceConfig], label: str) -> None:
        if config is None or self.state.preview_raw is None:
            return
        if self._card_compare_saved is not None:
            self.end_card_compare()
        self.state.compare_reference = config
        self.state.compare_reference_label = label
        if not self.state.compare_mode:
            self.toggle_compare()
            return
        # Drop the old reference's pixels, or they show under the new badge until the render lands.
        self.state.compare_before_rect = None
        self.state.compare_before_key = ""
        self._drop_compare_before(redraw=True)
        self._request_compare_baseline()

    def begin_compare_hold(self) -> None:
        """Show the baseline over the whole picture until end_compare_hold. Only over the print:
        a peek, the proof view or an uncropped tool view has no baseline that lines up."""
        st = self.state
        if (
            st.preview_raw is None
            or st.proof is not None
            or st.negative_peek
            or st.flat_peek
            or st.average_peek
            or st.embedded_peek
            or st.flatfield_peek
            or st.export_size_view
            or st.active_tool in UNCROPPED_PREVIEW_TOOLS
        ):
            return
        # Kept after release, so the next hold on this frame needs no render. Drop a stale
        # baseline before raising compare_hold so a rotated/cropped edit never flashes it.
        need_baseline = not isinstance(st.compare_before, (np.ndarray, GPUTexture)) or st.compare_before_key != self._compare_before_key()
        if need_baseline and st.compare_before is not None:
            st.compare_before_rect = None
            st.compare_before_key = ""
            self._drop_compare_before(redraw=False)
        st.compare_hold = True
        if need_baseline:
            self._request_compare_baseline()
        self.compare_hold_changed.emit(True)

    def end_compare_hold(self) -> None:
        if self._card_compare_saved is not None:
            return
        if self.state.compare_hold:
            self.state.compare_hold = False
            self.compare_hold_changed.emit(False)

    def begin_card_compare(self, config: WorkspaceConfig, label: str) -> None:
        """Hold *config* (the edit with one card at its defaults) over the picture until
        end_card_compare. It borrows the compare reference, which end_card_compare gives back."""
        st = self.state
        if st.compare_hold:
            return
        self._card_compare_saved = (st.compare_reference, st.compare_reference_label)
        st.compare_reference, st.compare_reference_label = config, label
        self.begin_compare_hold()
        if not st.compare_hold:
            st.compare_reference, st.compare_reference_label = self._card_compare_saved
            self._card_compare_saved = None

    def end_card_compare(self) -> None:
        if self._card_compare_saved is None:
            return
        was_hold = self.state.compare_hold
        self.state.compare_hold = False
        self._restore_card_compare()
        if was_hold:
            self.compare_hold_changed.emit(False)

    def _restore_card_compare(self) -> None:
        if self._card_compare_saved is None:
            return
        st = self.state
        st.compare_reference, st.compare_reference_label = self._card_compare_saved
        self._card_compare_saved = None
        # The stash holds the card's pixels, never the split's baseline.
        st.compare_before_rect = None
        st.compare_before_key = ""
        if st.compare_before is not None:
            self._drop_compare_before(redraw=True)
        elif st.compare_mode:
            self.compare_frame_ready.emit()
        if st.compare_mode:
            self._request_compare_baseline()

    def toggle_compare(self) -> None:
        """Toggle the before/after split between the edit and the auto baseline, or the
        history step or work print set by _compare_with."""
        if self.state.preview_raw is None:
            return
        if self._card_compare_saved is not None:
            self.end_card_compare()
        if self.state.compare_mode:
            self.close_compare()
        else:
            # Mutually exclusive with flat-peek: drop it so its toggle cannot stay lit while
            # the compare baseline is on screen. toggle_flat_peek exits compare the same way.
            if self.state.flat_peek:
                self.state.flat_peek = False
                self.flat_peek_changed.emit(False)
            if self.state.average_peek:
                self.state.average_peek = False
                self.average_peek_changed.emit(False)
            if self.state.negative_peek:
                self.state.negative_peek = False
                self.negative_peek_changed.emit(False)
            if self.state.embedded_peek:
                self.state.embedded_peek = False
                self.embedded_peek_changed.emit(False)
            self._end_export_size_view()
            if self.state.flatfield_peek:
                self.state.flatfield_peek = False
                self.flatfield_peek_changed.emit(False)
            # Same reason the strip and the peek are exclusive: both want the canvas.
            self._close_proof()
            need_baseline = (
                not isinstance(self.state.compare_before, (np.ndarray, GPUTexture))
                or self.state.compare_before_key != self._compare_before_key()
            )
            if need_baseline and self.state.compare_before is not None:
                self.state.compare_before_rect = None
                self.state.compare_before_key = ""
                self._drop_compare_before(redraw=False)
            self.state.compare_mode = True
            self.compare_changed.emit(True)
            # Reuses a baseline retained from compare_hold when its key still matches.
            if need_baseline:
                self._request_compare_baseline()

    def _transform_active_thumbnail(self, xform: QTransform) -> None:
        st = self.state
        idx = st.selected_file_idx
        if 0 <= idx < len(st.uploaded_files):
            key = asset_thumbnail_key(st.uploaded_files[idx])
            icon = st.thumbnails.get(key)
            sizes = icon.availableSizes() if icon is not None else []
            if sizes and icon is not None:
                st.thumbnails[key] = QIcon(icon.pixmap(sizes[0]).transformed(xform))
                self.session.asset_model.refresh_thumbnails([key])

    def rotate_active_display(self, direction: int) -> None:
        """Turn the active frame's displayed pixels, UV grid and filmstrip icon immediately
        while the authoritative settle render runs in the background."""
        turns = direction % 4
        if not turns:
            return
        self._geometry_turn_gen += 1
        self._transform_active_thumbnail(QTransform().rotate(-90 * direction))
        st = self.state
        if st.proof is not None or st.negative_peek or st.embedded_peek or st.flatfield_peek or st.export_size_view:
            return
        st.export_view = None
        with st.metrics_lock:
            uv = st.last_metrics.get("uv_grid")
            if isinstance(uv, np.ndarray) and uv.ndim == 3:
                st.last_metrics["uv_grid"] = np.ascontiguousarray(np.rot90(uv, k=turns))
            st.last_metrics.pop("normalized_log", None)
            cur_turns, fh = st.last_metrics.get("display_orient", (0, False))
            new_turns = (cur_turns - turns) % 4 if fh else (cur_turns + turns) % 4
            # Kept at (0, False) too, until a render lands: one in flight may have written a turn
            # into the shared output texture.
            st.last_metrics["display_orient"] = (new_turns, fh)
        before = st.compare_before
        if isinstance(before, np.ndarray) and before.ndim >= 2:
            if st.compare_before_rect is not None:
                st.compare_before_rect = turn_pixel_rect(st.compare_before_rect, before.shape[1], before.shape[0], turns)
            st.compare_before = np.ascontiguousarray(np.rot90(before, k=turns))
        canvas = self.canvas
        if canvas is not None:
            canvas.rotate_display(direction)

    def _turn_open_photo(self, turns: int) -> None:
        """rotate_active_display after Auto Orient. While the photo loads, the canvas still shows the one
        before it, so only the thumbnail turns."""
        with self.state.metrics_lock:
            shown = self.state.last_metrics.get("source_hash")
        if shown == self.state.current_file_hash:
            self.rotate_active_display(turns)
        else:
            self._transform_active_thumbnail(QTransform().rotate(-90 * turns))

    def flip_active_display(self, horizontal: bool) -> None:
        """Mirror the active frame's displayed pixels, UV grid and filmstrip icon immediately
        while the authoritative settle render runs in the background."""
        self._geometry_turn_gen += 1
        self._transform_active_thumbnail(QTransform().scale(-1.0, 1.0) if horizontal else QTransform().scale(1.0, -1.0))
        st = self.state
        if st.proof is not None or st.negative_peek or st.embedded_peek or st.flatfield_peek or st.export_size_view:
            return
        st.export_view = None
        with st.metrics_lock:
            uv = st.last_metrics.get("uv_grid")
            if isinstance(uv, np.ndarray) and uv.ndim == 3:
                st.last_metrics["uv_grid"] = np.ascontiguousarray(np.fliplr(uv) if horizontal else np.flipud(uv))
            st.last_metrics.pop("normalized_log", None)
            cur_turns, fh = st.last_metrics.get("display_orient", (0, False))
            new_turns = cur_turns if horizontal else (cur_turns + 2) % 4
            new_fh = not fh
            st.last_metrics["display_orient"] = (new_turns, new_fh)
        before = st.compare_before
        if isinstance(before, np.ndarray) and before.ndim >= 2:
            if st.compare_before_rect is not None:
                st.compare_before_rect = flip_pixel_rect(st.compare_before_rect, before.shape[1], before.shape[0], horizontal)
            st.compare_before = np.ascontiguousarray(np.fliplr(before) if horizontal else np.flipud(before))
        canvas = self.canvas
        if canvas is not None:
            canvas.flip_display(horizontal)

    def rerender_active_view(self) -> None:
        """Re-render after a rotate or flip. Keeps the compare split, whose baseline half
        re-captures on the key change. A scan peek ends, as on every committed rotation."""
        if self.state.negative_peek or self.state.embedded_peek:
            self.reset_all_peeks()
        if self.state.flatfield_peek:
            self._paint_flatfield_peek()
        elif self.state.average_peek:
            self._render_average_peek()
        else:
            self.request_render()

    # --- Flat ("for editing elsewhere") master output -----------------------

    def set_flat_output(self, enabled: bool) -> None:
        """Toggle the flat digital-intermediate output intent (export + peek)."""
        if self.state.flat_output == enabled or self._intent_before_recipe is not None:
            return
        self.state.flat_output = enabled
        if enabled:
            self.state.linear_output = False
        self.session.save_flat_output_prefs()
        # Flat masters default to full resolution; only honour Print/Pixels when the
        # user explicitly selects those modes in the export panel.
        if enabled and self.state.config.export.export_resolution_mode == ExportResolutionMode.PRINT.value:
            self.session.update_config(
                replace(
                    self.state.config,
                    export=replace(
                        self.state.config.export,
                        export_resolution_mode=ExportResolutionMode.ORIGINAL.value,
                    ),
                ),
                persist=True,
            )
        self.flat_output_changed.emit(enabled)
        if enabled:
            self.linear_output_changed.emit(False)
        # If a peek is active and flat output was turned off, drop back to the edit.
        if not enabled and self.state.flat_peek:
            self.toggle_flat_peek(force=False)

    def set_linear_output(self, enabled: bool) -> None:
        """Toggle the linear output intent (raw loader dump, no pipeline)."""
        if self.state.linear_output == enabled or self._intent_before_recipe is not None:
            return
        self.state.linear_output = enabled
        if enabled:
            self.state.flat_output = False
            self.flat_output_changed.emit(False)
            if self.state.flat_peek:
                self.toggle_flat_peek(force=False)
        self.session.save_flat_output_prefs()
        self.linear_output_changed.emit(enabled)

    def set_bake_on_export(self, enabled: bool) -> None:
        """Toggle the app-wide Bake on Export: freeze Auto Density / Auto Grade on every export."""
        if self.state.bake_on_export == enabled:
            return
        self.state.bake_on_export = enabled
        self.session.repo.save_global_setting("bake_on_export", enabled)
        self.bake_on_export_changed.emit(enabled)

    def _end_flat_scan(self) -> None:
        """End Flat Scan without a render, for a view that is about to take the canvas."""
        if self.state.flat_peek:
            self.state.flat_peek = False
            self.flat_peek_changed.emit(False)

    def toggle_flat_peek(self, force: Optional[bool] = None) -> None:
        """Preview the flat master render in the canvas without changing the saved edit.

        ``force`` sets an explicit state; otherwise toggles. Mutually exclusive with
        the before/after compare view.
        """
        if self.state.preview_raw is None:
            return
        target = (not self.state.flat_peek) if force is None else force
        if target == self.state.flat_peek:
            return

        if target:
            self.exit_compare()
            if self.state.negative_peek:
                self.state.negative_peek = False
                self.negative_peek_changed.emit(False)
            if self.state.embedded_peek:
                self.state.embedded_peek = False
                self.embedded_peek_changed.emit(False)
            self._end_export_size_view()
            if self.state.flatfield_peek:
                self.state.flatfield_peek = False
                self.flatfield_peek_changed.emit(False)
            self._close_proof()
            if self.state.active_tool in PRINT_ONLY_TOOLS:
                self.set_active_tool(ToolMode.NONE)

        self.state.flat_peek = target
        self.flat_peek_changed.emit(target)
        self.request_render()

    def _peek_context(self, source: np.ndarray) -> PipelineContext:
        """A geometry-only context scaled from the buffer the peek crops, as the render scales its own."""
        height, width = source.shape[:2]
        return PipelineContext(
            original_size=(height, width),
            scale_factor=render_scale_factor(source.shape),
            process_mode=self.state.config.process.process_mode,
            crop_preview_full=self.state.active_tool in UNCROPPED_PREVIEW_TOOLS,
            wants_uv_grid=False,
        )

    def _paint_negative_peek(self) -> None:
        """Put the decoded source on the canvas: un-inverted, un-normalized, no tone edits.

        Geometry is the one thing the peek does apply, through the same two processors
        the base and crop stages use, so the negative sits at the orientation and
        framing the user set. Everything after it is skipped: no metering, no
        inversion, no look. Only the working OETF follows, or a linear buffer shows as
        near-black. ``content_rect`` is cleared because no border stage ran to inset the
        picture.

        The source is in camera primaries, so the camera matrix runs here: painting those
        numbers as display RGB flattens the film base, which on a C-41 negative reads as a
        mask far weaker than the one in the file. The multipliers fold into the matrix
        whenever the decode skipped them: unbalanced sensor RGB renders the mask green.
        Reconstruction can override
        the decode to bake real white balance in instead (`highlight_reconstruction_bakes_wb`);
        folding it again here would double it, so the fold sits out whenever baking did.
        `lightbox_level` supplies the brightness a decode with no auto-brightness never gets.
        The proof stays off: this is the scan, not a print.
        """
        source = self.state.preview_raw
        if source is None:
            return
        geometry = self.state.config.geometry
        context = self._peek_context(source)
        img = GeometryProcessor(geometry, sharp=True).process(source, context)
        process = self.state.config.process
        decoded_without_wb = effective_linear_raw(process) and not highlight_reconstruction_bakes_wb(process)
        matrix = camera_to_working_matrix(
            self.state.preview_cam_xyz,
            self.state.preview_camera_wb if decoded_without_wb else None,
        )
        level = lightbox_level(img, matrix)
        if not context.crop_preview_full:
            img = CropProcessor(geometry).process(img, context)
        self._store_peek_frame(
            lightbox_view(img, matrix, level),
            splash=False,
            crop_preview_full=context.crop_preview_full,
            # What the sharp view draws its parts from. The print's own identity is not that of these pixels, and an edit
            # of its look changes none of them.
            negative=(matrix, level),
            render_identity=None,
            override_identity=None if context.crop_preview_full else (self.state.current_file_hash, WorkspaceConfig(geometry=geometry)),
        )

    def toggle_negative_peek(self, force: Optional[bool] = None) -> None:
        """Show the negative as it was loaded, without changing the saved edit.

        ``force`` sets an explicit state; otherwise toggles. Mutually exclusive with
        the before/after compare view and the flat peek.
        """
        if self.state.preview_raw is None:
            return
        target = (not self.state.negative_peek) if force is None else force
        if target == self.state.negative_peek:
            return

        if target:
            self.exit_compare()
            if self.state.flat_peek:
                self.state.flat_peek = False
                self.flat_peek_changed.emit(False)
            if self.state.embedded_peek:
                self.state.embedded_peek = False
                self.embedded_peek_changed.emit(False)
            self._end_export_size_view()
            if self.state.flatfield_peek:
                self.state.flatfield_peek = False
                self.flatfield_peek_changed.emit(False)
            self._close_proof()

        self.state.negative_peek = target
        self._peek_sections = _peek_hidden_sections(self.state.config)
        self.negative_peek_changed.emit(target)

        if target:
            self._paint_negative_peek()
        else:
            self.request_render()

    def _load_embedded_preview(self) -> Optional[Any]:
        """The file's own embedded preview, read once per frame and kept in state.

        Read on first peek rather than kept from the load: the splash is skipped on a
        preview-cache hit. The half-frame slice is the active asset's, so a diptych peeks
        the half being edited.
        """
        if self.state.preview_embedded is not None:
            return self.state.preview_embedded
        path = self.state.current_file_path
        if not path:
            return None
        result = PreviewManager.try_splash_preview(path, half_slice=self._active_half())
        if result is None:
            return None
        self.state.preview_embedded = result[0]
        return self.state.preview_embedded

    def _paint_embedded_peek(self) -> None:
        """Put the camera's own preview on the canvas, at the user's geometry.

        The JPEG the camera wrote, so it carries that camera's white balance, tone curve and
        clipping, and none of NegPy's decode. Nothing is measured from it: the analysis chart
        keeps reading the frame's own metrics.

        Geometry runs against the preview's own pixel grid, which is not the raw's.
        """
        source = self._load_embedded_preview()
        if source is None:
            return
        geometry = self.state.config.geometry
        context = self._peek_context(source)
        img = GeometryProcessor(geometry, sharp=True).process(source, context)
        if not context.crop_preview_full:
            img = CropProcessor(geometry).process(img, context)
        # Already display-encoded sRGB, so no working OETF: the camera's curve is the whole
        # point of the view.
        self._store_peek_frame(img, splash=True, crop_preview_full=context.crop_preview_full)

    def _store_peek_frame(self, buffer: np.ndarray, splash: bool, crop_preview_full: bool, **keys: Any) -> None:
        """Put a painted peek on the canvas, beside the print in last_metrics. `interactive` is
        False: a prior Flat Peek render can leave it True, and right_panel then skips the histogram.
        `keys` overrides the defaults below."""
        self.state.peek_frame = {
            "base_positive": buffer,
            "content_rect": None,
            "crop_preview_full": crop_preview_full,
            "rotation_view": False,
            "render_long_edge": int(max(buffer.shape[:2])),
            "splash": splash,
            "flat_intent": False,
            "proof": False,
            "interactive": False,
            **keys,
        }
        self.image_updated.emit()

    def _paint_export_view(self) -> None:
        """Put the export render on the canvas. A print, so it takes the soft proof. Its long edge
        stands in for the scan's, so the zoom readout counts export pixels."""
        view = self.state.export_view
        if view is None:
            return
        key = view.get("key")
        params = key[2] if isinstance(key, tuple) and len(key) > 2 else None
        flat_intent = getattr(getattr(params, "exposure", None), "render_intent", None) == RenderIntent.FLAT
        self._store_peek_frame(
            view["buffer"],
            splash=False,
            crop_preview_full=False,
            content_rect=view["content_rect"],
            render_long_edge=max(self.state.original_res or (0, 0)),
            flat_intent=flat_intent,
            proof=True,
            export_view=True,
        )

    def toggle_export_size_view(self, force: Optional[bool] = None) -> None:
        """Show the frame as it exports, at the export size, without changing the edit. It follows
        each edit once its export render lands. Exclusive with the peeks, the compare view and the
        proof view."""
        if self.state.preview_raw is None:
            return
        target = (not self.state.export_size_view) if force is None else force
        if target == self.state.export_size_view:
            return
        if target:
            self.exit_compare()
            self.reset_all_peeks()
            self._end_flat_scan()
            self._close_proof()
        self.state.export_size_view = target
        self.export_size_view_changed.emit(target)
        if target and self.state.export_view is not None:
            self._paint_export_view()
        elif target:
            self._schedule_export_view()
        else:
            self.request_render()

    def _end_export_size_view(self) -> None:
        if self.state.export_size_view:
            self.state.export_size_view = False
            self.export_size_view_changed.emit(False)

    def _export_view_wanted(self) -> bool:
        st = self.state
        return (st.export_size_view or st.grain_focuser) and st.preview_raw is not None and bool(st.current_file_path)

    def _export_view_task(self) -> tuple[tuple, ExportTask]:
        """The export of the open frame with the Export panel's settings, as Export would run it,
        and the key that tells a later edit apart."""
        st = self.state
        params = flat_master_config(st.config) if st.flat_output else st.config
        export_conf = replace(st.config.export, icc_input_path=self.effective_input_icc(), icc_output_path=st.icc_output_path)
        export_conf = self._recipe_export(st.current_file_path, export_conf)
        if st.flat_output:
            export_conf = flat_export_config(export_conf)
        file_info = next(
            (f for f in st.uploaded_files if f.get("hash") == st.current_file_hash),
            {"name": os.path.basename(st.current_file_path or ""), "path": st.current_file_path, "hash": st.current_file_hash},
        )
        file_info, diptych = self._diptych_task(file_info)
        bounds_override = None
        if diptych is None:
            with st.metrics_lock:
                bounds_override = st.last_metrics.get("log_bounds")
        task = ExportTask(
            file_info=file_info,
            params=params,
            export_settings=preset_from_export_config(export_conf),
            gpu_enabled=st.gpu_enabled,
            bounds_override=bounds_override,
            diptych=diptych,
        )
        return (file_info.get("hash"), file_info.get("half"), params, export_conf, diptych, st.gpu_enabled), task

    def _schedule_export_view(self) -> None:
        """Drop an export render the edit has moved past and start the timer for a new one. Runs
        after each render, so the export uses that render's bounds."""
        if not self._export_view_wanted():
            self.state.export_view = None
            return
        view = self.state.export_view
        if view is not None and view["key"] != self._export_view_task()[0]:
            self.state.export_view = None
            self.export_view_ready.emit()
        if self.state.export_view is None:
            self._export_view_timer.start()

    def _dispatch_export_view(self) -> None:
        if self._export_view_busy or not self._export_view_wanted() or self.state.export_view is not None:
            return
        if self._export_view_thread is None:
            self._export_view_thread = QThread()
            self._export_view_worker = ExportViewWorker()
            self._export_view_worker.moveToThread(self._export_view_thread)
            self._export_view_requested.connect(self._export_view_worker.render)
            self._export_view_worker.finished.connect(self._on_export_view_done)
            self._export_view_thread.start()
        key, task = self._export_view_task()
        self._export_view_busy = True
        self._export_view_requested.emit(key, task)

    def _on_export_view_done(self, key: tuple, result: Optional[tuple]) -> None:
        self._export_view_busy = False
        if not self._export_view_wanted():
            return
        if result is not None and key == self._export_view_task()[0]:
            buffer, content_rect = result
            self.state.export_view = {"key": key, "buffer": buffer, "content_rect": content_rect}
            self.export_view_ready.emit()
            if self.state.export_size_view:
                self._paint_export_view()
        elif result is not None:
            # The edit moved on while this one rendered.
            self._export_view_timer.start()

    def toggle_embedded_peek(self, force: Optional[bool] = None) -> None:
        """Show the camera's embedded preview, without changing the saved edit.

        ``force`` sets an explicit state; otherwise toggles. Mutually exclusive with the
        other peeks, the before/after compare view and the proof view. A source that carries
        no preview (a scanner TIFF, most DNGs) says so and stays off.
        """
        if self.state.preview_raw is None:
            return
        target = (not self.state.embedded_peek) if force is None else force
        if target == self.state.embedded_peek:
            return

        if target and self._load_embedded_preview() is None:
            self.set_status(tr("This file carries no embedded preview"), 3000)
            self.embedded_peek_changed.emit(False)
            return

        if target:
            self.exit_compare()
            if self.state.flat_peek:
                self.state.flat_peek = False
                self.flat_peek_changed.emit(False)
            if self.state.negative_peek:
                self.state.negative_peek = False
                self.negative_peek_changed.emit(False)
            if self.state.flatfield_peek:
                self.state.flatfield_peek = False
                self.flatfield_peek_changed.emit(False)
            self._end_export_size_view()
            self._close_proof()

        self.state.embedded_peek = target
        self._peek_sections = _peek_hidden_sections(self.state.config)
        self.embedded_peek_changed.emit(target)

        if target:
            self._paint_embedded_peek()
        else:
            self.request_render()

    def _paint_flatfield_peek(self) -> None:
        """Paint the selected profile's reference times its gain, ±EVENNESS_RANGE as black..white:
        a good profile shows gray. With no stored reference, show the light its gain corrects.
        A sensor-layout profile takes the frame's EXIF orientation, quarter turns and flips only."""

        from negpy.features.flatfield.logic import EVENNESS_RANGE, GAIN_VIEW_RANGE, evenness_view, self_corrected
        from negpy.services.assets.flatfield import FlatFieldProfiles

        profile_id = self.state.config.flatfield.profile_id
        stored = FlatFieldProfiles.load_check(profile_id) if profile_id else None
        if stored is None:
            self.toggle_flatfield_peek(force=False)
            return
        profile = FlatFieldProfiles.get(profile_id)
        name = profile.name if profile else profile_id
        if stored.reference is not None:
            view, measured = evenness_view(self_corrected(stored.reference, stored.gain))
            check = stored.check or measured
            values = {"name": name, "low": check.low, "high": check.high, "color": check.color, "EVENNESS_RANGE": EVENNESS_RANGE}
            message = (
                tr(
                    "Check Flat Field '{name}': {low:+.1%} to {high:+.1%}, color ±{color:.1%}, reference clipped. Gray is even; full white or black is {EVENNESS_RANGE:.0%} off",
                    **values,
                )
                if check.clipped
                else tr(
                    "Check Flat Field '{name}': {low:+.1%} to {high:+.1%}, color ±{color:.1%}. Gray is even; full white or black is {EVENNESS_RANGE:.0%} off",
                    **values,
                )
            )
        else:
            view, _ = evenness_view(1.0 / stored.gain, span=GAIN_VIEW_RANGE)
            message = tr(
                "Flat Field '{name}' was saved before the check: showing the light it corrects, darker where there is less light. Save the profile again to check it",
                name=name,
            )
        if stored.sensor_layout:
            view = apply_exif_orientation(view, self.state.preview_orientation)
        # GeometryProcessor's order.
        geometry = self.state.config.geometry
        view = np.ascontiguousarray(apply_geometry_orientation(view, geometry.rotation, geometry.flip_horizontal, geometry.flip_vertical))
        h, w = view.shape[:2]
        scale = APP_CONFIG.preview_render_size / max(h, w)
        view = negpy_core.resize_linear(np.ascontiguousarray(view, dtype=np.float32), (round(w * scale), round(h * scale)))
        # Display-ready: the map is already black..white, so no working OETF.
        self._store_peek_frame(view, splash=False, crop_preview_full=False)
        self.set_status(message, 10000)

    def toggle_flatfield_peek(self, force: Optional[bool] = None) -> None:
        """Show how well the selected Flat Field profile corrects its own reference. Excludes the
        other peeks, the compare view and the proof view. With no profile it says so and stays off."""
        from negpy.services.assets.flatfield import FlatFieldProfiles

        if self.state.preview_raw is None:
            return
        target = (not self.state.flatfield_peek) if force is None else force
        if target == self.state.flatfield_peek:
            return
        profile_id = self.state.config.flatfield.profile_id
        if target and not (profile_id and FlatFieldProfiles.get(profile_id)):
            self.set_status(tr("Choose a Flat Field profile to check"), 3000)
            self.flatfield_peek_changed.emit(False)
            return

        if target:
            self.exit_compare()
            for flag, signal in (
                ("flat_peek", self.flat_peek_changed),
                ("negative_peek", self.negative_peek_changed),
                ("embedded_peek", self.embedded_peek_changed),
            ):
                if getattr(self.state, flag):
                    setattr(self.state, flag, False)
                    signal.emit(False)
            self._end_export_size_view()
            self._close_proof()

        self.state.flatfield_peek = target
        self.flatfield_peek_changed.emit(target)

        if target:
            self._paint_flatfield_peek()
        else:
            self.request_render()

    def _enabled_presets(self) -> List[ExportPreset]:
        return [p for p in self.state.export_presets if p.enabled]

    def _validate_preset_paths(self, presets: List[ExportPreset]) -> bool:
        """Returns True if all absolute-path presets have a valid directory configured."""
        from PyQt6.QtWidgets import QFileDialog

        for p in presets:
            if p.output_mode == ExportPresetOutputMode.ABSOLUTE and is_unset_output_path(p.output_path):
                new_path = QFileDialog.getExistingDirectory(
                    None, tr("Select output folder for preset '{name}'", name=p.name), os.path.expanduser("~")
                )
                if not new_path:
                    return False
                p.output_path = new_path
                self.session.save_export_presets()
        return True

    def _batch_params_for(self, f: dict) -> WorkspaceConfig:
        """Resolve a visible frame's export params: its saved DB config (else the current
        config), with its own RGB-scan green/blue re-injected from the asset dict — the
        same authoritative source individual export gets via select_file.

        For the currently active file, always use the live session config to ensure
        unsaved edits (e.g., crosstalk adjustments not yet persisted) are included
        in the export.

        Half-frame siblings share capture-side spectral-crosstalk calibration — if one
        half has it enabled and the other's DB entry defaults to 0, propagate the active
        session value so both frames get identical dye-unmixing during export.
        """
        # Other files use their saved edit as the canvas resolves it, else the session config.
        if f.get("hash") == self.state.current_file_hash:
            params = self.state.config
        elif self.session.repo.load_file_settings(f["hash"]) is not None:
            params = self.session.config_for_asset(f)
        else:
            # The roll and frame number belong to the frame, never to the open one.
            fresh = self.session.config_for_asset(f)
            own = fresh.metadata
            meta = replace(self.state.config.metadata, capture_roll=own.capture_roll, capture_frame=own.capture_frame)
            params = self._with_frame_setup(replace(self.state.config, metadata=meta), f)
            open_idx = self.state.selected_file_idx
            shown = self.state.uploaded_files[open_idx] if 0 <= open_idx < len(self.state.uploaded_files) else {}
            after_crop = params.geometry.autocrop_oriented
            if after_crop and params.geometry.crop_from_auto:  # it looks at each frame too, once it finds that frame's crop
                params = with_auto_crop(params, True)
            if after_crop or "upright" in f or "upright" in shown:  # so the open one's turn is its own, but not its mirrors
                mirrors = {name: getattr(params.geometry, name) for name in ("flip_horizontal", "flip_vertical")}
                stands = resolve_asset_upright(replace(fresh, geometry=replace(fresh.geometry, **mirrors)), f).geometry
                geometry, rect = match_orientation(params.geometry, params.process.analysis_rect, stands)
                params = replace(params, geometry=geometry, process=replace(params.process, analysis_rect=rect))
            params = replace(params, geometry=replace(params.geometry, rotated_by_hand=False))
            if fresh.process.auto_wb or params.process.auto_wb:  # its own light, not the open one's
                process = with_auto_wb(params.process, fresh.process.auto_wb, fresh.process.auto_wb_contrast)
                params = replace(params, process=process)
        params = self._with_sibling_crosstalk(params, f)
        return resolve_asset_hdr(resolve_asset_stitch(resolve_asset_rgbscan(params, f), f), f)

    def _with_frame_setup(self, params: WorkspaceConfig, f: dict) -> WorkspaceConfig:
        """*params* decoding and printing by *f*'s own Setup, which can differ from the open frame's."""
        rigged = scan_setups.with_setup(params, self.session.scan_setup_for(f))
        if rigged.process.linear_raw != params.process.linear_raw:
            # The bounds were measured on the other decode.
            rigged = replace(rigged, process=replace(rigged.process, **invalidate_local_bounds(params.process)))
        return rigged

    def _with_sibling_crosstalk(self, params: WorkspaceConfig, f: dict) -> WorkspaceConfig:
        """A default half takes its sibling's crosstalk: the calibration belongs to the scanner-film pair."""
        base = f.get("hash", "")
        half_val = half_of(base)
        if half_val is not None:
            sibling_hash = half_hash(base_hash(base) or base, 3 - half_val)
            sibling_params = self.session.repo.load_file_settings(sibling_hash)
            session_ct = self.state.config.process.crosstalk_strength
            params_ct = params.process.crosstalk_strength
            sibling_ct = sibling_params.process.crosstalk_strength if sibling_params else session_ct
            # If this frame's crosstalk differs from the sibling but is at default (0),
            # inherit the sibling's value so both get identical correction.
            if abs(params_ct) < 1e-9 and abs(sibling_ct) > 1e-9:
                proc = params.process
                params = replace(
                    params,
                    process=replace(
                        proc,
                        crosstalk_strength=sibling_ct,
                        crosstalk_matrix=sibling_params.process.crosstalk_matrix if sibling_params else proc.crosstalk_matrix,
                    ),
                )
        return params

    def _export_roll_name(self, file_info: dict) -> str:
        return rolls.export_roll_name(self.session.repo, self.state.active_roll_id, file_info.get("path") or "")

    def _tasks_for_file(
        self,
        file_info: dict,
        params: WorkspaceConfig,
        presets: List[ExportPreset],
        bounds_override=None,
        source_exif=None,
        metadata_config=None,
    ) -> List[ExportTask]:
        file_info, diptych = self._diptych_task(file_info)
        if diptych is not None:
            bounds_override = None  # the active frame's bounds belong to a half, not to the pair
        library_roll = self._export_roll_name(file_info)
        tasks = []
        for preset in presets:
            task_params, export_settings = resolve_preset_export(preset, params)
            export_settings.icc_input_path = self.effective_input_icc()
            tasks.append(
                ExportTask(
                    file_info=file_info,
                    params=task_params,
                    export_settings=export_settings,
                    gpu_enabled=self.state.gpu_enabled,
                    bounds_override=bounds_override,
                    source_exif=source_exif,
                    metadata_config=metadata_config,
                    working_color_space=self.state.workspace_color_space,
                    diptych=diptych,
                    library_roll=library_roll,
                )
            )
        return tasks

    def _ensure_valid_export_path(self) -> Optional[str]:
        """
        Checks if the current export path is valid. If not, prompts the user.
        Returns the valid path, or None if the user cancelled. The path can come back
        empty in the source-relative modes, which do not use it — callers must test
        `is None`, not truthiness, or an unset path silently cancels the export.
        """
        export_path = self.state.config.export.export_path
        if self.state.config.export.output_mode != ExportPresetOutputMode.ABSOLUTE:
            return export_path  # path irrelevant when the destination follows the source folder
        if is_unset_output_path(export_path):
            from PyQt6.QtWidgets import QFileDialog

            new_path = QFileDialog.getExistingDirectory(None, tr("Select Export Directory"), os.path.expanduser("~"))
            if new_path:
                new_export = replace(self.state.config.export, export_path=new_path)
                self.session.update_config(replace(self.state.config, export=new_export), persist=True)
                return new_path
            return None
        return export_path

    def history_steps(self) -> List[Dict[str, Any]]:
        """Rows for the History panel: one dict {index, name, detail, is_current, undone} per edit step."""
        file_hash = self.state.current_file_hash
        if not file_hash:
            return []
        configs = dict(self.session.repo.load_all_history(file_hash))
        # The live top step may not be persisted yet: it lives in state.config.
        configs[self.state.undo_index] = self.state.config

        rows: List[Dict[str, Any]] = []
        for i in range(self.state.max_history_index + 1):
            config = configs.get(i)
            if config is None:
                continue
            name, detail = history_step_label(configs.get(i - 1), config)
            rows.append(
                {
                    "index": i,
                    "name": name,
                    "detail": detail,
                    "is_current": i == self.state.undo_index,
                    "undone": i > self.state.undo_index,
                }
            )
        return rows

    def jump_to_history_step(self, index: int) -> None:
        self.session.jump_to_step(index)

    def export_history_step(self, index: int) -> None:
        """Load a history step, then export it through the normal export path."""
        self.session.jump_to_step(index)
        self.request_export()

    def export_work_print(self, name: str) -> None:
        """Make a named version live, then export it through the normal export path."""
        self.session.load_work_print(name)
        self.request_export()

    def _flush_export_ui(self) -> None:
        """Push pending Export-panel edits into state before any export path reads config."""
        flush = self.flush_export_settings
        if flush is not None:
            flush()

    def request_linear_output_export(self, files: list[dict] | None = None) -> None:
        """Export decoded linear buffers as untagged 16-bit TIFFs to the export folder."""
        from negpy.services.export.linear_output import is_linear_output_supported

        if self._batch_busy("export"):
            return

        export_path = self._ensure_valid_export_path()
        if export_path is None:
            return

        if files is None:
            file_path = self.state.current_file_path
            if not file_path:
                return
            if not is_linear_output_supported(file_path):
                self.set_status(tr("Linear Output is not supported for this file type"), 4000)
                return
            # Reuse the asset dict from uploaded_files so the RGB-scan triplet and stitch
            # fields reach _batch_params_for. A bare {path, name, hash} dict makes
            # resolve_asset_rgbscan/resolve_asset_stitch reset those configs and export only
            # the primary narrowband exposure.
            file_info = next(
                (f for f in self.state.uploaded_files if f.get("hash") == self.state.current_file_hash),
                None,
            )
            if file_info is None:
                file_info = {"path": file_path, "name": os.path.basename(file_path), "hash": self.state.current_file_hash}
            files = [file_info]

        supported = [f for f in files if is_linear_output_supported(f["path"])]
        if not supported:
            self.set_status(tr("No files support Linear Output"), 4000)
            return

        if len(supported) > 1 and not self._confirm_bulk_export(tr("Linear-export {value}?", value=count_of(len(supported), "frame"))):
            return

        tasks = self._linear_output_tasks(supported, export_path)

        self._export_start_time = time.time()
        self._export_errors = []
        if self._begin_batch("export", tr("Exporting Linear Output"), abortable=True) is None:
            return
        self._arm_launch_quit([t.file_info.get("path") for t in tasks])
        QMetaObject.invokeMethod(
            self.export_worker,
            "run_linear_output",
            Qt.ConnectionType.QueuedConnection,
            Q_ARG(list, tasks),
        )

    def _linear_output_tasks(self, supported: list[dict], export_path: str) -> list[LinearOutputTask]:
        """Resolve each frame's config and destination on the UI thread; the worker only writes."""
        expansion = self.state.linear_expansion
        linear_fmt = self.state.linear_format
        out_ext = "jxl" if linear_fmt == "jxl" else "tiff"
        # Destination and naming are the Export panel's, shared with print and flat. Only the
        # format belongs to the Linear intent, so the ephemeral preset carries it: `{{ format }}`
        # in a filename template has to name the file that is actually written.
        delivery = replace(
            preset_from_export_config(replace(self.state.config.export, export_path=export_path)),
            export_fmt=ExportFormat.JXL if linear_fmt == "jxl" else ExportFormat.TIFF,
        )
        taken: set[str] = set()
        tasks = []
        for f in supported:
            params = self._batch_params_for(f)
            stitch = params.stitch if params.stitch.stitch_enabled else None
            frames = hdr_frame_paths(f)
            delivery = replace(
                preset_from_export_config(self._recipe_export(f["path"], replace(self.state.config.export, export_path=export_path))),
                export_fmt=ExportFormat.JXL if linear_fmt == "jxl" else ExportFormat.TIFF,
            )
            out_dir = resolve_output_dir(f["path"], delivery)
            # Same naming rule as a normal export: the bracket's first frame, suffixed so
            # the merge does not write over that frame's own linear output. No border and no
            # half: a linear dump is the whole decoded source, whatever the print crop says.
            stem = render_export_filename(
                min(frames, key=lambda p: os.path.basename(p).lower()) if frames else f["path"],
                delivery,
                metadata=params.metadata,
                composite="HDR" if frames else "",
                library_roll=self._export_roll_name(f),
            )
            # `_linear` always, on top of whatever the template rendered: without it a dump
            # written next to its source under the default pattern overwrites that source.
            out_path = os.path.join(out_dir, f"{stem}_linear.{out_ext}")
            counter = 2
            # `taken` as well as the disk: the whole batch is named up front, before the
            # worker writes any of it, so same-stem frames would collide.
            while out_path in taken or (os.path.exists(out_path) and not delivery.overwrite):
                out_path = os.path.join(out_dir, f"{stem}_linear_{counter}.{out_ext}")
                counter += 1
            taken.add(out_path)
            tasks.append(
                LinearOutputTask(
                    file_info=f,
                    out_path=out_path,
                    options={
                        "geometry": params.geometry,
                        "expansion": expansion,
                        "rgbscan": params.rgbscan,
                        "stitch": stitch,
                        "hdr": params.hdr,
                        "flatfield": params.flatfield,
                        "process": params.process,
                        "apply_wb": self.state.linear_apply_wb,
                        "apply_flatfield": self.state.linear_apply_flatfield,
                        "apply_sensor": self.state.linear_apply_sensor,
                        "apply_lens": self.state.linear_apply_lens,
                        "half": int(f.get("half") or 0),
                        "apply_ice": self.state.linear_apply_ice,
                        "retouch": params.retouch,
                        "gamma_key": self.state.linear_gamma_key,
                        "output_format": linear_fmt,
                        "jxl_effort": self.state.linear_jxl_effort,
                        "tiff_compression": self.state.config.export.tiff_compression,
                    },
                )
            )
        return tasks

    def request_export(self) -> None:
        """Exports the current file using the settings currently shown in the Export panel."""
        self._flush_export_ui()
        if self._batch_busy("export"):
            return
        if not self.state.current_file_path:
            return

        export_path = self._ensure_valid_export_path()
        if export_path is None:
            return

        export_conf = replace(
            self.state.config.export,
            export_path=export_path,
            icc_input_path=self.effective_input_icc(),
            icc_output_path=self.state.icc_output_path,
        )
        export_conf = self._recipe_export(self.state.current_file_path, export_conf)
        if self.state.flat_output:
            export_conf = flat_export_config(export_conf)
        source_exif = self.state.source_exif.get(self.state.current_file_hash or "")

        # Reuse the asset dict from uploaded_files so the half-frame fields reach the
        # exporter. Without them process_export gets half=0 and renders the whole scan,
        # dropping the crop and shifting the log bounds.
        file_info = next(
            (f for f in self.state.uploaded_files if f.get("hash") == self.state.current_file_hash),
            None,
        )
        if file_info is None:
            file_info = {
                "name": os.path.basename(self.state.current_file_path),
                "path": self.state.current_file_path,
                "hash": self.state.current_file_hash,
            }

        file_info, diptych = self._diptych_task(file_info)

        if self.state.bake_on_export:
            self._bake_auto_density_grade_for_export([file_info])

        params = self.state.config
        if self.state.flat_output:
            params = flat_master_config(params)

        bounds_override = None
        if diptych is None and file_info.get("hash") == self.state.current_file_hash:
            with self.state.metrics_lock:
                bounds_override = self.state.last_metrics.get("log_bounds")

        self._run_export_tasks(
            [
                ExportTask(
                    file_info=file_info,
                    params=params,
                    export_settings=preset_from_export_config(export_conf),
                    gpu_enabled=self.state.gpu_enabled,
                    bounds_override=bounds_override,
                    source_exif=source_exif,
                    metadata_config=self.state.config.metadata,
                    working_color_space=self.state.workspace_color_space,
                    diptych=diptych,
                    library_roll=self._export_roll_name(file_info),
                )
            ]
        )

    def request_export_selected(self) -> None:
        """Batch-exports the currently selected files using the current export settings."""
        selected = [self.state.uploaded_files[i] for i in self.state.selected_indices if 0 <= i < len(self.state.uploaded_files)]
        self.request_batch_export(files=[f for f in selected if not f.get("excluded")])

    def request_batch_export(self, files: list[dict] | None = None) -> None:
        """Batch-exports the given files (all visible by default) using the current export settings."""
        self._flush_export_ui()
        if self._batch_busy("export"):
            return
        export_path = self._ensure_valid_export_path()
        if export_path is None:
            return

        current_export = replace(self.state.config.export, export_path=export_path)
        icc_output = self.state.icc_output_path

        if files is None:
            files = [
                self.state.uploaded_files[i]
                for i in self.session.asset_model.visible_actual_indices_ordered()
                if not self.state.uploaded_files[i].get("excluded")
            ]

        if len(files) > 1 and not self._confirm_bulk_export(tr("Export {value}?", value=count_of(len(files), "frame"))):
            return
        if not self._confirm_unopened_frames(files):
            return

        if self.state.bake_on_export:
            self._bake_auto_density_grade_for_export(files)

        if self.state.config.export.export_sidecars_enabled:
            self._write_edit_sidecars(files)

        tasks = []
        for f in files:
            flat = self._recipe_flat(f["path"])
            # Delivery settings are session-level. A per-file config from the DB bypasses
            # _apply_sticky_settings and carries the export block current when that frame was
            # last saved, so honouring it exports at a size the panel never shows (#750).
            params = replace(self._batch_params_for(f), export=current_export)

            if flat:
                params = flat_master_config(params)

            final_export = self._recipe_export(
                f["path"],
                replace(params.export, icc_input_path=self.effective_input_icc(), icc_output_path=icc_output),
            )

            if flat:
                final_export = flat_export_config(final_export)

            file_info, diptych = self._diptych_task(f)

            bounds_override = None
            if diptych is None and f["hash"] == self.state.current_file_hash:
                with self.state.metrics_lock:
                    bounds_override = self.state.last_metrics.get("log_bounds")

            source_exif = self.state.source_exif.get(f["hash"])
            metadata_config = params.metadata

            tasks.append(
                ExportTask(
                    file_info=file_info,
                    params=params,
                    export_settings=preset_from_export_config(final_export),
                    gpu_enabled=self.state.gpu_enabled,
                    bounds_override=bounds_override,
                    source_exif=source_exif,
                    metadata_config=metadata_config,
                    working_color_space=self.state.workspace_color_space,
                    diptych=diptych,
                    library_roll=self._export_roll_name(file_info),
                )
            )

        if tasks:
            self._run_export_tasks(tasks)

    def _preset_export_files_for_selection(self) -> list[dict]:
        """Selected filmstrip frames in display order; single selection exports the preview frame."""
        n = len(self.state.uploaded_files)
        selected = [i for i in self.state.selected_indices if 0 <= i < n]

        if len(selected) <= 1:
            if not self.state.current_file_path or not (0 <= self.state.selected_file_idx < n):
                return []
            file_info = self.state.uploaded_files[self.state.selected_file_idx]
            if file_info.get("excluded"):
                return []
            return [file_info]

        selected_set = set(selected)
        visible_order = self.session.asset_model.visible_actual_indices_ordered()
        ordered = [i for i in visible_order if i in selected_set]
        for i in sorted(selected_set):
            if i not in ordered:
                ordered.append(i)
        files = [self.state.uploaded_files[i] for i in ordered]
        return [f for f in files if not f.get("excluded")]

    def _build_preset_export_tasks(self, files: list[dict], presets: List[ExportPreset]) -> List[ExportTask]:
        tasks: List[ExportTask] = []
        for f in files:
            params = self._batch_params_for(f)

            bounds_override = None
            if f["hash"] == self.state.current_file_hash:
                with self.state.metrics_lock:
                    bounds_override = self.state.last_metrics.get("log_bounds")

            source_exif = self.state.source_exif.get(f["hash"])
            metadata_config = params.metadata

            tasks.extend(
                self._tasks_for_file(
                    f,
                    params,
                    presets,
                    bounds_override=bounds_override,
                    source_exif=source_exif,
                    metadata_config=metadata_config,
                )
            )
        return tasks

    def _confirm_unopened_frames(self, files: list[dict]) -> bool:
        """A frame with no saved edit exports with the live session settings, but its thumbnail
        is a quick inversion, so the two can differ badly. The open frame is exempt."""
        hashes = [f["hash"] for f in files if f["hash"] != self.state.current_file_hash]
        if not hashes:
            return True
        saved = self.session.repo.saved_hashes(hashes)
        unopened = sum(1 for h in hashes if h not in saved)
        if not unopened:
            return True
        return self._confirm_bulk_export(
            tr(
                "Frames without a saved edit: {unopened} of {value}. They export with the current settings and may not match their thumbnails. Export anyway?",
                unopened=unopened,
                value=count_of(len(files), "frame"),
            )
        )

    def _confirm_bulk_export(self, text: str) -> bool:
        reply = QMessageBox.question(
            None,
            tr("Export"),
            text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        return reply == QMessageBox.StandardButton.Yes

    def _dispatch_preset_export(self, files: list[dict]) -> None:
        self._flush_export_ui()
        if self._batch_busy("export"):
            return
        # A frame opened with a command-line recipe exports only where its command expects the file.
        files = [f for f in files if self.launch_recipe_for(f.get("path")) is None]
        if not files:
            return

        presets = self._enabled_presets()
        if not presets:
            QMessageBox.information(None, tr("Export"), tr("Enable at least one export preset in the Export panel."))
            return

        if not self._validate_preset_paths(presets):
            return

        if len(files) > 1:
            n_frames = len(files)
            n_presets = len(presets)
            n_files = n_frames * n_presets
            if not self._confirm_bulk_export(
                tr(
                    "Export {value} through {value1} ({value2})?",
                    value=count_of(n_frames, "frame"),
                    value1=count_of(n_presets, "preset"),
                    value2=count_of(n_files, "file"),
                )
            ):
                return
        if not self._confirm_unopened_frames(files):
            return

        if self.state.bake_on_export:
            self._bake_auto_density_grade_for_export(files)

        if self.state.config.export.export_sidecars_enabled:
            self._write_edit_sidecars(files)

        tasks = self._build_preset_export_tasks(files, presets)
        if tasks:
            self._run_export_tasks(tasks)

    def request_preset_export(self) -> None:
        """Initiates high-resolution export for the current file using enabled presets."""
        if not self.state.current_file_path:
            return

        # Reuse the asset dict from uploaded_files so the RGB-scan triplet and stitch fields
        # reach _batch_params_for. A bare {path, name, hash} dict makes
        # resolve_asset_rgbscan/resolve_asset_stitch reset those configs and preset-export
        # only the primary un-merged exposure.
        file_info = next(
            (f for f in self.state.uploaded_files if f.get("hash") == self.state.current_file_hash),
            None,
        )
        if file_info is None:
            file_info = {
                "name": os.path.basename(self.state.current_file_path),
                "path": self.state.current_file_path,
                "hash": self.state.current_file_hash,
            }
        self._dispatch_preset_export([file_info])

    def request_preset_export_selected(self) -> None:
        """Initiates preset export for every selected filmstrip frame."""
        files = self._preset_export_files_for_selection()
        self._dispatch_preset_export(files)

    def request_preset_batch_export(self) -> None:
        """Initiates batch export for all visible files using enabled presets."""
        visible_files = [
            self.state.uploaded_files[i]
            for i in self.session.asset_model.visible_actual_indices_ordered()
            if not self.state.uploaded_files[i].get("excluded")
        ]
        self._dispatch_preset_export(visible_files)

    def _contact_sheet_default_dir(self, visible_files: list) -> Optional[str]:
        """The export destination rules' folder, used when the sheet has no folder of its own."""
        export_path = self._ensure_valid_export_path()
        if export_path is None:
            return None
        export_conf = replace(self.state.config.export, export_path=export_path)
        # The sheet covers the whole roll, so the source-relative modes follow the first frame.
        return resolve_output_dir(visible_files[0]["path"], preset_from_export_config(export_conf))

    _CONTACT_SHEET_SETTINGS_KEY = "contact_sheet_settings"

    def request_contact_sheet(self) -> None:
        """Opens the Contact Sheet dialog for every visible frame once their capture dates are read."""
        self._flush_export_ui()
        if self._batch_busy(tr("contact sheet")):
            return
        if self._contact_sheet_pending is not None:
            return
        visible_files = [self.state.uploaded_files[i] for i in self.session.asset_model.visible_actual_indices_ordered()]
        if not visible_files:
            return
        custom_dir = self.state.config.export.contact_sheet_output_path.strip()
        # A sheet with its own folder never needs the export folder, which can prompt for a path.
        default_dir = "" if custom_dir else self._contact_sheet_default_dir(visible_files)
        if not custom_dir and not default_dir:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            configs = [self._with_sibling_crosstalk(self._config_for_batch_asset(f), f) for f in visible_files]
        finally:
            QApplication.restoreOverrideCursor()
        generation = self.contact_sheet_preview.prepare(tuple(visible_files))
        self._contact_sheet_pending = {
            "generation": generation,
            "assets": visible_files,
            "configs": configs,
            "custom_dir": custom_dir,
            "default_dir": default_dir,
        }
        self.set_status(tr("Reading capture dates…"), 0)

    def _on_contact_sheet_prepared(self, generation: int, facts: list) -> None:
        pending = self._contact_sheet_pending
        if pending is None or generation != pending["generation"]:
            return
        self._contact_sheet_pending = None
        self.set_status("", 0)
        frames = name_order(
            [SheetFrame(asset, config, fact or FrameFacts()) for asset, config, fact in zip(pending["assets"], pending["configs"], facts)]
        )
        try:
            library = self.load_gear_library()
        except Exception:
            library = None
        roll_id = self.state.active_roll_id
        # With no roll open a frame splits by its own roll, so the halves loaded decide.
        half = self.half_frame_mode_for_roll(roll_id) if roll_id else any(f.get("half") for f in pending["assets"])
        film_format, frame_size = infer_format(frames, half)
        label = roll_label_text(self._contact_sheet_roll_name(frames), frames, library)
        settings = ContactSheetSettings.from_dict(self.session.repo.get_global_setting(self._CONTACT_SHEET_SETTINGS_KEY, None))
        roll_baseline = rolls.roll_normalization(self.session.repo, roll_id) if roll_id else None
        proof = straight_proof(frames, roll_baseline)
        scene_baselines = {
            scene_id: rolls.scene_normalization(self.session.repo, roll_id, scene_id)
            for scene_id, _entry in rolls.roll_scenes(self.session.repo, roll_id)
        }
        scene_proof = straight_proof(frames, roll_baseline, scene_baselines)

        from negpy.desktop.view.widgets.contact_sheet_dialog import ContactSheetDialog

        dialog = ContactSheetDialog(
            frames,
            film_format,
            frame_size,
            settings,
            lambda fmt: sheet_look(frames, fmt, label, library),
            label,
            pending["custom_dir"],
            tiles=self.contact_sheet_preview,
            lane_busy=self._contact_sheet_lane_message,
            proof=proof,
            scene_proof=scene_proof,
            parent=QApplication.activeWindow(),
            repo=self.session.repo,
            default_dir=pending["default_dir"],
        )
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        folder = dialog.folder()
        if folder != pending["custom_dir"]:
            export = replace(self.state.config.export, contact_sheet_output_path=folder)
            self.session.update_config(replace(self.state.config, export=export), persist=True)
        out_dir = folder or pending["default_dir"] or self._contact_sheet_default_dir(pending["assets"])
        if not out_dir:
            return
        settings = dialog.settings()
        self.session.repo.save_global_setting(self._CONTACT_SHEET_SETTINGS_KEY, settings.to_dict())
        film_format, frame_size = dialog.film()
        export_conf = self.state.config.export
        job = ContactSheetJob(
            frames=dialog.kept_frames(),
            format=film_format,
            frame_size=frame_size,
            settings=settings,
            look=dialog.look(),
            out_dir=out_dir,
            gpu_enabled=self.state.gpu_enabled,
            working_color_space=self.state.workspace_color_space,
            jpeg_quality=int(export_conf.jpeg_quality),
            jpeg_progressive=bool(export_conf.jpeg_progressive),
            numbers=dialog.numbers(),
            breaks=dialog.breaks(),
            aspects=dialog.aspects(),
            annotations=dialog.annotations(),
            paper_marks=dialog.paper_marks(),
        )
        self._export_start_time = time.time()
        self._export_errors = []
        self._contact_sheet_folder = ""
        if self._begin_batch("contact_sheet", tr("Contact sheet"), abortable=True) is None:
            return
        self.contact_sheet_requested.emit(job)

    def _contact_sheet_lane_message(self) -> str:
        if self._active_batch is None:
            return ""
        return tr("{title} is running; export once it finishes.", title=self._active_batch_title)

    def _contact_sheet_roll_name(self, frames: list) -> str:
        roll_id = self.state.active_roll_id
        if roll_id:
            entry = rolls.roll_for_id(self.session.repo, roll_id)
            if entry and str(entry.get("name") or "").strip():
                return str(entry["name"]).strip()
        captured = [f.config.metadata.capture_roll for f in frames if f.config.metadata.capture_roll]
        if captured:
            return max(set(captured), key=captured.count)
        paths = [str(f.asset.get("path", "")) for f in frames]
        return os.path.basename(os.path.dirname(paths[0])) if paths and paths[0] else ""

    def _write_edit_sidecars(self, files: list[dict]) -> tuple[int, int, int]:
        """Write a .negpy edit sidecar next to each source. Returns (written, failed, skipped), so a
        read-only folder is no silent success. A composite or a roll fork is skipped: the sidecar
        beside its path belongs to the shared frame."""
        repo = self.session.repo
        written = 0
        failed = 0
        skipped = 0
        for f in files:
            if f.get("hdr_paths") or f.get("stitch_paths") or "#roll:" in f["hash"]:
                skipped += 1
                continue
            half = int(f.get("half") or 0)
            params = load_or_promote(repo, f["hash"], f["path"], half=half) or self.session.config_for_asset(f)
            try:
                write_sidecar(f["path"], params, half=half)
                written += 1
            except Exception as exc:
                failed += 1
                logger.warning("Sidecar write failed for %s: %s", f.get("path"), exc)
        return written, failed, skipped

    def export_edit_sidecars(self) -> None:
        """Explicit batch sidecar export for all visible files (ignores the on-export toggle)."""
        visible_files = [
            self.state.uploaded_files[i]
            for i in self.session.asset_model.visible_actual_indices_ordered()
            if not self.state.uploaded_files[i].get("excluded")
        ]
        if not visible_files:
            return
        written, failed, skipped = self._write_edit_sidecars(visible_files)
        parts = [tr("Wrote {value}", value=count_of(written, "edit sidecar"))]
        if failed:
            parts.append(tr("{value} failed", value=failed))
        if skipped:
            parts.append(tr("{value} composite or forked skipped", value=skipped))
        self.set_status(", ".join(parts), 6000 if failed else 4000)

    def _baked_exposure_config(self, params: WorkspaceConfig, meters: Dict[str, Any]) -> Optional[WorkspaceConfig]:
        """Freeze the on Auto Density / Auto Grade to this frame's metered values, or None when
        there is nothing to freeze. Each auto freezes only when its main value metered (density for
        Auto Density, grade for Auto Grade), so a flag never turns off without its value fixed. A
        freeze is a config change, not a pixel write, so it renders identically."""
        if not meters:
            return None
        exposure = params.exposure
        if not (exposure.auto_exposure or exposure.auto_normalize_contrast):
            return None
        shown = shown_values(params, meters)
        if not shown:
            return None
        fields: Dict[str, Any] = {}
        if "density" in shown:
            fields["density"] = shown["density"]
            fields["auto_exposure"] = False
        if "grade" in shown:
            fields["grade"] = shown["grade"]
            if "highlight_density" in shown:
                fields["highlight_density"] = shown["highlight_density"]
            if "highlight_hold" in shown:
                fields["highlight_hold"] = shown["highlight_hold"]
            if "shadow_density" in shown:
                fields["shadow_density"] = shown["shadow_density"]
            fields["auto_normalize_contrast"] = False
        if not fields:
            return None
        return replace(params, exposure=replace(exposure, **fields))

    def _params_for_file(self, f: dict) -> Optional[WorkspaceConfig]:
        """The config one file freezes from: the active frame's live config (unsaved edits
        included), another frame's saved config. None for a composite or a roll fork — the freeze
        belongs to the shared frame, so metering or freezing one half would touch the other."""
        if f.get("hdr_paths") or f.get("stitch_paths") or "#roll:" in f["hash"]:
            return None
        if f["hash"] == (self.state.current_file_hash or ""):
            return self.state.config
        return load_or_promote(self.session.repo, f["hash"], f["path"], half=int(f.get("half") or 0)) or self.session.config_for_asset(f)

    def _meter_file(self, f: dict, params: WorkspaceConfig) -> Dict[str, Any]:
        """The frame's own meters, decoded and preprocessed the way its render does — the same
        source decode, flat field, sensor unmix and geometry, then the normalization stage that
        writes every meter key. A fresh meter, so it reaches a frame the user never viewed."""
        from negpy.desktop.auto_sliders import METER_KEYS
        from negpy.desktop.workers.render import _decode_asset_preview_with_meta, gain_slices_for_asset
        from negpy.features.exposure.processor import NormalizationProcessor
        from negpy.features.process.sensor import apply_sensor_correction, effective_sensor_matrix
        from negpy.services.rendering.image_processor import preview_takes_unmix

        raw, decode_meta = _decode_asset_preview_with_meta(self.preview_service, f, params, self.state.workspace_color_space)
        raw = flatfield_source(raw, params, gain_slices_for_asset(f), orientation=decode_meta.get("orientation", 1))
        sensor_matrix = effective_sensor_matrix(params.process)
        if sensor_matrix is not None and preview_takes_unmix(params):
            raw = apply_sensor_correction(raw, sensor_matrix, params.process.sensor_unmix)
        ctx = PipelineContext(
            original_size=(raw.shape[1], raw.shape[0]),
            scale_factor=1.0,
            process_mode=params.process.process_mode,
        )
        transformed = GeometryProcessor(params.geometry).process(raw, ctx)
        NormalizationProcessor(params.process, tone_version=params.exposure.tone_version).process(transformed, ctx)
        return {k: ctx.metrics.get(k) for k in METER_KEYS}

    def _baked_config_for_file(self, f: dict) -> Optional[WorkspaceConfig]:
        """The frozen config for one file, or None when there is nothing to freeze."""
        params = self._params_for_file(f)
        if params is None:
            return None
        return self._baked_exposure_config(params, self._frame_meters(f, params))

    def _frame_meters(self, f: dict, params: WorkspaceConfig) -> Dict[str, Any]:
        """The frame's kept meters, or none when it was never metered. A paste or a reset can move an
        unopened frame to another tone version, whose anchor differs, so that one is metered again."""
        meters = self.state.auto_meters.get(f["hash"], {})
        if meters.get("tone_version") not in (None, params.exposure.tone_version):
            meters = self.state.auto_meters[f["hash"]] = self._meter_file(f, params)
        return meters

    def bake_auto_density_grade_to_roll(self) -> None:
        """Freeze Auto Density / Auto Grade for every visible frame now (the manual Bake to Roll
        button). A frame with no meters yet is metered first, so an unviewed frame still freezes.
        The active frame is applied to the live config so the canvas shows the frozen values; the
        others are written to the DB only."""
        visible_files = [
            self.state.uploaded_files[i]
            for i in self.session.asset_model.visible_actual_indices_ordered()
            if not self.state.uploaded_files[i].get("excluded")
        ]
        if not visible_files:
            return
        current_hash = self.state.current_file_hash or ""
        baked = skipped = failed = 0
        for f in visible_files:
            params = self._params_for_file(f)
            if params is None:
                skipped += 1
                continue
            # A frame the session has not metered (an unviewed one) has no values to freeze, so
            # meter it first. The active frame already carries the live render's meters.
            if f["hash"] not in self.state.auto_meters:
                self.state.auto_meters[f["hash"]] = self._meter_file(f, params)
            baked_cfg = self._baked_exposure_config(params, self._frame_meters(f, params))
            if baked_cfg is None:
                skipped += 1
                continue
            try:
                if f["hash"] == current_hash:
                    self.apply_config(baked_cfg, persist=True, readback_metrics=True)
                else:
                    self.session.repo.save_file_settings(f["hash"], baked_cfg, file_path=f["path"])
                baked += 1
            except Exception as exc:
                failed += 1
                logger.warning("Bake auto density/grade failed for %s: %s", f.get("path"), exc)
        parts = [tr("Froze Auto Density/Grade for {value}", value=count_of(baked, "frame"))]
        if failed:
            parts.append(tr("{value} failed", value=failed))
        if skipped:
            parts.append(tr("{count} skipped", count=skipped))
        self.set_status(", ".join(parts), 6000 if failed else 4000)

    def _bake_auto_density_grade_for_export(self, files: list[dict]) -> None:
        """Freeze Auto Density / Auto Grade in each exported file's saved edit, so it no longer
        reads the meters; the frozen values render the same pixels. The open frame goes through
        the live config, because the next save would overwrite a DB-only write."""
        current_hash = self.state.current_file_hash or ""
        for f in files:
            baked_cfg = self._baked_config_for_file(f)
            if baked_cfg is None:
                continue
            try:
                if f["hash"] == current_hash:
                    self.session.update_config(baked_cfg, persist=True, render=False, record_history=True)
                    self.config_updated.emit()
                else:
                    self.session.repo.save_file_settings(f["hash"], baked_cfg, file_path=f["path"])
            except Exception as exc:
                logger.warning("Bake auto density/grade failed for %s: %s", f.get("path", ""), exc)

    def _run_export_tasks(self, tasks: List[ExportTask]) -> None:
        # Reject unencodable format/color-space pairings before anything else.
        blocked = [t for t in tasks if export_blocked(t.export_settings.export_fmt, t.export_settings.export_color_space)]
        if blocked:
            names = ", ".join(sorted({t.file_info.get("name", "?") for t in blocked})[:5])
            QMessageBox.warning(
                None,
                tr("Export"),
                tr(
                    "JPEG XL cannot tag the selected color space ({names}).\nChoose sRGB, P3 D65, Rec 2020 or Grayscale, or a different format.",
                    names=names,
                ),
            )
            return

        # Then confirm any overwrites before dispatching to the worker.
        tasks = self._resolve_export_conflicts(tasks)
        if not tasks:
            return

        self._export_start_time = time.time()
        self._export_errors = []
        if self._begin_batch("export", tr("Exporting"), abortable=True) is None:
            return
        self._arm_launch_quit([t.file_info.get("path") for t in tasks])
        QMetaObject.invokeMethod(
            self.export_worker,
            "run_batch",
            Qt.ConnectionType.QueuedConnection,
            Q_ARG(list, tasks),
        )

    def _resolve_export_conflicts(self, tasks: List[ExportTask]) -> Optional[List[ExportTask]]:
        """Decide how to handle existing destination files before dispatching an export.

        If the "Overwrite existing files" preference is on, overwrite silently (no prompt)
        — for single Export and Export All alike. Otherwise, if the batch would clobber
        existing files, prompt (Overwrite / Rename / Cancel); the dialog's "always
        overwrite without asking" toggle persists the preference. Returns the tasks to run
        (overwrite flag set to the chosen action) or None to cancel the whole export."""
        if not tasks:
            return tasks

        # A frame a command-line launch opened follows its recipe's overwrite flag, not the panel's.
        own = [self.launch_recipe_for(t.file_info.get("path")) is not None for t in tasks]
        panel_overwrite = self.state.config.export.overwrite
        if panel_overwrite:
            tasks = [t if mine else replace(t, export_settings=replace(t.export_settings, overwrite=True)) for t, mine in zip(tasks, own)]
        ask = [(not t.export_settings.overwrite) if mine else not panel_overwrite for t, mine in zip(tasks, own)]

        conflicts = find_export_conflicts([t for t, a in zip(tasks, ask) if a])
        if not conflicts:
            return tasks

        choice, remember = self._prompt_overwrite_conflicts(conflicts)
        if choice is None:
            return None
        if remember and choice:
            self._set_overwrite_preference(True)
        return [replace(t, export_settings=replace(t.export_settings, overwrite=choice)) if a else t for t, a in zip(tasks, ask)]

    def _set_overwrite_preference(self, value: bool) -> None:
        """Persist the global 'Overwrite existing files' preference (syncs the Export tab
        toggle and the sticky default) without touching edit history or re-rendering."""
        cfg = self.state.config
        if bool(cfg.export.overwrite) == value:
            return
        new_config = replace(cfg, export=replace(cfg.export, overwrite=value))
        self.session.update_config(new_config, persist=True, render=True, record_history=False)

    @staticmethod
    def _prompt_overwrite_conflicts(conflicts: List[str]) -> tuple[Optional[bool], bool]:
        """Ask how to handle existing destination files. Returns (choice, remember):
        choice is True (overwrite), False (rename with a numbered suffix) or None (cancel);
        remember is whether the user asked to always overwrite without being asked again."""
        n = len(conflicts)
        names = "\n".join("  • " + os.path.basename(p) for p in conflicts[:8])
        if n > 8:
            names += "\n  " + tr("…and {value} more", value=n - 8)

        box = QMessageBox()
        box.setIcon(QMessageBox.Icon.Warning)
        if n == 1:
            box.setWindowTitle(tr("File Already Exists"))
            box.setText(tr("“{value}” already exists in the export folder.", value=os.path.basename(conflicts[0])))
        else:
            box.setWindowTitle(tr("Files Already Exist"))
            box.setText(
                tr("{value} already {value1} in the export destination.", value=count_of(n, "file"), value1=plural(n, "exists", "exist"))
            )
        box.setInformativeText(tr("{names}\n\nOverwrite, save with a new name, or cancel?", names=names))

        from negpy.desktop.view.styles.templates import box_toggle

        remember_check = box_toggle(
            tr("Always Overwrite Without Asking"),
            tooltip=tr("Turns on the Export panel's “Overwrite existing files” option; stays on until you turn it off."),
        )
        box.setCheckBox(remember_check)

        overwrite_label = tr("Overwrite") if n == 1 else tr("Overwrite All")
        rename_label = tr("Rename") if n == 1 else tr("Rename All")
        overwrite_btn = box.addButton(overwrite_label, QMessageBox.ButtonRole.DestructiveRole)
        rename_btn = box.addButton(rename_label, QMessageBox.ButtonRole.AcceptRole)
        cancel_btn = box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(rename_btn)
        box.setEscapeButton(cancel_btn)
        box.exec()

        clicked = box.clickedButton()
        remember = remember_check.isChecked()
        if clicked is overwrite_btn:
            return True, remember
        if clicked is rename_btn:
            return False, remember
        return None, False

    def _on_render_busy(self, label: str) -> None:
        """Slow uncached render step (IR bake, inpaint) — hold a toast until the frame lands."""
        self._busy_toast = True
        self.set_status(label, _BUSY_TOAST_MS)

    def _clear_busy_toast(self) -> None:
        if self._busy_toast:
            self._busy_toast = False
            self.set_status("")

    def _renders_another_frame(self, metrics: Dict[str, Any]) -> bool:
        """Reject pixels and measurements for a different file or superseded edit."""
        src = metrics.get("source_hash")
        key = metrics.get("memo_key")
        turn_gen = metrics.get("turn_gen")
        return (
            (src is not None and src != (self.state.current_file_hash or "preview"))
            or (turn_gen is not None and turn_gen != self._geometry_turn_gen)
            or bool(key and self._expected_render_key and key != self._expected_render_key)
        )

    def _on_render_finished(self, _result: Any, metrics: Dict[str, Any]) -> None:
        self._is_rendering = False
        self._clear_busy_toast()

        if not isinstance(metrics.get("base_positive"), GPUTexture):
            # The CPU path turns the frame itself, so each angle needs a render, also the ones asked for meanwhile.
            if self._film is not None and self.hand_geometry is not None and self._film[2] != self.state.config.geometry.fine_rotation:
                self._render_debounce.start()
            self._film = None

        # The queue still drains — only the frame this render produced is unusable.
        if self._renders_another_frame(metrics):
            self._film = None
            if metrics.get("compare"):
                self._in_flight_compare_key = ""
                if isinstance(metrics.get("base_positive"), GPUTexture) or metrics.get("gpu_fallback"):
                    AppController._shared_texture_taken(self)
            elif (shown := self.state.last_metrics).get("base_positive") is metrics.get("base_positive"):
                # The texture on screen. A later edit of this photo has the same crop and angle there (`displayed_moved`).
                if shown.get("source_hash") != metrics.get("source_hash"):
                    self._shown_pool_stamp = None
            self._dispatch_pending_render()
            AppController._continue_background_work(self)
            return

        # The hand took the slider again, or the crop tool opened, before this print landed, and the film it asked for
        # since is next.
        if metrics.get("memo_key") and self._film is not None and self._in_film_view():
            metrics["dropped"] = True
            if self.hand_geometry is None:
                self._freeze_resolved_auto_crop(metrics)
            if self.state.active_tool == ToolMode.CROP_MANUAL:  # no other print comes while it is open
                record_meters(self.state.auto_meters, self.state.current_file_hash or "", metrics)
            self._freeze_resolved_meter(metrics)  # its bounds are stored too
            with self.state.metrics_lock:
                if metrics.get("normalized_log") is self.state.last_metrics.get("normalized_log"):
                    self.state.last_metrics.pop("normalized_log", None)  # a pick would read this print there
            self._dispatch_pending_render()
            return

        # The baseline half of the split is stashed, never displayed: it must not reach
        # last_metrics, the memo, the thumbnail or the canvas.
        if metrics.get("compare"):
            compare_key = self._in_flight_compare_key or metrics.get("compare_key") or ""
            self._in_flight_compare_key = ""
            if isinstance(metrics.get("base_positive"), GPUTexture) or metrics.get("gpu_fallback"):
                AppController._shared_texture_taken(self)
            if metrics.get("gpu_fallback"):
                if not self._gpu_fallback_notified:
                    self._gpu_fallback_notified = True
                    self.set_status(tr("GPU acceleration failed. Using the CPU."), 5000, kind="warning")
                if isinstance(self.state.compare_before, GPUTexture):
                    self.state.compare_before_rect = None
                    self.state.compare_before_key = ""
                    self._drop_compare_before(redraw=False)
                self._spared_texture = None
                self._render_memo.clear()
                with self.state.metrics_lock:
                    for k in ("base_positive", "normalized_log"):
                        if isinstance(self.state.last_metrics.get(k), GPUTexture):
                            self.state.last_metrics.pop(k, None)
                    self.state.last_metrics.pop("render_identity", None)
                    self.state.last_metrics.pop("override_identity", None)
                self.gpu_textures_released.emit(True)
            key_matches = not compare_key or compare_key == self._compare_before_key()
            if (self.state.compare_mode or self.state.compare_hold) and key_matches:
                self._capture_compare_before(metrics)
            elif isinstance(metrics.get("base_positive"), GPUTexture):
                self.compare_before_staged.emit(True)
            if (
                not key_matches
                and (self.state.compare_mode or self.state.compare_hold)
                and self._pending_render_task is None
                and (
                    not isinstance(self.state.compare_before, (np.ndarray, GPUTexture))
                    or self.state.compare_before_key != self._compare_before_key()
                )
            ):
                self._request_compare_baseline()
            if self._pending_render_task is not None:
                self._dispatch_pending_render()
            elif not self._is_rendering:
                # The baseline can land in the texture that holds the edit. Print the edit again.
                AppController._reprint_view(self)
            AppController._continue_background_work(self)
            return

        if self._first_render_t0 is not None and not metrics.get("ephemeral"):
            logger.info(
                "load-timing first_render %.0fms (buffer -> painted) %s",
                (time.perf_counter() - self._first_render_t0) * 1000,
                self.state.current_file_path,
            )
            self._first_render_t0 = None

        # Config is replaced wholesale on every edit, so identity detects any change.
        # Not mid-gesture: the filmstrip only has to be right once the drag settles.
        should_update_thumb = (
            self._pending_render_task is None
            and not metrics.get("ephemeral")
            and not metrics.get("interactive")
            and not metrics.get("crop_preview_full")
            and not metrics.get("config_override")
            and self.state.config is not self._thumb_config
        )

        with self.state.metrics_lock:
            self.state.last_metrics.pop("display_orient", None)
            self.state.last_metrics.pop("gpu_fallback", None)  # of this frame, not of one before it
            self.state.last_metrics.update(metrics)
            _stamp_render_serial(self.state.last_metrics, metrics)
            self.state.last_metrics["splash"] = False
        self._shown_pool_stamp = metrics.get("pool_stamp")

        self._freeze_resolved_auto_crop(metrics)
        self._freeze_resolved_meter(metrics)
        record_meters(self.state.auto_meters, self.state.current_file_hash or "", metrics)

        result = metrics.get("base_positive")
        memoizable = bool(metrics.get("memo_key")) and metrics.get("source_hash") == self.state.current_file_hash
        # The pool overwrites a GPU texture on the next frame, so only its identity is kept
        # here. load_file files the texture itself on the way out.
        self._last_render_identity = (
            (metrics["source_hash"], metrics["memo_key"], metrics.get("content_rect"))
            if memoizable and isinstance(result, GPUTexture)
            else None
        )

        if metrics.get("gpu_fallback") and not self._gpu_fallback_notified:
            self._gpu_fallback_notified = True
            self.set_status(tr("GPU acceleration failed. Using the CPU."), 5000, kind="warning")

        # A stale baseline stays up until its replacement lands, or a drag that changes it on
        # every tick would blink the split. An edit in host memory (the fallback, or an HQ frame too
        # large for the GPU) outdates one held in VRAM: the canvas draws both or neither on the GPU.
        compare_before = self.state.compare_before
        if compare_before is not None and (
            (isinstance(result, np.ndarray) and isinstance(compare_before, GPUTexture)) or self._compare_before_turn != self._compare_turn()
        ):
            self.state.compare_before_rect = None
            self.state.compare_before_key = ""
            self._drop_compare_before(redraw=False)

        overlapped = False
        # A render already in flight when the peek went on would otherwise repaint over it.
        if self.state.negative_peek:
            self._paint_negative_peek()
        elif self.state.embedded_peek:
            self._paint_embedded_peek()
        elif self.state.flatfield_peek:
            self._paint_flatfield_peek()
        elif self.state.export_size_view and self.state.export_view is not None:
            self._paint_export_view()
        else:
            self.state.peek_frame = None
            overlapped = AppController._starts_next_drag_frame(self, metrics)
            if overlapped:
                self._dispatch_pending_render()
            self.image_updated.emit()
        self._schedule_export_view()

        # By reference, because display buffers are read-only downstream. After the repaint:
        # overwriting an entry frees the texture the canvas has just stopped sampling.
        # An HQ frame waits for load_file while there is room, and otherwise takes the place
        # of an entry now, so that the frame on screen counts toward the budget.
        own_texture = isinstance(result, GPUTexture) and not result.pooled
        if memoizable and (isinstance(result, np.ndarray) or (own_texture and self._render_memo.full())):
            self._render_memo.store(
                metrics["source_hash"],
                metrics["memo_key"],
                {
                    "base_positive": result,
                    "content_rect": metrics.get("content_rect"),
                    "render_long_edge": metrics.get("render_long_edge", 0),
                },
            )

        if isinstance(result, GPUTexture):
            # The canvas has moved on from it, and an HQ frame is hundreds of MB.
            self._spared_texture = None

        if should_update_thumb:
            self._thumb_config = self.state.config
            # persist=False: refresh in-memory only; disk JPEG written on switch/save/export.
            self._update_thumbnail_from_state(persist=False)

        # Geometry, process or display changes make the stashed baseline half disagree with
        # the frame beside it; re-capture once the queue is empty.
        if (
            (self.state.compare_mode or self.state.compare_hold)
            and self._pending_render_task is None
            and self.state.compare_before_key != self._compare_before_key()
        ):
            self._request_compare_baseline()
            AppController._continue_background_work(self)
            return

        if not overlapped:
            self._dispatch_pending_render()
        AppController._continue_background_work(self)

    def _starts_next_drag_frame(self, metrics: Dict[str, Any]) -> bool:
        """Whether the queued frame of a drag renders while the panels and the canvas take this one. It never
        writes the texture this one is in. A comparison may render its baseline first."""
        task = self._pending_render_task
        return (
            task is not None
            and task.interactive
            and not task.crop_preview_full
            and bool(metrics.get("interactive"))
            and not (self.state.compare_mode or self.state.compare_hold)
        )

    def _measured_fade_white(self, metrics: Dict[str, Any]) -> Dict[str, Any]:
        """The fade white fields a render measured for a stale one (`resolve_fade_white`), to store
        with its bounds. A reading of this frame's decode, so it locks no card."""
        from negpy.features.process.fade import fade_white_stale, render_white_space

        measured = metrics.get("fade_white")
        process = self.state.config.process
        cam_xyz, camera_wb = self._effective_cam_xyz()
        if measured is None or measured[3] != render_white_space(process, process.process_mode, cam_xyz, camera_wb):
            return {}
        if not fade_white_stale(process, measured[3]):
            return {}
        return dict(zip(("fade_white_r", "fade_white_g", "fade_white_b", "fade_white_space"), measured))

    def _measured_fade_crossover(self, metrics: Dict[str, Any], process: ProcessConfig) -> Dict[str, Any]:
        """The crossover table a render measured for a missing one (`resolve_crossover`), when it was
        measured in this config's space. It fills a frame the roll gave no table, so it locks no card."""
        from negpy.features.process.fade import crossover_space, fade_density, render_white_space

        measured = metrics.get("fade_crossover")
        if measured is None or process.fade_crossover == 0.0 or measured[1] == process.fade_crossover_space:
            return {}
        cam_xyz, camera_wb = self._effective_cam_xyz()
        white_space = render_white_space(process, process.process_mode, cam_xyz, camera_wb)
        if measured[1] != crossover_space(fade_density(process, process.process_mode, white_space), white_space, process):
            return {}
        return {"fade_crossover_table": measured[0], "fade_crossover_space": measured[1]}

    def _freeze_resolved_auto_crop(self, metrics: Dict[str, Any]) -> None:
        """Store the crop this render detected, so nothing detects it a second time.

        No render is requested: the rect is what was just painted. The key guards the gap
        between the render starting and this landing, so a ratio change mid-flight drops
        the result, which a queued render then re-detects.
        """
        resolved = metrics.get("autocrop_resolved")
        if resolved is None:
            return
        rect, key, skew, squared, turn, oriented = resolved
        if rect is None and not squared and not oriented:
            return
        geom = self.state.config.geometry
        if not geom.crop_from_auto:
            return
        if squared:
            # Square was turned off, the frame got its own angle, or another render squared it.
            if not squares_on_arm(geom):
                return
            if skew is not None:
                geom = replace(geom, fine_rotation=skew[0], converge_v=skew[1], converge_h=skew[2])
            geom = replace(geom, autocrop_squared=True)  # the fit runs once per arm, found or not
        proc = self.state.config.process
        if oriented:
            if not orients_on_arm(geom):
                return
            geom = replace(geom, autocrop_oriented=True)
            if turn:
                geom, new_analysis = rotate_geometry_and_analysis(geom, proc.analysis_rect, turn)
                if proc.analysis_rect is not None:
                    proc = replace(proc, analysis_rect=new_analysis)
        # The key was taken on the squared/oriented geometry, so it is checked against that.
        if autocrop_detection_key(geom) != key:
            return
        if rect is not None:
            geom = replace(geom, crop_rect=tuple(float(v) for v in rect), crop_detect_key=key)
        if geom == self.state.config.geometry and proc == self.state.config.process:
            return
        new_geo = geom
        # record_history=False: tail of the Auto press, not a second edit to undo past.
        before = self.state.config
        if turn:
            self._store_crop_turns({self.state.current_file_hash or "": upright_rotation(geom)})
        self.session.update_config(
            replace(self.state.config, geometry=new_geo, process=proc),
            persist=True,
            render=False,
            record_history=False,
            carry=self.state.max_history_index > 0,  # the Auto press was an edit; a carried one is only looked at
        )
        self._carry_render_identity(before)
        self.config_updated.emit()
        if turn:
            self.session.refresh_unsure_frames()

    def _store_crop_turns(self, upright: Dict[str, int]) -> None:
        """Orient After Crop turned these photos, so their way up is known: the turn is no edit, and they get no first look.
        Call it before the edit is saved, or a carried Rotation takes the turn for one by hand."""
        self._orient_unseen -= upright.keys()
        self.session.store_upright(upright)

    def _freeze_resolved_meter(self, metrics: Dict[str, Any]) -> None:
        """Store the meter rect this render resolved, so nothing detects it a second time. The render
        metered inside it, so bounds stored from before it are dropped; no render is requested."""
        box = metrics.get("meter_resolved")
        # Like measured bounds: a proxy or one diptych half is not this frame's picture.
        if box is None or metrics.get("ephemeral") or metrics.get("interactive") or metrics.get("diptych"):
            return
        geom, proc = self.state.config.geometry, self.state.config.process
        if crops_frame(geom) or geom.crop_from_auto or proc.analysis_rect is not None:
            return
        if autocrop_detection_key(geom) != box.geometry_key or proc.meter_key == box.key:
            return
        stale = invalidate_local_bounds(proc) if box.rect != proc.meter_rect else {}
        before = self.state.config
        self.session.update_config(
            replace(before, process=replace(proc, meter_rect=box.rect, meter_key=box.key, **stale)),
            persist=self._may_persist_measured_bounds(),
            render=False,
            record_history=False,
            carry=False,
        )
        self._carry_render_identity(before)

    def _carry_render_identity(self, before: WorkspaceConfig) -> None:
        """Call after a write that leaves the pixels as they are. Identity, not equality: an edit since the render breaks
        the chain. A render that found the crop has it in its config already."""
        with self.state.metrics_lock:
            identity = self.state.last_metrics.get("render_identity")
            now = self.state.config
            if (
                isinstance(identity, tuple)
                and identity[0] == self.state.current_file_hash
                and (identity[1] is before or identity[1] == now)
            ):
                self.state.last_metrics["render_identity"] = (identity[0], now)
        dispatched = self._dispatched_render_state
        if isinstance(dispatched, tuple) and dispatched and dispatched[0] is before:
            self._dispatched_render_state = (self.state.config, *dispatched[1:])
        self._carry_peek(before)

    def _peek_shows(self, config: WorkspaceConfig) -> bool:
        shown = self._peek_sections
        return shown is not None and all(_same_section(a, b) for a, b in zip(shown, _peek_hidden_sections(config)))

    def _carry_peek(self, before: WorkspaceConfig) -> None:
        """Call after a write that is not an edit of its own, so a scan peek open on `before` stays up."""
        if self._peek_shows(before):
            self._peek_sections = _peek_hidden_sections(self.state.config)

    def _reprint_view(self) -> None:
        """Print again what the canvas shows, after a baseline capture took its texture."""
        unchanged = self._render_state_unchanged()
        if self.state.average_peek and unchanged:
            self._render_average_peek()
        elif unchanged and self._zone_preview_shown:
            self._preview_zone_solution()
        else:
            self.request_render(keep_overlays=unchanged)

    def _dispatch_pending_render(self) -> None:
        """Start the render queued while the last one was running, if any."""
        if self._pending_render_task:
            task = self._pending_render_task
            self._pending_render_task = None
            if task.compare:
                if not (self.state.compare_mode or self.state.compare_hold):
                    if not self._is_rendering and self._pool_overwritten():
                        AppController._reprint_view(self)
                    self.sharp_viewer.refresh()  # the edit's print has been up since before, and nothing else lands
                    return
                if self.state.last_metrics.get("display_orient") is not None:
                    if not self._is_rendering:
                        self.rerender_active_view()
                    return
                fresh_key = self._compare_before_key()
                updates: dict[str, Any] = {}
                if task.compare_key != fresh_key:
                    updates["config"] = self._baseline_compare_config()
                    updates["compare_key"] = fresh_key
                if task.turn_gen != self._geometry_turn_gen:
                    updates["turn_gen"] = self._geometry_turn_gen
                if updates:
                    task = replace(task, **updates)
            self._emit_render_task(task)

    def _on_metrics_updated(self, metrics: Dict[str, Any]) -> None:
        """
        Handles late-arriving metrics and persists analysis results.
        """
        # A render of a frame the user has left measured that frame, not this one:
        # merging it corrupts the histogram, densitometer and UV grid until the next
        # render replaces every key it touched. The compare baseline measures a config
        # the user never set, so it is dropped for the same reason.
        if self._renders_another_frame(metrics) or metrics.get("compare"):
            return

        if not metrics.get("dropped"):
            with self.state.metrics_lock:
                # Keep render_identity: _carry_render_identity may have moved it on since the render.
                self.state.last_metrics.update({k: v for k, v in metrics.items() if k != "render_identity"})
                _stamp_render_serial(self.state.last_metrics, metrics)
            if "ir_degenerate" in metrics:
                self.state.ir_degenerate = bool(metrics["ir_degenerate"])
            self.metrics_available.emit(metrics)

        # Do not persist bounds from a splash render, or from a frame with no identity of
        # its own: they are not this frame's bounds. Nor from a mid-gesture frame, which
        # measured the proxy rather than the real buffer. A render of another file was
        # already dropped above.
        # A diptych's bounds were measured on one half, under that half's edit; writing them
        # onto the whole-frame config would file a half's measurement as the scan's.
        if metrics.get("ephemeral") or metrics.get("interactive") or metrics.get("diptych"):
            return
        src = metrics.get("source_hash")
        if src is not None and src != self.state.current_file_hash:
            return

        # Persist the per-frame *base*, not the final mix: re-feeding a mix as the next base
        # stacks edits. Skip only when both axes ride the roll baseline.
        proc = self.state.config.process
        bounds = metrics.get("log_bounds_base") or metrics.get("log_bounds")
        changes = self._measured_fade_white(metrics)
        changes.update(self._measured_fade_crossover(metrics, replace(proc, **changes)))
        waiting_for_white_model = auto_wb_sets_white(proc) and not proc.is_local_initialized and not white_model_ready()
        if bounds and not (proc.use_luma_average and proc.use_color_average) and not waiting_for_white_model:
            if not proc.lock_bounds and (bounds.floors != proc.local_floors or bounds.ceils != proc.local_ceils):
                changes["local_floors"] = bounds.floors
                changes["local_ceils"] = bounds.ceils

        if changes:
            before = self.state.config
            old_compare_key = self._compare_before_key()
            new_process = replace(self.state.config.process, **changes)
            persist = self._may_persist_measured_bounds()
            self.session.update_config(
                replace(self.state.config, process=new_process),
                persist=persist,
                render=False,
                record_history=False,
                carry=False,
            )
            if persist and self.state.current_file_hash:
                self.session.follow_last_batch(self.state.current_file_hash, self.state.config, ("local_floors", "local_ceils"))
            self._carry_render_identity(before)
            # render=False: the displayed pixels already reflect these measured bounds and white.
            # Move the frame's memo entry to the updated config's key so the first
            # navigate-back after an initial render still hits. A GPU render is not filed
            # until navigate-away, so its identity follows too.
            self._render_memo.rekey(src or self.state.current_file_hash or "", self._render_memo_key(), old_key=metrics.get("memo_key", ""))
            if self._last_render_identity is not None and not metrics.get("dropped"):
                self._last_render_identity = (
                    self._last_render_identity[0],
                    self._render_memo_key(),
                    self._last_render_identity[2],
                )
            new_compare_key = self._compare_before_key()
            if self.state.compare_before is not None and self.state.compare_before_key == old_compare_key:
                self.state.compare_before_key = new_compare_key
                self._compare_before_config = self._baseline_compare_config()
            if self._in_flight_compare_key == old_compare_key:
                self._in_flight_compare_key = new_compare_key
            pending = self._pending_render_task
            if pending is not None and pending.compare and pending.compare_key == old_compare_key:
                self._pending_render_task = replace(
                    pending,
                    config=self._baseline_compare_config(),
                    compare_key=new_compare_key,
                )

    def _may_persist_measured_bounds(self) -> bool:
        """Whether an auto-measured bounds write may reach the database.

        A half must not be brought into existence by a measurement. Looking at one half of a
        scan renders it, which meters it, which would file a settings row under `<hash>#1` —
        and the mere existence of that row is what later says the scan is a diptych. Turning
        Half Frame on and straight back off then leaves the frame stuck as one, having never
        been edited. A half the user did edit already has a row, and its bounds keep tracking.
        """
        file_hash = self.state.current_file_hash or ""
        if half_of(file_hash) is None:
            return True
        if file_hash not in self._measured_half_rows:
            if self.session.repo.load_file_settings(file_hash) is None:
                return False
            self._measured_half_rows.add(file_hash)
        return True

    def _on_preview_load_error(self, message: str) -> None:
        self._foreground_preview_generation = None
        self._neighbor_prefetch_generation = None
        self._neighbor_prefetch_queue.clear()
        self._prefetch_wave_tasks.clear()
        if self._loads_whole_pair():
            logger.warning(f"The pair keeps its small print: {message}")
            self.sharp_viewer.pair_failed = True
            AppController._continue_background_work(self)
            return
        logger.error(f"Preview load failure: {message}")
        self.set_status(tr("Failed to load file: {message}", message=message), 5000, kind="error")
        self.load_failed.emit()
        AppController._continue_background_work(self)

    def _on_render_error(self, message: str) -> None:
        self.state.is_processing = self._is_rendering = False
        self._film = None
        self._in_flight_compare_key = ""
        self._busy_toast = False  # the failure message below replaces the toast
        logger.error(f"Render failure: {message}")
        self.set_status(tr("Failed to load file: {message}", message=message), 5000, kind="error")
        self.load_failed.emit()
        self._dispatch_pending_render()
        AppController._continue_background_work(self)

    def _on_export_task_warning(self, message: str) -> None:
        """Advisory about files that were written; stays out of the failure count."""
        self.set_status(message, 6000, kind="warning")

    def _on_export_task_error(self, message: str) -> None:
        self._export_errors.append(message)
        self._report_worker_error(tr("Export"), message)

    def _report_worker_error(self, source: str, message: str) -> None:
        """A background job failed. Names the job and leaves the canvas alone: only a failed
        load of the shown frame (_on_render_error) may blank it."""
        logger.error(f"{source} failed: {message}")
        self.set_status(tr("{value} failed: {message}", value=source, message=message), 6000, kind="error")

    def _on_library_search_error(self, message: str) -> None:
        if self._active_batch == "library_index":
            self._end_batch("library_index")
            self._report_worker_error(tr("Library indexing"), message)
        else:
            self._report_worker_error(tr("Library search"), message)

    def _on_export_finished(self) -> None:
        elapsed = time.time() - self._export_start_time
        owner = self._active_batch if self._active_batch in ("export", "contact_sheet") else "export"
        self._end_batch(owner)
        folder, self._export_folder = self._export_folder, ""
        self.export_finished.emit(elapsed, list(self._export_errors), folder)
        quit_pending, self._launch_quit_pending = self._launch_quit_pending, None
        if quit_pending is not None and owner == "export" and not self._export_errors:
            self.launch_export_done.emit(quit_pending)
        if owner == "contact_sheet" and self._contact_sheet_folder:
            folder, errors = self._contact_sheet_folder, len(self._export_errors)
            self.set_status(
                tr("Contact sheet saved to {folder}, {failed} failed", folder=folder, failed=count_of(errors, "frame"))
                if errors
                else tr("Contact sheet saved to {folder}", folder=folder),
                6000,
                kind="warning" if errors else "info",
            )
            self._contact_sheet_folder = ""
        self._update_thumbnail_from_state()

    def _on_export_batch_written(self, folder: str) -> None:
        self._export_folder = folder

    def _on_contact_sheet_written(self, folder: str) -> None:
        self._contact_sheet_folder = folder

    def _asset_for_render(self, metrics: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The asset a finished render belongs to — not whichever one is selected now.

        A render carries the hash it was started for, and it can land after the user has
        moved on: select a frame, start its render, click the next one before the decode
        finishes. Keying those pixels by the current selection files one frame's picture
        under another frame's thumbnail, which then shows the wrong image until that frame
        is clicked and re-rendered. The render memo already guards this way.

        Falls back to the selection when the render carries no hash, which is the
        active_file_changing caller — there the outgoing file is still selected.
        """
        source_hash = metrics.get("source_hash")
        if not source_hash:
            return None
        for asset in self.state.uploaded_files:
            if asset.get("hash") == source_hash:
                return asset
        # No fallback to the selected frame. This runs on file switch, on save and after an
        # export as well as from the render itself, so last_metrics can hold a render whose
        # frame has left the list. Guessing files that buffer under whatever is selected now
        # and persists it, so one frame wears another's picture until it renders again. A
        # skipped refresh costs nothing: the next render of that frame writes it.
        return None

    def _update_thumbnail_from_state(self, persist: bool = True, sync: bool = False) -> None:
        if not self.state.current_file_path or not self.state.current_file_hash:
            return
        with self.state.metrics_lock:
            metrics = dict(self.state.last_metrics)
        # An uncropped preview is not the print. A left frame re-renders a tick later:
        # refresh_thumbnails_for skips the current file, which the outgoing frame still is.
        if metrics.get("crop_preview_full"):
            stale_hash = metrics.get("source_hash")
            if persist and stale_hash and self.state.config is not self._thumb_config:
                QTimer.singleShot(0, lambda: self.refresh_thumbnails_for([stale_hash]))
            return
        asset = self._asset_for_render(metrics)
        if asset is None:
            return
        buffer = metrics.get("base_positive")

        # The render worker supplies host pixels. Reading back here would put a full-frame
        # copy on the UI thread.
        if isinstance(buffer, GPUTexture):
            buffer = metrics.get("thumbnail_source")

        if buffer is not None and not isinstance(buffer, np.ndarray):
            buffer = metrics.get("analysis_buffer")
        if buffer is None or not isinstance(buffer, np.ndarray):
            return

        # The same transform the canvas used for this buffer, so the filmstrip and the canvas
        # cannot disagree about the frame's color.
        display_cs, monitor_bytes, proof = self.display_transform_params(
            splash=bool(metrics.get("splash")), proofed=bool(metrics.get("proof", True))
        )
        # Disk gets only pixels known to be this frame's render; anything else gets the stale dot.
        fingerprint = None
        if persist:
            identity = metrics.get("render_identity")
            if metrics.get("splash") or not isinstance(identity, tuple) or identity[0] != asset.get("hash"):
                self._flag_if_stale(asset)
                return
            fingerprint = self._filed_fingerprint(identity[1], asset)
            if asset.get("hash") == self.state.current_file_hash and fingerprint != self._filed_fingerprint(self.state.config, asset):
                # Edited since this render; a written thumbnail would clear the stale flag.
                self.state.stale_thumbnails.add(asset_thumbnail_key(asset))
                self.session.asset_model.refresh()
                return
        # The asset's own key, so the batch (source) path re-serves this rendered positive
        # instead of the uninverted source merge it would decode itself.
        task = ThumbnailUpdateTask(
            file_hash=asset_thumbnail_key(asset),
            buffer=buffer,
            color_space=display_cs,
            monitor_icc_bytes=monitor_bytes,
            proof=proof,
            persist=persist,
            fingerprint=fingerprint,
        )
        if sync:
            self.thumb_worker.update_rendered(task)
        else:
            self.thumbnail_update_requested.emit(task)

    def _filed_fingerprint(self, config: WorkspaceConfig, asset: dict) -> str:
        """When measured bounds may not persist, the stored ones stand in, or the frame reads stale on every visit."""
        if asset.get("hash") == self.state.current_file_hash and not self._may_persist_measured_bounds():
            stored = self.session.config_for_asset(asset).process
            config = replace(config, process=replace(config.process, local_floors=stored.local_floors, local_ceils=stored.local_ceils))
        return self.thumbnail_fingerprint_for(config)

    def _flag_if_stale(self, asset: dict) -> None:
        key = asset_thumbnail_key(asset)
        if key in self.state.stale_thumbnails or self.diptych_pair(asset) is not None:
            return
        stored = self.asset_store.get_thumbnail_fingerprint(key)
        if stored is None or thumbnail_is_quick(stored) or self._thumbnail_matches(asset, stored):
            return
        self.state.stale_thumbnails.add(key)
        self.session.asset_model.refresh()

    def cleanup(self) -> None:
        """
        Total system evacuation on exit.
        """
        if self._cleaned_up:
            return
        self._cleaned_up = True
        self._close_proof()
        self._flush_brush_size()
        self._render_debounce.stop()
        self._cursor_readout_timer.stop()
        self._export_view_timer.stop()
        self.sharp_viewer.close()
        if self._export_view_thread is not None:
            self._export_view_thread.quit()
            self._export_view_thread.wait()
        if self.render_thread.isRunning():
            self.render_thread.quit()
            self.render_thread.wait()
        # A long batch runs inside its slot, so quit() alone would wait for all of it.
        if self.export_thread.isRunning():
            for worker in (self.export_worker, self.stitch_worker, self.hdr_worker, self.frame_merge_worker):
                worker.cancel()
            self.export_thread.quit()
            self.export_thread.wait()
        if self.thumb_thread.isRunning():
            self.thumb_worker.cancel_pending()
            self.embedding_worker.cancel()
            self.thumb_thread.quit()
            self.thumb_thread.wait()
        # Save the active frame's thumbnail as a switch would; its thread is stopped, so it runs here.
        self.thumb_worker.blockSignals(True)
        try:
            self._update_thumbnail_from_state(sync=True)
        except Exception:
            logger.exception("Saving the active frame's thumbnail on exit failed")
        self._autocrop_cancel_requested = True
        self.batch_autocrop_worker.cancel(self._autocrop_batch_token)
        self.batch_orient_worker.cancel(self._orient_batch_token)
        self._cancel_first_orient()
        self.thumbnail_render_worker.cancel(self._thumbnail_render_generation)
        if self.norm_thread.isRunning():
            self.norm_worker.cancel()
            self.bg_norm_worker.cancel()
            self.norm_thread.quit()
            self.norm_thread.wait()
        if self.discovery_thread.isRunning():
            self.discovery_thread.quit()
            self.discovery_thread.wait()
        # Obsolete preview work first, so each join waits one cancel point, not a whole decode.
        self._prefetch_gen += 1
        self.preview_load_state.expect_generation(self._prefetch_gen)
        self._cancel_neighbor_prefetch()
        if self.preview_load_thread.isRunning():
            self.preview_load_thread.quit()
            self.preview_load_thread.wait()
        if self.prefetch_load_thread.isRunning():
            self.prefetch_load_thread.quit()
            self.prefetch_load_thread.wait()
        self.prefetch_load_worker.shutdown()
        self.scan_worker.cancel()
        if self.scan_thread.isRunning():
            self.scan_thread.quit()
            self.scan_thread.wait()
        self.contact_sheet_preview.shutdown()
        self.capture_worker.shutdown()
        if self.capture_thread.isRunning():
            self.capture_thread.quit()
            self.capture_thread.wait()
        # Memo-owned textures outlive the pool, so they must die before the device.
        self._drop_compare_before(redraw=False)
        self.gpu_textures_released.emit(True)
        self._render_memo.clear()
        self.render_worker.destroy_all()
        if self._export_view_worker is not None:
            self._export_view_worker.destroy()

        # All GPU-touching threads are now joined; release the wgpu device.
        GPUDevice.destroy_singleton()
