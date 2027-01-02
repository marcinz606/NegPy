from negpy.kernel.system.i18n import tr
from negpy.kernel.system import timing
from negpy.kernel.system.logging import get_logger
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import List, Optional, Any, Union
import gc
import math
import os
import tempfile
import threading

import negpy_core
import numpy as np
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot
from negpy.domain.models import (
    ColorSpace,
    WorkspaceConfig,
    ExportConfig,
    ExportFormat,
    ExportPreset,
    ExportPresetOutputMode,
    ExportResolutionMode,
)
from negpy.features.metadata import resolution as resolution_source
from negpy.features.metadata.resolution import Resolution
from negpy.features.metadata.writer import embed_metadata, export_embed_plan, preserve_source_metadata
from negpy.features.metadata.fsdate import sync_export_filesystem_dates
from negpy.features.metadata.models import MetadataConfig
from negpy.infrastructure.loaders.helpers import read_exif_from_file
from negpy.infrastructure.display.color_spaces import WORKING_COLOR_SPACE, ColorSpaceRegistry
from negpy.services.rendering.image_processor import ImageProcessor
from negpy.features.hdr.models import hdr_frame_paths
from negpy.services.export.print import PrintService
from negpy.services.export.templating import render_export_filename
from negpy.services.export.contact_sheet import ContactSheetService
from negpy.services.export.contact_sheet_layout import MM_PER_INCH, ContactSheetSettings, best_dpi, plan_rows, plan_sheets
from negpy.services.export.contact_sheet_marks import FrameAnnotation, PaperMark
from negpy.services.film_edge.geometry import SheetFormat, film_geometry
from negpy.services.export.contact_sheet_roll import SheetFrame, SheetLook, tile_params, turns_for
from negpy.services.export.encoders import encode_jpeg
from negpy.kernel.system.paths import apply_umask_mode, replace_file, safe_unlink
from negpy.kernel.system.memory import available_system_memory_bytes
from negpy.services.rendering.prefetch_policy import MIN_RAM_RESERVE_BYTES

logger = get_logger(__name__)


def _protects_metadata(task: "ExportTask") -> bool:
    return task.metadata_config is not None and task.metadata_config.protect_original_metadata


def _export_resolution(task: "ExportTask") -> Optional[Resolution]:
    """Resolution to write into the exported file, or None to make no claim at all.

    Protect original metadata returns the source's own record untouched — the exact
    rationals and unit, and nothing when it declares nothing. Otherwise Original
    resamples no pixels, so the source still describes them; Print and Pixels do, so
    the size the user asked for wins.

    The cached EXIF only covers files the user has selected, so a batch export of
    untouched frames has to reach the file itself.
    """
    source = resolution_source.read_source(task.file_info.get("path"), task.source_exif)
    if _protects_metadata(task):
        return source
    if task.export_settings.export_resolution_mode == ExportResolutionMode.ORIGINAL and source is not None:
        return source
    return Resolution.from_dpi(PrintService.resolution_tag_dpi(task.export_settings))


def _srgb_icc_bytes() -> Optional[bytes]:
    """Bundled sRGB profile for tagging contact sheets (tiles are display/sRGB)."""
    path = ColorSpaceRegistry.get_icc_path(ColorSpace.SRGB.value)
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    return None


@dataclass(frozen=True)
class ExportTask:
    """Immutable data for a high-resolution export job."""

    file_info: dict
    params: WorkspaceConfig
    export_settings: Union[ExportConfig, ExportPreset]
    gpu_enabled: bool = True
    bounds_override: Optional[Any] = None
    source_exif: Optional[dict] = None
    metadata_config: Optional[MetadataConfig] = None
    working_color_space: str = WORKING_COLOR_SPACE
    # The two halves' own edits, for a whole-frame scan that was worked on split.
    # Set means one file holding both frames; `params` is then only a naming/metadata carrier.
    diptych: Optional[tuple[WorkspaceConfig, WorkspaceConfig]] = None
    # The Library roll name `{{ roll }}` falls back to; resolved on the GUI thread, which knows the open roll.
    library_roll: str = ""


@dataclass(frozen=True)
class ContactSheetJob:
    """Built on the GUI thread; `frames` come in sheet order with the configs they print with."""

    frames: tuple[SheetFrame, ...]
    format: SheetFormat
    frame_size: str
    settings: ContactSheetSettings
    look: SheetLook
    out_dir: str
    gpu_enabled: bool = True
    working_color_space: str = WORKING_COLOR_SPACE
    jpeg_quality: int = 95
    jpeg_progressive: bool = False
    # Each frame's place on the roll; empty means 0, 1, 2 …
    numbers: tuple[int, ...] = ()
    # Frames that start a new strip.
    breaks: tuple[int, ...] = ()
    # Each frame's upright print aspect, which lays out the rows when Film Edges is off.
    aspects: tuple[float, ...] = ()
    # Magnum-style grease-pencil markings and notes, aligned to `frames`.
    annotations: tuple[Optional[FrameAnnotation], ...] = ()
    # Grease-pencil marks and notes placed on the blank paper space.
    paper_marks: tuple[PaperMark, ...] = ()


def contact_sheet_paths(out_dir: str, count: int) -> list[str]:
    """One free suffix for every sheet of the set."""
    pages = [""] if count == 1 else [f"_{i + 1}of{count}" for i in range(count)]
    serial = 1
    while True:
        suffix = "" if serial == 1 else f"_{serial}"
        paths = [os.path.join(out_dir, f"contact_sheet{suffix}{page}.jpg") for page in pages]
        if not any(os.path.exists(path) for path in paths):
            return paths
        serial += 1


@dataclass(frozen=True)
class LinearOutputTask:
    """One frame's linear-output job. ``options`` is the keyword payload for
    export_linear_output, resolved on the UI thread where the config lives."""

    file_info: dict
    out_path: str
    options: dict


_EXT = {
    ExportFormat.JPEG: "jpg",
    ExportFormat.TIFF: "tiff",
    ExportFormat.PNG: "png",
    ExportFormat.JXL: "jxl",
    ExportFormat.WEBP: "webp",
}

_UNSET_OUTPUT_PATHS = frozenset({"", "export", "/export"})


def is_unset_output_path(path: str) -> bool:
    """Whether the path names no folder: blank, or the "export" placeholder an old preset carries."""
    return path.strip().lower() in _UNSET_OUTPUT_PATHS


def resolve_output_dir(source_path: str, settings: ExportPreset) -> str:
    """Destination folder for one source file, per its output-mode rule. Linear Output
    calls this too, so every intent answers the destination question the same way.
    Subfolder of Source is always under the file's own folder, whatever roll is open.
    An Absolute path that names no folder falls back to the source folder."""
    source_dir = os.path.dirname(source_path)
    output_mode = settings.output_mode
    if output_mode == ExportPresetOutputMode.SUBFOLDER_OF_SOURCE:
        subfolder = settings.output_subfolder or ""
        return os.path.join(source_dir, subfolder) if subfolder else source_dir
    if output_mode == ExportPresetOutputMode.ABSOLUTE:
        return source_dir if is_unset_output_path(settings.output_path) else settings.output_path
    return source_dir


def resolve_export_dir(task: ExportTask) -> str:
    """Destination folder for a task, per its output-mode rule."""
    return resolve_output_dir(task.file_info["path"], task.export_settings)


def _looks_border_crushed(buffer, task: "ExportTask") -> bool:
    """An uncropped scan whose bright holder border drove normalization: on the rendered
    positive, a black border ring around an inner region far darker than any plausible print."""
    if task.params.geometry.crop_rect is not None:
        return False
    arr = buffer[:: max(1, buffer.shape[0] // 512), :: max(1, buffer.shape[1] // 512)]
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    arr = arr if arr.ndim == 2 else negpy_core.mean_channels(np.ascontiguousarray(arr[..., :3]))
    h, w = arr.shape[:2]
    m = max(2, int(0.04 * min(h, w)))
    if 2 * m >= min(h, w):
        return False
    ring, inner = negpy_core.ring_inner_medians(arr, m)
    return float(ring) < 0.02 and float(inner) < 0.12


def _companion_source_paths(task: "ExportTask") -> tuple:
    """Every file this frame's render reads besides its own: triplet exposures,
    bracket frames, stitch parts, IR sidecars."""
    info = task.file_info
    cfg = task.params
    triplets = tuple(part for pair in cfg.stitch.stitch_triplets for part in pair)
    from negpy.infrastructure.loaders.constants import IR_SIDECAR_SUFFIXES, SUPPORTED_TIFF_EXTENSIONS, camera_ir_path

    stem = os.path.splitext(info["path"])[0]
    # Constructed names, so only ones that exist count: a target merely spelled like
    # a sidecar must not be refused.
    ir_sidecars = tuple(
        candidate
        for token in IR_SIDECAR_SUFFIXES
        for ext in SUPPORTED_TIFF_EXTENSIONS
        if os.path.exists(candidate := f"{stem}{token}{ext}")
    )
    return tuple(
        p
        for p in (
            info.get("green_path"),
            info.get("blue_path"),
            *hdr_frame_paths(info),
            *cfg.stitch.stitch_paths,
            *triplets,
            *ir_sidecars,
            *(camera_ir_path(part) for part in (info["path"], *cfg.stitch.stitch_paths)),
        )
        if p
    )


def _export_target_is_a_source(path: str, task: "ExportTask") -> bool:
    """An export must never land on a frame it was rendered from: a source under
    Same as source with the default name pattern can resolve to its own path, and
    the overwrite flag would replace the scan with the render."""
    target = os.path.realpath(path)
    target_norm = os.path.normcase(target)
    for source in (task.file_info["path"], *_companion_source_paths(task)):
        if not source:
            continue
        real = os.path.realpath(source)
        if os.path.normcase(real) == target_norm:
            return True
        # normcase is the identity on macOS, so a case-variant target needs the
        # filesystem's own answer: on case-insensitive APFS, same inode, same file.
        try:
            if os.path.samefile(target, real):
                return True
        except OSError:
            continue
    return False


def resolve_export_naming(task: ExportTask) -> tuple[str, str, str]:
    """(out_dir, filename-stem, extension) for a task — the shared source of truth for
    both conflict detection and the actual write, so they can never disagree."""
    out_dir = resolve_export_dir(task)
    ext = _EXT.get(task.export_settings.export_fmt, "jpg")
    frames = hdr_frame_paths(task.file_info)
    filename = render_export_filename(
        # A merge is named after its alphabetically first frame, not the reference frame its path
        # points at, because the reference is chosen from picture content.
        min(frames, key=lambda p: os.path.basename(p).lower()) if frames else task.file_info["path"],
        task.export_settings,
        border_size=task.params.finish.border_size,
        half=int(task.file_info.get("half") or 0),
        metadata=task.metadata_config,
        composite="DIPTYCH" if task.diptych else ("HDR" if frames else ""),
        library_roll=task.library_roll,
    )
    return out_dir, filename, ext


def resolve_export_target_path(task: ExportTask) -> str:
    """The path a task writes to before any overwrite/rename resolution."""
    out_dir, filename, ext = resolve_export_naming(task)
    return os.path.join(out_dir, f"{filename}.{ext}")


def find_export_conflicts(tasks: List[ExportTask]) -> List[str]:
    """Target paths for the batch that already exist on disk (would be overwritten)."""
    return [path for task in tasks if os.path.exists(path := resolve_export_target_path(task))]


# Each encode runs on one core; more than a few at once only multiplies the held renders.
_ENCODE_WORKERS = max(1, min(3, (os.cpu_count() or 1) // 4))


def encode_slots(nbytes: int, available: Optional[int]) -> int:
    """Renders that may wait for or run an encode at once: each holds its buffer and about as much
    again in encoded bytes, above the RAM reserve. Unknown RAM gives one."""
    if available is None:
        return 1
    return max(1, min(_ENCODE_WORKERS, (available - MIN_RAM_RESERVE_BYTES) // max(1, 2 * nbytes)))


class ExportWorker(QObject):
    """
    Background batch export orchestrator.
    Maintains UI responsiveness during heavy processing.
    """

    progress = pyqtSignal(int, int, str)  # current, total, filename
    finished = pyqtSignal()
    cancelled = pyqtSignal()
    error = pyqtSignal(str)
    # Advisory about files that were written; never counted as a failure.
    warning = pyqtSignal(str)
    contact_sheet_written = pyqtSignal(str)  # the folder the sheets went to
    batch_written = pyqtSignal(str)  # the folder a finished batch wrote to, "" for several or none

    def __init__(self) -> None:
        super().__init__()
        self._processor = ImageProcessor()
        self._cancel = threading.Event()
        self._written: set[str] = set()  # paths this batch wrote
        self._names_lock = threading.Lock()  # finishers pick output names one at a time

    @pyqtSlot()
    def cancel(self) -> None:
        """Requests the running batch stop after the current file (keeps partial output)."""
        self._cancel.set()

    def arm(self) -> None:
        """Clears a Stop left from an earlier run. Called on the GUI thread before dispatch,
        so a Stop pressed before the queued run starts is kept."""
        self._cancel.clear()

    @pyqtSlot(list)
    def run_batch(self, tasks: List[ExportTask]) -> None:
        """Export the tasks pipelined: the next source prepares and earlier renders encode while
        the current one renders. `encode_slots` bounds the renders held for encoding. A failed file
        never stops the batch, and every exit emits `finished` or `cancelled` to free the lane."""
        self._written = set()
        total = len(tasks)
        finisher = ThreadPoolExecutor(max_workers=_ENCODE_WORKERS)
        prefetcher = ThreadPoolExecutor(max_workers=1)
        pending: deque[Future] = deque()

        def _drain(fut: Future) -> None:
            try:
                err = fut.result()
            except Exception as e:
                err = str(e)
            if err:
                self.error.emit(err)

        border_crushed = 0
        try:
            for i, task in enumerate(tasks):
                if self._cancel.is_set():
                    break
                full_name = task.file_info["name"]
                name = os.path.splitext(full_name)[0]
                self.progress.emit(i + 1, total, name)
                try:
                    # The session caches EXIF only for frames opened this session.
                    if task.source_exif is None and task.metadata_config is not None:
                        task = replace(task, source_exif=read_exif_from_file(task.file_info["path"]))

                    nxt = tasks[i + 1] if i + 1 < len(tasks) else None
                    prefetch_next = nxt is not None and nxt.diptych is None
                    # Not on the first task: its own prepare would queue behind this on the gate.
                    if prefetch_next and i > 0:
                        self._submit_prefetch(prefetcher, nxt)

                    # TIFF/PNG take the metadata at the first encode; the post-hoc
                    # rewrite re-compresses the full-res file.
                    embed_plan = None
                    if task.metadata_config is not None and task.export_settings.export_fmt in (ExportFormat.TIFF, ExportFormat.PNG):
                        embed_plan = export_embed_plan(
                            task.metadata_config,
                            task.source_exif,
                            task.file_info["path"],
                            resolution=_export_resolution(task),
                        )

                    if task.export_settings.overwrite:
                        out_dir0, filename0, ext0 = resolve_export_naming(task)
                        if _export_target_is_a_source(os.path.join(out_dir0, f"{filename0}.{ext0}"), task):
                            self.error.emit(
                                tr(
                                    "Export skipped for {value}: it would overwrite the source file. Change the filename pattern or destination.",
                                    value=task.file_info["name"],
                                )
                            )
                            continue

                    buffer, status = self._processor.render_export(
                        task.file_info["path"],
                        task.params,
                        task.export_settings,
                        task.file_info["hash"],
                        prefer_gpu=task.gpu_enabled,
                        bounds_override=task.bounds_override,
                        half=int(task.file_info.get("half") or 0),
                        split_x=float(task.file_info.get("split_x") or 0.5),
                        crop_rect=tuple(task.file_info["crop_rect"]) if task.file_info.get("crop_rect") else None,
                        gutter_thickness=float(task.file_info.get("gutter_thickness") or 0.0),
                        split_axis=str(task.file_info.get("split_axis") or "x"),
                        diptych=task.diptych,
                    )
                    if prefetch_next and i == 0:
                        self._submit_prefetch(prefetcher, nxt)

                    if buffer is not None and _looks_border_crushed(buffer, task):
                        border_crushed += 1

                    if buffer is None:
                        # render_export returns (None, error) on failure. Surface it rather
                        # than skipping the file silently.
                        self.error.emit(status)
                        continue

                    while pending and len(pending) >= encode_slots(buffer.nbytes, available_system_memory_bytes()):
                        _drain(pending.popleft())
                    pending.append(finisher.submit(self._finish_task, task, buffer, status, embed_plan))
                except Exception as e:
                    self.error.emit(tr("Export failed for {full_name}: {e}", full_name=full_name, e=e))

            while pending:
                _drain(pending.popleft())
            if border_crushed:
                self.warning.emit(
                    tr(
                        "{count} of {total} exports rendered almost black with no crop set: "
                        "the bright scan border drives automatic levels. Crop or Auto Crop, then re-export.",
                        count=border_crushed,
                        total=len(tasks),
                    )
                )
            if self._cancel.is_set():
                self.cancelled.emit()
            else:
                folders = {os.path.dirname(path) for path in self._written}
                self.batch_written.emit(folders.pop() if len(folders) == 1 else "")
                self.finished.emit()
        except Exception as e:
            self.error.emit(str(e))
            self.finished.emit()
        finally:
            prefetcher.shutdown(wait=True)
            finisher.shutdown(wait=True)
            self._processor.cleanup(release_source_cache=True, collect=False)
            gc.collect()

    def _submit_prefetch(self, prefetcher: ThreadPoolExecutor, nxt: ExportTask) -> None:
        prefetcher.submit(
            self._processor.prefetch_export_source,
            nxt.file_info["path"],
            nxt.params,
            nxt.file_info["hash"],
            half=int(nxt.file_info.get("half") or 0),
            split_x=float(nxt.file_info.get("split_x") or 0.5),
            crop_rect=tuple(nxt.file_info["crop_rect"]) if nxt.file_info.get("crop_rect") else None,
            gutter_thickness=float(nxt.file_info.get("gutter_thickness") or 0.0),
            split_axis=str(nxt.file_info.get("split_axis") or "x"),
        )

    def _finish_task(self, task: ExportTask, buffer: np.ndarray, color_space: str, embed_plan: Optional[tuple]) -> Optional[str]:
        """Encode + metadata + atomic write for one rendered frame, on the finisher
        thread. Returns an error message, or None on success."""
        with timing.collect() as times:
            error = self._encode_and_write(task, buffer, color_space, embed_plan)
        logger.info("export-timing encode %s | %s", timing.summary(times), task.file_info["name"])
        return error

    def _encode_and_write(self, task: ExportTask, buffer: np.ndarray, color_space: str, embed_plan: Optional[tuple]) -> Optional[str]:
        resolution = _export_resolution(task)
        bits, status = self._processor.encode_export(
            buffer,
            task.export_settings,
            color_space,
            task.working_color_space,
            embed_plan=embed_plan,
            resolution=resolution,
        )
        timing.lap("encode")
        if not bits:
            return status

        if task.metadata_config is not None and embed_plan is None:
            if task.metadata_config.protect_original_metadata:
                bits = preserve_source_metadata(
                    bits,
                    task.file_info["path"],
                    task.source_exif,
                    resolution=resolution,
                )
            else:
                bits = embed_metadata(bits, task.metadata_config, task.source_exif, resolution=resolution)
        timing.lap("metadata")

        out_dir, filename, ext = resolve_export_naming(task)
        path = os.path.join(out_dir, f"{filename}.{ext}")
        # A slash in the filename pattern names a subfolder.
        folder = os.path.dirname(path)
        os.makedirs(folder, exist_ok=True)

        # Overwrite replaces files from before the batch, never another frame of it.
        counter = 2
        with self._names_lock:
            while path in self._written or (not task.export_settings.overwrite and os.path.exists(path)):
                path = os.path.join(out_dir, f"{filename}_{counter}.{ext}")
                counter += 1
            self._written.add(path)

        if _export_target_is_a_source(path, task):
            return tr(
                "Export skipped for {value}: it would overwrite the source file. Change the filename pattern or destination.",
                value=task.file_info["name"],
            )

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=folder, delete=False, suffix=".part") as tmp:
                tmp_path = tmp.name
                tmp.write(bits)
            apply_umask_mode(tmp_path)
            replace_file(tmp_path, path)
            # The write above stamps the filesystem dates with the export time; the EXIF
            # dates are already right. Tools that sort by file date read the former.
            sync_export_filesystem_dates(path, task.file_info["path"])
            timing.lap("write")
        except Exception as write_err:
            safe_unlink(tmp_path)
            return str(write_err)
        return None

    @pyqtSlot(list)
    def run_linear_output(self, tasks: List[LinearOutputTask]) -> None:
        """Writes each frame's decoded linear buffer. Own slot rather than a branch in
        run_batch: linear output bypasses the render pipeline and the export settings."""
        from negpy.services.export.linear_output import export_linear_output

        total = len(tasks)
        try:
            for i, task in enumerate(tasks):
                if self._cancel.is_set():
                    self.cancelled.emit()
                    return
                name = os.path.splitext(task.file_info["name"])[0]
                self.progress.emit(i + 1, total, name)
                try:
                    export_linear_output(task.file_info["path"], task.out_path, **task.options)
                except Exception as e:
                    self.error.emit(tr("Linear Output failed for {name}: {e}", name=name, e=e))

            self.finished.emit()
        except Exception as e:
            self.error.emit(str(e))
            self.finished.emit()
        finally:
            gc.collect()

    @pyqtSlot(object)
    def run_contact_sheet(self, job: "ContactSheetJob") -> None:
        """Sheets are written as `.part` files and moved into place together, so a run never leaves half a set.

        Every exit emits `finished` or `cancelled`: that releases the batch lane.
        """
        parts: list[str] = []
        try:
            geometry = film_geometry(job.format, job.frame_size)
            settings = job.settings
            if settings.film_edges:
                plan = plan_sheets(settings.paper_width, settings.paper_height, geometry, len(job.frames), settings.roll_label, job.breaks)
            else:
                aspects = job.aspects or tuple(geometry.window_aspect for _ in job.frames)
                plan = plan_rows(settings.paper_width, settings.paper_height, geometry, aspects, settings.roll_label, job.breaks)
            if not plan.pages:
                self.error.emit(tr("Contact sheet: {reason}", reason=plan.reason))
                self.finished.emit()
                return
            dpi = best_dpi(settings.paper_width, settings.paper_height, settings.dpi)
            px_per_mm = dpi / MM_PER_INCH
            if settings.film_edges:
                window_long_px = int(math.ceil(max(geometry.frame_along, geometry.frame_across) * px_per_mm))
                target_long_px = int(window_long_px * 1.5)
            else:
                # A row frame takes the tile's own aspect, so the tile need only cover its longest side.
                longest = max(max(f.width, f.height) for page in plan.pages for row in page.rows for f in row.frames)
                target_long_px = int(math.ceil(longest * px_per_mm))
            paths = contact_sheet_paths(job.out_dir, len(plan.pages))
            os.makedirs(job.out_dir, exist_ok=True)
            icc = _srgb_icc_bytes()
            total = len(job.frames) + len(plan.pages)
            step = 0

            for page_index, page in enumerate(plan.pages):
                tiles: list[Optional[np.ndarray]] = [None] * len(job.frames)
                turns = [0] * len(job.frames)
                indices = page.slots()
                for n, index in enumerate(indices):
                    if self._cancel.is_set():
                        self.cancelled.emit()
                        return
                    frame = job.frames[index]
                    info = frame.asset
                    step += 1
                    self.progress.emit(step, total, os.path.splitext(frame.name)[0])
                    next_path = job.frames[indices[n + 1]].asset.get("path") if n + 1 < len(indices) else None
                    rotations: list[int] = []
                    tile = self._processor.render_display_array(
                        info["path"],
                        tile_params(frame.config),
                        info["hash"],
                        target_long_px=target_long_px,
                        prefer_gpu=job.gpu_enabled,
                        working_color_space=job.working_color_space,
                        fast_decode=True,
                        half=int(info.get("half") or 0),
                        split_x=float(info.get("split_x") or 0.5),
                        crop_rect=tuple(info["crop_rect"]) if info.get("crop_rect") else None,
                        gutter_thickness=float(info.get("gutter_thickness") or 0.0),
                        split_axis=str(info.get("split_axis") or "x"),
                        keep_source=next_path == info.get("path"),
                        on_rotation=rotations.append,
                    )
                    if tile is None:
                        # The frame prints blank so the numbering stays in step.
                        self.error.emit(tr("{name}: could not be rendered for the contact sheet", name=frame.name))
                        continue
                    turns[index] = turns_for(frame, geometry, tile.shape[:2], next(iter(rotations), None))
                    tiles[index] = tile

                if self._cancel.is_set():
                    self.cancelled.emit()
                    return
                step += 1
                self.progress.emit(step, total, f"Sheet {page_index + 1} of {len(plan.pages)}")
                sheet = ContactSheetService.render_sheet(
                    plan,
                    page_index,
                    tiles,
                    turns,
                    px_per_mm,
                    job.look,
                    numbers=job.numbers or None,
                    annotations=job.annotations or None,
                    paper_marks=job.paper_marks or None,
                )
                del tiles
                if self._cancel.is_set():
                    self.cancelled.emit()
                    return
                with tempfile.NamedTemporaryFile(dir=job.out_dir, delete=False, suffix=".part") as tmp:
                    parts.append(tmp.name)
                    tmp.write(
                        encode_jpeg(
                            sheet,
                            icc=icc,
                            resolution=Resolution.from_dpi(dpi),
                            quality=job.jpeg_quality,
                            progressive=job.jpeg_progressive,
                        )
                    )
                del sheet

            for part, path in zip(parts, paths):
                apply_umask_mode(part)
                replace_file(part, path)
            parts.clear()
            self.contact_sheet_written.emit(job.out_dir)
            self.finished.emit()
        except Exception as e:
            self.error.emit(str(e))
            self.finished.emit()
        finally:
            for part in parts:
                safe_unlink(part)
            # Release GPU resources once per batch, not per tile (avoids pool rebuild each frame).
            self._processor.cleanup()
