import math
import re
from negpy.kernel.system.i18n import tr
from typing import Any, List, Tuple

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QTextLayout, QTextLine
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QSpacerItem, QWidget

from negpy.desktop.view.styles.templates import INFO_LINE_HEIGHT, bar_inks, contrast, ink_on, labeled_action, mix, with_alpha
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.elided_label import ElidedLabel
from negpy.domain.models import ExportResolutionMode
from negpy.features.geometry.models import AspectRatio

_DEFAULT_MESSAGE_MS = 2500
# Long enough to read the batch message and reach the button.
_UNDO_OFFER_MS = 8000
_BAR_HEIGHT = 4
_BAR_TOP = 1
# The text and the buttons share the room below the job bar.
_TEXT_TOP = _BAR_TOP + _BAR_HEIGHT + THEME.space_xs
_TEXT_BOTTOM = 1
# The unfilled part of the bar: the text color, thinned.
_TRACK_ALPHA = 50
#: Up to this many items, the bar splits into one segment per item.
_MAX_SEGMENTS = 40
_SEGMENT_GAP = 4

# Between two facts in the frame info: em spaces.
_GAP = "\u2003"
_ONE_LINE = 1e6
# A button under the pointer has to stand out from the strip by at least this.
_HOVER_CONTRAST = 1.2
# In "old → new" only the new value: a number with an arrow ahead of it in its own entry is the old one.
_NUMBER = re.compile(rf"[+\-−]?\d[\d.,]*(?![\d.,])(?![^{_GAP}→]*→)")

INFO_OFF, INFO_BASIC, INFO_FULL = range(3)
INFO_LEVEL_LABELS = (tr("Off"), tr("Basic"), tr("Full"))
_ABORTING = tr("Aborting…")
_MESSAGE_COLORS = {"warning": THEME.warn_amber, "error": THEME.error_text}


def _film_line(meta: Any) -> str:
    film = meta.film.strip()
    if film and meta.push_pull and meta.film_iso:
        return f"{film} @ EI {int(meta.film_iso * 2**meta.push_pull)}"
    return film or (f"ISO {meta.film_iso}" if meta.film_iso else "")


def _camera_line(meta: Any) -> str:
    make, model = meta.camera_make.strip(), meta.camera_model.strip()
    camera = model if make and model.lower().startswith(make.lower()) else " ".join(p for p in (make, model) if p)
    lens = meta.lens_model.strip()
    if not lens and meta.focal_length_mm:
        lens = f"{meta.focal_length_mm:g}mm" + (f" f/{meta.max_aperture:g}" if meta.max_aperture else "")
    return " · ".join(p for p in (camera, lens) if p)


def _export_line(export: Any) -> str:
    mode = export.export_resolution_mode
    if mode == ExportResolutionMode.PRINT:
        size = tr("Print {size:g} cm @ {dpi} dpi", size=export.export_print_size, dpi=export.export_dpi)
    elif mode == ExportResolutionMode.TARGET_PX:
        size = tr("Export {value} px", value=export.export_target_long_edge_px)
    else:
        size = ""
    paper = export.paper_aspect_ratio
    paper = tr("{ratio} paper", ratio=paper) if paper and paper not in (AspectRatio.ORIGINAL, AspectRatio.FREE) else ""
    return " · ".join(p for p in (size, paper) if p)


def frame_position(model, actual_idx: int) -> str:
    """n / total in the Film Strip's order and filter, the one Next and Previous follow."""
    total = model.rowCount()
    row = model.actual_to_display(actual_idx)
    return f"{row + 1} / {total}" if total > 1 and row >= 0 else ""


def frame_info(
    level: int, config: Any, filename: str, res: str, recipe: List[str], position: str = "", proof: str = "", auto_wb: bool = False
) -> Tuple[str, str]:
    """Left and right strip text for an info level: the frame on the left, its print recipe on the right.
    The caller passes the brief recipe at Basic and the whole one at Full."""
    if level == INFO_OFF or not filename:
        return "", ""
    if auto_wb:
        # First, so a narrow strip cuts the recipe and not this.
        recipe = [tr("ML AWB"), *recipe]
    if level == INFO_BASIC:
        return " · ".join(s for s in (position, filename, res) if s), " · ".join(recipe)
    meta = config.metadata
    left = " · ".join(s for s in (position, filename, res, _film_line(meta), _camera_line(meta)) if s)
    right = " · ".join(s for s in (*recipe, _export_line(config.export), tr("Proof: {value}", value=proof) if proof else "") if s)
    return left, right


class _InfoLabel(ElidedLabel):
    """Frame facts in one line: a gap in place of each " · ", and what *strong* matches in bold."""

    strong: re.Pattern | None = None

    def _line(self, text: str) -> QTextLayout:
        layout = QTextLayout(text, self.font())
        bold = []
        for match in self.strong.finditer(text) if self.strong else ():
            span = QTextLayout.FormatRange()
            span.start, span.length = match.start(), len(match.group())
            span.format.setFontWeight(THEME.weight_bold)
            bold.append(span)
        layout.setFormats(bold)
        layout.beginLayout()
        layout.createLine().setLineWidth(_ONE_LINE)
        layout.endLayout()
        return layout

    def _shown_text(self) -> str:
        return self.text().replace(" · ", _GAP)

    def _natural_width(self) -> int:
        if not self.text():
            return 0
        layout = self._line(self._shown_text())  # owns the line: Qt frees both together
        return math.ceil(layout.lineAt(0).naturalTextWidth())

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(self._natural_width(), super().sizeHint().height())

    def is_elided(self) -> bool:
        return self._natural_width() > self.contentsRect().width()

    def paintEvent(self, a0) -> None:  # noqa: N802
        if not self.text():
            return
        rect, text = self.contentsRect(), self._shown_text()
        layout = self._line(text)
        if self.is_elided():
            room = rect.width() - self.fontMetrics().horizontalAdvance("…")
            cut = layout.lineAt(0).xToCursor(room, QTextLine.CursorPosition.CursorOnCharacter)
            layout = self._line(text[:cut].rstrip() + "…")
        line = layout.lineAt(0)
        right = bool(self.alignment() & Qt.AlignmentFlag.AlignRight)
        x = rect.right() + 1 - line.naturalTextWidth() if right else rect.left()
        layout.draw(QPainter(self), QPointF(x, rect.top() + (rect.height() - line.height()) / 2))


class _MessageLabel(ElidedLabel):
    """Rich text (a Shortcut Hint) draws as Qt draws it, and never elides."""

    def is_elided(self) -> bool:
        return not Qt.mightBeRichText(self.text()) and super().is_elided()

    def paintEvent(self, a0) -> None:  # noqa: N802
        if Qt.mightBeRichText(self.text()):
            QLabel.paintEvent(self, a0)
        else:
            super().paintEvent(a0)


class CanvasHud(QWidget):
    """
    Line docked below the canvas, on the canvas background: frame info at the sides, the latest
    message or job in the middle, and job progress as a bar along its top edge. It keeps one height
    and stays in place when empty, because each change of its height moves the photo.
    """

    abort_requested = pyqtSignal()
    undo_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(INFO_LINE_HEIGHT)

        self._row = layout = QHBoxLayout(self)
        layout.setContentsMargins(THEME.space_xl, _TEXT_TOP, THEME.space_xl, _TEXT_BOTTOM)
        layout.setSpacing(THEME.space_xl)

        self.lbl_left = _InfoLabel()
        self.lbl_right = _InfoLabel()
        self.lbl_right.strong = _NUMBER
        self.lbl_right.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_left.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

        self.message = _MessageLabel()
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.message.hide()

        self.abort_button = labeled_action("", tr("Abort"), tr("Stop the running job."))
        self.abort_button.clicked.connect(self._on_abort)
        self.abort_button.hide()
        self.undo_button = labeled_action("", tr("Undo"), tr("Undo this change on every frame it reached."))
        self.undo_button.clicked.connect(self._on_undo)
        self.undo_button.hide()
        for button in (self.abort_button, self.undo_button):
            button.setFixedHeight(INFO_LINE_HEIGHT - _TEXT_TOP - _TEXT_BOTTOM)
        self._undo_timer = QTimer(self)
        self._undo_timer.setSingleShot(True)
        self._undo_timer.timeout.connect(self.withdraw_undo)

        layout.addWidget(self.lbl_left, 1)
        # No stretch: a long message takes the room of the sides before it elides.
        layout.addWidget(self.message)
        layout.addWidget(self.abort_button)
        layout.addWidget(self.undo_button)
        # As wide as the two margins differ, so what is in the middle centers on the line.
        self._centering = QSpacerItem(0, 0)
        layout.addSpacerItem(self._centering)
        layout.addWidget(self.lbl_right, 1)

        self._message_kind = "info"
        self.set_ground(THEME.bg_panel)

        self._info = ("", "")
        self._zoom_note = ""
        self._advisory = ""
        self._advisory_shown = False
        self._done = 0
        self._total = 0
        self._shown_progress = (0, 0)

        self._message_timer = QTimer(self)
        self._message_timer.setSingleShot(True)
        # A bound method, not a lambda: a collection on another thread clears a closure and defers the
        # widget's delete, so a due timer would call a function with no closure.
        self._message_timer.timeout.connect(self._expire_message)
        self._progress_timer = QTimer(self)
        self._progress_timer.setSingleShot(True)
        self._progress_timer.timeout.connect(self.hide_progress)
        self._sync()

    def set_right_inset(self, inset: int) -> None:
        margins = self._row.contentsMargins()
        margins.setRight(inset)
        self._row.setContentsMargins(margins)
        self._sync()

    def set_ground(self, ground: str) -> None:
        """The canvas background, which the strip fills with and its text reads against. Its buttons
        take the canvas bar's track and inks."""
        self._ground = ground
        side = f"color: {ink_on(THEME.text_secondary, ground)}; font-size: {THEME.font_size_base}px; background: transparent;"
        for lbl in (self.lbl_left, self.lbl_right):
            lbl.setStyleSheet(side)
        inks = bar_inks(ground)
        # A bar's hover shade is made to lie on a track. Here it lies on the ground, and on the mid gray the two match.
        hover = inks.hover if contrast(inks.hover, ground) >= _HOVER_CONTRAST else mix(inks.track, THEME.mark_shadow, 0.25)
        # No vertical padding: the line is lower than a standard button, and padding would clip the text.
        button = (
            f"QPushButton {{ background: {inks.track}; border: 1px solid {inks.track}; border-radius: {THEME.radius_md}px;"
            f" color: {inks.ink}; font-size: {THEME.font_size_base}px; padding: 0 {THEME.space_lg}px; }}"
            f"QPushButton:hover {{ background: {hover}; border-color: {hover}; }}"
            f"QPushButton:focus {{ border-color: {THEME.border_focus}; }}"
            f"QPushButton:disabled {{ color: {inks.off}; }}"
        )
        for btn in (self.abort_button, self.undo_button):
            btn.setStyleSheet(button)
        self._style_message()
        self.update()

    def progress_visible(self) -> bool:
        return self._total > 0

    def update_info(self, left: str, right: str, name: str = "") -> None:
        """*name*, the part of *left* that names the frame, stands out."""
        self._info = (left, right)
        self.lbl_left.strong = re.compile(re.escape(name)) if name else None
        self._sync()

    def set_advisory(self, text: str) -> None:
        """A standing warning about the whole preview, in the message slot whenever no message shows."""
        self._advisory = text
        if self.message.isHidden() or self._advisory_shown:
            self.showMessage("")

    def set_zoom_note(self, note: str) -> None:
        """Qualifier for what the canvas shows at this zoom."""
        self._zoom_note = note
        self._sync()

    def showMessage(self, text: str, timeout: int = 0, kind: str = "info") -> None:
        """kind: "info" | "warning" | "error". A negative timeout keeps the message until
        clear_message; an empty text clears any message."""
        if not text:
            self._message_timer.stop()
            self._advisory_shown = bool(self._advisory)
            if self._advisory:
                self._show_text(self._advisory, "warning")
            else:
                self.message.hide()
            self._sync()
            return
        self._advisory_shown = False
        self._show_text(text, kind)
        self._message_timer.stop()
        if timeout >= 0:
            self._message_timer.start(timeout or _DEFAULT_MESSAGE_MS)
        self._sync()

    def _show_text(self, text: str, kind: str) -> None:
        self._message_kind = kind
        self._style_message()
        self.message.setText(" ".join(text.splitlines()))
        self.message.show()

    def _style_message(self) -> None:
        color = ink_on(_MESSAGE_COLORS.get(self._message_kind, THEME.text_primary), self._ground)
        self.message.setStyleSheet(
            f"color: {color}; font-size: {THEME.font_size_base}px; font-weight: {THEME.weight_semibold}; background: transparent;"
        )

    def _expire_message(self) -> None:
        self.showMessage("")

    def clear_message(self, text: str) -> None:
        """Clears the message only if it is still `text`, so a later message survives."""
        if text and self.message.text() == text and not self.message.isHidden() and not self._advisory_shown:
            self.showMessage("")

    def offer_undo(self) -> None:
        """Undo beside the message of a change to several frames, while the message shows."""
        self.undo_button.show()
        self._undo_timer.start(_UNDO_OFFER_MS)
        self._sync()

    def withdraw_undo(self) -> None:
        self._undo_timer.stop()
        self.undo_button.hide()
        self._sync()

    def _on_undo(self) -> None:
        self.withdraw_undo()
        self.undo_requested.emit()

    def set_abortable(self, on: bool) -> None:
        self.abort_button.setEnabled(True)
        self.abort_button.setVisible(on)
        if not on:
            self.clear_message(_ABORTING)
        self._sync()

    def _on_abort(self) -> None:
        # A job stops at its next item, so the strip says so until the batch ends.
        self.abort_button.setEnabled(False)
        self.showMessage(_ABORTING, -1)
        self.abort_requested.emit()

    def set_progress(self, current: int, total: int) -> None:
        if total <= 0:
            self.hide_progress()
            return
        self._progress_timer.stop()
        self._done, self._total = max(0, min(current, total)), total
        if current >= total:
            self._progress_timer.start(1000)
        self._sync()

    def hide_progress(self) -> None:
        self._progress_timer.stop()
        self._done = self._total = 0
        self._sync()

    def _sync(self) -> None:
        left, right = self._info
        self.lbl_left.setText(left)
        self.lbl_left.setToolTip(left)
        self.lbl_right.setText(" · ".join(s for s in (right, self._zoom_note) if s))
        middle = any(widget.isVisibleTo(self) for widget in (self.message, self.abort_button, self.undo_button))
        # Equal sides center the message; with none, each side takes the room its text needs.
        margins = self._row.contentsMargins()
        self._centering.changeSize(max(0, margins.left() - margins.right()) if middle else 0, 0)
        self._row.invalidate()
        for label in (self.lbl_left, self.lbl_right):
            self._row.setStretchFactor(label, 1 if middle else max(1, label.sizeHint().width()))
        if (self._done, self._total) != self._shown_progress:
            self._shown_progress = self._done, self._total
            self.update()

    def paintEvent(self, a0) -> None:
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(self._ground))
        if not self._total:
            return
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        fill = QColor(max((THEME.progress_fill, THEME.progress_fill_light), key=lambda c: contrast(c, self._ground)))
        track = with_alpha(ink_on(THEME.text_secondary, self._ground), _TRACK_ALPHA)
        left, width = THEME.space_xl, self.width() - 2 * THEME.space_xl

        def pill(x: float, w: float, color: QColor) -> None:
            p.setBrush(color)
            p.drawRoundedRect(QRectF(left + x, _BAR_TOP, w, _BAR_HEIGHT), _BAR_HEIGHT / 2, _BAR_HEIGHT / 2)

        if self._total > _MAX_SEGMENTS:
            pill(0, width, track)
            if self._done:
                pill(0, max(_BAR_HEIGHT, width * self._done / self._total), fill)
            return
        step = (width + _SEGMENT_GAP) / self._total
        for i in range(self._total):
            pill(i * step, step - _SEGMENT_GAP, fill if i < self._done else track)
