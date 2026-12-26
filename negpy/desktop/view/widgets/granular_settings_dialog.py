from negpy.kernel.system.i18n import tr
from negpy.kernel.system.text import count_of
import os
from functools import partial

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from negpy.desktop.settings_catalog import CATALOG, WHITE_BALANCE_ROW_ID, SettingRow, catalog_sections
from negpy.desktop.view.styles.templates import (
    field_label,
    hint_label,
    labeled_action,
    labeled_toggle,
    pin_dialog_default,
    tool_toggle,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.desktop.view.widgets.collapsible import CollapsibleSection
from negpy.desktop.view.widgets.dialog_geometry import remember_dialog_geometry


def _triplet(values) -> str:
    return " / ".join(f"{v:g}" for v in values)


def _value_row(box: QPushButton, value: str = "") -> QWidget:
    """A toggle and its value. Every row splits its width alike, so the toggles line up whatever the value."""
    line = QWidget()
    layout = QHBoxLayout(line)
    layout.setContentsMargins(0, 0, 0, 0)
    val = QLabel(value)
    # A value too long for its third of the row shows its end; the tooltip holds all of it.
    val.setToolTip(value)
    val.setStyleSheet(f"color: {THEME.text_hint};")
    val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    for widget, stretch in ((box, 2), (val, 1)):
        widget.setSizePolicy(QSizePolicy.Policy.Ignored, widget.sizePolicy().verticalPolicy())
        layout.addWidget(widget, stretch)
    return line


def build_scope_row(sel_count: int, roll_count: int, show_current: bool = False) -> tuple[QHBoxLayout, SegmentedChoice]:
    """Current/Selected/Whole Roll choice row, shared by every dialog that applies settings
    to more than the active frame. Its data is "current", "selection" or "roll"."""
    choices = [
        ("selection", tr("Selected Frames ({sel_count})", sel_count=sel_count), sel_count),
        ("roll", tr("Whole Roll ({roll_count})", roll_count=roll_count), roll_count),
    ]
    if show_current:
        choices.insert(0, ("current", tr("Current Frame"), 1))
    choice = SegmentedChoice(
        tuple(("", label) for _key, label, _count in choices),
        tr("The frames the settings go to"),
        data=tuple(key for key, *_ in choices),
    )
    for i, (_key, _label, count) in enumerate(choices):
        choice.set_choice_enabled(i, count > 0)
    if not show_current:
        choice.setCurrentIndex(choice.findData("selection" if sel_count > 0 else "roll"))
    row = QHBoxLayout()
    row.addWidget(choice)
    row.addStretch()
    return row, choice


class GranularSettingsDialog(QDialog):
    """Per-setting picker for paste / apply-to-many. Lists one collapsible section
    per edit area, each setting with a toggle and its value. Settings still at
    their default are built but hidden until "Show Defaults": they stay
    pickable so a roll can be reset to a default value (#656). Reuses the
    shortcut-editor's CollapsibleSection look."""

    def __init__(
        self,
        parent,
        source_cfg,
        source_name: str,
        *,
        show_scope: bool = False,
        bounds_mode: str = "",
        sel_count: int = 0,
        roll_count: int = 0,
        ask_name: bool = False,
        exclude_sections: frozenset[str] = frozenset(),
        exclude_rows: frozenset[str] = frozenset(),
        show_current: bool = False,
        show_apply_mode: bool = False,
        preselect_ids: frozenset[str] | None = None,
        repo=None,
    ):
        super().__init__(parent)
        self._checks: list[tuple[QPushButton, SettingRow, bool, QWidget]] = []
        self._sections: list[tuple[QWidget, int]] = []
        self._section_ids: list[tuple[str, ...]] = []
        self._section_rows: list[tuple[CollapsibleSection, tuple[str, ...]]] = []
        self._scope_choice: SegmentedChoice | None = None
        self._preselect_ids = preselect_ids
        self._bounds_luma: QPushButton | None = None
        self._bounds_color: QPushButton | None = None
        self._bounds_local: QPushButton | None = None
        self._name_edit: QLineEdit | None = None
        if show_current:
            self._scope = "current"
        else:
            self._scope = "selection" if sel_count > 0 else "roll"

        if preselect_ids is not None:
            self.setWindowTitle(tr("Persistent Settings"))
        elif ask_name:
            self.setWindowTitle(tr("Save Preset"))
        else:
            self.setWindowTitle(tr("Paste Settings") if not show_scope else tr("Apply Settings"))
        self.resize(420, 620)

        root = QVBoxLayout(self)
        root.setContentsMargins(THEME.space_2xl, THEME.space_2xl, THEME.space_2xl, THEME.space_2xl)
        root.setSpacing(THEME.space_xl)

        if preselect_ids is not None:
            header = QLabel(tr("Settings that carry onto the next file you open"))
            header.setToolTip(tr("A file you have already edited keeps its own look; only export and metadata settings reach it."))
        else:
            header = QLabel(tr('From "{source_name}"', source_name=source_name) if source_name else tr("Nothing to apply"))
        header.setStyleSheet(f"color: {THEME.text_primary}; font-weight: bold;")
        root.addWidget(header)

        if ask_name:
            self._name_edit = QLineEdit()
            self._name_edit.setPlaceholderText(tr("Preset Name"))
            self._name_edit.textChanged.connect(self._update_apply_enabled)
            root.addWidget(self._name_edit)
        if show_scope:
            root.addLayout(self._build_scope_row(sel_count, roll_count, show_current))
        if show_apply_mode:
            root.addLayout(self._build_mode_row())
        root.addLayout(self._build_checks_row())
        root.addWidget(self._build_sections(source_cfg, bounds_mode, exclude_sections, exclude_rows), 1)
        root.addLayout(self._build_footer(ask_name))

        self._apply_visibility()
        self._refresh_section_states()
        self._update_apply_enabled()
        remember_dialog_geometry(self, repo, "granular_settings")

    def _build_scope_row(self, sel_count: int, roll_count: int, show_current: bool = False) -> QHBoxLayout:
        row, self._scope_choice = build_scope_row(sel_count, roll_count, show_current)
        return row

    def _build_mode_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self.mode_choice = SegmentedChoice(
            (("", tr("Apply on Top")), ("", tr("Replace Look"))),
            tr("How the settings that are on meet each frame's edit"),
            data=("overlay", "replace"),
        )
        self.mode_choice.set_choice_tooltip(0, tr("Only the settings that are on change; the rest of each frame's edit stays"))
        self.mode_choice.set_choice_tooltip(
            1, tr("Reset the look settings to defaults first, and keep crop, rotation, metadata, export and retouch marks.")
        )
        row.addWidget(self.mode_choice)
        row.addStretch()
        return row

    def _build_checks_row(self) -> QHBoxLayout:
        row = QHBoxLayout()
        check_all = labeled_action("", tr("All On"), tr("Turn on every listed setting"))
        check_all.clicked.connect(lambda: self._set_all_checked(True))
        check_none = labeled_action("", tr("All Off"), tr("Turn off every listed setting"))
        check_none.clicked.connect(lambda: self._set_all_checked(False))
        self._show_unchanged = labeled_toggle(
            "fa5s.eye", tr("Show Defaults"), False, tr("List settings still at their default, so they can be applied too")
        )
        self._show_unchanged.toggled.connect(self._apply_visibility)
        self._show_unchanged.setVisible(self._preselect_ids is None)
        row.addWidget(check_all)
        row.addWidget(check_none)
        row.addStretch()
        row.addWidget(self._show_unchanged)
        return row

    def _build_sections(
        self, source_cfg, bounds_mode: str, exclude_sections: frozenset[str] = frozenset(), exclude_rows: frozenset[str] = frozenset()
    ) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        container = QWidget()
        col = QVBoxLayout(container)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(THEME.space_sm)

        pick_mode = self._preselect_ids is not None
        for title, rows in catalog_sections(source_cfg):
            rows = [entry for entry in rows if entry[0].id not in exclude_rows]
            if title in exclude_sections or not rows:
                continue
            edited_count = sum(1 for _r, _v, edited in rows if edited)
            section = CollapsibleSection(tr(title), expanded=not pick_mode, select=pick_mode)
            if pick_mode:
                boxes = self._build_rows(rows)
                section.set_content(boxes)
                section.selection_toggled.connect(partial(self._on_section_toggled, section, tuple(r for r, _v, _e in rows)))
                self._section_rows.append((section, tuple(r.id for r, _v, _e in rows)))
            else:
                section.set_modified(edited_count)
                section.set_content(self._build_rows(rows))
            col.addWidget(section)
            self._sections.append((section, edited_count))
            self._section_ids.append(tuple(r.id for r, _v, _e in rows))

        if bounds_mode == "axes":
            section = CollapsibleSection(tr("Roll Baseline"), expanded=True)
            section.set_content(self._build_bounds_rows())
            col.addWidget(section)
        elif bounds_mode == "local":
            section = CollapsibleSection(tr("Normalization Bounds"), expanded=True)
            section.set_content(self._build_local_bounds_row(source_cfg.process))
            col.addWidget(section)

        col.addStretch()
        scroll.setWidget(container)
        return scroll

    def _build_rows(self, rows: list[tuple[SettingRow, str, bool]]) -> QWidget:
        body = QWidget()
        col = QVBoxLayout(body)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(THEME.space_xs)
        for row, value, edited in rows:
            label = tr(row.label)
            box = tool_toggle("", label, tr("Include {value}", value=label), align_left=True)
            box.setChecked(
                row.id != WHITE_BALANCE_ROW_ID and (row.id in self._preselect_ids if self._preselect_ids is not None else edited)
            )
            box.toggled.connect(self._update_apply_enabled)
            box.toggled.connect(self._refresh_section_states)
            # One widget per row (not a grid) so an unchanged row hides as a unit.
            line = _value_row(box, value)
            self._checks.append((box, row, edited, line))
            col.addWidget(line)
        return body

    def _build_bounds_rows(self) -> QWidget:
        body = QWidget()
        col = QVBoxLayout(body)
        col.setContentsMargins(0, 0, 0, 0)
        self._bounds_luma = tool_toggle("", tr("Tonal Span"), tr("Take the black and white point span from this frame"), align_left=True)
        self._bounds_color = tool_toggle("", tr("Color Balance"), tr("Take the per-channel color balance from this frame"), align_left=True)
        for box in (self._bounds_luma, self._bounds_color):
            box.toggled.connect(self._update_apply_enabled)
            col.addWidget(_value_row(box))
        return body

    def _build_local_bounds_row(self, process) -> QWidget:
        """The source frame's own metered bounds, as one opt-out row: they are not
        catalog fields, so they cannot be listed with the rest."""
        label = tr("Copied frame's bounds (locked)") if process.lock_bounds else tr("Copied frame's bounds")
        self._bounds_local = tool_toggle("", label, tr("Apply the copied frame's own metered bounds"), align_left=True)
        self._bounds_local.setChecked(True)
        self._bounds_local.toggled.connect(self._update_apply_enabled)
        return _value_row(
            self._bounds_local, tr("{value} → {value1}", value=_triplet(process.local_floors), value1=_triplet(process.local_ceils))
        )

    def _build_footer(self, ask_name: bool = False) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addStretch()
        cancel_btn = QPushButton(tr("Cancel"))
        cancel_btn.clicked.connect(self.reject)
        self.apply_btn = QPushButton(tr("Save") if ask_name else tr("Apply"))
        self.apply_btn.clicked.connect(self._on_apply)
        row.addWidget(cancel_btn)
        row.addWidget(self.apply_btn)
        pin_dialog_default(self.apply_btn, cancel_btn)
        return row

    def _all_boxes(self) -> list[QPushButton]:
        boxes = [box for box, _row, _edited, _line in self._checks]
        boxes += [b for b in (self._bounds_luma, self._bounds_color, self._bounds_local) if b is not None]
        return boxes

    def _on_section_toggled(self, _section, rows: tuple[SettingRow, ...], checked: bool) -> None:
        wanted = {r.id for r in rows}
        for box, row, _edited, _line in self._checks:
            if row.id in wanted:
                box.setChecked(checked)

    def _refresh_section_states(self) -> None:
        if self._preselect_ids is None:
            return
        state = {row.id: box.isChecked() for box, row, _edited, _line in self._checks}
        for section, row_ids in self._section_rows:
            section.set_selection_state(sum(1 for i in row_ids if state.get(i)), len(row_ids))

    def _apply_visibility(self) -> None:
        # Pick mode lists everything: a setting still at its default must stay selectable.
        if self._preselect_ids is not None:
            return
        show_all = self._show_unchanged.isChecked()
        for box, _row, edited, line in self._checks:
            if edited:
                continue
            line.setVisible(show_all)
            # A hidden row that is on would keep Apply enabled with nothing on screen.
            if not show_all:
                box.setChecked(False)
        for section, edited_count in self._sections:
            section.setVisible(show_all or edited_count > 0)

    def _set_all_checked(self, checked: bool) -> None:
        show_all = self._show_unchanged.isChecked() or self._preselect_ids is not None
        for box, _row, edited, _line in self._checks:
            if edited or show_all:
                box.setChecked(checked)
        for box in (self._bounds_luma, self._bounds_color, self._bounds_local):
            if box is not None:
                box.setChecked(checked)

    def _update_apply_enabled(self) -> None:
        # Turning nothing on is a valid choice in pick mode: nothing carries over.
        if self._preselect_ids is not None:
            self.apply_btn.setEnabled(True)
            return
        enabled = any(box.isChecked() for box in self._all_boxes())
        if self._name_edit is not None:
            enabled = enabled and bool(self._name_edit.text().strip())
        self.apply_btn.setEnabled(enabled)

    def _on_apply(self) -> None:
        if self._scope_choice is not None:
            self._scope = self._scope_choice.currentData()
        self.accept()

    def selected(self) -> list[SettingRow]:
        return [row for box, row, _edited, _line in self._checks if box.isChecked()]

    def show_unchanged_settings(self, shown: bool = True) -> None:
        """List the rows still at their default, so they can be turned on without hunting."""
        self._show_unchanged.setChecked(shown)

    def set_checked_rows(self, row_ids) -> None:
        """Turn on exactly these rows. A row sitting at its default is hidden until "show
        unchanged", and _apply_visibility turns hidden rows off, so reveal them first."""
        wanted = set(row_ids)
        if any(row.id in wanted and not edited for _box, row, edited, _line in self._checks):
            self._show_unchanged.setChecked(True)
        for box, row, _edited, _line in self._checks:
            box.setChecked(row.id in wanted)

    def uncheck_rows(self, row_ids) -> None:
        """Start these rows off; the user can still turn them on."""
        for box, row, _edited, _line in self._checks:
            if row.id in row_ids:
                box.setChecked(False)

    def limit_to_rows(self, row_ids) -> None:
        """Show only these rows, for a picker opened from one section's own header. The
        rest leave _checks entirely, so All On and the Apply gate never see them."""
        wanted = set(row_ids)
        kept = []
        for box, row, edited, line in self._checks:
            if row.id in wanted:
                kept.append((box, row, edited, line))
            else:
                box.setChecked(False)
                line.setVisible(False)
                line.setParent(None)
        self._checks = kept
        # A section's own edited count drives whether it shows at all, so recount it over
        # what is left rather than over what it was built with.
        kept_edited = {row.id for _box, row, edited, _line in kept if edited}
        rebuilt = []
        rebuilt_ids = []
        for (section, _old), ids in zip(self._sections, self._section_ids):
            # A section with no row left has nothing for Show Defaults to list.
            if not wanted.intersection(ids):
                section.setVisible(False)
                continue
            count = sum(1 for i in ids if i in kept_edited)
            section.set_modified(count)
            rebuilt.append((section, count))
            rebuilt_ids.append(ids)
        self._sections = rebuilt
        self._section_ids = rebuilt_ids
        self._apply_visibility()
        self._update_apply_enabled()

    def set_hint(self, text: str) -> None:
        """An advisory line under the header."""
        self.layout().insertWidget(1, hint_label(text, kind="warning"))

    def selected_ids(self) -> list[str]:
        return [row.id for row in self.selected()]

    def name(self) -> str:
        return self._name_edit.text().strip() if self._name_edit is not None else ""

    def set_name(self, value: str) -> None:
        if self._name_edit is not None:
            self._name_edit.setText(value)

    def bounds_flags(self) -> tuple[bool, bool]:
        return (
            self._bounds_luma is not None and self._bounds_luma.isChecked(),
            self._bounds_color is not None and self._bounds_color.isChecked(),
        )

    def paste_bounds(self) -> bool:
        return self._bounds_local is not None and self._bounds_local.isChecked()

    def scope(self) -> str:
        return self._scope

    def apply_mode(self) -> str:
        mode = getattr(self, "mode_choice", None)
        return mode.currentData() if mode is not None else "overlay"


class SyncBoundsDialog(QDialog):
    """The active frame's metering bounds and nothing else. The Apply picker reaches the
    same two axes, but only once every edited row has been turned off by hand."""

    def __init__(self, parent, floors, ceils, source_name: str, sel_count: int, roll_count: int, *, repo=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Sync Bounds"))
        self.apply_btn = QPushButton(tr("Apply"))

        root = QVBoxLayout(self)
        root.setContentsMargins(THEME.space_2xl, THEME.space_2xl, THEME.space_2xl, THEME.space_2xl)
        root.setSpacing(THEME.space_xl)

        header = QLabel(tr('From "{source_name}"', source_name=source_name) if source_name else tr("From this frame"))
        header.setStyleSheet(f"color: {THEME.text_primary}; font-weight: bold;")
        root.addWidget(header)
        value = QLabel(tr("{value} → {value1}", value=_triplet(floors), value1=_triplet(ceils)))
        value.setStyleSheet(f"color: {THEME.text_hint};")
        root.addWidget(value)

        row, self._scope_choice = build_scope_row(sel_count, roll_count)
        root.addLayout(row)

        self.luma_box = tool_toggle("", tr("Tonal Span"), tr("Take the black and white point span from this frame"), align_left=True)
        self.color_box = tool_toggle("", tr("Color Balance"), tr("Take the per-channel color balance from this frame"), align_left=True)
        for box in (self.luma_box, self.color_box):
            box.setChecked(True)
            box.toggled.connect(self._update_apply_enabled)
            root.addWidget(box)

        footer = QHBoxLayout()
        footer.addStretch()
        cancel_btn = QPushButton(tr("Cancel"))
        cancel_btn.clicked.connect(self.reject)
        self.apply_btn.clicked.connect(self.accept)
        footer.addWidget(cancel_btn)
        footer.addWidget(self.apply_btn)
        pin_dialog_default(self.apply_btn, cancel_btn)
        root.addLayout(footer)
        remember_dialog_geometry(self, repo, "sync_bounds")

    def _update_apply_enabled(self) -> None:
        self.apply_btn.setEnabled(self.luma_box.isChecked() or self.color_box.isChecked())

    def bounds_flags(self) -> tuple[bool, bool]:
        return self.luma_box.isChecked(), self.color_box.isChecked()

    def scope(self) -> str:
        return self._scope_choice.currentData()


def _apply_targets(session) -> tuple[int, int, int] | None:
    """(source index, selected targets, roll targets) for a frame-to-frames apply, or
    None when there is nothing to apply to.

    "Whole roll" means the visible (filtered) frames, not every loaded file: a filename
    filter is a non-destructive view, so hidden files are not counted.
    """
    state = session.state
    src = state.selected_file_idx
    if src == -1:
        return None
    visible = session.asset_model.visible_actual_indices()
    sel_targets = len([i for i in set(state.selected_indices) if i != src and i in visible])
    roll_targets = len([i for i in visible if i != src])
    if not sel_targets and not roll_targets:
        session.settings_synced.emit(tr("Only one frame here, so there is nothing to apply to."))
        return None
    return src, sel_targets, roll_targets


def _source_name(session, src: int) -> str:
    files = session.state.uploaded_files
    return os.path.basename(files[src]["path"]) if src < len(files) else ""


def open_sync_bounds_dialog(parent, session) -> None:
    """Push the active frame's metering bounds onto other frames, leaving every other
    setting where it is."""
    from negpy.desktop.session import _source_effective_bounds

    bounds = _source_effective_bounds(session.state.config.process)
    if bounds is None:
        session.settings_synced.emit(tr("Render this frame before syncing its bounds"))
        return
    targets = _apply_targets(session)
    if targets is None:
        return
    src, sel_targets, roll_targets = targets
    dlg = SyncBoundsDialog(parent, bounds[0], bounds[1], _source_name(session, src), sel_targets, roll_targets, repo=session.repo)
    if dlg.exec() == QDialog.DialogCode.Accepted:
        session.sync_selected_settings([], dlg.bounds_flags(), dlg.scope())


# A photo's own way up, as Auto Orient found it: no setting to hand to other photos.
_ROTATION_ROW_IDS = frozenset({"geometry.rotation"})
# One frame's placement on its film: the full picker starts these off, so a copy to the roll
# never crops or turns every frame alike by default.
_PLACEMENT_ROW_IDS = frozenset({"geometry.crop_rect"} | {r.id for title, rows in CATALOG if title == "Straighten" for r in rows})


def open_apply_dialog(parent, session, rows=None, title: str = "") -> tuple[list, str] | None:
    """Apply the active frame's settings to the selection or the whole roll.

    *rows* limits the picker to one section's own settings, for the Roll button on that
    section's header; None lists every section, which is the Film Strip's own button. The
    metered-bounds rows come only with the full list: they belong to Normalization, a
    Roll-tab card with a scope pair of its own.

    Returns what was applied, as (rows, scope), or None if nothing was.
    """
    from negpy.desktop.session import _source_effective_bounds

    targets = _apply_targets(session)
    if targets is None:
        return None
    src, sel_targets, roll_targets = targets

    source_cfg = session.state.config
    source_name = _source_name(session, src)
    bounds_mode = "axes" if rows is None and _source_effective_bounds(source_cfg.process) is not None else ""
    dlg = GranularSettingsDialog(
        parent,
        source_cfg,
        source_name,
        show_scope=True,
        bounds_mode=bounds_mode,
        sel_count=sel_targets,
        roll_count=roll_targets,
        repo=session.repo,
    )
    if rows is not None:
        dlg.limit_to_rows([r.id for r in rows])
        # One card lists every row: a value set back to its default must reach the roll too.
        dlg.show_unchanged_settings()
        if session.rotation_is_found(session.state.selected_file_idx, source_cfg):
            dlg.uncheck_rows(_ROTATION_ROW_IDS)
    else:
        dlg.uncheck_rows(_PLACEMENT_ROW_IDS)
    if title:
        dlg.setWindowTitle(title)
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None
    applied = dlg.selected()
    session.sync_selected_settings(applied, dlg.bounds_flags(), dlg.scope())
    return applied, dlg.scope()


class SequentialFrameDialog(QDialog):
    """A running capture-frame number across the selection or the whole roll. The first
    frame gets the start number and each later frame adds the step (subtracted when
    descending). The active frame is always a target, so the scope row carries no
    Current Frame choice — it is never outside the run."""

    def __init__(
        self, parent, sel_count: int, roll_count: int, start: int, sel_rejected: int = 0, roll_rejected: int = 0, *, repo=None
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("Sequential Frame Numbers"))
        self._sel_count = sel_count
        self._roll_count = roll_count
        self._sel_rejected = sel_rejected
        self._roll_rejected = roll_rejected
        self._default_start = start
        self.apply_btn = QPushButton(tr("Apply"))

        root = QVBoxLayout(self)
        root.setContentsMargins(THEME.space_2xl, THEME.space_2xl, THEME.space_2xl, THEME.space_2xl)
        root.setSpacing(THEME.space_xl)

        row, self._scope_choice = build_scope_row(sel_count, roll_count)
        root.addLayout(row)

        fields = QHBoxLayout()
        fields.setSpacing(THEME.space_xl)
        start_col = QVBoxLayout()
        start_col.setSpacing(THEME.space_md)
        start_col.addWidget(field_label(tr("Start")))
        self.start_edit = QLineEdit(str(start))
        self.start_edit.setToolTip(wrap_tooltip(tr("The frame number the first frame of the run is set to.")))
        start_col.addWidget(self.start_edit)
        fields.addLayout(start_col, 1)
        step_col = QVBoxLayout()
        step_col.setSpacing(THEME.space_md)
        step_col.addWidget(field_label(tr("Step")))
        self.step_edit = QLineEdit("1")
        self.step_edit.setToolTip(wrap_tooltip(tr("The gap between successive frame numbers.")))
        step_col.addWidget(self.step_edit)
        fields.addLayout(step_col, 1)
        root.addLayout(fields)

        dir_row = QHBoxLayout()
        self.direction_choice = SegmentedChoice(
            (("", tr("Ascending")), ("", tr("Descending"))), tr("Count up or down from the start number"), data=("asc", "desc")
        )
        dir_row.addWidget(self.direction_choice)
        dir_row.addStretch()
        root.addLayout(dir_row)

        self.skip_reject_box = labeled_toggle(
            "mdi6.close-circle-outline",
            tr("Skip Rejected Frames"),
            False,
            tr("Leave frames in the rejected state out of the run; the numbers fill the frames that remain."),
        )
        self.skip_reject_box.toggled.connect(self._refresh_preview)
        root.addWidget(self.skip_reject_box)

        self.preview = hint_label()
        self.preview.setWordWrap(True)
        root.addWidget(self.preview)

        footer = QHBoxLayout()
        footer.addStretch()
        cancel_btn = QPushButton(tr("Cancel"))
        cancel_btn.clicked.connect(self.reject)
        self.apply_btn.clicked.connect(self.accept)
        footer.addWidget(cancel_btn)
        footer.addWidget(self.apply_btn)
        pin_dialog_default(self.apply_btn, cancel_btn)
        root.addLayout(footer)

        for edit in (self.start_edit, self.step_edit):
            edit.textChanged.connect(self._refresh_preview)
        for choice in (self.direction_choice, self._scope_choice):
            choice.currentChanged.connect(self._refresh_preview)
        self._refresh_preview()
        remember_dialog_geometry(self, repo, "sequential_frame")

    def _count(self) -> int:
        if self._scope_choice.currentData() == "roll":
            base, rejected = self._roll_count, self._roll_rejected
        else:
            base, rejected = self._sel_count, self._sel_rejected
        if self.skip_reject_box.isChecked():
            return max(0, base - rejected)
        return base

    def _start(self) -> int:
        try:
            return int(self.start_edit.text().strip())
        except ValueError:
            return self._default_start

    def _step(self) -> int:
        try:
            step = int(self.step_edit.text().strip())
        except ValueError:
            step = 1
        return max(1, abs(step))

    def _direction(self) -> str:
        return self.direction_choice.currentData()

    def _refresh_preview(self, *_args) -> None:
        n = self._count()
        if n == 0:
            self.preview.setText("")
            return
        start = self._start()
        step = self._step()
        values = [start - i * step if self._direction() == "desc" else start + i * step for i in range(n)]
        shown = ", ".join(str(v) for v in values[:3])
        tail = " …" if n > 3 else ""
        self.preview.setText(f"{shown}{tail}    ({count_of(n, 'frame')})")

    def result(self) -> tuple[int, int, str, str, bool]:
        return (self._start(), self._step(), self._direction(), self._scope_choice.currentData(), self.skip_reject_box.isChecked())


def open_sequential_frame_dialog(parent, session) -> tuple[int, int, str, str, bool] | None:
    """Collect the start number, step and direction for a running capture-frame number,
    and which frames it runs over (the selection, or the whole roll). Returns
    (start, step, direction, scope, skip_rejected) or None if the user cancelled or there is no frame."""
    state = session.state
    if state.selected_file_idx == -1:
        return None
    start = state.config.metadata.capture_frame
    if start is None:
        start = 1
    visible = session.asset_model.visible_actual_indices_ordered()
    files = state.uploaded_files
    sel = set(state.selected_indices)
    sel.add(state.selected_file_idx)
    sel_indices = [i for i in sel if 0 <= i < len(files)]
    sel_count = len(sel_indices)
    roll_count = len(visible)
    sel_rejected = sum(1 for i in sel_indices if files[i].get("excluded"))
    roll_rejected = sum(1 for i in visible if files[i].get("excluded"))
    if not sel_count and not roll_count:
        return None
    dlg = SequentialFrameDialog(parent, sel_count, roll_count, start, sel_rejected, roll_rejected, repo=session.repo)
    if dlg.exec() != QDialog.DialogCode.Accepted:
        return None
    return dlg.result()


def open_paste_dialog(parent, controller) -> None:
    """Open the picker on the clipboard and paste the chosen settings onto the active frame,
    or every selected frame. After a card copy the picker lists that card's rows alone."""
    session = controller.session
    state = session.state
    if not state.current_file_hash:
        return
    if state.clipboard is None:
        controller.set_status(tr("Nothing to paste"), 2000)
        return
    card_rows = state.clipboard_rows
    bounds_mode = "local" if card_rows is None and state.clipboard.process.is_local_initialized else ""
    dlg = GranularSettingsDialog(parent, state.clipboard, tr("clipboard"), bounds_mode=bounds_mode, repo=session.repo)
    if card_rows is not None:
        dlg.limit_to_rows([r.id for r in card_rows])
        if state.clipboard_whole_card:
            dlg.set_checked_rows([r.id for r in card_rows])
    if state.clipboard_rotation_found:
        dlg.uncheck_rows(_ROTATION_ROW_IDS)
    if dlg.exec() == QDialog.DialogCode.Accepted:
        session.apply_pasted_fields(dlg.selected(), include_bounds=dlg.paste_bounds())


def open_sticky_dialog(parent, controller) -> None:
    """Pick which settings carry onto a freshly-opened file. Values shown are the last
    saved edit's, so the list reads as what would actually carry."""
    from negpy.domain.models import WorkspaceConfig
    from negpy.desktop.sticky import ALWAYS_STICKY_ROW_IDS, load_sticky_config, load_sticky_rows, save_sticky_rows

    repo = controller.session.repo
    source = load_sticky_config(repo) or WorkspaceConfig()
    chosen = frozenset(r.id for r in load_sticky_rows(repo))
    dlg = GranularSettingsDialog(parent, source, "", preselect_ids=chosen, exclude_rows=ALWAYS_STICKY_ROW_IDS, repo=repo)
    if dlg.exec() == QDialog.DialogCode.Accepted:
        save_sticky_rows(repo, dlg.selected_ids())
