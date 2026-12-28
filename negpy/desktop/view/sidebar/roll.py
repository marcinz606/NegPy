from negpy.kernel.system.i18n import tr
from typing import Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMenu, QVBoxLayout, QWidget

from negpy.desktop.controller import ROLL_ANALYSIS_NEEDS_A_ROLL
from negpy.desktop.view.confirm import confirm_action, prompt_delete_scene
from negpy.desktop.view.sidebar.base import BaseSidebar
from negpy.desktop.view.styles.templates import (
    field_label,
    field_row,
    header_actions,
    hint_label,
    labeled_action,
    section_subheader,
    set_hint_kind,
    wrap_tooltip,
)
from negpy.desktop.view.styles.theme import THEME, scene_color
from negpy.kernel.system.text import count_of
from negpy.desktop.view.widgets.elided_label import ElidedLabel
from negpy.desktop.view.widgets.fold import group_fold
from negpy.desktop.view.widgets.searchable_gear_combo import SearchableGearCombo
from negpy.services.assets import rolls

# Prefixes a roll's label once it has a saved baseline -- the field itself is the
# "analyzed" indicator, so the search text ignores it (built from the plain name).
_TICK = "✓ "

# Roll Analysis is the action, Roll Baseline the field it fills; the Library's own
# menu item runs the same action, so it reads these rather than restating them.
BATCH_ANALYSIS_TOOLTIP = tr("Roll Analysis: measure every loaded frame and save the average as the roll's baseline.")
BATCH_ANALYSIS_DISABLED_TOOLTIP = tr("Open this roll first, because Roll Analysis measures the loaded files.")
FROM_FRAME_TOOLTIP = tr("Use This Frame: make this frame's measurement the roll's baseline.")
FROM_FRAME_DISABLED_TOOLTIP = tr("Open this roll first, because the baseline goes onto the loaded files.")
STALE_ROLL_HINT = tr("Baseline from an older analysis: click Analyze Roll")
STALE_SCENE_TOOLTIP = tr("Baseline from an older analysis: choose Analyze Scene in the menu")
DETECT_SCENES_TOOLTIP = tr("Detect Scenes: find the groups of frames under another light than the roll and show them on the Light Table.")


class RollAnalysisSidebar(BaseSidebar):
    """The roll baseline this frame's Use Luma/Color Average axes read. Analyze Roll and Use This
    Frame act on the open files, so only the loaded roll enables them."""

    def _init_ui(self) -> None:
        # With no roll open the body grays out under one hint; the hint stays readable outside it.
        outer = self.layout
        self.no_roll_hint = hint_label(ROLL_ANALYSIS_NEEDS_A_ROLL)
        self.no_roll_hint.setContentsMargins(0, 0, 0, THEME.space_md)
        outer.addWidget(self.no_roll_hint)
        self.body = QWidget()
        # Nested in a card body, so it takes the body's transparent rule, not the global QWidget fill.
        self.body.setObjectName("collapsible_content_body")
        self.layout = QVBoxLayout(self.body)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.setSpacing(outer.spacing())
        outer.addWidget(self.body)

        self.roll_combo = SearchableGearCombo(placeholder=tr("Search rolls…"))
        self.roll_combo.setToolTip(wrap_tooltip(tr("Picking a roll loads its saved baseline onto the loaded files.")))
        self.reanalyze_btn = self._labeled_action("fa5s.tachometer-alt", tr("Analyze Roll"), BATCH_ANALYSIS_TOOLTIP)
        self.from_frame_btn = self._labeled_action("fa5s.crosshairs", tr("Use This Frame"), FROM_FRAME_TOOLTIP)
        self.layout.addLayout(header_actions(section_subheader(tr("ROLL BASELINE")), self.reanalyze_btn))
        self.roll_status_hint = hint_label("", "muted")
        self.layout.addWidget(self.roll_status_hint)
        other_row, self.other_roll_fold = group_fold(
            "baseline_other_roll", tr("Other Baseline"), self.from_frame_btn, field_row(tr("Another roll"), self.roll_combo)
        )
        self.layout.addLayout(other_row)
        self.layout.addWidget(self.other_roll_fold)

        self.scenes_header = section_subheader(tr("SCENES"))
        self.detect_scenes_btn = self._labeled_action("mdi6.lightbulb-group-outline", tr("Detect"), DETECT_SCENES_TOOLTIP)
        self.layout.addLayout(header_actions(self.scenes_header, self.detect_scenes_btn))
        self.scene_rows = QWidget()
        self._scene_rows_layout = QVBoxLayout(self.scene_rows)
        self._scene_rows_layout.setContentsMargins(0, 0, 0, 0)
        self.layout.addWidget(self.scene_rows)
        self.scenes_hint = hint_label(tr("Select frames in the Film Strip, then right-click › Scene › Group as Scene…"), "muted")
        self.layout.addWidget(self.scenes_hint)

        self.found_rows = QWidget()
        self._found_rows_layout = QVBoxLayout(self.found_rows)
        self._found_rows_layout.setContentsMargins(0, 0, 0, 0)
        self.layout.addWidget(self.found_rows)
        self.found_hint = hint_label(
            tr("Check each group on the Light Table. To change one, drag frames onto another group or right-click › Scene."),
            "muted",
        )
        self.layout.addWidget(self.found_hint)
        self.discard_all_btn = self._labeled_action(
            "fa5s.times", tr("Discard All"), tr("Forget every group: their frames stay with the roll baseline.")
        )
        self.accept_all_btn = labeled_action(
            "fa5s.check", tr("Accept All"), tr("Make every group a scene and give each one its own baseline."), primary=True
        )
        self.found_actions = QWidget()
        actions_layout = QHBoxLayout(self.found_actions)
        actions_layout.setContentsMargins(0, 0, 0, 0)
        actions_layout.addWidget(self.discard_all_btn)
        actions_layout.addWidget(self.accept_all_btn)
        self.layout.addWidget(self.found_actions)
        self._found_edits: list[QLineEdit] = []

        self._roll_sync_key = None
        self._scene_sync_key = None
        self._found_sync_key: Optional[str] = None
        self._refresh_rolls(force=True)
        self.layout.addStretch()
        self.layout = outer

    def _connect_signals(self) -> None:
        self.roll_combo.selection_changed.connect(self._on_roll_picked)
        self.reanalyze_btn.clicked.connect(self.controller.request_batch_normalization)
        self.from_frame_btn.clicked.connect(self._on_from_frame_clicked)
        self.detect_scenes_btn.clicked.connect(self.controller.request_detect_scenes)
        self.discard_all_btn.clicked.connect(lambda: self.controller.discard_found_scenes(list(range(len(self._found_edits)))))
        self.accept_all_btn.clicked.connect(lambda: self._accept_found(list(range(len(self._found_edits)))))
        self.controller.session.files_changed.connect(self._refresh_scenes)
        self.sync_ui()

    def _on_roll_picked(self, roll_id: str) -> None:
        """Picking a roll is the whole action: it loads that roll's saved baseline
        onto the currently loaded files. A no-op if it has never been analyzed."""
        if roll_id:
            self.controller.apply_normalization_roll(roll_id)
        active_id = self.controller.state.active_roll_id
        self._update_roll_status_hint(active_id, roll_id)
        self._update_reanalyze_btn(active_id, roll_id)

    def _on_from_frame_clicked(self) -> None:
        active_id = self.controller.state.active_roll_id
        if active_id and confirm_action(
            self,
            tr("Use This Frame"),
            tr("Make this frame's own measurement the roll average? Every frame on the average takes it."),
            tr("Use Frame"),
            tr("Cast turns off, because one frame has no shared gray balance."),
            destructive=False,
        ):
            self.controller.set_roll_baseline_from_frame(active_id)

    def _name_for_id(self, roll_id: str) -> str:
        entry = rolls.roll_for_id(self.controller.session.repo, roll_id)
        return entry["name"] if entry else roll_id

    def _refresh_rolls(self, *, force: bool = False) -> None:
        """
        Rebuilds the picker from every library roll, skipping a rebuild mid-search
        (SearchableGearCombo.is_editing) and one the roll set and selection don't need.
        The loaded roll is pinned first in the dropdown, ahead of the alphabetical
        rest, since it is the default choice.
        """
        if not force and self.roll_combo.is_editing():
            return
        repo = self.controller.session.repo
        active_id = self.controller.state.active_roll_id
        listed = rolls.all_rolls_sorted(repo)
        analyzed = {rid for rid, entry in listed if entry.get("normalization")}
        stale = {rid for rid, entry in listed if rolls.baseline_stale(entry.get("normalization"))}
        conf = self.state.config.process
        selected = active_id or ""
        kind, _, ref = conf.baseline_source.partition(":")
        if kind == "roll":
            if any(rid == ref for rid, _entry in listed):
                selected = ref
        elif not conf.baseline_source and conf.roll_name:
            # A baseline saved before sources were recorded names only its roll.
            matching = next((rid for rid, entry in listed if entry.get("name") == conf.roll_name), None)
            if matching:
                selected = matching
        measured = next((e.get("normalization") or {} for rid, e in listed if rid == selected), {})
        counts = (len(measured.get("frames") or ()), len(measured.get("outliers") or ()))
        key = (tuple(rid for rid, _entry in listed), tuple(sorted(analyzed)), tuple(sorted(stale)), selected, active_id, counts)
        if not force and key == self._roll_sync_key:
            return
        self._roll_sync_key = key
        ordered = [pair for pair in listed if pair[0] == active_id] + [pair for pair in listed if pair[0] != active_id]
        entries = [(f"{_TICK}{entry.get('name', '')}" if rid in analyzed else entry.get("name", ""), rid) for rid, entry in ordered]
        self.roll_combo.set_labeled_items(entries, selected, search_fn=lambda _label, item_id: self._name_for_id(item_id))
        self._update_roll_status_hint(active_id, selected)
        self._update_reanalyze_btn(active_id, selected)

    def _refresh_scenes(self) -> None:
        """One row per scene of the loaded roll: its mark, name, loaded frame count and
        whether it has a baseline. Hidden entirely outside a roll."""
        active_id = self.controller.state.active_roll_id
        scenes = rolls.roll_scenes(self.controller.session.repo, active_id)
        loaded = [f.get("scene") for f in self.controller.state.uploaded_files]
        key = (active_id, repr(scenes), repr(loaded))
        if key == self._scene_sync_key:
            self._refresh_found(len(scenes))
            return
        self._scene_sync_key = key
        while self._scene_rows_layout.count():
            item = self._scene_rows_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for ordinal, (scene_id, entry) in enumerate(scenes, 1):
            count = sum(1 for s in loaded if s and s[1] == scene_id)
            stale = rolls.baseline_stale(entry.get("normalization"))
            tick = f' · <span style="color:{THEME.warn_amber}">✓</span>' if stale else " · ✓" if entry.get("normalization") else ""
            self._scene_rows_layout.addWidget(self._scene_row(scene_id, ordinal, entry["name"], count, tick, stale))
        in_roll = active_id is not None
        self.scenes_header.setVisible(in_roll)
        self.detect_scenes_btn.setVisible(in_roll)
        self.scene_rows.setVisible(bool(scenes))
        self._refresh_found(len(scenes))

    def _scene_row(self, scene_id: str, ordinal: int, name: str, count: int, tick: str, stale: bool) -> QWidget:
        """The scene as one button that selects its frames, and a menu for the rest."""
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        tip = tr("Select the frames of “{value}” in the Film Strip", value=name)
        select = labeled_action("", "", STALE_SCENE_TOOLTIP if stale else tip)
        select.setAccessibleName(f"{name}, {count_of(count, 'frame')}")
        select.setEnabled(count > 0)
        select.clicked.connect(lambda: self.controller.select_scene_frames(scene_id))
        # Labels over the button, so a long name elides and the tick can take a color.
        face = QHBoxLayout(select)
        face.setContentsMargins(THEME.space_lg, 0, THEME.space_lg, 0)
        face.setSpacing(THEME.space_md)
        dot = f'<span style="color:{scene_color(ordinal)}">●</span> {ordinal}'
        name_label = ElidedLabel(name)
        name_label.setTextFormat(Qt.TextFormat.PlainText)
        for part, stretch in (
            (field_label(dot), 0),
            (name_label, 1),
            (hint_label(f"{count_of(count, 'frame')}{tick}", "muted"), 0),
        ):
            if isinstance(part, QLabel):
                part.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            face.addWidget(part, stretch)
        more = self._icon_action("fa5s.ellipsis-v", tr("More actions for “{value}”", value=name))
        more.clicked.connect(lambda: self._scene_menu(scene_id, name, count).popup(more.mapToGlobal(more.rect().bottomLeft())))
        row_layout.addWidget(select, 1)
        row_layout.addWidget(more)
        return row

    def _scene_menu(self, scene_id: str, name: str, count: int) -> QMenu:
        menu = QMenu(self)
        menu.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        analyze = menu.addAction(tr("Analyze Scene…"))
        analyze.setEnabled(count > 0)
        analyze.triggered.connect(lambda: self.controller.request_scene_analysis(scene_id))
        menu.addAction(tr("Rename Scene…")).triggered.connect(lambda: self._on_rename_scene(scene_id, name))
        menu.addAction(tr("Delete Scene…")).triggered.connect(lambda: prompt_delete_scene(self, self.controller, scene_id))
        return menu

    def _on_rename_scene(self, scene_id: str, current: str) -> None:
        name, ok = QInputDialog.getText(self, tr("Rename Scene"), tr("Name:"), text=current)
        if ok and name.strip():
            self.controller.request_rename_scene(scene_id, name.strip())

    def _refresh_found(self, scene_count: int) -> None:
        """One row per group Detect Scenes found: its mark, the name it takes as a scene, its frame
        count, Accept and Discard. A name commits on Enter; Accept reads the field as it stands."""
        found = self.controller.state.found_scenes
        self.scenes_hint.setVisible(self.controller.state.active_roll_id is not None and not scene_count and not found)
        key = repr(found)
        if key == self._found_sync_key:
            return
        self._found_sync_key = key
        while self._found_rows_layout.count():
            item = self._found_rows_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._found_edits = []
        for k, scene in enumerate(found):
            ordinal = scene_count + 1 + k
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.addWidget(
                field_label(tr('<span style="color:{value}">◌</span> {ordinal}', value=scene_color(ordinal), ordinal=ordinal))
            )
            edit = QLineEdit(scene["name"])
            edit.setToolTip(wrap_tooltip(tr("The name this group takes as a scene.")))
            edit.returnPressed.connect(lambda k=k, e=edit: self.controller.rename_found_scene(k, e.text().strip()))
            row_layout.addWidget(edit, 1)
            row_layout.addWidget(hint_label(count_of(len(scene["hashes"]), "frame"), "muted"))
            accept = self._icon_action("fa5s.check", tr("Accept: make this group a scene and give its frames their own baseline."))
            accept.clicked.connect(lambda _=False, k=k: self._accept_found([k]))
            discard = self._icon_action("fa5s.times", tr("Discard: forget this group, and its frames stay with the roll baseline."))
            discard.clicked.connect(lambda _=False, k=k: self.controller.discard_found_scenes([k]))
            row_layout.addWidget(accept)
            row_layout.addWidget(discard)
            self._found_rows_layout.addWidget(row)
            self._found_edits.append(edit)
        for widget in (self.found_rows, self.found_hint, self.found_actions):
            widget.setVisible(bool(found))

    def _accept_found(self, indices: list[int]) -> None:
        found = self.controller.state.found_scenes
        names = {k: self._found_edits[k].text().strip() or found[k]["name"] for k in indices if k < len(found)}
        self.controller.accept_found_scenes(names)

    def _update_roll_status_hint(self, active_id: Optional[str], selected_id: str) -> None:
        """What the baseline was measured from. Warns on one picked from another roll or from an older analysis."""
        self.roll_status_hint.setToolTip("")
        entry = rolls.roll_for_id(self.controller.session.repo, selected_id) if selected_id else None
        if active_id and selected_id and selected_id != active_id:
            set_hint_kind(self.roll_status_hint, "warning")
            self.roll_status_hint.setText(
                tr("Using “{value}”, a baseline saved for a different roll", value=self._name_for_id(selected_id))
            )
        elif entry and rolls.baseline_stale(entry.get("normalization")):
            set_hint_kind(self.roll_status_hint, "warning")
            self.roll_status_hint.setText(STALE_ROLL_HINT)
        else:
            set_hint_kind(self.roll_status_hint, "muted")
            self.roll_status_hint.setText(self._measured_from(entry.get("normalization")) if entry and active_id else "")
        self.roll_status_hint.setVisible(bool(self.roll_status_hint.text()))

    def _measured_from(self, saved: Optional[dict]) -> str:
        if not saved:
            return tr("Not measured yet.")
        frames, outliers = saved.get("frames"), saved.get("outliers") or ()
        if frames is None:
            return ""
        measured = count_of(len(frames), "frame")
        if not outliers:
            return tr("{frames} measured.", frames=measured)
        self.roll_status_hint.setToolTip(
            wrap_tooltip(tr("A frame whose color is far from the roll is left out and keeps its own exposure and color."))
        )
        return tr("{frames} measured, {count} left out.", frames=measured, count=len(outliers))

    def _update_reanalyze_btn(self, active_id: Optional[str], selected_id: str) -> None:
        """Both ways of filling a baseline write onto the loaded roll, same as the
        Library's own "Roll Analysis" -- grayed out otherwise, with the same
        explanation."""
        is_active = bool(selected_id) and selected_id == active_id
        for btn, on, off in (
            (self.reanalyze_btn, BATCH_ANALYSIS_TOOLTIP, BATCH_ANALYSIS_DISABLED_TOOLTIP),
            (self.from_frame_btn, FROM_FRAME_TOOLTIP, FROM_FRAME_DISABLED_TOOLTIP),
        ):
            btn.setEnabled(is_active)
            btn.setToolTip(wrap_tooltip(on if is_active else off if active_id else ROLL_ANALYSIS_NEEDS_A_ROLL))

    def sync_ui(self) -> None:
        self.block_signals(True)
        try:
            self._refresh_rolls()
            self._refresh_scenes()
        finally:
            self.block_signals(False)
        has_roll = bool(self.controller.state.active_roll_id)
        self.no_roll_hint.setVisible(not has_roll)
        self.body.setEnabled(has_roll)

    def block_signals(self, blocked: bool) -> None:
        """
        Helper to block/unblock all buttons.
        """
        self.roll_combo.blockSignals(blocked)
