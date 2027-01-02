from negpy.kernel.system.i18n import tr
from collections.abc import Callable
from functools import partial
from typing import Optional

from PyQt6.QtCore import QEvent, QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QKeyEvent, QKeySequence, QShortcut
from PyQt6.QtWidgets import QAbstractSpinBox, QApplication, QDockWidget, QLineEdit, QWidget

from negpy.desktop.session import RETOUCH_TOOLS, ToolMode
from negpy.desktop.view.styles.templates import is_text_input_focused
from negpy.services.assets import rolls
from negpy.services.assets.rehome import gone_member_paths
from negpy.desktop.view.confirm import (
    confirm_remove_from_roll,
    confirm_remove_missing,
    confirm_reset_frames,
    confirm_reset_roll,
    confirm_restore_removed,
    confirm_unload_all,
)
from negpy.desktop.view.widgets.granular_settings_dialog import open_paste_dialog, open_sticky_dialog, open_sync_bounds_dialog
from negpy.desktop.view.widgets.rgb_triplet_dialog import open_triplet_dialog
from negpy.desktop.view.widgets.saved_line_edit import SavedLineEdit
from negpy.desktop.view.shortcut_registry import (
    REGISTRY,
    load_bindings,
    load_slider_steps,
    save_bindings,
    save_slider_steps,
    set_current_bindings,
    slider_step_for,
)
from negpy.desktop.view.slider_shortcut_groups import SLIDER_GROUP_BY_ACTION, SLIDER_GROUPS, SliderShortcutGroup, sign_for_action
from negpy.desktop.view.frame_merge_action import SCOPE_FRAME, SCOPE_ROLL, SCOPE_SELECTION, merge_to_tiff
from negpy.desktop.view.sidecar_action import load_edit_from_sidecar
from negpy.desktop.view.file_actions import move_selected_to_trash, show_current_in_folder
from negpy.desktop.view.slider_targets import slider_widget_map
from negpy.desktop.view.widgets.collapsible import hidden_by_gating
from negpy.features.altprocess.models import AltProcess


def _toggle_if_live(button) -> None:
    """Toggle a panel button only while it can be used: a grayed-out or gated one keeps its setting."""
    if button.isEnabled() and not hidden_by_gating(button):
        button.toggle()


def _switch_state(switch, *holders: QWidget) -> Optional[bool]:
    """Whether a panel's switch is on, or None while the photo or the device has no use for it:
    the panel hides it then, or grays it out. ``holders`` are what it hides or grays out in the
    switch's place."""
    if holders:
        shown = all(holder.isEnabled() and not holder.isHidden() for holder in holders)
    else:
        # A menu action that is hidden is disabled as well.
        shown = isinstance(switch, QAction) or not hidden_by_gating(switch)
    return switch.isChecked() if shown and switch.isEnabled() else None


def _fire_tab_header(right, action: str) -> None:
    """The tab in front answers for its own cards; a tab that owns no settings has no
    header and nothing happens."""
    header = right.active_tab_header()
    if header is None:
        return
    if action == "cards":
        header.cards_btn.click()
        return
    signal = {"reset": header.reset_requested, "revert": header.roll_revert_requested}.get(action, header.apply_requested)
    signal.emit()


def _reset_roll(window, controller) -> None:
    count = len(controller.session.asset_model.visible_actual_indices_ordered())
    if count and confirm_reset_frames(window, count, roll=True) and controller.session.reset_roll_settings(scope="roll"):
        controller.request_render()


def reset_open_roll(window, controller) -> None:
    """Reset the open roll and every frame loaded from it, after a confirmation."""
    roll_id = controller.state.active_roll_id
    count = len(controller.state.uploaded_files)
    if not roll_id or not count:
        return
    name = (rolls.roll_for_id(controller.session.repo, roll_id) or {}).get("name") or tr("this roll")
    if confirm_reset_roll(window, name, count):
        controller.reset_open_roll()


def _unload_all(window, controller) -> None:
    """Empty the Film Strip and close the open roll, which stays in the Library."""
    session = controller.session
    if not session.state.uploaded_files:
        return
    roll_id = session.state.active_roll_id
    name = None
    if roll_id:
        name = (rolls.roll_for_id(session.repo, roll_id) or {}).get("name") or tr("this roll")
    if confirm_unload_all(window, name):
        session.clear_files()


def remove_from_roll(window, controller) -> None:
    """Take the selected frames out of the open roll, after a confirmation."""
    state = controller.state
    if not state.active_roll_id or not state.uploaded_files:
        return
    indices = list(state.selected_indices) or [state.selected_file_idx]
    count = len(controller.roll_removal(indices))
    name = (rolls.roll_for_id(controller.session.repo, state.active_roll_id) or {}).get("name") or tr("this roll")
    if count and confirm_remove_from_roll(window, count, name):
        controller.request_remove_from_roll(indices)


def remove_missing_frames(window, controller, roll_id: Optional[str] = None) -> bool:
    """Take the frames whose files are gone out of a virtual roll (the open one by default), after a confirmation."""
    roll_id = roll_id or controller.state.active_roll_id
    entry = rolls.roll_for_id(controller.session.repo, roll_id) if roll_id else None
    count = len(gone_member_paths(entry))
    if not count:
        return False
    if not confirm_remove_missing(window, count, (entry or {}).get("name") or tr("this roll")):
        return False
    controller.remove_missing_frames(roll_id)
    return True


def restore_removed_frames(window, controller, roll_id: Optional[str] = None) -> bool:
    """Bring back the frames removed from a folder roll (the open one by default), after a confirmation."""
    roll_id = roll_id or controller.state.active_roll_id
    count = controller.removed_frame_count(roll_id) if roll_id else 0
    if not count:
        return False
    name = (rolls.roll_for_id(controller.session.repo, roll_id) or {}).get("name") or tr("this roll")
    if not confirm_restore_removed(window, count, name):
        return False
    controller.restore_removed_frames(roll_id)
    return True


def _reset_selected(window, controller) -> None:
    count = len(controller.session.state.selected_indices)
    if count and confirm_reset_frames(window, count) and controller.session.reset_roll_settings(scope="selection"):
        controller.request_render()


def _step_file(window, controller, step: int) -> None:
    """Previous/next file, or the version on that side while the proof view is open."""
    if controller.state.proof is not None:
        window.canvas.proof_view.move_frame(step, 0)
    else:
        (controller.session.next_file if step > 0 else controller.session.prev_file)()


def _zoom_light_table(window, steps: int) -> None:
    if window.light_table_active():
        window.file_browser.light_table_view.zoom(steps)


def _leave_typing(window) -> bool:
    """Give the keyboard back to the shortcuts, and end the search in a search or filter box. True when
    that is all Esc does: in a number box it still cancels the tool too, because a slider keeps the
    focus after Enter."""
    popup = QApplication.activePopupWidget()
    if popup is not None:
        # Qt runs this shortcut while a box's list of suggestions is open. Esc closes the list first.
        popup.close()
        return True
    focused = QApplication.focusWidget()
    if focused is None or not is_text_input_focused():
        return False
    if isinstance(focused, SavedLineEdit):
        focused.cancel_typing()
    else:
        focused.clearFocus()
    if focused is window.file_browser.search_input:
        window.leave_search()
    elif focused is window.right_panel.library_tree.filter_input:
        window.right_panel.library_tree.close_filter_bar()
    elif isinstance(focused, QLineEdit) and focused.isClearButtonEnabled():
        focused.clear()
    # Enter keeps a crop and opens a Light Table frame only where the focus is.
    (window.file_browser.light_table_view if window.light_table_active() else window.canvas.overlay).setFocus()
    return not isinstance(focused, QAbstractSpinBox)


def _context_cancel(controller, window) -> None:
    """Esc ladder: whatever has taken the canvas over goes first: the proof view, any peek,
    the before/after split — then the grain focuser loupe, then an armed zone, then
    in-progress tool geometry (polyline points, straighten line, zone pins), then the tool
    itself (Crop and Draw Region put back what they changed), or the Zone Overlay when no
    tool is armed."""
    if window.light_table_active():
        window.set_light_table(False)
        return
    if controller.state.proof is not None:
        controller.cancel_proof()
        return
    if controller.state.negative_peek:
        controller.toggle_negative_peek(force=False)
        return
    if controller.state.average_peek:
        controller.toggle_average_peek(force=False)
        return
    if controller.state.embedded_peek:
        controller.toggle_embedded_peek(force=False)
        return
    if controller.state.flatfield_peek:
        controller.toggle_flatfield_peek(force=False)
        return
    if controller.state.flat_peek:
        controller.toggle_flat_peek(force=False)
        return
    if controller.state.export_size_view:
        controller.toggle_export_size_view(force=False)
        return
    if controller.state.compare_mode:
        controller.toggle_compare()
        return
    if getattr(controller.state, "compare_hold", False) is True:
        if isinstance(getattr(controller, "_card_compare_saved", None), tuple):
            controller.end_card_compare()
        else:
            controller.end_compare_hold()
        return
    if controller.state.grain_focuser:
        controller.toggle_grain_focuser(force=False)
        return
    if controller.state.zone_arm_target is not None:
        controller._disarm_zone_target()
        return
    if controller.state.zone_pins:
        controller.clear_zone_pins()
        return
    if window.canvas.overlay.cancel_in_progress():
        return
    if controller.state.active_tool == ToolMode.NONE and controller.state.zones_overlay:
        controller.toggle_zones_overlay(force=False)
        return
    controller.revert_active_tool()


def _toggle_tool_button(window, tab_key: str | None, button) -> None:
    """Reveal the tool's tab first: the tab-switch suspend/restore logic only runs
    on switches, so activating a tool while its tab is hidden would leave it live
    with its controls off-screen. None for a tool above the tabs."""
    was_checked = button.isChecked()
    if tab_key is not None:
        window.right_panel.show_tab_by_key(tab_key)
        if not was_checked and button.isChecked():
            return
    # toggle() bypasses the enabled state: a gated tool must not arm, but an armed one always goes down.
    if button.isChecked() or (button.isEnabled() and not hidden_by_gating(button)):
        button.toggle()
    else:
        # An icon-only tool names itself in its tooltip ("Film Base: ...").
        name = button.text().strip() or getattr(button, "plain_tooltip", "").split(":")[0]
        window.controller.set_status(tr("{value} not available", value=name), 1500, kind="warning")


def _slider_name(slider: object, group: SliderShortcutGroup) -> str:
    label = getattr(slider, "label", None)
    return label.text() if label is not None else group.label.replace(" ↑/↓", "")


def _show_shortcuts(window) -> None:
    from negpy.desktop.view.widgets.shortcuts_overlay import ShortcutsOverlay

    dlg = ShortcutsOverlay(window.shortcut_manager, window, repo=window.controller.session.repo)
    dlg.exec()


def _open_preferences(window, controller) -> None:
    # Deferred: the dialog reaches the toolbar for the canvas palette, which imports this module.
    from negpy.desktop.view.widgets.preferences_dialog import open_preferences

    open_preferences(window, controller)


SPACE_PAN_DELAY_MS = 200


class SpacePanKeyFilter(QObject):
    """Track Space so left-drag can pan while a pointer-driven canvas tool is active."""

    space_held_changed = pyqtSignal(bool)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self._app = QApplication.instance()
        if self._app is None:
            raise RuntimeError("Space pan requires an active QApplication")
        self._space_down = False
        self._space_consumed = False
        self._pending_target: Optional[QWidget] = None
        self._hold_timer = QTimer(self)
        self._hold_timer.setSingleShot(True)
        self._hold_timer.timeout.connect(self._on_space_timeout)
        self._replay_guard = False
        self._app.installEventFilter(self)
        self._app.focusChanged.connect(self._on_focus_changed)

    def _inside_window(self, widget: Optional[QWidget]) -> bool:
        return widget is not None and (widget is self.window or self.window.isAncestorOf(widget))

    def _clear_pending_space(self) -> None:
        self._hold_timer.stop()
        self._pending_target = None

    def _set_space_down(self, held: bool) -> None:
        if held != self._space_down:
            self._space_down = held
            self.space_held_changed.emit(held)

    def _replay_short_press(self, target: QWidget) -> None:
        self._replay_guard = True
        try:
            press = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " ", False, 1)
            release = QKeyEvent(QEvent.Type.KeyRelease, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " ", False, 1)
            QApplication.sendEvent(target, press)
            QApplication.sendEvent(target, release)
        finally:
            self._replay_guard = False

    def _on_space_timeout(self) -> None:
        if self._pending_target is None:
            return
        self._clear_pending_space()
        self._set_space_down(True)
        self._space_consumed = True

    def _on_focus_changed(self, _old, new) -> None:
        if self._pending_target is not None and not self._inside_window(new):
            self._clear_pending_space()
            self._space_consumed = False
        if not self._inside_window(new):
            self._set_space_down(False)

    def eventFilter(self, watched, event) -> bool:
        # A missing guard means the collector is tearing this filter down.
        if getattr(self, "_replay_guard", True):
            return False

        event_type = event.type()
        if event_type in (QEvent.Type.ApplicationDeactivate, QEvent.Type.WindowDeactivate):
            if event_type == QEvent.Type.ApplicationDeactivate or not self.window.isActiveWindow():
                self._clear_pending_space()
                self._set_space_down(False)
                self._space_consumed = False
            return False

        if event_type not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) or event.key() != Qt.Key.Key_Space:
            return False

        if event.isAutoRepeat():
            return self._space_consumed

        if event_type == QEvent.Type.KeyPress:
            target = watched if isinstance(watched, QWidget) else QApplication.focusWidget()
            if not self.window.isActiveWindow() or not self._inside_window(target):
                self._clear_pending_space()
                self._set_space_down(False)
                return False
            self._clear_pending_space()
            self._pending_target = target
            self._hold_timer.start(SPACE_PAN_DELAY_MS)
            return True

        if self._pending_target is not None:
            target = self._pending_target
            self._clear_pending_space()
            self._replay_short_press(target)
            return True

        consumed = self._space_consumed
        self._space_consumed = False
        self._set_space_down(False)
        return consumed

    def uninstall(self) -> None:
        self._clear_pending_space()
        self._set_space_down(False)
        self._space_consumed = False
        self._app.removeEventFilter(self)
        try:
            self._app.focusChanged.disconnect(self._on_focus_changed)
        except (TypeError, RuntimeError):
            pass


class RetouchDeleteKeyFilter(QObject):
    """Route Delete and Backspace to the active retouch tool without stealing widget focus."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self._app = QApplication.instance()
        if self._app is None:
            raise RuntimeError("Retouch key filter requires an active QApplication")
        self._installed = True
        self._app.installEventFilter(self)
        self._app.focusChanged.connect(self._on_focus_changed)
        window.destroyed.connect(self.uninstall)
        window.canvas.overlay.destroyed.connect(self.uninstall)

    def _on_focus_changed(self, _old, _new) -> None:
        try:
            self.window.canvas.overlay.sync_retouch_hover()
        except RuntimeError:
            self.uninstall()

    def _owns_key(self, event) -> bool:
        if event.key() not in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete):
            return False
        if (event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier) != Qt.KeyboardModifier.NoModifier:
            return False
        try:
            if self.window.state.active_tool not in RETOUCH_TOOLS:
                return False
            if not self.window.canvas.overlay.isVisible():
                return False
            if QApplication.activePopupWidget() is not None or QApplication.activeModalWidget() is not None:
                return False
            active = QApplication.activeWindow()
            if not (active is self.window or (isinstance(active, QDockWidget) and active.parentWidget() is self.window)):
                return False
        except RuntimeError:
            self.uninstall()
            return False
        return not is_text_input_focused()

    def eventFilter(self, _watched, event) -> bool:
        event_type = event.type()
        if event_type not in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            return False
        if not self._owns_key(event):
            return False
        if event_type == QEvent.Type.KeyPress and not event.isAutoRepeat():
            if event.key() == Qt.Key.Key_Backspace:
                self.window.canvas.overlay.handle_retouch_backspace()
            else:
                self.window.canvas.overlay.delete_hovered_heal()
        event.accept()
        return True

    def uninstall(self, *_args) -> None:
        if not self._installed:
            return
        self._installed = False
        self._app.removeEventFilter(self)
        try:
            self._app.focusChanged.disconnect(self._on_focus_changed)
        except (TypeError, RuntimeError):
            pass


# Same threshold as Space: a press held past it is a hold, not a tap.
KEY_HOLD_MS = SPACE_PAN_DELAY_MS


class KeyHold(QObject):
    """Tells a tap of a shortcut key from a hold. The shortcut reports the press; this watches
    the release, which a QShortcut never sees. One key at a time: a second press ends the first."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self._key: Optional[int] = None
        self._callbacks: tuple[Optional[Callable[[], None]], ...] = (None, None, None)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(KEY_HOLD_MS)
        self._timer.timeout.connect(self._on_held)

    def press(
        self,
        key: int,
        on_tap: Optional[Callable[[], None]] = None,
        on_hold: Optional[Callable[[], None]] = None,
        on_end: Optional[Callable[[], None]] = None,
    ) -> None:
        """on_tap runs on a quick release; on_hold once the press outlasts KEY_HOLD_MS, and on_end on its release."""
        if self._key is not None:
            self._finish()
        self._key = key
        self._callbacks = (on_tap, on_hold, on_end)
        QApplication.instance().installEventFilter(self)
        self._timer.start()

    def _on_held(self) -> None:
        on_hold = self._callbacks[1]
        if on_hold is not None:
            on_hold()

    def _finish(self) -> None:
        QApplication.instance().removeEventFilter(self)
        on_tap, _on_hold, on_end = self._callbacks
        callback = on_tap if self._timer.isActive() else on_end
        self._timer.stop()
        self._key = None
        self._callbacks = (None, None, None)
        if callback is not None:
            callback()

    def eventFilter(self, watched, event) -> bool:
        # The collector clears attributes before Qt destroys the filter, which still sees WindowDeactivate.
        if not hasattr(self, "window"):
            return False
        event_type = event.type()
        if event_type in (QEvent.Type.ApplicationDeactivate, QEvent.Type.WindowDeactivate):
            # The release lands in another window, or nowhere.
            if event_type == QEvent.Type.ApplicationDeactivate or not self.window.isActiveWindow():
                self._finish()
            return False
        if event_type in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease) and event.key() == self._key:
            if event.isAutoRepeat():
                return True
            if event_type == QEvent.Type.KeyRelease:
                self._finish()
        return False


# (repeats, multiplier), largest first: a held slider key takes the first row its repeat count reaches.
REPEAT_ACCELERATION: tuple[tuple[int, float], ...] = ((24, 5.0), (8, 2.0))


class KeyRepeat(QObject):
    """Counts the repeats of one held slider key, so a hold moves the slider faster than taps.
    The shortcut reports each press; this watches the release, which a QShortcut never sees."""

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self._key: Optional[int] = None
        self._count = 0

    def press(self, key: int) -> None:
        if key != self._key:
            self._end()
            self._key = key
            QApplication.instance().installEventFilter(self)
        self._count += 1

    def multiplier(self) -> float:
        """1.0 with no key down, so a menu or palette run of the action keeps the plain step."""
        repeats = self._count - 1
        return next((factor for threshold, factor in REPEAT_ACCELERATION if repeats >= threshold), 1.0)

    def _end(self) -> None:
        if self._key is not None:
            QApplication.instance().removeEventFilter(self)
        self._key = None
        self._count = 0

    def eventFilter(self, watched, event) -> bool:
        # The collector clears attributes before Qt destroys the filter, which still sees WindowDeactivate.
        if not hasattr(self, "window"):
            return False
        event_type = event.type()
        if event_type in (QEvent.Type.ApplicationDeactivate, QEvent.Type.WindowDeactivate):
            # The release lands in another window, or nowhere.
            if event_type == QEvent.Type.ApplicationDeactivate or not self.window.isActiveWindow():
                self._end()
        elif event_type == QEvent.Type.KeyRelease and event.key() == self._key and not event.isAutoRepeat():
            self._end()
        return False


class ShortcutManager:
    def __init__(self, window):
        self.window = window
        self.bindings = load_bindings(window.controller.session.repo)
        self.slider_steps = load_slider_steps(window.controller.session.repo)
        self._shortcuts: list[QShortcut] = []
        self.key_repeat = KeyRepeat(window)
        self._actions = self._build_actions()
        self._states = self._build_states()
        self.key_hold = KeyHold(window)
        self._held_actions = self._build_held_actions()
        self.apply_bindings(self.bindings)

    def _build_held_actions(self) -> dict[str, Callable[[int], None]]:
        """Keys that act differently when held, and Esc, which leaves a text box first. Only the key
        does: a menu item has no release, so menus and action_for() keep the plain action."""
        controller = self.window.controller
        held = {
            action_id: self._spring_loaded(flag, toggle)
            for action_id, flag, toggle in (
                ("toggle_negative_peek", "negative_peek", controller.toggle_negative_peek),
                ("toggle_average_peek", "average_peek", controller.toggle_average_peek),
                ("toggle_flat_peek", "flat_peek", controller.toggle_flat_peek),
                ("toggle_embedded_peek", "embedded_peek", controller.toggle_embedded_peek),
            )
        }
        held["toggle_compare"] = lambda key: self.key_hold.press(
            key, on_tap=controller.toggle_compare, on_hold=controller.begin_compare_hold, on_end=controller.end_compare_hold
        )
        held["cancel_tool"] = lambda _key: _leave_typing(self.window) or _context_cancel(controller, self.window)
        return held

    def _spring_loaded(self, flag: str, toggle: Callable[..., None]) -> Callable[[int], None]:
        """Toggles on press; a held press puts the flag back on release. A refused toggle
        changed nothing, so its release does nothing."""
        state = self.window.controller.state

        def press(key: int) -> None:
            before = bool(getattr(state, flag))
            toggle()
            if bool(getattr(state, flag)) != before:
                self.key_hold.press(key, on_end=lambda: toggle(force=before))

        return press

    def _slider_adjuster(self, getter: Callable[[], object], action_id: str) -> Callable[[], None]:
        group = SLIDER_GROUP_BY_ACTION[action_id]

        def _adjust() -> None:
            slider = getter()
            # A window-wide QShortcut fires from any tab, so the gating a mouse gets for free on a
            # disabled or mode-hidden control has to be applied here by hand.
            if not slider.isEnabled() or hidden_by_gating(slider):
                self.window.controller.set_status(tr("{value} not available", value=_slider_name(slider, group)), 1500, kind="warning")
                return
            step = slider_step_for(group.id, self.slider_steps)
            slider.adjust_by(step * sign_for_action(action_id) * self.key_repeat.multiplier())
            self._announce(slider, group)

        return _adjust

    def _announce(self, slider: object, group: SliderShortcutGroup) -> None:
        """Report the new value in the HUD. Nothing else does: the slider may sit on a
        hidden tab, and its value box only appears under the pointer."""
        name = _slider_name(slider, group)
        spin = getattr(slider, "spin", None)
        # The spin box already carries this slider's decimals and unit suffix.
        value = spin.text().strip() if spin is not None else f"{slider.value():.2f}"
        self.window.controller.set_status(tr("{value} {value1}", value=name, value1=value), 1500)

    def _build_actions(self) -> dict[str, Callable[[], None]]:
        controller = self.window.controller
        toolbar = self.window.toolbar
        controls = self.window.controls_panel
        right = self.window.right_panel

        actions: dict[str, Callable[[], None]] = {
            "prev_file": lambda: _step_file(self.window, controller, -1),
            "next_file": lambda: _step_file(self.window, controller, 1),
            "first_file": controller.session.first_file,
            "last_file": controller.session.last_file,
            "toggle_keep": lambda: controller.session.toggle_mark("keeper"),
            "toggle_advance_after_mark": lambda: self.window.file_browser.act_advance_after_mark.toggle(),
            "hdr_merge": controller.request_hdr_merge_selected,
            "hdr_unmerge": controller.request_unmerge_hdr,
            "triplet_merge": controller.request_trichrome_merge,
            "triplet_edit": lambda: open_triplet_dialog(self.window, controller),
            "triplet_split": controller.request_split_triplet,
            # The view method, not the controller's: it carries the confirm the deletion needs.
            "half_frame_undiptych": self.window.file_browser.prompt_undiptych,
            "update_thumbnails_selection": (
                lambda: controller.cancel_thumbnail_refresh()
                if controller.thumbnail_refresh_running
                else controller.request_thumbnail_refresh("selection")
            ),
            "update_thumbnails_roll": (
                lambda: controller.cancel_thumbnail_refresh()
                if controller.thumbnail_refresh_running
                else controller.request_thumbnail_refresh("roll")
            ),
            "toggle_reject": lambda: controller.session.toggle_mark("excluded"),
            "toggle_compare": controller.toggle_compare,
            "rotate_ccw": lambda: toolbar.rotate(1),
            "rotate_cw": lambda: toolbar.rotate(-1),
            "flip_h": lambda: toolbar.flip("horizontal"),
            "flip_v": lambda: toolbar.flip("vertical"),
            "lock_bounds_toggle": lambda: controls.process_sidebar.lock_bounds_btn.toggle(),
            "reanalyze_frame": lambda: controls.process_sidebar.reanalyze_frame_btn.click(),
            "cast_average_toggle": lambda: controls.process_sidebar.use_cast_avg_btn.toggle(),
            "fade_white_anchor_toggle": lambda: controls.fade_sidebar.fade_white_anchor_btn.toggle(),
            "metadata_preset_load": lambda: right.gear_panel.presets.apply_btn.click(),
            "metadata_clear_gear": lambda: right.metadata_sidebar.clear_card("metadata_clear_gear"),
            "metadata_clear_process": lambda: right.metadata_sidebar.clear_card("metadata_clear_process"),
            "metadata_clear_scanning": lambda: right.metadata_sidebar.clear_card("metadata_clear_scanning"),
            "assign_sequential_frame": lambda: right.metadata_sidebar.frame_sequence_btn.click(),
            "assign_capture_times": lambda: right.metadata_sidebar.capture_times_btn.click(),
            "measure_chart": lambda: controls.sensor_sidebar.measure_chart_btn.click(),
            "estimate_fade": lambda: controls.fade_sidebar.estimate_fade_btn.click(),
            "fade_auto_red": lambda: controls.fade_sidebar.fade_auto_red_btn.click(),
            "estimate_fade_roll": lambda: controls.fade_sidebar.estimate_roll_btn.click(),
            "share_crossover": lambda: controls.fade_sidebar.share_crossover_btn.click(),
            "scan_prescan": (lambda: right.scan_sidebar.prescan_btn.click() if getattr(right, "scan_sidebar", None) is not None else None),
            "scan_meter_frame": (
                lambda: right.scan_sidebar.exposure_meter_btn.click() if getattr(right, "scan_sidebar", None) is not None else None
            ),
            "scan_grain_dissolver": lambda: (
                right.scan_sidebar.grain_dissolver_btn.toggle()
                if getattr(right, "scan_sidebar", None) is not None and not right.scan_sidebar.grain_dissolver_btn.isHidden()
                else None
            ),
            "scan_calibrate": lambda: (
                right.scan_sidebar.calibrate_btn.click()
                if getattr(right, "scan_sidebar", None) is not None and not right.scan_sidebar.calibrate_widget.isHidden()
                else None
            ),
            "scan_wb_lock": lambda: (
                right.scan_sidebar.wb_lock_btn.toggle()
                if getattr(right, "scan_sidebar", None) is not None and not right.scan_sidebar.wb_lock_btn.isHidden()
                else None
            ),
            "scan_as_roll": lambda: right.scan_output.set_as_roll(not right.scan_output.as_roll()),
            "new_roll": self.window.open_new_roll,
            "scan_new_roll": lambda: right.scan_output.new_roll_btn.click(),
            "scanlight_light": lambda: (
                right.scanlight_sidebar.light_btn.click() if not right.scanlight_sidebar.light_body.isHidden() else None
            ),
            "scanlight_keep_light_on": lambda: (
                right.scanlight_sidebar.keep_light_btn.toggle() if not right.scanlight_sidebar.keep_light_btn.isHidden() else None
            ),
            "lento_film_off": lambda: (
                right.scanlight_sidebar.film_choice.setCurrentIndex(0) if not right.scanlight_sidebar.dock_body.isHidden() else None
            ),
            "lento_film_next": lambda: (
                right.scanlight_sidebar.film_choice.setCurrentIndex(1) if not right.scanlight_sidebar.dock_body.isHidden() else None
            ),
            "lento_film_strip": lambda: (
                right.scanlight_sidebar.film_choice.setCurrentIndex(2) if not right.scanlight_sidebar.dock_body.isHidden() else None
            ),
            "lento_strip_flat": lambda: (
                right.scanlight_sidebar.strip_flat_btn.toggle() if not right.scanlight_sidebar.strip_flat_btn.isHidden() else None
            ),
            "lento_eject": lambda: right.scanlight_sidebar.eject_btn.click() if not right.scanlight_sidebar.dock_body.isHidden() else None,
            "scanlight_infrared": lambda: (
                right.scanlight_sidebar.ir_toggle.toggle() if not right.scanlight_sidebar._ir_exposure_widget.isHidden() else None
            ),
            "mode_color_negative": lambda: controls.process_sidebar.mode_btn.setCurrentIndex(0),
            "mode_bw_negative": lambda: controls.process_sidebar.mode_btn.setCurrentIndex(1),
            "mode_transparency": lambda: controls.process_sidebar.mode_btn.setCurrentIndex(2),
            "pick_wb": lambda: controls.color_sidebar.pick_wb_btn.toggle(),
            "manual_crop": lambda: controls.autocrop_sidebar.manual_crop_btn.toggle(),
            "auto_skew": lambda: controls.geometry_sidebar.auto_skew_btn.click(),
            "auto_orient": lambda: controls.geometry_sidebar.auto_orient_btn.click(),
            "straighten": lambda: controls.geometry_sidebar.straighten_btn.toggle(),
            "keystone_lines": lambda: controls.geometry_sidebar.keystone_lines_btn.toggle(),
            "crop_guide_next": lambda: controls.autocrop_sidebar.cycle_guide(),
            "crop_guide_orient": controller.cycle_crop_guide_orientation,
            "auto_crop": lambda: controls.autocrop_sidebar.auto_frame_btn.toggle(),
            "auto_crop_square": lambda: controls.autocrop_sidebar.square_btn.toggle(),
            "auto_crop_orient": lambda: controls.autocrop_sidebar.orient_btn.toggle(),
            "crop_to_valid": lambda: controls.geometry_sidebar.crop_to_valid_btn.toggle(),
            "lens_distortion_from_metadata": lambda: controls.lens_sidebar.metadata_distortion_btn.click(),
            "lens_ca_from_metadata": lambda: controls.lens_sidebar.metadata_ca_btn.click(),
            "pick_dust": lambda: _toggle_tool_button(self.window, "finish", controls.retouch_sidebar.pick_dust_btn),
            "pick_scratch": lambda: _toggle_tool_button(self.window, "finish", controls.retouch_sidebar.pick_scratch_btn),
            "clone_tool": lambda: _toggle_tool_button(self.window, "finish", controls.retouch_sidebar.clone_btn),
            "pick_scratch_line": lambda: _toggle_tool_button(self.window, "finish", controls.retouch_sidebar.pick_line_btn),
            "local_draw": lambda: _toggle_tool_button(self.window, "tone", controls.local_sidebar.draw_btn),
            "local_oval": lambda: _toggle_tool_button(self.window, "tone", controls.local_sidebar.oval_btn),
            "local_gradient": lambda: _toggle_tool_button(self.window, "tone", controls.local_sidebar.gradient_btn),
            "analysis_draw": lambda: _toggle_tool_button(self.window, "roll", controls.process_sidebar.analysis_region_btn),
            "film_base": lambda: _toggle_tool_button(self.window, None, self.window.right_panel.film_base_btn),
            "dmin_pick": lambda: _toggle_tool_button(self.window, "roll", controls.process_sidebar.dmin_btn),
            "dmax_pick": lambda: _toggle_tool_button(self.window, "roll", controls.process_sidebar.dmax_btn),
            "open_tools_menu": lambda: self.window.toolbar.open_tools_menu(),
            "toggle_flat_peek": controller.toggle_flat_peek,
            "toggle_negative_peek": controller.toggle_negative_peek,
            "toggle_average_peek": controller.toggle_average_peek,
            "toggle_embedded_peek": controller.toggle_embedded_peek,
            "toggle_flatfield_peek": controller.toggle_flatfield_peek,
            "estimate_flatfield_roll": controller.estimate_flatfield_from_roll,
            "toggle_export_size_view": controller.toggle_export_size_view,
            "toggle_zones": controller.toggle_zones_overlay,
            "toggle_clipping_overlay": controller.toggle_clipping_overlay,
            "toggle_zone_hover_highlight": controller.toggle_zone_hover_highlight,
            "toggle_analysis_overlay": right.analysis_overlay_btn.toggle,
            "cycle_curve_view": right.cycle_curve_view,
            "toggle_parade_overlay": lambda: _toggle_if_live(right.parade_overlay_btn),
            "toggle_scan_parade_base": lambda: _toggle_if_live(right.scan_base_btn),
            "toggle_test_strip": controller.toggle_test_strip,
            "toggle_paper_strip": controller.toggle_paper_strip,
            "toggle_pick_better": controller.toggle_pick_better,
            "pick_proof_version": self.window.canvas.proof_view.pick_framed,
            "skip_pick_better": controller.skip_proof_round,
            "finish_pick_better": controller.keep_proof,
            "undo_pick_better": controller.undo_proof_pick,
            "toggle_ring_around": controller.toggle_ring_around,
            "toggle_grain_focuser": controller.toggle_grain_focuser,
            "toggle_lith": controller.toggle_lith,
            "toggle_cyanotype": controller.toggle_cyanotype,
            "toggle_sabattier": controller.toggle_sabattier,
            "toggle_printing_notes": controller.toggle_printing_notes,
            "toggle_cursor_probe": controller.toggle_cursor_probe,
            "cycle_frame_info": controller.cycle_canvas_info,
            "toggle_soft_proof": lambda: controller.set_soft_proof(not controller.state.soft_proof_enabled),
            "toggle_proof_scopes": controller.toggle_proof_scopes,
            "cancel_tool": lambda: _context_cancel(controller, self.window),
            "show_library": self.window.show_library,
            "focus_search": self.window.focus_search,
            "search_library": self.window.file_browser.search_library,
            "library_discovery_filters": self.window.right_panel.library_tree.edit_discovery_filters,
            "toggle_sticky_zoom": lambda: controller.session.set_sticky_zoom(not controller.session.state.sticky_zoom),
            "toggle_sticky_settings": lambda: controller.session.set_sticky_settings_enabled(
                not controller.session.state.sticky_settings_enabled
            ),
            "toggle_invert_zoom_scroll": lambda: controller.session.set_invert_zoom_scroll(not controller.session.state.invert_zoom_scroll),
            "toggle_canvas_outline": lambda: controller.session.set_canvas_outline(not controller.session.state.canvas_outline),
            "toggle_film_strip_scrollbar": lambda: controller.session.set_film_strip_scrollbar(
                not controller.session.state.film_strip_scrollbar
            ),
            "toggle_analysis_below": lambda: controller.session.set_analysis_below(not controller.session.state.analysis_below),
            "toggle_shortcut_hints": lambda: controller.session.set_shortcut_hints(not controller.session.state.shortcut_hints),
            "toggle_film_strip": self.window.toggle_film_strip,
            "toggle_toolbar_mode": self.window.toolbar.toggle_mode,
            "toggle_right_panel": self.window.toggle_controls_dock,
            "reset_panel_layout": self.window.reset_panel_layout,
            "edit_toolbar": toolbar.open_toolbar_editor,
            "tab_roll": lambda: right.show_tab_by_key("roll"),
            "tab_basic": lambda: right.show_tab_by_key("basic"),
            "tab_geometry": lambda: right.show_tab_by_key("geometry"),
            "tab_tone": lambda: right.show_tab_by_key("tone"),
            "tab_color": lambda: right.show_tab_by_key("color"),
            "tab_finish": lambda: right.show_tab_by_key("finish"),
            "tab_export": lambda: right.show_tab_by_key("export"),
            "tab_metadata": lambda: right.show_tab_by_key("metadata"),
            "tab_history": lambda: right.show_tab_by_key("history"),
            "tab_gear_items": lambda: right.show_gear_section_by_key("items"),
            "tab_gear_presets": lambda: right.show_gear_section_by_key("presets"),
            "tab_scan": lambda: right.show_tab_by_key("scan"),
            "fit_view": self.window.canvas.fit_to_window,
            "zoom_100": self.window.canvas.zoom_to_original,
            "zoom_200": lambda: self.window.canvas.zoom_to_percent(200.0),
            "export": controller.request_export,
            "export_linear_output": controller.request_linear_output_export,
            "merge_frame": lambda: merge_to_tiff(self.window, controller, SCOPE_FRAME),
            "merge_selected": lambda: merge_to_tiff(self.window, controller, SCOPE_SELECTION),
            "merge_roll": lambda: merge_to_tiff(self.window, controller, SCOPE_ROLL),
            "copy": controller.session.copy_settings,
            "copy_with_bounds": controller.session.copy_settings_with_bounds,
            "paste": lambda: open_paste_dialog(self.window, controller),
            "sync_bounds": lambda: open_sync_bounds_dialog(self.window, controller.session),
            "reset_roll": lambda: _reset_roll(self.window, controller),
            "reset_open_roll": lambda: reset_open_roll(self.window, controller),
            "close_roll": lambda: _unload_all(self.window, controller),
            "remove_from_roll": lambda: remove_from_roll(self.window, controller),
            "locate_roll_folder": lambda: self.window.right_panel.library_tree.locate_open_roll_folder(),
            "restore_removed_frames": lambda: restore_removed_frames(self.window, controller),
            "remove_missing_frames": lambda: remove_missing_frames(self.window, controller),
            "reset_tab": lambda: _fire_tab_header(right, "reset"),
            "reset_tab_to_roll": lambda: _fire_tab_header(right, "revert"),
            "reset_to_roll": controller.revert_frame_to_roll,
            "undo_roll_push": controller.undo_last_batch,
            "load_sidecar": lambda: load_edit_from_sidecar(self.window, controller),
            "show_in_folder": lambda: show_current_in_folder(controller),
            "move_to_trash": lambda: move_selected_to_trash(self.window, controller),
            "apply_tab": lambda: _fire_tab_header(right, "apply"),
            "toggle_tab_cards": lambda: _fire_tab_header(right, "cards"),
            "roll_batch_analysis": controller.request_batch_normalization,
            "analyze_all_scenes": controller.request_analyze_all_scenes,
            "detect_scenes": controller.request_detect_scenes,
            "roll_settings": lambda: self.window.file_browser.roll_settings_btn.click(),
            "contact_sheet": lambda: right.export_sidebar.contact_sheet_action.trigger(),
            "save_as_roll": lambda: self.window.file_browser.save_roll_action.trigger(),
            "save_to_folder_roll": lambda: self.window.file_browser.save_to_folder_roll(),
            "import_roll": lambda: self.window.right_panel.library_tree.prompt_import_folder(),
            "index_library": lambda: self.window.right_panel.library_tree.index_action.trigger(),
            "metadata_infer_gear": lambda: right.metadata_sidebar.caption.infer_btn.click(),
            "toggle_gear_catalog": lambda: right.gear_panel.items.show_catalog_btn.click(),
            "toggle_semantic_search": lambda: self.window.file_browser.semantic_action.trigger(),
            "toggle_positive_source": lambda: controls.process_sidebar.positive_source_btn.click(),
            "toggle_slide_bw": lambda: controls.process_sidebar.slide_bw_btn.click(),
            "persistent_settings": lambda: open_sticky_dialog(self.window, controller),
            "open_preferences": lambda: _open_preferences(self.window, controller),
            "save_work_print": self.window.right_panel.history_panel.save_work_print,
            "apply_work_print_metadata": lambda: self.window.right_panel.history_panel.apply_metadata_btn.click(),
            "undo": controller.undo,
            "redo": controller.session.redo,
            "show_shortcuts": lambda: _show_shortcuts(self.window),
            "show_tour": self.window.show_tutorial,
            "command_palette": self.window.show_command_palette,
            "toggle_side_panels": self.window.toggle_side_panels,
            "toggle_reference": self.window.toggle_reference,
            "toggle_light_table": lambda: self.window.set_light_table(not self.window.light_table_active()),
            "light_table_zoom_in": lambda: _zoom_light_table(self.window, 1),
            "light_table_zoom_out": lambda: _zoom_light_table(self.window, -1),
            "show_analysis_help": self.window.right_panel.show_analysis_help,
            "check_for_updates": lambda: self.window.update_notice.check_for_updates(),
            "show_about": self.window.show_about,
            "toggle_hq": controller.toggle_hq_preview,
            # Button clicks, so the shortcut runs the same gating and toast the mouse gets.
            "toggle_optical_removal": controls.retouch_sidebar.auto_dust_btn.click,
            "toggle_right_click_excludes": controls.retouch_sidebar.right_click_btn.click,
            "toggle_ir_removal": controls.retouch_sidebar.ir_dust_btn.click,
            "toggle_flat_field": controls.flatfield_sidebar.enable_btn.click,
            "batch_autocrop": controls.autocrop_sidebar.auto_crop_all_btn.click,
            "batch_orient": controls.orient_roll_btn.click,
            "toggle_auto_density": controls.tone_sidebar.auto_density_action.trigger,
            "toggle_auto_grade": controls.tone_sidebar.auto_grade_action.trigger,
            "toggle_auto_masking": controls.lab_sidebar.auto_masking_btn.click,
            "toggle_auto_both": controls.tone_sidebar.auto_both_action.trigger,
            "toggle_hold_black": controls.tone_sidebar.hold_black_action.trigger,
            "preset_apply": controls.presets_sidebar.apply_btn.click,
            "preset_save": controls.presets_sidebar.save_btn.click,
        }

        widgets = slider_widget_map(controls)
        for group in SLIDER_GROUPS:
            getter = widgets[group.id]
            actions[group.inc_action] = self._slider_adjuster(getter, group.inc_action)
            actions[group.dec_action] = self._slider_adjuster(getter, group.dec_action)
        return actions

    def _build_states(self) -> dict[str, Callable[[], Optional[bool]]]:
        """Whether each on/off command is on. A command that opens a view, or changes between two
        named things, has no entry: the window shows which one is there."""
        state = self.window.controller.state
        controls = self.window.controls_panel
        right = self.window.right_panel
        process, geometry, crop = controls.process_sidebar, controls.geometry_sidebar, controls.autocrop_sidebar
        retouch, local, tone, fade = controls.retouch_sidebar, controls.local_sidebar, controls.tone_sidebar, controls.fade_sidebar
        scan, light = right.scan_sidebar, right.scanlight_sidebar

        flags = {
            "toggle_hq": "hq_preview",
            "toggle_grain_focuser": "grain_focuser",
            "toggle_printing_notes": "printing_notes",
            "toggle_cursor_probe": "cursor_probe",
            "toggle_soft_proof": "soft_proof_enabled",
            "toggle_sticky_zoom": "sticky_zoom",
            "toggle_sticky_settings": "sticky_settings_enabled",
            "toggle_invert_zoom_scroll": "invert_zoom_scroll",
            "toggle_canvas_outline": "canvas_outline",
            "toggle_film_strip_scrollbar": "film_strip_scrollbar",
            "toggle_shortcut_hints": "shortcut_hints",
        }
        tools = {
            "analysis_draw": process.analysis_region_btn,
            "dmin_pick": process.dmin_btn,
            "dmax_pick": process.dmax_btn,
            "film_base": right.film_base_btn,
            "pick_wb": controls.color_sidebar.pick_wb_btn,
            "manual_crop": crop.manual_crop_btn,
            "straighten": geometry.straighten_btn,
            "keystone_lines": geometry.keystone_lines_btn,
            "pick_dust": retouch.pick_dust_btn,
            "pick_scratch": retouch.pick_scratch_btn,
            "pick_scratch_line": retouch.pick_line_btn,
            "clone_tool": retouch.clone_btn,
            "local_draw": local.draw_btn,
            "local_oval": local.oval_btn,
            "local_gradient": local.gradient_btn,
        }
        switches = {
            "lock_bounds_toggle": process.lock_bounds_btn,
            "cast_average_toggle": process.use_cast_avg_btn,
            "toggle_positive_source": process.positive_source_btn,
            "toggle_slide_bw": process.slide_bw_btn,
            "fade_white_anchor_toggle": fade.fade_white_anchor_btn,
            "fade_auto_red": fade.fade_auto_red_btn,
            "auto_crop": crop.auto_frame_btn,
            "auto_crop_square": crop.square_btn,
            "auto_crop_orient": crop.orient_btn,
            "crop_to_valid": geometry.crop_to_valid_btn,
            "lens_distortion_from_metadata": controls.lens_sidebar.metadata_distortion_btn,
            "lens_ca_from_metadata": controls.lens_sidebar.metadata_ca_btn,
            "toggle_flat_field": controls.flatfield_sidebar.enable_btn,
            "toggle_optical_removal": retouch.auto_dust_btn,
            "toggle_right_click_excludes": retouch.right_click_btn,
            "toggle_ir_removal": retouch.ir_dust_btn,
            "toggle_auto_masking": controls.lab_sidebar.auto_masking_btn,
            "toggle_parade_overlay": right.parade_overlay_btn,
            "toggle_scan_parade_base": right.scan_base_btn,
            "toggle_semantic_search": self.window.file_browser.semantic_action,
            "toggle_advance_after_mark": self.window.file_browser.act_advance_after_mark,
            "toggle_gear_catalog": right.gear_panel.items.show_catalog_btn,
        }
        # With their holders. A device's switch is its own: its command acts while its card is away.
        held_switches = {
            "toggle_auto_density": (tone.auto_density_action, tone.auto_btn),
            "toggle_auto_grade": (tone.auto_grade_action, tone.auto_btn),
            "toggle_auto_both": (tone.auto_both_action, tone.auto_btn),
            "toggle_hold_black": (tone.hold_black_action, tone.auto_btn),
            "scan_grain_dissolver": (scan.grain_dissolver_btn, scan.grain_dissolver_btn),
            "scan_wb_lock": (scan.wb_lock_btn, scan.wb_lock_btn),
            "scanlight_keep_light_on": (light.keep_light_btn, light.keep_light_btn),
            "scanlight_light": (light.light_btn, light.light_body),
            "scanlight_infrared": (light.ir_toggle, light._ir_exposure_widget),
            "lento_strip_flat": (light.strip_flat_btn, light.dock_body, light.strip_flat_btn),
        }

        def overlay(flag: str) -> Optional[bool]:
            # Flat Scan draws none of them.
            return None if state.flat_peek else getattr(state, flag)

        def tool_state(button) -> Optional[bool]:
            # An armed tool stays armed while its card is out of view.
            return button.isChecked() or _switch_state(button)

        def alt_process(process: AltProcess) -> Optional[bool]:
            card = controls.altproc_section
            if card.isHidden() or not card.content_area.isEnabled():
                return None
            return state.config.altproc.alt_process == process

        return {
            **{action_id: partial(getattr, state, flag) for action_id, flag in flags.items()},
            **{action_id: partial(tool_state, button) for action_id, button in tools.items()},
            **{action_id: partial(_switch_state, switch) for action_id, switch in switches.items()},
            **{action_id: partial(_switch_state, *parts) for action_id, parts in held_switches.items()},
            "toggle_lith": partial(alt_process, AltProcess.LITH),
            "toggle_cyanotype": partial(alt_process, AltProcess.CYANOTYPE),
            "toggle_sabattier": partial(alt_process, AltProcess.SABATTIER),
            "toggle_zones": partial(overlay, "zones_overlay"),
            "toggle_clipping_overlay": partial(overlay, "clipping_overlay"),
            "toggle_zone_hover_highlight": partial(overlay, "zone_hover_highlight"),
            "toggle_proof_scopes": lambda: state.proof_scopes if state.soft_proof_enabled else None,
            "toggle_right_panel": lambda: self.window.drawer.isVisible(),
            # These two act while their button is out of view, too.
            "toggle_analysis_overlay": right.analysis_overlay_btn.isChecked,
            "apply_work_print_metadata": right.history_panel.apply_metadata_btn.isChecked,
        }

    def state_for(self, action_id: str) -> Optional[bool]:
        """Whether an on/off command is on now; None for any other command, and for one the frame
        or the device cannot use."""
        state = self._states.get(action_id)
        if state is None:
            return None
        self.window.controls_panel.finish_sync()
        return state()

    def action_for(self, action_id: str) -> Optional[Callable[[], None]]:
        """The handler a shortcut runs. The macOS menu bar dispatches through this, so a
        menu item and its key can never drift apart."""
        return self._actions.get(action_id)

    def apply_bindings(self, bindings: dict[str, str]) -> None:
        self.bindings = dict(bindings)
        set_current_bindings(self.bindings)
        for shortcut in self._shortcuts:
            shortcut.setParent(None)
        self._shortcuts.clear()

        for action_id, callback in self._actions.items():
            key = self.bindings.get(action_id, "")
            if not key:
                continue
            shortcut = QShortcut(QKeySequence(key), self.window)
            held = self._held_actions.get(action_id)
            if held is not None:
                # Autorepeat would re-run the press while the key is down.
                shortcut.setAutoRepeat(False)
                shortcut.activated.connect(lambda held=held, k=QKeySequence(key)[0].key(): held(k))
            elif action_id in SLIDER_GROUP_BY_ACTION:
                shortcut.activated.connect(lambda run=callback, k=QKeySequence(key)[0].key(): (self.key_repeat.press(k), run()))
            else:
                shortcut.activated.connect(callback)
            self._shortcuts.append(shortcut)

        self.window.controls_panel.apply_shortcut_tooltips()
        self.window.right_panel.apply_shortcut_tooltips()
        self.window.toolbar.apply_shortcut_tooltips()
        for arrow in (self.window.strip_arrow, self.window.panel_arrow):
            arrow.apply_shortcut_tooltip()
        # The macOS menu bar carries key equivalents of its own; a rebind has to reach them
        # or the retired key keeps working from the menu.
        menus = getattr(self.window, "mac_menus", None)
        if menus is not None:
            menus.sync_shortcuts()

    def update_bindings(self, bindings: dict[str, str]) -> None:
        save_bindings(self.window.controller.session.repo, bindings)
        self.apply_bindings(bindings)

    def update_slider_steps(self, steps: dict[str, float]) -> None:
        repo = self.window.controller.session.repo
        save_slider_steps(repo, steps)
        self.slider_steps = load_slider_steps(repo)

    def open_editor(self, parent=None) -> bool:
        from negpy.desktop.view.widgets.shortcut_editor import ShortcutEditorDialog

        dlg = ShortcutEditorDialog(self.bindings, self.slider_steps, parent or self.window, repo=self.window.controller.session.repo)
        if dlg.exec():
            self.update_bindings(dlg.bindings())
            self.update_slider_steps(dlg.slider_steps())
            return True
        return False


def setup_keyboard_shortcuts(window) -> ShortcutManager:
    manager = ShortcutManager(window)
    missing = [action_id for action_id, entry in REGISTRY.items() if entry.window == "main" and action_id not in manager._actions]
    if missing:
        raise RuntimeError(f"Shortcut actions missing handlers: {missing}")
    return manager
