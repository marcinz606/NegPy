import sys
import unittest
from dataclasses import replace
from unittest.mock import MagicMock, patch

import pytest

from PyQt6.QtCore import QEvent, QObject, QPoint, Qt
from PyQt6.QtWidgets import QAbstractButton, QApplication, QDialog, QLabel, QMenu, QPushButton, QWidget

from negpy.desktop.proof_session import ProofSession
from negpy.features.proof.logic import ProofCell, ProofKind
from negpy.features.exposure.models import ExposureConfig
from negpy.desktop.view.canvas.toolbar import DEFAULT_TOOLBAR_IDS, TOOLBAR_ITEM_BY_ID, TOOLBAR_ITEMS, ActionToolbar, load_toolbar_items
from negpy.desktop.view.shortcut_registry import display_key
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.desktop.session import ToolMode
from negpy.domain.models import WorkspaceConfig

if not QApplication.instance():
    _app = QApplication(sys.argv)


def _make_toolbar() -> ActionToolbar:
    controller = MagicMock()
    controller.session = MagicMock()
    controller.session.state = MagicMock()
    controller.session.state.gpu_enabled = False
    controller.session.state.hq_preview = False
    controller.session.state.compare_mode = False
    controller.session.state.flat_peek = False
    controller.session.state.negative_peek = False
    controller.session.state.average_peek = False
    controller.session.state.embedded_peek = False
    controller.session.state.flatfield_peek = False
    controller.session.state.export_size_view = False
    controller.session.state.flat_output = False
    controller.session.state.config.flatfield.profile_id = ""
    controller.session.state.zones_overlay = False
    controller.session.state.proof = None
    controller.session.state.clipping_overlay = False
    controller.session.state.printing_notes = False
    controller.session.state.grain_focuser = False
    controller.session.state.cursor_probe = False
    controller.session.state.canvas_info_level = 1
    controller.session.state.zones_style = "false_color"
    controller.session.state.color_vision = "standard"
    controller.session.state.active_tool = ToolMode.NONE
    controller.session.state.clone_picking = False
    controller.session.state.selected_file_idx = 0
    controller.session.state.undo_index = 0
    controller.session.state.max_history_index = 0
    controller.session.state.clipboard = None
    controller.session.state.config.geometry.flip_horizontal = False
    controller.session.state.config.geometry.flip_vertical = False
    controller.session.state.canvas_bg_index = 0
    controller.session.asset_model.actual_to_display.return_value = 0
    controller.session.asset_model.rowCount.return_value = 2
    controller.session.repo.get_global_setting.return_value = 1.0
    controller.canvas = None
    controller.average_scopes.return_value = {}
    controller.render_worker.processor.backend_name = "CPU"
    return ActionToolbar(controller)


def _repo(stored, added=("tools", "export", "average")) -> MagicMock:
    """A stored row whose new items were already offered, unless *added* says otherwise."""
    repo = MagicMock()
    settings = {"toolbar_items": stored, "toolbar_added_items": list(added)}
    repo.get_global_setting.side_effect = lambda key, default=None: settings.get(key, default)
    return repo


def _visible_item_count(tb: ActionToolbar) -> int:
    return sum(1 for item_id in tb._item_ids if not tb._row_widgets[item_id].isHidden())


def _row_order(tb: ActionToolbar) -> list[str]:
    """Ids in layout order, so a reorder is checked against the real row, not the stored list."""
    by_widget = {widget: item_id for item_id, widget in tb._row_widgets.items()}
    layout = tb._row_layout
    return [by_widget[w] for i in range(layout.count()) if (w := layout.itemAt(i).widget()) in by_widget]


def test_construction_does_not_show_orphan_controls(top_level_show_spy):
    _make_toolbar()

    assert top_level_show_spy.events == []


class TestCanvasToolbarResponsive(unittest.TestCase):
    def test_bar_width_never_exceeds_the_available_width(self):
        tb = _make_toolbar()
        tb.show()
        QApplication.processEvents()

        for bar_w in (640, 800, 1200):
            tb.set_available_width(bar_w)
            QApplication.processEvents()
            self.assertLessEqual(tb._bar_width(), bar_w)

    def test_the_window_sets_the_width_and_the_row_collapses_to_it(self):
        from PyQt6.QtWidgets import QVBoxLayout, QWidget

        host = QWidget()
        QVBoxLayout(host).addWidget(tb := _make_toolbar())
        host.resize(560, 60)
        host.show()
        QApplication.processEvents()

        self.assertEqual(host.width(), 560)
        self.assertLessEqual(tb._bar_width(), tb.width())
        self.assertLess(_visible_item_count(tb), len(tb._item_ids))

    def test_wider_canvas_shows_more_controls(self):
        tb = _make_toolbar()
        tb.show()
        QApplication.processEvents()

        counts: list[int] = []
        widths: list[int] = []
        for canvas_w in (480, 640, 800, 1600):
            tb.set_available_width(canvas_w)
            QApplication.processEvents()
            counts.append(_visible_item_count(tb))
            widths.append(tb._bar_width())

        for prev, nxt in zip(counts[:-1], counts[1:], strict=True):
            self.assertGreaterEqual(nxt, prev)
        for prev, nxt in zip(widths[:-1], widths[1:], strict=True):
            self.assertGreaterEqual(nxt, prev)

    def test_anchors_and_core_controls_always_visible(self):
        tb = _make_toolbar()
        tb.show()
        QApplication.processEvents()

        for canvas_w in (480, 800, 1200):
            tb.set_available_width(canvas_w)
            QApplication.processEvents()
            self.assertTrue(tb.mode_switch.isVisible())
            self.assertTrue(tb.btn_overflow.isVisible())
            self.assertTrue(tb.btn_light_table.isVisible())

    def test_full_width_shows_every_chosen_control(self):
        tb = _make_toolbar()
        tb.show()
        QApplication.processEvents()

        tb.set_available_width(2000)
        QApplication.processEvents()

        self.assertEqual(_visible_item_count(tb), len(tb._item_ids))
        self.assertTrue(tb.source_choice.isVisible())
        self.assertTrue(tb.btn_undo.isVisible())
        self.assertTrue(tb.btn_zoom.isVisible())

    def test_every_visible_control_shares_one_row_height(self):
        tb = _make_toolbar()
        tb.set_available_width(1600)
        tb.show()
        QApplication.processEvents()

        row = [
            tb.btn_prev,
            tb.btn_next,
            tb.btn_zoom,
            tb.btn_rot_l,
            tb.btn_rot_r,
            tb.btn_flip_h,
            tb.btn_flip_v,
            tb.btn_tools,
            tb.btn_undo,
            tb.btn_redo,
            tb.source_choice,
            tb.overlays_menu,
            tb.btn_overflow,
        ]
        edges = {(w.mapTo(tb, w.rect().topLeft()).y(), w.mapTo(tb, w.rect().bottomLeft()).y()) for w in row if w.isVisible()}
        self.assertEqual(len(edges), 1, f"toolbar controls disagree on top/bottom edges: {sorted(edges)}")

    def _all_overflow_actions(self, tb: ActionToolbar) -> list:
        return [
            tb._ov_hq_action,
            tb._ov_fit_action,
            tb._ov_original_action,
            *tb._source_actions,
            tb._ov_zones_action,
            tb._ov_loupe_action,
            tb._ov_clipping_action,
            tb._ov_notes_action,
            tb._ov_prev_action,
            tb._ov_next_action,
            tb._ov_undo_action,
            tb._ov_redo_action,
            tb._ov_rot_l_action,
            tb._ov_rot_r_action,
            tb._ov_flip_h_action,
            tb._ov_flip_v_action,
            tb._ov_export_action,
        ]

    def test_the_overflow_menu_groups_the_view_and_help_in_submenus(self):
        from PyQt6.QtWidgets import QWidgetAction

        tb = _make_toolbar()
        top = tb.btn_overflow.menu().actions()
        submenus = {a.text(): a.menu() for a in top if a.menu() is not None}
        self.assertEqual(list(submenus), ["Tools", "View", "Help"])
        self.assertLessEqual(len([a for a in top if not a.isSeparator()]), 22)

        view = submenus["View"].actions()
        headers = [a.defaultWidget().text() for a in view if isinstance(a, QWidgetAction)]
        self.assertEqual([h.upper() for h in headers], ["ZOOM", "SHOW", "COMPARE", "OVERLAYS", "PANELS"])
        for action in (tb._ov_hq_action, *tb.source_choice.choice_menu.actions(), tb._ov_zones_action, tb._ov_notes_action):
            self.assertIn(action, view)
        self.assertIn("Frame Info", [a.text() for a in view if a.menu() is not None])
        self.assertIn(tb._update_action, submenus["Help"].actions())

    def test_flip_in_the_overflow_menu_carries_its_icon_like_rotate(self):
        tb = _make_toolbar()
        for action in (tb._ov_rot_l_action, tb._ov_flip_h_action, tb._ov_flip_v_action):
            self.assertFalse(action.icon().isNull())
            self.assertFalse(action.isCheckable())

    def test_a_waiting_update_marks_the_help_submenu(self):
        tb = _make_toolbar()
        before = tb._help_menu.menuAction().icon().cacheKey()

        tb.set_update_available("9.9.9")

        self.assertNotEqual(tb._help_menu.menuAction().icon().cacheKey(), before)
        self.assertEqual(tb._update_action.text(), "Update to v9.9.9…")

    def test_ring_around_is_not_in_the_toolbar(self):
        tb = _make_toolbar()
        labels = [a.text() for a in tb.btn_overflow.menu().actions()]
        self.assertNotIn("Color Ring-Around", labels)
        self.assertFalse(hasattr(tb, "_ov_ring_action"))

    def test_app_settings_moved_out_of_the_overflow_menu(self):
        tb = _make_toolbar()
        labels = [a.text() for a in tb.btn_overflow.menu().actions()]
        for gone in (
            "GPU Acceleration",
            "Multi-core CPU Rendering",
            "Canvas: Black",
            "UI Scale",
            "Immersive Canvas",
            "Sticky Zoom",
            "Reverse Scroll Zoom",
            "Show Slider Values",
            "Reset Panel Layout",
            "Edit Toolbar…",
            "Manage Database…",
        ):
            self.assertNotIn(gone, labels)
        self.assertTrue(any("Preferences" in label for label in labels))

    def test_the_view_menu_overlays_carry_the_overlays_menu_icons(self):
        """The checked item's chip marks an overlay on, so its icon can stay."""
        tb = _make_toolbar()
        for flag, action in tb._ov_view_actions.items():
            if flag in tb._overlay_actions:
                self.assertTrue(action.isCheckable())
                self.assertEqual(action.icon().cacheKey(), tb._overlay_actions[flag].icon().cacheKey())

    def test_every_keyed_overflow_item_shows_its_key(self):
        tb = _make_toolbar()
        self.assertTrue(tb._ov_fit_action.text().endswith("0"))
        self.assertTrue(tb._ov_rot_r_action.text().endswith("]"))
        self.assertTrue(tb._ov_next_action.text().endswith(display_key("Right")))

    def test_right_click_offers_edit_toolbar(self):
        tb = _make_toolbar()
        seen: list[str] = []
        with unittest.mock.patch(
            "negpy.desktop.view.canvas.toolbar.QMenu.exec", lambda menu, *_a: seen.extend(a.text() for a in menu.actions())
        ):
            tb.contextMenuEvent(MagicMock())
        self.assertEqual(seen, ["Edit Toolbar…"])

    def test_overflow_menu_always_shows_full_action_set(self):
        """Regression: the overflow menu previously mirrored only whatever the row's
        responsive collapse hid, so a control moving into the row (e.g. a side panel
        toggle freeing up width) made it vanish from the menu too. The menu must stay
        complete regardless of how much of the row is currently collapsed."""
        tb = _make_toolbar()
        tb.show()
        QApplication.processEvents()

        for canvas_w in (320, 480, 640, 800, 1200, 2000):
            tb.set_available_width(canvas_w)
            QApplication.processEvents()
            for action in self._all_overflow_actions(tb):
                self.assertTrue(action.isVisible(), f"{action.text()!r} hidden from overflow at width {canvas_w}")

    def test_narrow_canvas_still_shows_row_controls_via_overflow(self):
        tb = _make_toolbar()
        tb.show()
        QApplication.processEvents()

        tb.set_available_width(480)
        QApplication.processEvents()
        narrow_count = _visible_item_count(tb)

        tb.set_available_width(2000)
        QApplication.processEvents()
        wide_count = _visible_item_count(tb)

        self.assertLess(narrow_count, wide_count)
        # Whatever the row hides at the narrow width, the overflow copy still works.
        self.assertTrue(tb._source_actions[0].isVisible())
        self.assertTrue(tb._ov_undo_action.isVisible())


class TestToolbarCustomization(unittest.TestCase):
    def test_default_row_is_used_when_nothing_is_stored(self):
        tb = _make_toolbar()
        self.assertEqual(tb._item_ids, list(DEFAULT_TOOLBAR_IDS))
        self.assertEqual(_row_order(tb), list(DEFAULT_TOOLBAR_IDS))

    def test_load_drops_unknown_ids(self):
        repo = _repo(["overlays", "retired_button", "prev"])
        self.assertEqual(load_toolbar_items(repo), ["overlays", "prev"])

    def test_folded_buttons_become_their_menu_and_the_row_is_saved_once(self):
        repo = _repo(
            [
                "prev",
                "next",
                "zoom_label",
                "zoom_fit",
                "hq",
                "undo",
                "compare",
                "negative_peek",
                "zones",
                "loupe",
            ]
        )
        migrated = ["prev", "next", "zoom", "undo", "source", "overlays"]
        self.assertEqual(load_toolbar_items(repo), migrated)
        repo.save_global_setting.assert_called_once_with("toolbar_items", migrated)

    def test_a_stored_frame_counter_drops_out(self):
        """The info line holds the count."""
        repo = _repo(["prev", "position", "next", "zoom"])
        self.assertEqual(load_toolbar_items(repo), ["prev", "next", "zoom"])
        repo.save_global_setting.assert_not_called()

    def test_the_stock_row_follows_the_work_in_four_groups(self):
        categories = [TOOLBAR_ITEM_BY_ID[i].category for i in DEFAULT_TOOLBAR_IDS]
        self.assertEqual(list(dict.fromkeys(categories)), ["Navigation", "View", "Edit", "Export"])
        self.assertEqual(categories, sorted(categories, key=["Navigation", "View", "Edit", "Export"].index))
        self.assertNotIn("flip_h", DEFAULT_TOOLBAR_IDS)
        self.assertIn("flip_h", TOOLBAR_ITEM_BY_ID)

    def test_a_stored_row_gets_tools_once_before_undo(self):
        repo = _repo(["prev", "undo", "redo"], added=("export", "average"))
        self.assertEqual(load_toolbar_items(repo), ["prev", "tools", "undo", "redo"])
        repo.save_global_settings.assert_called_once_with(
            {"toolbar_items": ["prev", "tools", "undo", "redo"], "toolbar_added_items": ["average", "export", "tools"]}
        )

    def test_a_stored_row_gets_roll_average_once_before_export(self):
        repo = _repo(["prev", "source", "export"], added=("tools", "export"))
        self.assertEqual(load_toolbar_items(repo)[-3:], ["source", "average", "export"])

    def test_a_stored_row_without_undo_gets_tools_last(self):
        self.assertEqual(load_toolbar_items(_repo(["prev", "next"], added=("average",))), ["prev", "next", "tools", "export"])

    def test_a_removed_tools_button_stays_removed(self):
        repo = _repo(["prev", "undo"])
        self.assertEqual(load_toolbar_items(repo), ["prev", "undo"])
        repo.save_global_settings.assert_not_called()

    def test_load_tolerates_a_malformed_setting(self):
        repo = MagicMock()
        repo.get_global_setting.return_value = "prev"
        self.assertEqual(load_toolbar_items(repo), list(DEFAULT_TOOLBAR_IDS))

    def test_stored_order_drives_the_row(self):
        tb = _make_toolbar()
        tb._item_ids = load_toolbar_items(_repo(["overlays", "prev", "undo"]))
        tb._rebuild_row()

        self.assertEqual(_row_order(tb), ["overlays", "prev", "undo"])
        self.assertTrue(tb.btn_next.isHidden())

    def test_a_separator_sits_at_every_visible_category_boundary(self):
        tb = _make_toolbar()
        tb.show()
        tb.set_available_width(2000)
        QApplication.processEvents()

        categories = [TOOLBAR_ITEM_BY_ID[i].category for i in tb._item_ids]
        boundaries = sum(1 for a, b in zip(categories[:-1], categories[1:], strict=True) if a != b)
        visible_separators = sum(1 for widget, is_sep in tb._row_sequence if is_sep and not widget.isHidden())
        self.assertEqual(visible_separators, boundaries)

    def test_no_dangling_separator_once_the_row_collapses(self):
        tb = _make_toolbar()
        tb.show()
        QApplication.processEvents()

        for canvas_w in (320, 480, 640, 900):
            tb.set_available_width(canvas_w)
            QApplication.processEvents()
            visible = [(w, is_sep) for w, is_sep in tb._row_sequence if not w.isHidden()]
            if not visible:
                continue
            self.assertFalse(visible[0][1], f"row starts with a separator at width {canvas_w}")
            self.assertFalse(visible[-1][1], f"row ends with a separator at width {canvas_w}")

    def _fold(self, tb: ActionToolbar) -> list[tuple[str, ...]]:
        """The groups a bar hides, one narrowing at a time."""
        tb.show()
        tb.set_available_width(4000)
        steps, shown = [], set(tb._item_ids)
        while shown:
            tb.set_available_width(tb._bar_width() - 1)
            left = {i for i in tb._item_ids if not tb._row_widgets[i].isHidden()}
            if left != shown:
                steps.append(tuple(i for i in tb._item_ids if i in shown - left))
            shown = left
        return steps

    def test_a_narrow_bar_hides_undo_before_rotate_and_a_pair_at_once(self):
        self.assertEqual(
            self._fold(_make_toolbar()),
            [
                ("average",),
                ("undo", "redo"),
                ("overlays",),
                ("prev", "next"),
                ("rot_l", "rot_r"),
                ("zoom",),
                ("source",),
                ("tools",),
                ("export",),
            ],
        )

    def test_flip_on_the_row_hides_first(self):
        tb = _make_toolbar()
        tb._item_ids = ["prev", "flip_h", "flip_v", "zoom"]
        tb._rebuild_row()
        self.assertEqual(self._fold(tb), [("flip_h", "flip_v"), ("prev",), ("zoom",)])

    def test_the_row_starts_clear_of_a_macs_window_buttons(self):
        from negpy.desktop.view.styles.theme import THEME

        tb = _make_toolbar()
        tb.show()
        tb.set_available_width(1600)
        start, width = tb.mode_switch.x(), tb._bar_width()
        tb.set_available_width(width)
        shown = _visible_item_count(tb)

        tb.set_title_bar_room(74, moves_window=True)
        self.assertEqual(tb.mode_switch.x(), 74 + 2 * THEME.space_md)
        self.assertLess(_visible_item_count(tb), shown)

        tb.set_title_bar_room(0, moves_window=False)
        self.assertEqual((tb.mode_switch.x(), _visible_item_count(tb)), (start, shown))

    def test_menu_actions_on_the_row_hide_before_the_stock_controls(self):
        tb = _make_toolbar()
        tb._item_ids = ["copy", *DEFAULT_TOOLBAR_IDS]
        tb._rebuild_row()
        tb.show()
        QApplication.processEvents()

        tb.set_available_width(4000)
        QApplication.processEvents()
        full = tb._bar_width()
        tb.set_available_width(full - 1)
        QApplication.processEvents()
        self.assertEqual(tb.btn_tools.text(), "", "a name goes before a button")
        self.assertFalse(tb.btn_copy.isHidden())

        tb.set_available_width(tb._bar_width() - 1)
        QApplication.processEvents()
        self.assertTrue(tb.btn_copy.isHidden())
        self.assertTrue(all(not tb._row_widgets[i].isHidden() for i in DEFAULT_TOOLBAR_IDS))

    def test_every_item_can_be_put_on_the_row(self):
        tb = _make_toolbar()
        tb._item_ids = [item.id for item in TOOLBAR_ITEMS]
        tb._rebuild_row()

        self.assertEqual(_row_order(tb), tb._item_ids)

    def test_menu_only_actions_on_the_row_drive_the_controller(self):
        tb = _make_toolbar()
        tb._item_ids = ["copy", "reset_to_roll"]
        tb._rebuild_row()

        tb.btn_copy.click()
        tb.session.copy_settings.assert_called_once()
        tb.btn_reset_to_roll.click()
        tb.controller.revert_frame_to_roll.assert_called_once()

    def test_editing_the_toolbar_saves_and_rebuilds(self):
        tb = _make_toolbar()
        with unittest.mock.patch("negpy.desktop.view.widgets.favourites_dialog.FavouritesDialog") as dialog_cls:
            dialog = dialog_cls.return_value
            dialog.exec.return_value = QDialog.DialogCode.Accepted
            dialog.selected_ids.return_value = ["next", "prev"]
            tb.open_toolbar_editor()

        tb.session.repo.save_global_setting.assert_called_once_with("toolbar_items", ["next", "prev"])
        self.assertEqual(_row_order(tb), ["next", "prev"])

    def test_a_cancelled_edit_changes_nothing(self):
        tb = _make_toolbar()
        with unittest.mock.patch("negpy.desktop.view.widgets.favourites_dialog.FavouritesDialog") as dialog_cls:
            dialog_cls.return_value.exec.return_value = QDialog.DialogCode.Rejected
            tb.open_toolbar_editor()

        tb.session.repo.save_global_setting.assert_not_called()
        self.assertEqual(_row_order(tb), list(DEFAULT_TOOLBAR_IDS))

    def test_the_overflow_menu_stays_complete_with_an_empty_row(self):
        tb = _make_toolbar()
        tb._item_ids = []
        tb._rebuild_row()
        tb.show()
        tb.set_available_width(480)
        QApplication.processEvents()

        for action in TestCanvasToolbarResponsive()._all_overflow_actions(tb):
            self.assertTrue(action.isVisible(), f"{action.text()!r} hidden from overflow")
        self.assertTrue(tb.btn_overflow.isVisible())


class TestRotateRouting(unittest.TestCase):
    """Which frames the 90° rotate buttons turn."""

    def test_the_open_image_rotates(self):
        tb = _make_toolbar()
        tb.session.state.config = WorkspaceConfig()
        tb.session.state.selected_indices = [0]

        tb.rotate(1)

        tb.session.update_config.assert_called_once()
        self.assertEqual(tb.session.update_config.call_args.args[0].geometry.rotation, 1)
        tb.session.rotate_selected_frames.assert_called_once_with(1, active_included=True)
        tb.controller.rerender_active_view.assert_called_once()

    def test_a_selection_that_excludes_the_active_frame_leaves_it_alone(self):
        tb = _make_toolbar()
        tb.session.state.selected_file_idx = 0
        tb.session.state.selected_indices = [1, 2]

        tb.rotate(1)

        tb.session.update_config.assert_not_called()
        tb.session.rotate_selected_frames.assert_called_once_with(1, active_included=False)
        tb.controller.rerender_active_view.assert_not_called()

    def test_one_selected_frame_that_is_not_open_rotates_alone(self):
        """A Light Table click selects a frame without opening it."""
        tb = _make_toolbar()
        tb.session.state.selected_file_idx = 0
        tb.session.state.selected_indices = [2]

        tb.rotate(1)

        tb.session.update_config.assert_not_called()
        tb.session.rotate_selected_frames.assert_called_once_with(1, active_included=False)

    def test_a_selection_that_includes_the_active_frame_still_rotates_it(self):
        tb = _make_toolbar()
        tb.session.state.config = WorkspaceConfig()
        tb.session.state.selected_file_idx = 0
        tb.session.state.selected_indices = [0, 1, 2]

        tb.rotate(1)

        tb.session.update_config.assert_called_once()
        tb.controller.rotate_active_display.assert_called_once_with(1)
        tb.session.rotate_selected_frames.assert_called_once_with(1, active_included=True)
        tb.controller.rerender_active_view.assert_called_once()

    def test_rotate_display_turns_canvas_buffer_and_resets_on_settle_update(self):
        import numpy as np

        from negpy.desktop.session import AppState
        from negpy.desktop.view.canvas.widget import ImageCanvas

        state = AppState()
        state.gpu_enabled = False
        canvas = ImageCanvas(state)
        canvas.resize(800, 600)
        buf = np.zeros((20, 40, 3), dtype=np.float32)
        buf[0, 39] = (1.0, 0.25, 0.5)  # top-right corner before CCW turn -> top-left after CCW turn
        canvas.update_buffer(buf, "sRGB", content_rect=(4, 2, 30, 14))

        canvas.rotate_display(1)

        self.assertEqual(canvas.display_size(), (20, 40))
        self.assertEqual(canvas.content_rect(), (2, 6, 14, 30))
        np.testing.assert_allclose(canvas._last_buffer[0, 0], (1.0, 0.25, 0.5))

        # Authoritative settle frame resets transient GPU display rotation cleanly.
        canvas.gpu_widget.display_rotation = 3
        canvas.gpu_widget.clear()
        self.assertEqual(canvas.gpu_widget.display_rotation, 0)

    def test_rotate_display_updates_image_dims_and_rejects_inflight_prerotate_renders(self):
        import numpy as np

        from negpy.desktop.controller import AppController
        from negpy.desktop.session import AppState
        from negpy.desktop.view.canvas.widget import ImageCanvas

        state = AppState()
        state.gpu_enabled = False
        buf = np.zeros((20, 40, 3), dtype=np.float32)
        state.last_metrics = {"base_positive": buf, "render_long_edge": 40}
        state.original_res = (20, 40)
        canvas = ImageCanvas(state)
        canvas.resize(800, 400)
        canvas.update_buffer(buf, "sRGB")
        before_dims = canvas._image_dims()
        canvas.rotate_display(1)
        self.assertEqual(before_dims, (40, 20))
        self.assertEqual(canvas._image_dims(), (20, 40))

        # Pre-rotation render with empty memo_key (e.g. crop_preview_full / interactive) is rejected via turn_gen.
        from types import SimpleNamespace

        stub = SimpleNamespace(state=state, _geometry_turn_gen=1, _expected_render_key="")
        self.assertTrue(AppController._renders_another_frame(stub, {"memo_key": "", "turn_gen": 0}))
        self.assertFalse(AppController._renders_another_frame(stub, {"memo_key": "", "turn_gen": 1}))

        # Splash preview for a newly opened frame clears any outgoing frame's display turn.
        state.last_metrics["display_orient"] = (3, False)
        splash_stub = SimpleNamespace(
            state=state,
            _requested_file_path="/tmp/next.arw",
            _is_stale_preview=lambda _g: False,
            _file_hash_for_path=lambda _p: "h_next",
            _split_active_half=lambda r, d: (r, d),
            image_updated=MagicMock(),
        )
        AppController._on_splash_preview(splash_stub, "/tmp/next.arw", buf, (20, 40), generation=1)
        self.assertNotIn("display_orient", state.last_metrics)


class TestFlipRouting(unittest.TestCase):
    """See TestRotateRouting: flip shares the same active/selection targeting rule."""

    def test_a_selection_that_excludes_the_active_frame_leaves_it_alone(self):
        tb = _make_toolbar()
        tb.session.state.selected_file_idx = 0
        tb.session.state.selected_indices = [1, 2]

        tb.flip("horizontal")

        tb.session.update_config.assert_not_called()
        tb.session.flip_selected_frames.assert_called_once_with(True, active_included=False)
        tb.controller.rerender_active_view.assert_not_called()

    def test_a_selection_that_includes_the_active_frame_still_flips_it(self):
        tb = _make_toolbar()
        tb.session.state.config = WorkspaceConfig()
        tb.session.state.selected_file_idx = 0
        tb.session.state.selected_indices = [0, 1, 2]

        tb.flip("horizontal")

        tb.session.update_config.assert_called_once()
        tb.controller.flip_active_display.assert_called_once_with(True)
        tb.session.flip_selected_frames.assert_called_once_with(True, active_included=True)
        tb.controller.rerender_active_view.assert_called_once()

    def test_flip_and_rotate_compose_across_all_d4_orientations(self):
        import numpy as np

        from negpy.desktop.session import AppState
        from negpy.desktop.view.canvas.widget import ImageCanvas

        state = AppState()
        state.gpu_enabled = False
        canvas = ImageCanvas(state)
        canvas.resize(800, 600)
        buf = np.arange(20 * 40 * 3, dtype=np.float32).reshape(20, 40, 3)
        canvas.update_buffer(buf.copy(), "sRGB", content_rect=(4, 2, 30, 14))

        # Horizontal flip mirrors pixels and content_rect horizontally.
        canvas.flip_display(True)
        self.assertEqual(canvas.content_rect(), (6, 2, 30, 14))
        np.testing.assert_allclose(canvas._last_buffer, np.fliplr(buf))

        # Vertical flip mirrors pixels and content_rect vertically.
        canvas.flip_display(False)
        self.assertEqual(canvas.content_rect(), (6, 4, 30, 14))
        np.testing.assert_allclose(canvas._last_buffer, np.flipud(np.fliplr(buf)))

        # GPU D4 state composition: Rotate CCW -> Flip H -> Rotate CW -> Flip V matches NumPy oracle.
        canvas.gpu_widget.clear()
        canvas.gpu_widget.rotate_display(1)
        canvas.gpu_widget.flip_display(True)
        canvas.gpu_widget.rotate_display(-1)
        canvas.gpu_widget.flip_display(False)
        oracle = np.flipud(np.rot90(np.fliplr(np.rot90(buf, k=1)), k=-1))
        reconstructed = np.rot90(buf, k=canvas.gpu_widget.display_rotation)
        if canvas.gpu_widget.display_flip_h:
            reconstructed = np.fliplr(reconstructed)
        np.testing.assert_allclose(reconstructed, oracle)

        # Grain Focuser cached export_view is invalidated on instant rotate/flip so the loupe never shows pre-turn pixels.
        from types import SimpleNamespace

        from negpy.desktop.controller import AppController

        ctrl_stub = SimpleNamespace(
            state=state,
            _geometry_turn_gen=0,
            _orient_unseen=set(),
            _transform_active_thumbnail=lambda _x: None,
            canvas=canvas,
        )
        state.export_view = {"key": "k", "buffer": buf, "content_rect": None}
        AppController.rotate_active_display(ctrl_stub, 1)
        self.assertIsNone(state.export_view)
        state.export_view = {"key": "k", "buffer": buf, "content_rect": None}
        AppController.flip_active_display(ctrl_stub, True)
        self.assertIsNone(state.export_view)

    def test_slider_updates_run_toolbar_ui_state_once_and_turns_detach_gpu_pool(self):
        import tempfile
        from dataclasses import replace

        from PyQt6.QtCore import QThread, QTimer

        from negpy.desktop.controller import AppController
        from negpy.desktop.session import DesktopSessionManager
        from negpy.desktop.view.canvas.widget import ImageCanvas
        from negpy.infrastructure.gpu.resources import GPUTexture
        from negpy.infrastructure.storage.repository import StorageRepository
        from negpy.services.rendering.preview_manager import PreviewManager

        with tempfile.TemporaryDirectory() as tmp:
            repo = StorageRepository(f"{tmp}/edits.db", f"{tmp}/settings.db")
            repo.initialize()
            session = DesktopSessionManager(repo)
            session.state.uploaded_files = [
                {"name": "f0.arw", "path": "/tmp/f0.arw", "hash": "h0"},
                {"name": "f1.arw", "path": "/tmp/f1.arw", "hash": "h1"},
            ]
            session.state.selected_file_idx, session.state.current_file_hash = 0, "h0"
            with (
                patch("negpy.desktop.controller.RenderWorker", return_value=MagicMock()),
                patch("negpy.desktop.controller.PreviewManager", return_value=MagicMock(spec=PreviewManager)),
            ):
                ctrl = AppController(session)

            tb = canvas = None
            try:
                tb = ActionToolbar(ctrl)
                tb._item_ids = list(dict.fromkeys([*tb._item_ids, "reset_to_roll", "average"]))
                calls: list[int] = []
                orig_revert = ctrl.can_revert_frame_to_roll
                ctrl.can_revert_frame_to_roll = lambda: (calls.append(1), orig_revert())[1]

                # Slider tick runs _update_ui_state once; history-only update runs 0 DB queries; standalone config_updated runs once.
                session.update_config(
                    replace(session.state.config, exposure=replace(session.state.config.exposure, density=1.2)),
                    persist=False,
                    render=True,
                )
                self.assertEqual(len(calls), 1)
                calls.clear()
                session.update_config(
                    replace(session.state.config, exposure=replace(session.state.config.exposure, density=1.3)),
                    persist=True,
                    render=False,
                )
                self.assertEqual(len(calls), 0)
                self.assertTrue(tb.btn_undo.isEnabled() and tb.btn_tool_undo.isEnabled())
                ctrl.config_updated.emit()
                self.assertEqual(len(calls), 1)

                # Multi-selection excluding active frame restores checkable btn_flip_* to active frame's geometry.
                session.state.selected_indices = {1}
                tb.btn_flip_h.setChecked(True)
                tb.flip("horizontal")
                self.assertFalse(tb.btn_flip_h.isChecked())

                # GPU display turn/flip clones off the engine pool once and destroys the clone when superseded or cleared.
                session.state.gpu_enabled, session.state.gpu_viewport_failed = True, ""
                with patch("negpy.desktop.view.canvas.widget.GPUDevice") as mock_dev:
                    mock_dev.get.return_value.is_available = False
                    canvas = ImageCanvas(session.state)
                pool_tex, cloned_tex, next_tex = (GPUTexture.__new__(GPUTexture) for _ in range(3))
                for t in (pool_tex, cloned_tex, next_tex):
                    t.width, t.height, t.view = 64, 64, object()
                cloned_tex.destroy = MagicMock()
                # autospec, so the test fails if GPUTexture loses clone_gpu and the detach silently does nothing.
                with patch.object(GPUTexture, "clone_gpu", autospec=True, return_value=cloned_tex) as clone_gpu:
                    canvas._last_buffer = pool_tex
                    canvas.rotate_display(1)
                    canvas.flip_display(True)
                clone_gpu.assert_called_once_with(pool_tex)
                self.assertIs(canvas._last_buffer, cloned_tex)
                canvas.update_buffer(next_tex, "sRGB")
                cloned_tex.destroy.assert_called_once()

                # Hold-to-compare awaiting edit (_last_buffer is None) still rotates/flips display across D4.
                session.state.compare_before = next_tex
                canvas._last_buffer, canvas.overlay._current_size = None, None
                canvas.gpu_widget._has_drawable_texture = lambda: True
                canvas.gpu_widget.canvas.request_draw = MagicMock()
                canvas.rotate_display(1)
                canvas.flip_display(True)
                canvas.rotate_display(1)
                self.assertEqual((canvas.gpu_widget.display_rotation, canvas.gpu_widget.display_flip_h), (0, True))
            finally:
                session.state.compare_before = None
                for w_obj in (tb, canvas):
                    if w_obj is not None:
                        w_obj.close()
                for val in vars(ctrl).values():
                    if isinstance(val, QTimer):
                        val.stop()
                    elif isinstance(val, QThread) and val.isRunning():
                        val.quit()
                        val.wait()


if __name__ == "__main__":
    unittest.main()


class TestZoomButton(unittest.TestCase):
    def _toolbar_at(self, percent: int) -> ActionToolbar:
        tb = _make_toolbar()
        tb.controller.canvas = MagicMock()
        tb.controller.canvas.current_zoom_percent.return_value = percent
        return tb

    def test_reads_out_the_true_zoom(self):
        tb = self._toolbar_at(65)
        tb._on_zoom_changed(1.0)
        self.assertEqual(tb.btn_zoom.text(), "65%")
        self.assertFalse(tb._ov_original_action.isChecked())

    def test_says_when_hq_is_on(self):
        tb = self._toolbar_at(100)
        tb.session.state.hq_preview = True
        tb._on_zoom_changed(1.0)
        self.assertEqual(tb.btn_zoom.text(), "100% HQ")
        self.assertTrue(tb._ov_original_action.isChecked())

    def test_a_readout_longer_than_its_slot_relays_the_bar(self):
        tb = self._toolbar_at(1600)
        tb.session.state.hq_preview = True
        with unittest.mock.patch.object(tb, "set_available_width") as relayout:
            tb._on_zoom_changed(1.0)
        relayout.assert_called()

    def test_a_preset_sets_that_zoom(self):
        tb = self._toolbar_at(65)
        preset = next(a for a in tb.btn_zoom.choice_menu.actions() if a.text() == "200%")
        preset.trigger()
        tb.controller.canvas.zoom_to_percent.assert_called_once_with(200)

    def test_hq_item_drives_the_controller(self):
        tb = _make_toolbar()
        tb._zoom_hq_action.trigger()
        tb.controller.toggle_hq_preview.assert_called_once()


class TestFrameArrows(unittest.TestCase):
    def test_the_more_menu_steps_through_the_strip_like_the_arrows(self):
        tb = _make_toolbar()
        tb.session.asset_model.actual_to_display.return_value = 1
        tb.session.asset_model.rowCount.return_value = 2
        tb._update_ui_state()
        self.assertEqual((tb._ov_prev_action.isEnabled(), tb._ov_next_action.isEnabled()), (True, False))
        tb._ov_prev_action.trigger()
        tb.session.prev_file.assert_called_once()


class TestViewChooser(unittest.TestCase):
    def _choose(self, tb: ActionToolbar, label: str) -> None:
        next(a for a in tb._source_actions if a.text().startswith(label)).trigger()

    def test_a_peek_drives_the_controller(self):
        tb = _make_toolbar()
        self._choose(tb, "Negative")
        tb.controller.toggle_negative_peek.assert_called_once_with(force=True)

    def test_before_after_turns_compare_on(self):
        tb = _make_toolbar()
        self._choose(tb, "Before / After")
        tb.controller.toggle_compare.assert_called_once()

    def test_print_leaves_whatever_has_the_canvas(self):
        tb = _make_toolbar()
        tb.session.state.compare_mode = True
        tb._sync_view_state()
        self._choose(tb, "Print")
        tb.controller.close_compare.assert_called_once()

        tb.session.state.compare_mode = False
        tb.session.state.negative_peek = True
        tb._sync_view_state()
        self._choose(tb, "Print")
        tb.controller.toggle_negative_peek.assert_called_once_with(force=False)

    def test_the_label_follows_a_peek_started_by_its_key(self):
        tb = _make_toolbar()
        tb.session.state.embedded_peek = True
        tb._sync_view_state()
        self.assertEqual(tb.source_choice.text().strip(), "Embedded")
        tb.controller.toggle_embedded_peek.assert_not_called()

    def test_an_edit_in_the_same_view_sets_no_icon(self):
        """A new icon lays out and repaints the bar."""
        tb = _make_toolbar()
        tb._sync_view_state()
        with patch.object(tb.source_choice, "setIcon") as set_icon:
            tb._sync_view_state()
            set_icon.assert_not_called()
            tb.session.state.embedded_peek = True
            tb._sync_view_state()
            set_icon.assert_called_once()

    def test_a_refused_peek_falls_back_to_print(self):
        """A file with no embedded preview leaves the state off; the chooser must not claim it is on."""
        tb = _make_toolbar()
        self._choose(tb, "Embedded")
        self.assertEqual(tb.source_choice.text().strip(), "Print")
        self.assertEqual(
            [a.text().split("\t")[0] for a in tb._source_actions if a.isChecked()], [tb._source_actions[0].text().split("\t")[0]]
        )

    def test_flat_scan_needs_no_flat_output(self):
        """The peek renders the flat master from any frame, like its key."""
        tb = _make_toolbar()
        tb.session.state.flat_output = False
        tb._sync_view_state()
        flat = next(a for a in tb._source_actions if a.text().startswith("Flat Scan"))
        self.assertTrue(flat.isEnabled())


class TestExportMirror(unittest.TestCase):
    def _mirrored(self):
        tb = _make_toolbar()
        source = QPushButton()
        source.setToolTip("Export the current frame")
        menu = QMenu()
        for text in ("Frame", "Selected", "Roll"):
            menu.addAction(text).setCheckable(True)
        menu.actions()[0].setChecked(True)
        tb.mirror_export(source, menu)
        return tb, source, menu

    def test_clicks_the_panel_button_and_shares_its_scope_menu(self):
        tb, source, menu = self._mirrored()
        clicked = []
        source.clicked.connect(lambda: clicked.append(True))
        tb.btn_export.click()
        tb._ov_export_action.trigger()
        self.assertEqual(clicked, [True, True])
        self.assertEqual(tb._export_menu.actions(), menu.actions())

    def test_the_label_names_the_chosen_scope(self):
        tb, _source, menu = self._mirrored()
        tb.set_available_width(4000)
        self.assertEqual(tb.btn_export.text().strip(), "Export Frame")
        menu.actions()[2].setChecked(True)
        self.assertEqual(tb.btn_export.text().strip(), "Export Roll")
        tb.apply_shortcut_tooltips()
        self.assertTrue(tb._ov_export_action.text().startswith("Export Roll"))
        menu.actions()[1].setChecked(True)
        self.assertEqual(tb.btn_export.text().strip(), "Export Selected")

    def test_only_the_names_that_do_not_fit_go(self):
        tb, _source, _menu = self._mirrored()
        tb.show()
        tb.set_available_width(4000)
        QApplication.processEvents()
        all_names = tb._bar_width()
        for _ in range(3):
            tb.set_available_width(all_names - 1)
            QApplication.processEvents()
            self.assertEqual((tb.btn_export.text().strip(), tb.btn_tools.text().strip()), ("Frame", "Tools"))
            self.assertLess(tb._bar_width(), all_names)

    def test_a_narrow_bar_shortens_the_export_label_before_it_hides_a_button(self):
        tb, _source, menu = self._mirrored()
        tb.set_available_width(4000)
        tb.set_available_width(tb._bar_width() - 1)
        self.assertEqual(tb.btn_export.text().strip(), "Frame")
        self.assertTrue(all(not tb._row_widgets[item].isHidden() for item in tb._item_ids))
        menu.actions()[2].setChecked(True)
        self.assertEqual(tb.btn_export.text().strip(), "Roll")

    def test_follows_the_panel_buttons_state(self):
        tb, source, _menu = self._mirrored()
        source.setEnabled(False)
        source.setToolTip("Export every visible frame")
        self.assertFalse(tb.btn_export.isEnabled())
        self.assertFalse(tb.btn_export_menu.isEnabled())
        self.assertFalse(tb._ov_export_action.isEnabled())
        self.assertEqual(tb.btn_export.toolTip(), "Export every visible frame")

    def test_a_stored_row_gets_export_once_before_overlays(self):
        repo = _repo(["source", "overlays"], added=("tools", "average"))
        self.assertEqual(load_toolbar_items(repo), ["source", "export", "overlays"])

    def test_on_the_stock_row_and_hideable(self):
        self.assertIn("export", DEFAULT_TOOLBAR_IDS)
        self.assertIn("export", TOOLBAR_ITEM_BY_ID)


class TestOverlaysMenu(unittest.TestCase):
    def test_an_overlay_drives_the_controller(self):
        tb = _make_toolbar()
        tb._overlay_actions["clipping_overlay"].trigger()
        tb.controller.toggle_clipping_overlay.assert_called_once_with(force=True)

    def test_state_sync_checks_the_item_and_lights_the_button_without_echo(self):
        tb = _make_toolbar()
        tb.session.state.grain_focuser = True
        tb._sync_view_state()
        self.assertTrue(tb._overlay_actions["grain_focuser"].isChecked())
        self.assertTrue(tb.overlays_menu.isChecked())
        tb.controller.toggle_grain_focuser.assert_not_called()

        tb.session.state.grain_focuser = False
        tb._sync_view_state()
        self.assertFalse(tb.overlays_menu.isChecked())


class TestToolRow(unittest.TestCase):
    def _armed(self, mode: ToolMode) -> ActionToolbar:
        tb = _make_toolbar()
        tb.session.state.active_tool = mode
        tb._sync_tool_row()
        return tb

    def test_arming_a_tool_swaps_the_rows(self):
        tb = self._armed(ToolMode.DUST_PICK)
        self.assertTrue(tb._view_row.isHidden())
        self.assertFalse(tb._tool_row.isHidden())
        self.assertEqual(tb.tool_name.text(), "Heal")
        self.assertIn("dust", tb.tool_hint.text())

    def test_leaving_the_tool_brings_the_view_row_back(self):
        tb = self._armed(ToolMode.STRAIGHTEN)
        tb.session.state.active_tool = ToolMode.NONE
        tb._sync_tool_row()
        self.assertFalse(tb._view_row.isHidden())
        self.assertTrue(tb._tool_row.isHidden())

    def test_every_tool_has_a_row(self):
        from negpy.desktop.view.canvas.toolbar import _TOOL_ROWS

        self.assertEqual(set(_TOOL_ROWS), set(ToolMode) - {ToolMode.NONE})

    def test_clone_asks_for_a_source_first(self):
        tb = _make_toolbar()
        tb.session.state.active_tool = ToolMode.CLONE
        tb.session.state.clone_picking = True
        tb._sync_tool_row()
        self.assertIn("pick the area to copy from", tb.tool_hint.text())

    def test_done_finishes_the_draft_then_leaves(self):
        tb = self._armed(ToolMode.SCRATCH_PICK)
        tb.controller.canvas = MagicMock()
        tb.btn_tool_done.click()
        tb.controller.canvas.overlay.finish_in_progress.assert_called_once()
        tb.controller.cancel_active_tool.assert_called_once()

    def test_the_slider_mirrors_the_sidebar_both_ways(self):
        from negpy.desktop.view.widgets.sliders import CompactSlider

        source = CompactSlider("Brush Size", 1, 50, 10, step=1)
        source.setValue(10)
        tb = _make_toolbar()
        with unittest.mock.patch.object(tb, "_find_widget", side_effect=lambda path: source if path.endswith("slider") else None):
            tb.session.state.active_tool = ToolMode.DUST_PICK
            tb._sync_tool_row()
        mirror = tb._tool_slider
        self.assertEqual(mirror.value(), 10)

        source.mirror_value(20, commit=False)
        self.assertEqual(mirror.value(), 20)
        mirror.valueChanged.emit(30.0)
        self.assertEqual(source.value(), 30)

        tb.session.state.active_tool = ToolMode.NONE
        tb._sync_tool_row()
        self.assertIsNone(tb._tool_slider)
        source.mirror_value(25, commit=False)  # a dropped mirror is no longer connected

    def test_the_slider_follows_a_panel_resync(self):
        from PyQt6.QtCore import QObject, pyqtSignal

        from negpy.desktop.view.widgets.sliders import CompactSlider

        class Panel(QObject):
            modified_synced = pyqtSignal()

        source, panel = CompactSlider("Fine Rotation", -5, 5, 0, step=0.01), Panel()
        source.setValue(2.81)
        tb = _make_toolbar()
        found = {"controls_panel": panel}
        with unittest.mock.patch.object(
            tb, "_find_widget", side_effect=lambda path: found.get(path, source if path.endswith("slider") else None)
        ):
            tb.session.state.active_tool = ToolMode.STRAIGHTEN
            tb._sync_tool_row()
            source.setValue(0.0)
            panel.modified_synced.emit()
            self.assertEqual(tb._tool_slider.value(), 0.0)
            tb.session.state.active_tool = ToolMode.NONE
            tb._sync_tool_row()
            panel.modified_synced.emit()

    def test_a_narrow_canvas_drops_the_hint_before_done(self):
        tb = self._armed(ToolMode.KEYSTONE_LINES)
        tb.show()
        QApplication.processEvents()
        tb.set_available_width(320)
        QApplication.processEvents()
        self.assertTrue(tb.tool_hint.isHidden())
        self.assertFalse(tb.btn_tool_done.isHidden())


class TestModes(unittest.TestCase):
    def _with_roll_row(self):
        from PyQt6.QtWidgets import QPushButton, QWidget

        tb = _make_toolbar()
        row = QWidget()
        row.button = QPushButton(row)
        tb.set_roll_row(row)
        return tb, row

    def test_roll_mode_swaps_the_photo_row_for_the_strip_row_and_is_saved(self):
        tb, row = self._with_roll_row()
        self.assertFalse(tb._view_row.isHidden())
        self.assertTrue(row.isHidden())

        tb.mode_switch.setCurrentIndex(1)

        self.assertEqual(tb.mode(), "roll")
        self.assertTrue(tb._view_row.isHidden())
        self.assertFalse(row.isHidden())
        tb.session.repo.save_global_setting.assert_called_with("toolbar_mode", "roll")

    def test_the_search_gives_back_the_row_it_replaced(self):
        tb, _row = self._with_roll_row()
        tb.set_mode("roll", for_search=True)
        tb.set_mode("roll", for_search=True)
        self.assertEqual(tb.mode(), "roll")
        tb.leave_search_mode()
        self.assertEqual(tb.mode(), "photo")
        tb.session.repo.save_global_setting.assert_called_with("toolbar_mode", "photo")

        # Already in the Roll row, or switched there by hand since: the row stays.
        tb.set_mode("roll")
        tb.set_mode("roll", for_search=True)
        tb.leave_search_mode()
        self.assertEqual(tb.mode(), "roll")
        tb.set_mode("photo")
        tb.set_mode("roll", for_search=True)
        tb.toggle_mode()
        tb.toggle_mode()
        tb.leave_search_mode()
        self.assertEqual(tb.mode(), "roll")
        tb.set_mode("photo")
        tb.set_mode("roll", for_search=True)
        tb.keep_search_mode()
        tb.leave_search_mode()
        self.assertEqual(tb.mode(), "roll")

    def test_an_armed_tool_outranks_the_roll_row(self):
        tb, row = self._with_roll_row()
        tb.set_mode("roll")
        tb.session.state.active_tool = ToolMode.DUST_PICK
        tb._sync_tool_row()
        self.assertTrue(row.isHidden())
        self.assertFalse(tb._tool_row.isHidden())

        tb.session.state.active_tool = ToolMode.NONE
        tb._sync_tool_row()
        self.assertFalse(row.isHidden())
        self.assertTrue(tb._view_row.isHidden())

    def test_the_light_table_swaps_the_photo_row_for_its_own(self):
        tb, row = self._with_roll_row()
        tb.set_light_table(True)
        self.assertTrue(tb._view_row.isHidden())
        self.assertFalse(tb._light_table_row.isHidden())

        tb.set_mode("roll")
        self.assertTrue(tb._light_table_row.isHidden())
        self.assertFalse(row.isHidden())

        tb.set_mode("photo")
        tb.set_light_table(False)
        self.assertFalse(tb._view_row.isHidden())
        self.assertTrue(tb._light_table_row.isHidden())

    def test_a_narrow_bar_folds_the_count_names_turns_and_crop_and_keeps_triage(self):
        tb = _make_toolbar()
        tb.set_light_table(True)
        tb.show()
        tb.set_available_width(2000)
        QApplication.processEvents()
        self.assertFalse(tb.selection_count.isHidden())
        self.assertFalse(tb.btn_lt_export.isHidden())
        self.assertEqual(tb.btn_lt_keep.text().strip(), "Keep")

        tb.set_available_width(320)
        QApplication.processEvents()
        self.assertTrue(tb.selection_count.isHidden())
        self.assertTrue(tb.btn_lt_export.isHidden())
        self.assertEqual(tb.btn_lt_keep.text(), "")
        for widget in (tb.btn_lt_keep, tb.btn_lt_reject, tb.btn_lt_more, tb.frames_per_row):
            self.assertFalse(widget.isHidden())
        self.assertGreaterEqual(tb.frames_per_row.slider.width(), tb.frames_per_row.slider.minimumWidth())
        tb.hide()

    def test_the_light_table_row_acts_on_the_selection(self):
        tb = _make_toolbar()
        state = tb.session.state
        state.uploaded_files = [{"hash": "a", "keeper": True}, {"hash": "b", "keeper": True}, {"hash": "c", "excluded": True}]
        state.selected_indices = [0, 1]
        state.selected_file_idx = 0
        tb.set_light_table(True)

        self.assertEqual(tb.selection_count.text(), "2 frames")
        self.assertTrue(tb.btn_lt_keep.isChecked())
        self.assertFalse(tb.btn_lt_reject.isChecked())

        tb.btn_lt_reject.click()
        tb.session.toggle_mark.assert_called_once_with("excluded")
        tb.btn_lt_auto_crop.click()
        tb.controller.request_batch_auto_crop.assert_called_once_with(assets=state.uploaded_files[:2])
        on_table = tb.btn_lt_reject.parentWidget().findChildren(QAbstractButton)
        (orient,) = [b for b, text, _keys in tb._shortcut_tips if text == "Auto Orient" and b in on_table]
        orient.click()
        tb.controller.request_batch_auto_orient.assert_called_once_with(assets=state.uploaded_files[:2])
        tb.btn_lt_export.click()
        tb.controller.request_export_selected.assert_called_once()

    def test_selected_opens_the_film_strips_frame_menu_for_the_selection_of_now(self):
        from negpy.desktop.view.main_window import MainWindow

        tb = _make_toolbar()
        win = MagicMock(spec=MainWindow)
        win.file_browser = MagicMock()
        menus = [QMenu(), QMenu()]
        menus[0].addAction("Reset Settings")
        menus[1].addAction("Reset 2 Frames…")
        win.file_browser.build_frame_menu.side_effect = menus
        self.assertEqual(tb.btn_lt_more.text(), "Selected")
        with patch.object(tb, "window", return_value=win):
            for label in ("Reset Settings", "Reset 2 Frames…"):
                tb.btn_lt_more.choice_menu.aboutToShow.emit()
                self.assertEqual([a.text() for a in tb.btn_lt_more.choice_menu.actions()], [label])

    def test_a_mixed_selection_leaves_keep_unchecked(self):
        tb = _make_toolbar()
        state = tb.session.state
        state.uploaded_files = [{"hash": "a", "keeper": True}, {"hash": "b"}]
        state.selected_indices = [0, 1]
        tb.set_light_table(True)
        self.assertFalse(tb.btn_lt_keep.isChecked())

    def test_frames_per_row_follows_the_table_without_emitting(self):
        tb = _make_toolbar()
        emitted = []
        tb.frames_per_row.valueChanged.connect(emitted.append)
        tb.set_frames_per_row(6, 2, 5, 10)
        QApplication.processEvents()
        slider = tb.frames_per_row
        self.assertEqual((slider.value(), slider._min, slider.default_value(), slider._max), (6, 2, 5, 10))
        self.assertEqual(emitted, [])

    def test_the_plus_of_frames_per_row_is_where_the_frames_grow(self):
        tb = _make_toolbar()
        tb.set_frames_per_row(6, 2, 5, 10)
        track = tb.frames_per_row.slider
        track.resize(200, track.HEIGHT)
        self.assertTrue(track.plus_right)
        track.press_at(track.width() - 4, Qt.KeyboardModifier.NoModifier)
        track.release()
        self.assertEqual(tb.frames_per_row.value(), 5)
        self.assertIsNone(track.tip_at(QPoint(track.width() - 4, 5)), "the row's tip says it")

    def test_the_saved_mode_comes_back(self):
        controller = _make_toolbar().controller
        controller.session.repo.get_global_setting.side_effect = lambda key, default=None: "roll" if key == "toolbar_mode" else default
        tb = ActionToolbar(controller)
        self.assertEqual(tb.mode(), "roll")
        self.assertEqual(tb.mode_switch.currentIndex(), 1)

    def test_reveal_switches_to_the_row_holding_the_control(self):
        tb, row = self._with_roll_row()
        tb.reveal(row.button)
        self.assertEqual(tb.mode(), "roll")
        tb.reveal(tb.btn_tools)
        self.assertEqual(tb.mode(), "photo")


class TestToolsMenu(unittest.TestCase):
    def _items(self, menu):
        from PyQt6.QtWidgets import QWidgetAction

        return [a for a in menu.actions() if not a.isSeparator() and not isinstance(a, QWidgetAction)]

    def test_every_menu_tool_has_a_row_and_a_registry_action(self):
        from negpy.desktop.view.canvas.toolbar import _CANVAS_TOOLS, _TOOL_ROWS
        from negpy.desktop.view.shortcut_registry import REGISTRY

        tools = [spec for spec in _CANVAS_TOOLS if not isinstance(spec, str)]
        self.assertEqual({mode for mode, _a, _p in tools}, set(_TOOL_ROWS) - {ToolMode.ZONE_PLACE})
        for _mode, action_id, _path in tools:
            self.assertIn(action_id, REGISTRY)
        self.assertIn("open_tools_menu", REGISTRY)

    def test_the_menu_is_grouped_under_panel_section_titles(self):
        from PyQt6.QtWidgets import QWidgetAction

        tb = _make_toolbar()
        headers = [a.defaultWidget().text() for a in tb.btn_tools.choice_menu.actions() if isinstance(a, QWidgetAction)]
        self.assertEqual(headers, ["CROP", "STRAIGHTEN", "METERING", "FILTRATION", "DODGE & BURN", "RETOUCH"])

    def test_tools_is_on_the_stock_row_and_collapses(self):
        from negpy.desktop.view.canvas.toolbar import _COLLAPSE_ORDER

        self.assertIn("tools", DEFAULT_TOOLBAR_IDS)
        self.assertIn(("tools",), _COLLAPSE_ORDER)

    def test_an_item_runs_the_tools_shortcut_action(self):
        tb = _make_toolbar()
        with unittest.mock.patch.object(tb, "_arm_tool") as arm:
            heal = next(a for a in self._items(tb.btn_tools.choice_menu) if a.text().startswith("Heal"))
            heal.trigger()
        arm.assert_called_once_with("pick_dust")

    def test_a_gated_tool_and_the_armed_tool_are_grayed_out(self):
        from PyQt6.QtWidgets import QPushButton

        tb = _make_toolbar()
        disabled = QPushButton()
        disabled.setEnabled(False)
        tb.session.state.active_tool = ToolMode.CROP_MANUAL
        with unittest.mock.patch.object(
            tb, "_find_widget", side_effect=lambda path: disabled if path.endswith("clone_btn") else QPushButton()
        ):
            tb.tool_name.choice_menu.aboutToShow.emit()
        enabled = {a.text().split()[0]: a.isEnabled() for a in self._items(tb.tool_name.choice_menu)}
        self.assertFalse(enabled["Clone"])
        self.assertFalse(enabled["Crop"])
        self.assertTrue(enabled["Heal"])

    def test_the_overflow_menu_carries_the_tools(self):
        tb = _make_toolbar()
        submenu = next(a.menu() for a in tb.btn_overflow.menu().actions() if a.menu() is not None and a.text() == "Tools")
        self.assertEqual(len(self._items(submenu)), len(self._items(tb.btn_tools.choice_menu)))


class TestZoneRow(unittest.TestCase):
    def _rows(self, tb: ActionToolbar) -> tuple[bool, bool, bool]:
        return (not tb._view_row.isHidden(), not tb._tool_row.isHidden(), not tb._zone_row.isHidden())

    def test_zone_overlay_swaps_in_its_row_and_an_armed_tool_outranks_it(self):
        tb = _make_toolbar()
        state = tb.session.state
        state.zones_overlay = True
        tb._sync_tool_row()
        self.assertEqual(self._rows(tb), (False, False, True))
        self.assertEqual(tb.zone_style.currentData(), "false_color")

        state.active_tool = ToolMode.CROP_MANUAL
        tb._sync_tool_row()
        self.assertEqual(self._rows(tb), (False, True, False))

        state.active_tool = ToolMode.NONE
        state.zones_overlay = False
        tb._sync_tool_row()
        self.assertEqual(self._rows(tb), (True, False, False))

    def test_zone_row_closes_and_switches_the_look(self):
        tb = _make_toolbar()
        tb.btn_zone_close.click()
        tb.controller.toggle_zones_overlay.assert_called_with(force=False)
        tb.zone_style.setCurrentIndex(1)
        tb.controller.set_zones_style.assert_called_with("zone_map")
        tb.zone_style.setCurrentIndex(2)
        tb.controller.set_zones_style.assert_called_with("grid")

    def test_a_narrow_canvas_drops_the_name_then_the_readout(self):
        tb = _make_toolbar()
        tb.session.state.zones_overlay = True
        tb._sync_tool_row()
        tb.show()
        QApplication.processEvents()
        tb.set_available_width(4000)
        legend_w, bar_w = tb.zone_legend.width(), tb._bar_width()
        self.assertFalse(tb._zone_label.isHidden())
        tb.set_available_width(bar_w - 1)
        self.assertTrue(tb._zone_label.isHidden())
        self.assertEqual(tb.zone_legend.width(), legend_w)
        self.assertLess(tb._bar_width(), bar_w)
        tb.set_available_width(320)
        self.assertLess(tb.zone_legend.width(), legend_w)
        self.assertFalse(tb.btn_zone_close.isHidden())

    def test_legend_hover_highlights_whatever_the_strip_setting(self):
        tb = _make_toolbar()
        tb.zone_legend.zone_hovered.emit(6)
        tb.controller.highlight_zone.assert_called_with(6)


class TestProofRow(unittest.TestCase):
    def _rows(self, tb: ActionToolbar) -> tuple[bool, bool, bool, bool]:
        rows = (tb._view_row, tb._tool_row, tb._proof_row, tb._zone_row)
        return tuple(not row.isHidden() for row in rows)

    def _proof_up(self, kind=ProofKind.TONE, **fields) -> ActionToolbar:
        tb = _make_toolbar()
        tb.set_available_width(5000)
        cells = [ProofCell("Ektacolor", (0, 0), ExposureConfig())]
        tb.session.state.proof = ProofSession(kind, cells=cells, **fields)
        tb._sync_tool_row()
        return tb

    def test_a_proof_swaps_in_its_row_and_an_armed_tool_outranks_it(self):
        tb = self._proof_up()
        self.assertEqual(self._rows(tb), (False, False, True, False))
        tb.session.state.zones_overlay = True
        tb._sync_tool_row()
        self.assertEqual(self._rows(tb), (False, False, True, False))
        tb.session.state.active_tool = ToolMode.CROP_MANUAL
        tb._sync_tool_row()
        self.assertEqual(self._rows(tb), (False, True, False, False))

    def test_each_proof_shows_only_the_controls_it_has(self):
        shown = {}
        for kind in ProofKind:
            tb = self._proof_up(kind)
            shown[kind] = tuple(not w.isHidden() for w in (tb.proof_step, tb.proof_region, tb.btn_proof_routing, tb.btn_proof_skip))
        self.assertEqual(
            shown,
            {
                ProofKind.TONE: (True, False, False, False),
                ProofKind.COLOR: (True, True, False, False),
                ProofKind.PAPER: (False, False, False, False),
                ProofKind.PICK: (True, False, True, True),
            },
        )

    def test_each_proof_paints_its_row(self):
        for kind in ProofKind:
            with self.subTest(kind), patch("sys.excepthook") as hook:  # Qt aborts on an unhandled paint error
                self._proof_up(kind)._proof_row.grab()
                hook.assert_not_called()

    def test_the_row_shows_the_session_and_does_not_write_it_back(self):
        tb = self._proof_up(ProofKind.COLOR, step=2, region=1)
        self.assertEqual((tb.proof_step.currentIndex(), tb.proof_region.currentIndex()), (2, 1))
        self.assertTrue(tb.proof_title.isHidden(), "the center carries its name in the view")
        self.assertFalse(tb.btn_proof_undo.isEnabled())
        tb.controller.set_proof_step.assert_not_called()
        tb.controller.set_proof_region.assert_not_called()

    def test_cancel_comes_before_keep_as_in_a_dialog(self):
        tb = self._proof_up(ProofKind.PICK)
        self.assertEqual([tb.btn_proof_cancel.text(), tb.btn_proof_keep.text().strip()], ["Cancel", "Keep"])
        layout = tb._proof_row.layout()
        self.assertLess(layout.indexOf(tb.btn_proof_cancel), layout.indexOf(tb.btn_proof_keep))
        self.assertEqual(layout.indexOf(tb.btn_proof_keep), layout.count() - 1)

    def test_a_narrow_bar_keeps_the_exits_and_a_wide_one_brings_the_rest_back(self):
        tb = self._proof_up(ProofKind.COLOR)
        full = tb._bar_width()
        tb.set_available_width(full - 1)
        self.assertTrue(tb.proof_name.isHidden())
        self.assertFalse(tb.proof_step.isHidden())
        tb.set_available_width(1)
        self.assertTrue(tb.proof_step.isHidden() and tb.proof_region.isHidden())
        for exit_ in (tb.btn_proof_undo, tb.btn_proof_keep, tb.btn_proof_cancel):
            self.assertFalse(exit_.isHidden())
        tb.set_available_width(full)
        self.assertFalse(tb.proof_name.isHidden() or tb.proof_region.isHidden())
        self.assertTrue(tb.btn_proof_routing.isHidden())

    def test_skip_gives_way_before_the_step_which_has_no_other_place(self):
        tb = self._proof_up(ProofKind.PICK, title="Round 1")
        width = tb._bar_width()
        while tb.btn_proof_skip.isVisibleTo(tb):
            width -= 10
            tb.set_available_width(width)
        self.assertTrue(tb.proof_step.isVisibleTo(tb))

    def test_a_click_on_the_row_leaves_the_keys_with_the_view(self):
        tb = self._proof_up()
        for btn in (tb.btn_proof_routing, tb.btn_proof_undo, tb.btn_proof_skip, tb.btn_proof_keep, tb.btn_proof_cancel):
            self.assertEqual(btn.focusPolicy(), Qt.FocusPolicy.NoFocus)

    def test_the_row_drives_the_session(self):
        tb = self._proof_up(ProofKind.COLOR, step=1, region=0)
        tb.proof_step.setCurrentIndex(0)
        tb.controller.set_proof_step.assert_called_once_with(0)
        tb.proof_region.setCurrentIndex(2)
        tb.controller.set_proof_region.assert_called_once_with(2)
        tb.btn_proof_keep.click()
        tb.controller.keep_proof.assert_called_once_with()
        tb.btn_proof_cancel.click()
        tb.controller.cancel_proof.assert_called_once_with()
        tb.btn_proof_skip.click()
        tb.controller.skip_proof_round.assert_called_once_with()
        asked: list = []
        tb.custom_routing_requested.connect(lambda: asked.append(True))
        tb.btn_proof_routing.click()
        self.assertEqual(asked, [True])


def _shown(tb: ActionToolbar, width: int = 1600) -> ActionToolbar:
    tb.resize(width, tb.sizeHint().height())
    tb.show()
    tb.set_available_width(width)
    QApplication.processEvents()
    return tb


def test_the_bar_has_one_track_for_the_photo_and_one_for_the_window():
    from PyQt6.QtCore import QPoint, QRect
    from PyQt6.QtWidgets import QAbstractButton

    tb = _shown(_make_toolbar())
    tracks, dividers = tb._tracks()

    def rect(w):
        return QRect(w.mapTo(tb, QPoint(0, 0)), w.size())

    photo, window = tracks
    assert all(photo.contains(rect(b)) for b in tb._view_row.findChildren(QAbstractButton) if b.isVisible())
    assert window.contains(rect(tb.btn_overflow)) and window.contains(rect(tb.btn_light_table))
    assert not any(t.intersects(rect(tb.mode_switch)) for t in tracks)
    assert dividers and all(photo.intersects(d) or window.intersects(d) for d in dividers)
    assert tb.btn_tools.isFlat() and not tb.btn_tool_done.isFlat()
    tb.close()


@pytest.mark.parametrize("width", [760, 1400, 2000])
def test_the_photo_tools_sit_at_the_right_and_the_mode_switch_never_moves(width):
    from PyQt6.QtCore import QPoint
    from PyQt6.QtWidgets import QLineEdit

    tb = _make_toolbar()
    tb.set_roll_row(QLineEdit())
    _shown(tb, width)

    def span(w):
        left = w.mapTo(tb, QPoint(0, 0)).x()
        return left, left + w.width()

    switch = tb.mode_switch.mapTo(tb, QPoint(0, 0))
    assert 0 <= span(tb.btn_light_table)[0] - span(tb._view_row)[1] <= 20

    tb.set_mode("roll")
    QApplication.processEvents()
    assert tb.mode_switch.mapTo(tb, QPoint(0, 0)) == switch
    assert tb._roll_row.width() == tb._rows.width(), "the filter box takes all the room"
    tb.close()


def test_the_bar_reads_on_every_canvas_background():
    from negpy.desktop.view.canvas.toolbar import CANVAS_COLORS
    from negpy.desktop.view.styles.templates import bar_inks, contrast

    tb = _shown(_make_toolbar())
    for ground, *_ in CANVAS_COLORS:
        inks = bar_inks(ground)
        assert contrast(inks.ink, inks.track) >= 4.5 and contrast(inks.dim, inks.track) >= 4.5, ground
        tb.set_ground(ground)
        image = tb.grab().toImage()
        for track in tb._tracks()[0]:
            y = track.center().y()
            assert image.pixelColor(track.left() - 1, y).name() == inks.track
            assert image.pixelColor(track.left() - 4, y).name() == ground.lower()
        icon = tb.btn_overflow.icon().pixmap(18, 18).toImage()
        assert inks.ink.lower() in {icon.pixelColor(x, 9).name() for x in range(18) if icon.pixelColor(x, 9).alpha() == 255}
    tb.close()


def test_a_dialog_of_the_bar_keeps_the_panel_colors():
    """A dialog inherits its parent's style sheet, and the canvas background does not reach it."""
    from PyQt6.QtWidgets import QDialog, QHBoxLayout

    from negpy.desktop.view.styles.templates import hint_label
    from negpy.desktop.view.styles.theme import THEME

    tb = _make_toolbar()
    dialog = QDialog(tb)
    label, button = hint_label("text"), QPushButton("text")
    row = QHBoxLayout(dialog)
    row.addWidget(label)
    row.addWidget(button)
    looks = []
    for ground in (THEME.canvas_bg_black, THEME.canvas_bg_white):
        tb.set_ground(ground)
        for widget in (label, button):
            widget.ensurePolished()
        looks.append([w.palette().color(w.foregroundRole()).name() for w in (label, button)])
    assert looks[0] == looks[1]


def test_the_average_peek_shows_its_row_and_right_click_turns_every_average_on(qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    tb = _make_toolbar()
    state = tb.session.state
    state.average_peek = True
    state.average_peek_axes = {"use_luma_average": True, "use_color_average": False, "use_cast_average": False}
    state.config.process.process_mode = "B&W Negative"
    tb.controller.session.repo = MagicMock()
    with patch("negpy.desktop.view.canvas.toolbar.rolls.frame_saved_baseline", return_value=None):
        tb._sync_tool_row()

    assert not tb._average_row.isHidden()
    assert tb._average_toggles["use_luma_average"].isChecked()
    assert not tb._average_toggles["use_color_average"].isChecked()
    QTest.mouseClick(tb._average_toggles["use_color_average"], Qt.MouseButton.RightButton)
    tb.controller.set_average_peek_axes.assert_called_with(use_luma_average=True, use_color_average=True)


def test_the_average_row_says_what_the_frame_has_applied(qapp):
    """The toggles show what Apply gives; the hint says what the frame prints with now."""
    from dataclasses import replace

    tb = _make_toolbar()
    state = tb.session.state
    state.average_peek = True
    state.average_peek_axes = {"use_luma_average": True, "use_color_average": True, "use_cast_average": False}
    state.config.process = WorkspaceConfig().process
    tb.controller.average_scopes.return_value = {}
    with patch("negpy.desktop.view.canvas.toolbar.rolls.frame_saved_baseline", return_value=None):
        tb._sync_tool_row()
        assert tb.average_hint.text() == "Applied: none"
        state.config.process = replace(state.config.process, use_luma_average=True)
        tb._sync_tool_row()
    assert tb.average_hint.text() == "Applied: Luma"


def _open_row(name: str) -> ActionToolbar:
    tb = _make_toolbar()
    state = tb.session.state
    if name == "table":
        tb.set_light_table(True)
    elif name == "tool":
        state.active_tool = ToolMode.KEYSTONE_LINES
    elif name == "zones":
        state.zones_overlay = True
    elif name == "proof":
        state.proof = ProofSession(ProofKind.COLOR, cells=[ProofCell("Ektacolor", (0, 0), ExposureConfig())])
    elif name == "average":
        state.average_peek = True
        state.average_peek_axes = {"use_luma_average": True, "use_color_average": True, "use_cast_average": False}
        state.config.process = WorkspaceConfig().process
    with patch("negpy.desktop.view.canvas.toolbar.rolls.frame_saved_baseline", return_value=None):
        tb._sync_tool_row()
    tb.show()
    return tb


@pytest.mark.parametrize("name", ["photo", "tool", "proof", "zones", "average", "table"])
def test_a_row_leaves_a_place_to_move_the_window_by(qapp, name):
    tb = _open_row(name)
    controls = (QAbstractButton, QLabel, SegmentedChoice)

    def empty_before_the_row():
        row = next(row for row in tb._folded_rows if not row.isHidden())
        starts = [w.mapTo(tb, QPoint(0, 0)).x() for w in row.findChildren(QWidget) if isinstance(w, controls) and w.isVisibleTo(tb)]
        buttons_end = tb.layout().contentsMargins().left()
        return min(starts, default=tb.width()) - (buttons_end if tb.mode_switch.isHidden() else tb.mode_switch.geometry().right() + 1)

    tb.set_title_bar_room(74, moves_window=True)
    gaps, given_up = [], 0
    for width in (*range(1600, 400, -7), 1600):
        tb.resize(width, tb.height())
        tb.set_available_width(width)
        needed = tb._bar_width()
        if tb._view_row.layout().contentsMargins().left() == 0:
            given_up += 1
            assert tb.mode_switch.isHidden() and needed + 40 > width, "the row still had room for it"
        elif needed <= width:
            gaps.append(empty_before_the_row())
    assert len(gaps) > 50 and min(gaps) >= 40
    assert (given_up > 0) == (name != "photo"), "a row that is too wide takes the place"


def test_a_fold_asked_for_in_the_middle_of_another_waits(qapp):
    tb = _open_row("tool")
    tb.set_available_width(1)
    narrow = tb._bar_width()

    class Asks(QObject):
        left = 1

        def eventFilter(self, obj, event):
            if event.type() == QEvent.Type.Show and self.left:
                self.left -= 1
                tb._relayout()
            return False

    asks = Asks()
    tb.mode_switch.installEventFilter(asks)
    tb.set_available_width(narrow + 10)
    assert asks.left == 0 and tb.mode_switch.isHidden()


def test_a_fold_that_always_asks_for_another_ends(qapp):
    tb = _open_row("tool")
    with patch.object(tb, "_fold", side_effect=lambda _w: tb._relayout()) as fold:
        tb.set_available_width(500)
        assert fold.call_count == 3
    tb.set_available_width(4000)
    assert tb.tool_hint.isVisibleTo(tb)


def test_a_folded_mode_switch_gives_its_focus_to_no_button(qapp):
    tb = _open_row("tool")
    tb.set_available_width(4000)
    tb.mode_switch.setFocus()
    assert tb.focusWidget() is tb.mode_switch
    tb.set_available_width(1)
    assert tb.mode_switch.isHidden() and tb.focusWidget() is None


def _visible(tb: ActionToolbar) -> list[QWidget]:
    return [w for w in tb.findChildren(QWidget) if w.isVisibleTo(tb)]


@pytest.mark.parametrize("name", ["tool", "proof", "zones", "average", "table"])
def test_a_row_with_its_own_way_out_drops_the_mode_switch_last(qapp, name):
    tb = _open_row(name)
    tb.set_available_width(4000)
    folds = []
    while True:
        shown = _visible(tb)
        if not folds or shown != folds[-1]:
            folds.append(shown)
        width = tb._bar_width()
        tb.set_available_width(width - 1)
        if tb._bar_width() == width:
            break
    assert len(folds) > 2
    assert all(tb.mode_switch in shown for shown in folds[:-1]) and tb.mode_switch not in folds[-1]
    tb.set_available_width(4000)
    assert not tb.mode_switch.isHidden()


def _sync_row(tb: ActionToolbar) -> None:
    with patch("negpy.desktop.view.canvas.toolbar.rolls.frame_saved_baseline", return_value=None):
        tb._sync_tool_row()


def _assert_folded_for_its_width(tb: ActionToolbar) -> None:
    shown = _visible(tb)
    tb.set_available_width(tb._available_width)
    assert shown == _visible(tb)


def test_a_row_folds_again_when_the_tool_in_it_changes(qapp):
    tb = _open_row("tool")
    state = tb.session.state
    steps = [(tool, False) for tool in (ToolMode.WB_PICK, ToolMode.CROP_MANUAL, ToolMode.CLONE, ToolMode.WB_PICK)]
    steps.insert(3, (ToolMode.CLONE, True))
    folds = set()
    for available in range(300, 1100, 20):
        tb.set_available_width(available)
        for state.active_tool, state.clone_picking in steps:
            _sync_row(tb)
            _assert_folded_for_its_width(tb)
            folds.add((tb.tool_hint.isHidden(), tb.mode_switch.isHidden()))
    assert folds == {(False, False), (True, False), (True, True)}


def test_the_average_row_folds_again_when_its_text_changes(qapp):
    tb = _open_row("average")
    process = tb.session.state.config.process
    for available in range(300, 1100, 20):
        tb.set_available_width(available)
        for applied in (True, False):
            tb.session.state.config.process = replace(process, use_luma_average=applied, use_color_average=applied)
            _sync_row(tb)
            _assert_folded_for_its_width(tb)


def test_the_light_table_row_folds_again_when_the_selection_grows(qapp):
    tb = _open_row("table")
    for available in range(300, 1300, 10):
        tb.set_available_width(available)
        for count in (1, 1240, 1):
            with patch.object(tb, "_selected_frames", return_value=[{}] * count):
                tb._sync_light_table_row()
            _assert_folded_for_its_width(tb)


@pytest.mark.parametrize("mode", ["photo", "roll"])
def test_the_photo_and_the_roll_row_keep_the_mode_switch(qapp, mode):
    tb = _open_row("zones")
    tb.set_available_width(1)
    assert tb.mode_switch.isHidden()
    tb.set_mode(mode)
    tb.session.state.zones_overlay = False
    tb._sync_tool_row()
    assert not tb.mode_switch.isHidden()
    tb.set_available_width(1)
    assert not tb.mode_switch.isHidden()


def _average_toolbar(baseline):
    tb = _make_toolbar()
    process = WorkspaceConfig().process
    tb.session.state.config.process = process
    tb.session.state.active_roll_id = "r1"
    tb.session.state.current_file_hash = "h1"
    tb.controller.measuring_baseline.return_value = False
    with patch("negpy.desktop.view.canvas.toolbar.rolls.frame_saved_baseline", return_value=baseline):
        tb._sync_average_button()
    return tb


def test_the_average_row_offers_scene_or_roll_on_a_scene_frame(qapp):
    tb = _make_toolbar()
    state = tb.session.state
    state.average_peek = True
    state.average_peek_scope = None
    state.average_peek_axes = {"use_luma_average": True, "use_color_average": True, "use_cast_average": False}
    state.config.process = WorkspaceConfig().process
    tb.controller.average_scopes.return_value = {"scene": "Scene “Woods”", "roll": "Roll “Portra”"}
    with patch("negpy.desktop.view.canvas.toolbar.rolls.frame_saved_baseline", return_value=None):
        tb._sync_tool_row()

    assert not tb.average_scope.isHidden()
    tb.average_scope.setCurrentIndex(1)
    tb.controller.set_average_peek_scope.assert_called_with("roll")


def test_the_bar_average_button_waits_for_a_roll_baseline(qapp):
    tb = _average_toolbar(None)
    assert not tb.btn_average.isEnabled()
    assert "No average" in tb.btn_average.toolTip()


def test_the_bar_average_button_sets_its_icon_when_the_warning_changes(qapp):
    from negpy.desktop.view.styles.theme import THEME

    tb = _average_toolbar(None)
    with patch.object(tb.btn_average, "setIcon") as set_icon:
        for outlier, calls in ((False, 0), (True, 1), (True, 1), (False, 2), (False, 2)):
            with patch.object(tb, "_average_outlier", return_value=outlier):
                tb._sync_average_button()
            assert set_icon.call_count == calls
        with patch.object(tb, "_average_outlier", return_value=True):
            colors = []
            for ground in (THEME.canvas_bg_black, THEME.canvas_bg_white, THEME.canvas_bg_white):
                tb.set_ground(ground)
                colors.append(tb._average_warning)
        assert set_icon.call_count == 4 and colors[0] != colors[1]


def test_the_bar_average_button_opens_the_row_and_right_click_writes_all(qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    baseline = ({"floors": (0.0,) * 3, "ceils": (1.0,) * 3, "axis": None, "outliers": ()}, "roll:r1")
    tb = _average_toolbar(baseline)
    assert tb.btn_average.isEnabled()
    assert not tb.btn_average.isChecked()
    with patch("negpy.desktop.view.canvas.toolbar.rolls.frame_saved_baseline", return_value=baseline):
        tb.btn_average.click()
        tb.controller.toggle_average_peek.assert_called_once_with(force=True)
        assert not tb.btn_average.isChecked()
        QTest.mouseClick(tb.btn_average, Qt.MouseButton.RightButton)
    # Cast waits for a neutral axis, so right-click leaves it out.
    tb.controller.set_roll_average.assert_called_with(use_luma_average=True, use_color_average=True)
