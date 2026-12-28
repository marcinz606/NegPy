import pytest
from PyQt6.QtCore import QPoint
from PyQt6.QtWidgets import QApplication

from negpy.desktop.view.widgets import segmented_choice
from negpy.desktop.view.widgets.segmented_choice import MenuButton

_CHOICES = (("fa5s.globe", "Global"), ("fa5s.moon", "Shadows"), ("fa5s.sun", "Highlights"))


def test_toggle_menu_button_is_checked_while_any_option_is_on(qapp):
    from negpy.desktop.view.widgets.segmented_choice import ToggleMenuButton

    btn = ToggleMenuButton("fa5s.magic", "Auto", "tip")
    a = btn.add_toggle("A", "a")
    b = btn.add_toggle("B", "b")
    assert not btn.isChecked()

    a.trigger()
    assert btn.isChecked()
    b.trigger()
    a.trigger()
    assert btn.isChecked()
    b.trigger()
    assert not btn.isChecked()

    btn.nextCheckState()  # what a click runs besides opening the menu
    assert not btn.isChecked()


def test_a_right_click_turns_every_option_on_then_off(qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    from negpy.desktop.view.widgets.segmented_choice import ToggleMenuButton

    btn = ToggleMenuButton("fa5s.magic", "Auto", "tip", toggle_all=True)
    a = btn.add_toggle("A", "a")
    btn.add_toggle("B", "b")
    hidden = btn.add_toggle("C", "c")
    hidden.setVisible(False)
    asked = []
    btn.toggledAll.connect(asked.append)

    a.setChecked(True)
    QTest.mouseClick(btn, Qt.MouseButton.RightButton)
    for action in btn.choice_menu.actions()[:2]:
        action.setChecked(True)
    QTest.mouseClick(btn, Qt.MouseButton.RightButton)

    assert asked == [True, False]


def test_a_mirror_takes_the_same_right_click(qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QPushButton

    from negpy.desktop.view.widgets.segmented_choice import ToggleMenuButton

    btn = ToggleMenuButton("fa5s.magic", "", "tip", toggle_all=True)
    btn.add_toggle("A", "a")
    mirror = QPushButton()
    btn.mirror_right_click(mirror)
    asked = []
    btn.toggledAll.connect(asked.append)
    QTest.mouseClick(mirror, Qt.MouseButton.RightButton)
    assert asked == [True]


def test_a_right_click_does_nothing_without_toggle_all(qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    from negpy.desktop.view.widgets.segmented_choice import ToggleMenuButton

    btn = ToggleMenuButton("fa5s.magic", "Auto", "tip")
    btn.add_toggle("A", "a")
    asked = []
    btn.toggledAll.connect(asked.append)
    QTest.mouseClick(btn, Qt.MouseButton.RightButton)
    assert asked == []


def test_tool_toggle_centers_by_default_and_left_aligns_on_request(qapp):
    from negpy.desktop.view.styles.templates import tool_toggle

    assert "text-align" not in tool_toggle("fa5s.magic", "Label", "tip").styleSheet()
    assert "text-align: left" in tool_toggle("fa5s.magic", "Label", "tip", align_left=True).styleSheet()


def test_the_click_that_dismissed_the_menu_does_not_reopen_it(qapp, monkeypatch):
    btn = MenuButton("tip")
    opened = []
    monkeypatch.setattr(btn.choice_menu, "exec", lambda *_: opened.append(True))

    # A press on the button while the menu is open: Qt hides the menu, then emits clicked.
    monkeypatch.setattr(btn, "_dismissed_by_press_on_button", lambda: True)
    btn.choice_menu.aboutToHide.emit()
    btn.clicked.emit()
    assert opened == []

    btn.clicked.emit()
    assert opened == [True]


def test_a_hide_not_caused_by_the_button_leaves_the_next_click_live(qapp, monkeypatch):
    btn = MenuButton("tip")
    opened = []
    monkeypatch.setattr(btn.choice_menu, "exec", lambda *_: opened.append(True))

    monkeypatch.setattr(btn, "_dismissed_by_press_on_button", lambda: False)
    btn.choice_menu.aboutToHide.emit()
    btn.clicked.emit()
    assert opened == [True]


def test_a_release_off_the_button_disarms_the_swallow(qapp, monkeypatch):
    from PyQt6.QtCore import QPointF, Qt
    from PyQt6.QtGui import QMouseEvent

    btn = MenuButton("tip")
    opened = []
    monkeypatch.setattr(btn.choice_menu, "exec", lambda *_: opened.append(True))

    # Armed by the dismissing press; the release lands off the button, so no clicked fires.
    monkeypatch.setattr(btn, "_dismissed_by_press_on_button", lambda: True)
    btn.choice_menu.aboutToHide.emit()
    release = QMouseEvent(
        QMouseEvent.Type.MouseButtonRelease,
        QPointF(-10.0, -10.0),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    btn.mouseReleaseEvent(release)

    btn.clicked.emit()
    assert opened == [True]


def _segmented(width: int = 300):
    from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice

    seg = SegmentedChoice(_CHOICES, "tip", data=("g", "s", "h"))
    seg.resize(width, seg.height())
    return seg


def _press(seg, index: int) -> None:
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    QTest.mouseClick(seg, Qt.MouseButton.LeftButton, pos=seg._segments()[index].center().toPoint())


def test_segmented_click_selects_and_emits_once(qapp):
    seg = _segmented()
    seen = []
    seg.currentChanged.connect(seen.append)

    _press(seg, 2)
    _press(seg, 2)

    assert seg.currentIndex() == 2
    assert seg.currentData() == "h"
    assert seg.findData("s") == 1
    assert seen == [2]


def test_segmented_click_skips_a_disabled_choice(qapp):
    seg = _segmented()
    seg.set_choice_enabled(1, False)

    _press(seg, 1)

    assert seg.currentIndex() == 0
    assert not seg.is_choice_enabled(1)


def test_segmented_arrow_keys_step_over_a_disabled_choice(qapp):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    seg = _segmented()
    seg.set_choice_enabled(1, False)

    QTest.keyClick(seg, Qt.Key.Key_Right)
    assert seg.currentIndex() == 2
    QTest.keyClick(seg, Qt.Key.Key_Right)
    assert seg.currentIndex() == 2
    QTest.keyClick(seg, Qt.Key.Key_Left)
    assert seg.currentIndex() == 0


def test_segmented_focus_ring_only_follows_tab(qapp):
    """A dialog focuses its first widget when it opens: that focus draws no accent ring."""
    from PyQt6.QtCore import QEvent, Qt
    from PyQt6.QtGui import QFocusEvent

    seg = _segmented()

    def focus_in(reason):
        QApplication.sendEvent(seg, QFocusEvent(QEvent.Type.FocusIn, reason))
        return seg._tab_focus

    assert not focus_in(Qt.FocusReason.OtherFocusReason)
    assert not focus_in(Qt.FocusReason.ActiveWindowFocusReason)
    assert focus_in(Qt.FocusReason.TabFocusReason)
    assert focus_in(Qt.FocusReason.ActiveWindowFocusReason)  # regaining the window keeps it
    assert focus_in(Qt.FocusReason.BacktabFocusReason)
    assert not focus_in(Qt.FocusReason.MouseFocusReason)


def test_segmented_edited_marks_each_choice(qapp):
    seg = _segmented()
    hint = seg.sizeHint()
    seg.set_edited(2, 3)
    assert seg.is_edited(2) and not seg.is_edited(0)
    assert seg.sizeHint() == hint


@pytest.mark.parametrize("count", [3, 42])
def test_a_named_choice_counts_its_edits_inside_its_own_segment(qapp, monkeypatch, count):
    painted = []
    real = segmented_choice.paint_edit_count
    monkeypatch.setattr(segmented_choice, "paint_edit_count", lambda *args: (painted.append(args[3]), real(*args)))
    seg = _segmented()
    seg.resize(seg.sizeHint())
    plain = seg.grab().toImage()
    seg.set_edited(1, count)
    image, own = seg.grab().toImage(), seg._segments()[1]
    changed = [x for x in range(seg.width()) for y in range(seg.height()) if image.pixel(x, y) != plain.pixel(x, y)]
    assert painted == [count]
    assert changed and own.left() < min(changed) and max(changed) < own.right() - 1


def test_segmented_ignores_the_wheel(qapp):
    from PyQt6.QtCore import QPoint, QPointF, Qt
    from PyQt6.QtGui import QWheelEvent

    seg = _segmented()
    event = QWheelEvent(
        QPointF(5, 5),
        QPointF(5, 5),
        QPoint(0, 0),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    seg.wheelEvent(event)
    assert seg.currentIndex() == 0
    assert not event.isAccepted()


def test_segmented_segments_tile_the_track_and_shrink_without_overlap(qapp):
    seg = _segmented()
    for width in (seg.sizeHint().width() + 40, seg.minimumSizeHint().width()):
        seg.resize(width, seg.height())
        rects = seg._segments()
        assert all(a.right() <= b.left() + 1e-6 for a, b in zip(rects, rects[1:]))
        assert rects[-1].right() <= width


def test_segmented_chip_is_warm_while_live_and_gray_while_disabled(qapp):
    from PyQt6.QtGui import QColor

    from negpy.desktop.view.styles.theme import THEME

    seg = _segmented()
    probe = seg._segments()[0].topLeft().toPoint() + QPoint(6, seg.height() // 2)
    live = seg.grab().toImage().pixelColor(probe).name()
    seg.setEnabled(False)
    disabled = seg.grab().toImage().pixelColor(probe).name()

    assert (live, disabled) == (QColor(THEME.bg_checked).name(), QColor(THEME.bg_selected).name())
