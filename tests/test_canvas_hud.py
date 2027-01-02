import os
import subprocess
import sys
from pathlib import Path

import pytest
from PyQt6.QtCore import QPoint, QRect
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import QWidget

from negpy.desktop.view.canvas.hud import _BAR_TOP, CanvasHud
from negpy.desktop.view.styles.theme import THEME


def _hud(width=1200):
    """The parent is kept on the strip: a parentless strip that shows itself is a top-level window."""
    parent = QWidget()
    hud = CanvasHud(parent)
    hud.resize(width, hud.minimumHeight())
    hud._keepalive = parent
    return hud


_DUE_TIMER_AFTER_A_BACKGROUND_COLLECTION = """
import gc, threading, time
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget
from negpy.desktop.view.canvas.hud import CanvasHud

app = QApplication([])
gc.disable()

def strip():
    parent = QWidget()
    hud = CanvasHud(parent)
    hud.showMessage("x", 20)
    hud._keepalive = parent

strip()
thread = threading.Thread(target=gc.collect)
thread.start()
thread.join()
time.sleep(0.05)
QTest.qWait(30)
"""


def test_a_message_timer_survives_a_collection_on_another_thread():
    # In a subprocess: the failure is a segfault, which would end the test run.
    run = subprocess.run(
        [sys.executable, "-c", _DUE_TIMER_AFTER_A_BACKGROUND_COLLECTION],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=Path(__file__).parent.parent,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen"},
    )
    assert run.returncode == 0, run.stderr


def test_an_empty_strip_keeps_its_place(qapp):
    hud = _hud()
    assert not hud.isHidden()
    hud.update_info("roll.nef", "C-41")
    hud.update_info("", "")
    assert not hud.isHidden()


def test_update_info_fills_both_sides(qapp):
    hud = _hud()
    hud.update_info("roll.nef · 4032 x 3024 px", "C-41")
    assert hud.lbl_left.text() == "roll.nef · 4032 x 3024 px"
    assert hud.lbl_right.text() == "C-41"


def test_an_advisory_holds_the_message_slot_in_amber_between_messages(qapp):
    hud = _hud()
    hud.set_advisory("Gray preview")
    assert not hud.message.isHidden() and hud.message.text() == "Gray preview"
    assert THEME.warn_amber in hud.message.styleSheet()
    hud.showMessage("Saved", 1000)
    assert hud.message.text() == "Saved"
    hud._expire_message()
    assert hud.message.text() == "Gray preview"
    hud.showMessage("Aborting…", -1)
    hud.set_advisory("Other warning")
    assert hud.message.text() == "Aborting…"
    hud.clear_message("Aborting…")
    assert hud.message.text() == "Other warning"
    hud.set_advisory("")
    assert hud.message.isHidden()


def test_show_message_keeps_case_and_arms_timer(qapp):
    """A path or a filename in a message must stay as written."""
    hud = _hud()
    hud.showMessage("Settings Copied")
    assert hud.message.text() == "Settings Copied"
    assert not hud.message.isHidden()
    assert hud._message_timer.interval() == 2500

    hud.showMessage("boom", timeout=1500)
    assert hud._message_timer.interval() == 1500


def test_an_expired_message_goes_away(qapp):
    hud = _hud()
    hud.showMessage("Settings copied")
    hud._message_timer.timeout.emit()
    assert hud.message.isHidden()


def test_set_progress_show_hide(qapp):
    hud = _hud()
    hud.set_progress(1, 4)
    assert hud.progress_visible()

    hud.set_progress(0, 0)
    assert not hud.progress_visible()

    hud.set_progress(2, 4)
    hud.hide_progress()
    assert not hud.progress_visible()


def _bar_pixels(hud):
    image = hud.grab().toImage()
    return [image.pixelColor(x, _BAR_TOP + 1).name() for x in range(image.width())]


def test_a_short_batch_paints_one_segment_per_item(qapp):
    hud = _hud(width=400)
    hud.set_progress(1, 4)
    row = _bar_pixels(hud)
    fill, ground = THEME.progress_fill_light.lower(), THEME.bg_panel.lower()
    assert row[50] == fill and row[150] == row[350] not in (fill, ground)
    assert row[5] == row[104] == row[395] == ground, "the bar is inset and a gap separates the segments"


def test_a_long_job_paints_one_continuous_bar(qapp):
    hud = _hud(width=400)
    hud.set_progress(50, 100)
    row = _bar_pixels(hud)
    assert set(row[16:196]) == {THEME.progress_fill_light.lower()}
    assert len(set(row[204:384])) == 1 and row[300] not in (row[100], THEME.bg_panel.lower())


def test_the_bar_takes_the_red_that_stands_out_from_the_canvas(qapp):
    hud = _hud(width=400)
    hud.set_progress(50, 100)
    for ground, fill in ((THEME.canvas_bg_mid_grey, THEME.progress_fill_light), (THEME.canvas_bg_white, THEME.progress_fill)):
        hud.set_ground(ground)
        assert _bar_pixels(hud)[100] == fill.lower()


def test_abort_and_undo_show_their_whole_text(qapp):
    """The line is lower than a standard button, whose padding would clip the text."""
    hud = _hud()
    for button in (hud.abort_button, hud.undo_button):
        button.ensurePolished()
        assert button.sizeHint().height() <= button.height()


def test_abort_takes_the_canvas_bars_track_on_every_background(qapp):
    from negpy.desktop.view.styles.templates import bar_inks

    hud = _hud()
    for ground in (THEME.bg_panel, "#808080", "#FFFFFF"):
        hud.set_ground(ground)
        inks = bar_inks(ground)
        assert f"background: {inks.track}" in hud.abort_button.styleSheet()
        assert f"color: {inks.ink}" in hud.abort_button.styleSheet()


def test_zoom_note_survives_a_metadata_refresh(qapp):
    hud = _hud()
    hud.set_zoom_note("100% · preview res")
    hud.update_info("roll.nef", "C-41")
    assert hud.lbl_right.text() == "C-41 · 100% · preview res"


def test_show_message_kind_colours_the_message(qapp):
    """A failure and a progress note must not look the same."""
    hud = _hud()
    hud.showMessage("settings pasted")
    info_qss = hud.message.styleSheet()
    hud.showMessage("Could not write /tmp/x.tif", kind="error")
    assert hud.message.styleSheet() != info_qss
    assert THEME.error_text.upper() in hud.message.styleSheet().upper()


def test_abort_shows_only_for_an_abortable_job(qapp):
    hud = _hud()
    fired = []
    hud.abort_requested.connect(lambda: fired.append(True))
    hud.set_abortable(True)
    assert not hud.abort_button.isHidden()
    hud.abort_button.click()
    assert fired == [True]
    assert not hud.abort_button.isEnabled()
    assert hud.message.text() == "Aborting…"
    hud.set_abortable(False)
    assert hud.abort_button.isHidden()
    assert hud.message.isHidden()


def test_frame_position_follows_the_film_strip_order_and_filter(qapp):
    from negpy.desktop.session import AppState, AssetListModel
    from negpy.desktop.view.canvas.hud import frame_position

    state = AppState()
    state.uploaded_files = [
        {"name": "c.tif", "path": "/r/c.tif", "hash": "h3"},
        {"name": "a.tif", "path": "/r/a.tif", "hash": "h1"},
        {"name": "b.tif", "path": "/r/b.tif", "hash": "h2"},
    ]
    model = AssetListModel(state)

    assert frame_position(model, 1) == "1 / 3"
    model.set_sort_descending(True)
    assert frame_position(model, 1) == "3 / 3"
    model.set_filter("b", regex=False)
    assert frame_position(model, 1) == ""
    assert frame_position(model, 2) == ""


def _config(**meta):
    from dataclasses import replace

    from negpy.domain.models import ExportResolutionMode, WorkspaceConfig

    cfg = WorkspaceConfig()
    return replace(
        cfg,
        metadata=replace(cfg.metadata, **meta),
        export=replace(cfg.export, export_resolution_mode=ExportResolutionMode.PRINT, export_print_size=30.0, export_dpi=300),
    )


def test_info_off_shows_nothing():
    from negpy.desktop.view.canvas.hud import INFO_OFF, frame_info

    assert frame_info(INFO_OFF, _config(), "roll.nef", "4032 x 3024 px", ["Paper"]) == ("", "")


def test_info_basic_is_count_name_size_and_the_brief_recipe():
    from negpy.desktop.view.canvas.hud import INFO_BASIC, frame_info

    recipe = ["Crystal Archive", "Print Density 1.10", "Grade ISO-R 2"]
    assert frame_info(INFO_BASIC, _config(), "roll.nef", "4032 x 3024 px", recipe, "3 / 36", "Crystal") == (
        "3 / 36 · roll.nef · 4032 x 3024 px",
        "Crystal Archive · Print Density 1.10 · Grade ISO-R 2",
    )


def test_info_full_adds_gear_proof_and_export():
    from negpy.desktop.view.canvas.hud import INFO_FULL, frame_info

    cfg = _config(
        film="Portra 400", film_iso=400, push_pull=1, camera_make="Nikon", camera_model="Nikon F3", focal_length_mm=50.0, max_aperture=1.4
    )
    left, right = frame_info(INFO_FULL, cfg, "roll.nef", "4032 x 3024 px", ["Crystal Archive", "Snap +0.20"], "3 / 36", "Crystal")
    assert left == "3 / 36 · roll.nef · 4032 x 3024 px · Portra 400 @ EI 800 · Nikon F3 · 50mm f/1.4"
    assert right == "Crystal Archive · Snap +0.20 · Print 30 cm @ 300 dpi · Proof: Crystal"


def test_the_strip_puts_the_new_value_of_a_move_in_bold():
    from negpy.desktop.view.canvas.hud import _GAP, _NUMBER

    line = _GAP.join(("From start: ISO-R Grade 103 → 94", "Shadows CMY C0 M0 → C0 M0.1", "Print Density 0.89"))
    assert _NUMBER.findall(line) == ["94", "0", "0.1", "0.89"]


def test_info_full_skips_empty_metadata_lines():
    from negpy.desktop.view.canvas.hud import INFO_FULL, frame_info

    left, right = frame_info(INFO_FULL, _config(), "roll.nef", "", [])
    assert left == "roll.nef"
    assert right == "Print 30 cm @ 300 dpi"


def test_a_negative_timeout_holds_the_message_until_cleared(qapp):
    hud = _hud()
    hud.showMessage("Exporting: a.tif (1/3)", -1)
    assert not hud._message_timer.isActive()
    hud.clear_message("Exporting: a.tif (1/3)")
    assert hud.message.isHidden()


def test_clear_message_leaves_a_newer_message(qapp):
    hud = _hud()
    hud.showMessage("Processing…", -1)
    hud.showMessage("Export complete in 2.00s", 3000)
    hud.clear_message("Processing…")
    assert hud.message.text() == "Export complete in 2.00s"
    assert not hud.message.isHidden()


def test_a_job_and_its_buttons_fit_the_info_line(qapp):
    from negpy.desktop.view.styles.templates import INFO_LINE_HEIGHT

    hud = _hud()
    hud.update_info("frame.dng", "Grade 2")
    hud.showMessage("Exporting: a.tif (1/3)", -1)
    hud.set_progress(1, 3)
    hud.set_abortable(True)
    hud.offer_undo()
    assert hud.minimumHeight() == hud.maximumHeight() == INFO_LINE_HEIGHT
    assert hud.layout().sizeHint().height() <= INFO_LINE_HEIGHT, "the text and the buttons must not be clipped"


def test_a_bar_track_is_as_tall_as_a_bar_field():
    from negpy.desktop.view.styles.templates import BAR_BUTTON_HEIGHT, BAR_TRACK_BUTTON_HEIGHT, BAR_TRACK_PAD

    assert BAR_TRACK_BUTTON_HEIGHT + 2 * BAR_TRACK_PAD == BAR_BUTTON_HEIGHT


def test_undo_is_offered_beside_a_batch_message_and_withdrawn_on_click(qapp):
    hud = _hud()
    fired = []
    hud.undo_requested.connect(lambda: fired.append(True))

    hud.offer_undo()
    assert hud.undo_button.isVisibleTo(hud)

    hud.undo_button.click()
    assert fired == [True]
    assert not hud.undo_button.isVisibleTo(hud)


@pytest.mark.parametrize(
    "ground", ["canvas_bg_black", "canvas_bg_dark_grey", "canvas_bg_mid_grey", "canvas_bg_light_grey", "canvas_bg_white"]
)
@pytest.mark.parametrize("name", ["abort_button", "undo_button"])
def test_a_button_under_the_pointer_stands_out_on_every_background(qapp, ground, name):
    from PyQt6.QtGui import QImage, QPainter
    from PyQt6.QtWidgets import QStyle, QStyleOptionButton

    from negpy.desktop.view.styles.templates import contrast

    hud, ground = _hud(), getattr(THEME, ground)
    hud.set_ground(ground)
    button = getattr(hud, name)
    button.ensurePolished()

    def fill(under):
        option = QStyleOptionButton()
        option.initFrom(button)
        option.rect = QRect(0, 0, 40, 20)
        option.state |= QStyle.StateFlag.State_Enabled
        if under:
            option.state |= QStyle.StateFlag.State_MouseOver
        image = QImage(40, 20, QImage.Format.Format_RGB32)
        image.fill(QColor(ground))
        painter = QPainter(image)
        button.style().drawControl(QStyle.ControlElement.CE_PushButton, option, painter, button)
        painter.end()
        return image.pixelColor(4, 10).name()

    assert contrast(fill(True), ground) >= 1.2 and contrast(fill(True), fill(False)) >= 1.2


@pytest.mark.parametrize("inset", [0, 5, 12])
def test_the_middle_centers_on_the_line_whatever_its_right_margin(qapp, inset):
    hud = _hud(1400)
    hud.update_info("1 / 3   A.tif", "Digital (Adobe RGB)   Print Density 0.96")
    hud.showMessage("This looks like slide film. The roll was set to Slide.", 8000)
    hud.offer_undo()
    hud.set_right_inset(inset)
    hud.ensurePolished()
    hud._row.activate()
    middle = (hud.message.geometry().left() + hud.undo_button.geometry().right() + 1) / 2
    assert abs(middle - hud.width() / 2) <= 1
    hud.withdraw_undo()
    hud.clear_message(hud.message.text())
    assert hud._centering.sizeHint().width() == 0, "with nothing in the middle the sides get all of the line"
    hud._row.activate()
    assert hud.lbl_right.geometry().right() + 1 == hud.width() - inset


def test_the_strip_fills_with_the_canvas_background_and_its_text_reads_on_it(qapp):
    from negpy.desktop.view.canvas.toolbar import CANVAS_COLORS
    from negpy.desktop.view.styles.templates import contrast

    def ink(label) -> str:
        return label.styleSheet().split("color: ")[1][:7]

    hud = _hud()
    hud.update_info("frame.dng", "Grade 2")
    hud.showMessage("Could not read the file", -1, kind="error")
    for ground, *_ in CANVAS_COLORS:
        hud.set_ground(ground)
        image = hud.grab().toImage()
        for y in (0, hud.height() - 1):
            assert image.pixelColor(hud.width() // 2, y).name() == ground.lower()
        for label in (hud.lbl_left, hud.lbl_right, hud.message):
            assert contrast(ink(label), ground) >= 4.5, (ground, ink(label))


def test_text_that_already_reads_keeps_its_color():
    from negpy.desktop.view.styles.templates import ink_on

    assert ink_on(THEME.warn_amber, THEME.canvas_bg_black) == THEME.warn_amber


def test_text_is_light_up_to_mid_gray():
    from negpy.desktop.view.styles.templates import ink_on

    for ground in (THEME.canvas_bg_light_grey, THEME.canvas_bg_white):
        assert QColor(ink_on(THEME.text_secondary, ground)).lightnessF() < 0.45
    for ground in (THEME.canvas_bg_black, THEME.canvas_bg_dark_grey, THEME.canvas_bg_mid_grey):
        assert QColor(ink_on(THEME.text_secondary, ground)).lightnessF() > 0.7


def test_the_sides_show_their_whole_text_while_it_fits(qapp):
    hud = _hud(width=700)
    hud.update_info("frame.dng · 6000 × 4000 px", "Digital (Adobe RGB) · Print Density 0.70 (auto) · Grade ISO-R 67 (auto)", "frame.dng")
    hud.layout().activate()
    assert not hud.lbl_left.is_elided() and not hud.lbl_right.is_elided()
    hud.resize(300, hud.height())
    hud.grab()
    assert hud.lbl_right.is_elided()


def test_a_job_message_leaves_no_gap_before_abort(qapp):
    hud = _hud(width=1400)
    hud.showMessage("Exporting: frame.dng (1/4)", -1)
    hud.set_abortable(True)
    hud.layout().activate()
    text = hud.message.fontMetrics().horizontalAdvance(hud.message.text())
    assert text <= hud.message.width() <= text + THEME.space_xl


def test_the_strip_repaints_only_for_its_bar(qapp, monkeypatch):
    hud, painted = _hud(), []
    monkeypatch.setattr(hud, "update", lambda *_: painted.append(1))
    hud.update_info("roll.nef", "C-41")
    hud.update_info("roll.nef", "C-41, Density 1.10")
    assert not painted
    hud.set_progress(1, 4)
    hud.set_progress(2, 4)
    assert len(painted) == 2
    hud.hide_progress()
    assert len(painted) == 3, "the bar goes"
    hud.hide_progress()
    assert len(painted) == 3


LONG = "Nikon High Efficiency (HE) raw — NegPy cannot decode this format. Re-shoot as Lossless Compressed, or convert to DNG."


def test_a_message_takes_the_room_of_the_frame_info_before_it_is_cut(qapp):
    hud = _hud()
    hud.update_info("3 / 36 · frame.dng · 6000 × 4000 px", "Crystal Archive · Print Density 0.70 (auto) · Grade ISO-R 67 (auto)")
    hud.showMessage(LONG, 5000)
    hud.resize(hud.message.sizeHint().width() + 100, hud.height())
    hud.layout().activate()
    assert not hud.message.is_elided()
    assert hud.lbl_left.is_elided() and hud.lbl_right.is_elided()


def test_a_message_wider_than_the_line_shows_its_whole_text_on_hover(qapp):
    hud = _hud(width=400)
    hud.showMessage(LONG, 5000)
    hud.layout().activate()
    assert hud.message.geometry().right() <= hud.width()
    assert hud.message.is_elided()
    assert LONG in hud.message.tip_at(QPoint(0, 0))[0]


def test_an_error_of_several_lines_shows_on_one_line(qapp):
    hud = _hud()
    hud.showMessage("Failed to load file: bad header\nat offset 12", 5000, kind="error")
    hud.layout().activate()
    assert hud.message.text() == "Failed to load file: bad header at offset 12"
    assert not hud.message.is_elided()


def test_auto_white_balance_leads_the_recipe():
    from negpy.desktop.view.canvas.hud import INFO_BASIC, INFO_FULL, frame_info

    for level in (INFO_BASIC, INFO_FULL):
        _, right = frame_info(level, _config(), "roll.nef", "", ["Grade ISO-R 2"], auto_wb=True)
        assert right.startswith("ML AWB · Grade ISO-R 2")
