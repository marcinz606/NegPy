import unittest

import numpy as np

from negpy.features.exposure.models import EXPOSURE_CONSTANTS
from negpy.features.exposure.stats import clipping_row, negative_statistics


def _by_name(rows, name):
    return next(r for r in rows if r.name == name)


class TestNegativeStatistics(unittest.TestCase):
    def _rows(self, dr=1.3, anchor=0.46, lo=0.0, hi=0.0):
        return negative_statistics(dr, anchor, lo, hi)

    def test_density_value_in_negative_row(self):
        self.assertEqual(_by_name(self._rows(dr=1.82), "Negative").value, "Δ1.82")

    def test_exposure_ev_number(self):
        a = EXPOSURE_CONSTANTS["assumed_anchor"]
        # +0.1 normalized at dr 1.3 → +0.1*1.3/0.30103 ≈ +0.43 EV, brighter = +.
        row = _by_name(self._rows(anchor=a + 0.1, dr=1.3), "Exposure")
        self.assertIn("EV", row.value)
        self.assertTrue(row.value.startswith("+"))
        # No density range → no EV number to show.
        self.assertEqual(_by_name(self._rows(anchor=a + 0.1, dr=None), "Exposure").value, "—")

    def test_clipping_warn(self):
        clean = _by_name(self._rows(lo=0.001, hi=0.002), "Clipping")
        self.assertFalse(clean.warn)
        self.assertIn("%", clean.value)
        blown = _by_name(self._rows(lo=0.0, hi=0.05), "Clipping")
        self.assertTrue(blown.warn)
        self.assertEqual((blown.value, blown.detail), ("0.0 · 5.0%", "Shadows 0.0% · highlights 5.0%"))
        # The Metering card has the room for the names.
        self.assertEqual(clipping_row(0.0, 0.05).value, "Sh 0.0% · Hi 5.0%")

    def test_missing_inputs_blank(self):
        rows = negative_statistics(None, None, None, None)
        self.assertTrue(all(r.value == "—" for r in rows))

    def test_every_row_always_present(self):
        self.assertEqual(
            [r.name for r in self._rows()], ["Negative", "Exposure", "Black", "White", "Clipping", "Scan clip", "Repair", "Gamut"]
        )

    def test_scan_clip_warns_only_above_threshold(self):
        clean = _by_name(negative_statistics(1.3, 0.46, 0.0, 0.0, scan_clip=(0.001, 0.0, 0.0)), "Scan clip")
        self.assertFalse(clean.warn)
        self.assertEqual(clean.value, "0.1 · 0.0 · 0.0%")
        self.assertTrue(clean.per_channel and clean.detail == "Red 0.1% · green 0.0% · blue 0.0%")
        blown = _by_name(negative_statistics(1.3, 0.46, 0.0, 0.0, scan_clip=(0.031, 0.002, 0.0)), "Scan clip")
        self.assertTrue(blown.warn)
        self.assertEqual(blown.value, "3.1 · 0.2 · 0.0%")

    def test_negative_row_character(self):
        from negpy.features.exposure.logic import default_grade_range

        nominal = default_grade_range()
        # The value is the range alone; the hover names the character.
        self.assertTrue(_by_name(self._rows(dr=nominal), "Negative").detail.startswith("Normal negative. "))
        self.assertTrue(_by_name(self._rows(dr=nominal * 0.5), "Negative").detail.startswith("Flat negative. "))
        self.assertTrue(_by_name(self._rows(dr=nominal * 1.5), "Negative").detail.startswith("Contrasty negative. "))
        with_base = negative_statistics(1.82, None, None, None, density_above_base=(0.12, 0.85, 2.1), base_source="picked")
        self.assertEqual(_by_name(with_base, "Negative").value, "Δ1.82")
        self.assertEqual(_by_name(negative_statistics(None, None, None, None), "Negative").value, "—")

    def test_scan_clip_fraction_measurement(self):
        from negpy.features.exposure.normalization import measure_clip_fractions

        img = np.full((64, 64, 3), 0.5, dtype=np.float32)
        img[:16, :, 0] = 1.0  # top quarter of R at sensor white
        r, g, b = measure_clip_fractions(img)
        self.assertAlmostEqual(r, 0.25, delta=0.01)
        self.assertEqual(g, 0.0)
        self.assertEqual(b, 0.0)


def test_clip_fractions_from_bin_array():
    from negpy.features.exposure.analysis import output_clip_fractions

    # (4, 256) bins (R, G, B, L): 10% of R in the black bin, 20% of G in white.
    buf = np.zeros((4, 256), dtype=np.float32)
    buf[0, 0] = 10.0
    buf[0, 128] = 90.0  # R: 10% shadows clipped
    buf[1, 255] = 20.0
    buf[1, 128] = 80.0  # G: 20% highlights clipped
    buf[2, 128] = 100.0
    buf[3, 128] = 100.0
    lo, hi = output_clip_fractions(buf)
    assert abs(lo - 0.10) < 1e-4
    assert abs(hi - 0.20) < 1e-4


def test_histogram_log_scale_lifts_small_bins(qapp):
    from negpy.desktop.view.widgets.charts import PhotometricCurveWidget

    w = PhotometricCurveWidget()
    # A dominant peak plus a tiny tail bin: linear hides the tail, log reveals it.
    buf = np.zeros((4, 256), dtype=np.float32)
    buf[:, 128] = 1000.0
    buf[:, 200] = 1.0
    w.set_output_histogram(buf)

    assert w.log_scale() is False
    lin = w._hist_display(3)
    assert abs(lin[128] - 1.0) < 1e-6
    assert abs(lin[200] - 0.001) < 1e-6  # 1 / 1000

    w.set_log_scale(True)
    assert w.log_scale() is True
    log = w._hist_display(3)
    assert abs(log[128] - 1.0) < 1e-6  # peak still normalizes to 1
    # log1p(1) / log1p(1000) ≈ 0.0993 — two orders of magnitude more visible
    assert log[200] > lin[200] * 50
    assert 0.05 < log[200] < 0.15


def test_histogram_set_log_scale_idempotent_and_toggle(qapp):
    from negpy.desktop.view.widgets.charts import PhotometricCurveWidget

    w = PhotometricCurveWidget()
    w.set_log_scale(True)
    w.set_log_scale(True)  # no-op, already on
    assert w.log_scale() is True

    w.set_log_scale(False)
    assert w.log_scale() is False


def test_histogram_empty_display_safe(qapp):
    from negpy.desktop.view.widgets.charts import PhotometricCurveWidget

    w = PhotometricCurveWidget()
    assert w._hist_display(3) is None
    w.set_log_scale(True)
    assert w._hist_display(0) is None


if __name__ == "__main__":
    unittest.main()


def test_a_per_channel_value_takes_the_channel_colors_unless_it_warns(qapp):
    from negpy.desktop.view.styles.theme import THEME
    from negpy.desktop.view.widgets.stats import NegativeStatsWidget
    from negpy.features.exposure.stats import StatRow

    widget = NegativeStatsWidget()
    widget.update_stats([StatRow("Scan clip", "0.1 · 0.0 · 0.0%", per_channel=True)])
    text = widget._values[0].text()
    assert THEME.channel_red_text in text and THEME.channel_blue_text in text

    widget.update_stats([StatRow("Scan clip", "3.1 · 0.2 · 0.0%", warn=True, per_channel=True)])
    assert widget._values[0].text() == "3.1 · 0.2 · 0.0%"


def test_a_lost_share_warns_above_one_percent_and_keeps_its_name():
    rows = negative_statistics(1.3, 0.46, 0.0, 0.0, lost=(0.004, 0.7))
    black, white = _by_name(rows, "Black"), _by_name(rows, "White")
    assert (black.value, black.warn) == ("0.4%", False)
    assert (white.value, white.warn) == ("70%", True)
    assert _by_name(negative_statistics(1.3, 0.46, 0.0, 0.0), "White").value == "—"


def test_the_lost_shares_are_what_the_chart_tints():
    from negpy.features.exposure.analysis import DENSITY_HIST_BINS, lost_shares

    bins = np.zeros((4, DENSITY_HIST_BINS))
    # val 0.95, 0.5 and 0.05: plot x 0.05 (prints black), 0.5 and 0.95 (prints white).
    for i, count in ((105, 1.0), (60, 6.0), (15, 3.0)):
        bins[3, i] = count
    assert lost_shares(bins, (4, 16)) == (0.1, 0.3)
    assert lost_shares(bins, (0, 20)) == (0.0, 0.0)
    assert lost_shares(bins, None) is None and lost_shares(None, (0, 20)) is None
    assert lost_shares(np.zeros((4, DENSITY_HIST_BINS)), (0, 20)) is None


def _facts():
    from negpy.features.exposure.stats import FACT_ROWS

    return negative_statistics(1.01, 0.46, 0.0, 0.0, lost=(0.0, 0.7))[:FACT_ROWS]


def test_the_line_of_facts_shortens_before_it_drops_a_fact(qapp):
    from negpy.desktop.view.widgets.stats import FactsLine

    line = FactsLine()
    line.set_rows(_facts())
    line.resize(line.sizeHint())
    assert line._places()[0] is False and len(line._places()[1]) == 4
    line.resize(line.width() - 1, line.height())
    short, places = line._places()
    assert short and len(places) == 4
    assert "Normal negative Δ1.01" in line.text() and "⚠ White 70%" in line.accessibleName()
    assert "no detail" in line.tip_at(places[3][1].center())[0]
    assert not line.grab().isNull()


def test_a_warning_with_no_room_for_its_text_keeps_its_sign(qapp):
    from PyQt6.QtGui import QColor

    from negpy.desktop.view.styles.theme import THEME
    from negpy.desktop.view.widgets.stats import FactsLine

    def amber(rows) -> bool:
        line = FactsLine()
        line.set_rows(rows)
        line.resize(20, line.sizeHint().height())
        assert not line._places()[1]
        image = line.grab().toImage()
        return any(image.pixelColor(x, y).name() == QColor(THEME.warn_amber).name() for x in range(10) for y in range(image.height()))

    assert amber([row for row in _facts() if row.warn]) and not amber([row for row in _facts() if not row.warn])


def test_a_folded_analysis_card_keeps_its_warning_beside_the_title(qapp):
    from unittest.mock import MagicMock

    from negpy.desktop.session import AppState
    from negpy.desktop.view.sidebar.right_panel import RightPanel

    controller = MagicMock()
    controller.state = AppState()
    controller.session.repo.get_global_setting.side_effect = lambda key, default=None: default
    panel = RightPanel(controller)
    panel.facts_line.set_rows(_facts())
    panel.analysis_section.set_expanded(True)
    panel._sync_header_facts()
    assert panel.header_facts.isHidden()
    panel.analysis_section.set_expanded(False)
    assert not panel.header_facts.isHidden() and [r.name for r in panel.header_facts.rows()] == ["White"]
    panel.facts_line.set_rows([])
    panel._sync_header_facts()
    assert panel.header_facts.isHidden()


def test_a_slide_counts_pure_black_and_white(qapp):
    from unittest.mock import MagicMock

    from negpy.desktop.view.sidebar.right_panel import RightPanel

    panel = MagicMock(_clip_fracs=(0.02, 0.03), _usable_span=None)
    assert RightPanel._lost_shares(panel, {}, prints=False) == (0.02, 0.03)
    assert RightPanel._lost_shares(panel, {}, prints=True) is None
