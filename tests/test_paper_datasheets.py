"""The paper profiles against the datasheet curves they are fitted to (scripts/print_curves/)."""

import dataclasses
import pathlib

import numpy as np
import pytest

from negpy.features.exposure.logic import default_grade_range, grade_to_slope, print_curve, print_knees
from negpy.features.exposure.models import ExposureConfig
from negpy.features.exposure.papers import PAPER_PROFILES
from negpy.features.process.models import ProcessMode

CURVES = pathlib.Path(__file__).parents[1] / "scripts" / "print_curves"
STOCKS = sorted(p.stem for p in CURVES.glob("kodak_*.csv"))
# Above this the layers part and a Status A reading is no longer one layer's dye amount.
NEUTRAL_TOP = 1.8


def _sheet(key):
    a = np.genfromtxt(CURVES / f"{key}.csv", delimiter=",", names=True)
    return a["log_e"], np.stack([a[c] for c in "rgb"], 1)


def test_every_curve_file_names_a_profile():
    assert STOCKS and set(STOCKS) <= set(PAPER_PROFILES)


def _miss(key, mode, grade, x, d, layer=1):
    """RMS density error of one layer against the sheet, at the best print exposure."""
    paper, rng = PAPER_PROFILES[key], default_grade_range()
    slope = grade_to_slope(grade, rng, paper.slope_gain)
    toe, shoulder, _, _ = print_knees(slope, 0.0, 0.0, paper=paper)
    exposure = dataclasses.replace(ExposureConfig(), paper_profile=key, paper_dmin=True, paper_black=True, grade=grade)
    curve = print_curve(exposure, slope * paper.channel_gamma[layer], 0.0, mode, toe=toe[layer], shoulder=shoulder[layer])

    def rms(x0):
        xn = ((x - x0) / rng).astype(np.float32).reshape(1, -1, 1).repeat(3, 2)
        return float(np.sqrt(np.mean((np.asarray(curve(xn), dtype=np.float64)[0, :, 0] + paper.base_tint_cmy[layer] - d) ** 2)))

    return min(rms(x0) for x0 in np.linspace(x.min() - 1.0, x.max() + 1.0, 801))


@pytest.mark.parametrize("key", STOCKS)
def test_each_layer_follows_the_datasheet_at_the_default_grade(key):
    x, rgb = _sheet(key)
    for layer in range(3):
        d = rgb[:, layer]
        sel = d < NEUTRAL_TOP
        assert _miss(key, ProcessMode.C41, ExposureConfig.grade, x[sel], d[sel], layer) < 0.035, "rgb"[layer]


@pytest.mark.parametrize("column", ["g0", "g1", "g2", "g3", "g4", "g5"])
def test_fb_classic_follows_every_filter(column):
    a = np.genfromtxt(CURVES / "ilford_fb_classic.csv", delimiter=",", names=True)
    x, d = a["log_e"], a[column]
    grade = 100.0 * (np.interp(0.9 * d.max(), d, x) - np.interp(d.min() + 0.04, d, x))
    assert _miss("ilford_fb_classic", ProcessMode.BW, grade, x, d) < 0.045


@pytest.mark.parametrize("key", STOCKS)
def test_maximum_density_follows_the_datasheet(key):
    _, rgb = _sheet(key)
    profile = PAPER_PROFILES[key]
    assert abs(profile.d_max - rgb.max()) < 0.1
    assert min(profile.d_max_drop) == 0.0 and profile.d_max_drop[2] == max(profile.d_max_drop) > 0.0


@pytest.mark.parametrize("key", STOCKS)
def test_paper_white_follows_the_datasheet(key):
    feet = _sheet(key)[1].min(0)
    profile = PAPER_PROFILES[key]
    assert abs(profile.d_min - feet.mean()) < 0.02
    np.testing.assert_allclose(profile.base_tint_cmy, feet - feet.mean(), atol=0.02)
