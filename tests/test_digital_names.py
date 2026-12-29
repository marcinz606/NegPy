"""The Digital control names: other words and other numbers over the same stored edit."""

import hashlib
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import fields, replace
from functools import cache
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from conftest import FakeController, FakeRepo
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QValidator
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QWidget
from test_proof_canvas import _open, _pick
from test_proof_canvas import canvas as proof_canvas  # noqa: F401 (a fixture)
from test_slider_wheel import _slow_notch
from test_tooltip_budget import _WORD, MAX_WORDS, _plain
from test_ui_copy import BRITISH

# Module constants keep the names of their import, so all of these load before a test asks for Digital.
from negpy.desktop.session import AppState
from negpy.desktop.settings_catalog import preset_summary, preset_values
from negpy.desktop.view.shortcut_registry import default_bindings, default_slider_steps, load_slider_steps, save_slider_steps
from negpy.desktop.view.sidebar.local import LocalSidebar
from negpy.desktop.view.sidebar.right_panel import RightPanel
from negpy.desktop.view.sidebar.tone import ToneSidebar
from negpy.desktop.view.widgets.command_palette import make_entry, rank
from negpy.desktop.view.widgets.preferences_dialog import PreferencesDialog
from negpy.desktop.view.widgets.shortcut_editor import ShortcutEditorDialog
from negpy.desktop.view.widgets.section_help_dialog import _localized_guides, _read_guides, guide_markdown
from negpy.desktop.view.widgets.sliders import CompactSlider, clone_slider
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.models import ExposureConfig
from negpy.features.exposure.shown_units import _SCALES, shown_change, shown_scale, shown_text
from negpy.features.finish.models import FinishConfig
from negpy.features.local.models import LocalAdjustmentsConfig, LocalMask
from negpy.features.pickbetter.logic import move_summary, start_pick_better
from negpy.kernel.system import i18n
from negpy.services.view.printing_notes import mask_notes, recipe_lines
from scripts.extract_translations import ROOT, extract

_texts = cache(extract)
CATALOG = ROOT / "negpy" / "translations" / "digital.en.json"
GUIDE = CATALOG.with_name("USER_GUIDE.digital.en.md")
SQUARE = ((0.2, 0.2), (0.8, 0.2), (0.8, 0.8), (0.2, 0.8))

_RENAMED = re.compile(
    r"Print Density|ISO-R|\b[Gg]rades?\b|Snap\b|\bToe\b|Shoulder|Preflash|\bFlash\b|Contrast Mask|Printing Aids"
    r"|\b(Cyan|Magenta|Yellow)\b|CMY|\bChroma\b|CLAHE|[Vv]ignette [Bb]urn|Edge burn|Auto Density|[Dd]ensity (up|down)|(Shadows|Highlights) Density"
    r"|Dye Separation|Separation Damping|[Ff]iltration|[Rr]ebate"
)
# Texts that use one of those words for something else, or that name a control both sets share.
_SAME_IN_BOTH = {
    "Chroma Denoise",
    "Chroma Denoise ↑/↓",
    "Deep Yellow #15",
    "Yellow #8",
    "Yellow Green",
    "Yellow-Green #11",
    "Orange Yellow",
    "Primary Cyan",
    "Primary Magenta",
    "Primary Yellow",
    "As in a darkroom: Print Density, ISO-R Grade, Toe, Shoulder, Chroma. Lower is lighter.",
}

_ITEM = re.compile(r"^\s*[*-]\s+", re.M)
OTHER_LANGUAGES = [code for code, _ in i18n.LANGUAGES if code not in ("system", "en")]
# Names that no Digital text uses. The short ones, such as Toe, are parts of other words in some languages.
_DARKROOM_ONLY = (
    "Print Density",
    "ISO-R Grade",
    "Shadows Density",
    "Highlights Density",
    "Preflash",
    "Contrast Mask",
    "Printing Aids",
    "Dye Separation",
    "Separation Damping",
    "Filtration",
)
# The other languages already call the rebate the film's border, so these keep their Darkroom text there.
_ENGLISH_ONLY = re.compile(r"rebate", re.I)
# The sliders that stand together, so each needs a name of its own.
_CARDS = (
    ("Print Density", "Shadows Density", "Highlights Density", "ISO-R Grade", "Shadows Grade", "Highlights Grade", "White Point"),
    ("Preflash", "Diffusion", "Contrast Mask"),
    ("Snap", "Toe", "Shoulder"),
    ("Cyan", "Magenta", "Yellow"),
    ("Chroma", "CLAHE", "Sharpening"),
    ("Tone", "Filtration", "Paper Response", "Dodge & Burn"),
    # On different tabs, but the guide compares them.
    ("Chroma", "Dye Separation", "Separation Damping", "Skin Protection"),
)

# Each field with a Digital number: its slider's ends, what they show, and one step of the slider and of the shortcut.
_ENDS = {
    "density": (-1.0, 3.0, 2.0, -2.0, 0.01, 0.01),
    "grade": (50.0, 180.0, 100.0, -100.0, 1.0, 10.0),
    "shadow_density": (-1.0, 1.0, 100.0, -100.0, 1.0, 1.0),
    "highlight_density": (-1.0, 1.0, 100.0, -100.0, 1.0, 1.0),
    "shadow_grade": (-50.0, 50.0, 100.0, -100.0, 1.0, 1.0),
    "highlight_grade": (-50.0, 50.0, 100.0, -100.0, 1.0, 1.0),
    "grade_trim_red": (-30.0, 30.0, 100.0, -100.0, 1.0, 1.0),
    "white_point_offset": (-0.5, 0.5, -100.0, 100.0, 1.0, 1.0),
    "black_point_offset": (-0.5, 0.5, -100.0, 100.0, 1.0, 1.0),
    "contrast_mask_strength": (0.0, 1.0, 0.0, 100.0, 1.0, 1.0),
    "preflash": (0.0, 1.0, 0.0, 100.0, 1.0, 1.0),
    "diffusion": (0.0, 1.0, 0.0, 100.0, 1.0, 2.0),
    "vignette_stops": (-2.0, 2.0, 2.0, -2.0, 0.01, 0.01),
    "mask_grade": (-40.0, 40.0, 100.0, -100.0, 5.0, 1.0),
    "mask_flash": (0.0, 1.0, 0.0, 100.0, 1.0, 1.0),
}


@pytest.fixture
def digital(qapp) -> Iterator[None]:
    i18n.configure("en", i18n.DIGITAL)
    yield
    i18n.configure("en")


def _run(code: str, tmp_path: Path, *args: str) -> str:
    """A fresh process: module constants keep the names they start with."""
    result = subprocess.run(
        [sys.executable, "-c", code, *args],
        cwd=ROOT,
        env={**os.environ, "NEGPY_USER_DIR": str(tmp_path), "QT_QPA_PLATFORM": "offscreen", "ORT_DISABLE_TELEMETRY": "1"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "checked" in result.stdout, result.stdout + result.stderr
    return result.stdout


# --- the names ---


def test_the_catalog_renames_only_texts_the_app_has_and_keeps_their_format() -> None:
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    assert not catalog.keys() - _texts()
    for source, digital_text in catalog.items():
        assert digital_text and digital_text != source, source
        assert i18n.fields(source) == i18n.fields(digital_text), source
        assert re.findall(r"</?[A-Za-z][^>]*>", source) == re.findall(r"</?[A-Za-z][^>]*>", digital_text), source


def test_no_text_keeps_the_darkroom_name_of_a_renamed_control() -> None:
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    left = sorted(text for text in _texts() - catalog.keys() - _SAME_IN_BOTH if _RENAMED.search(text.title() if text.isupper() else text))
    assert not left, "Give these a Digital text in digital.en.json, or list them in _SAME_IN_BOTH:\n" + "\n".join(left)
    outside = {source: re.sub(r"\(Darkroom: [^)]*\)", "", text) for source, text in catalog.items()}
    mixed = sorted(
        text
        for text in outside.values()
        if _RENAMED.search(text.replace("Green/Magenta", "").replace("Red/Cyan", "").replace("Blue/Yellow", ""))
    )
    assert not mixed, mixed


def test_digital_changes_the_names_and_darkroom_stays_the_default(qapp) -> None:
    assert i18n.configure("en") == "en"
    assert not i18n.digital_names()
    assert i18n.tr("Print Density") == "Print Density"
    assert shown_scale("density") is None
    assert i18n.other_names("Print Density") == ("Exposure",)
    try:
        i18n.configure("en", i18n.DIGITAL)
        assert i18n.digital_names()
        assert i18n.tr("Print Density") == "Exposure"
        assert i18n.tr("Analysis Buffer") == "Analysis Buffer"
        assert i18n.tr("Print Density {value}", value="+1") == "Exposure +1"
        assert i18n.other_names("Exposure") == ("Print Density",)
        # A color patch is no control.
        assert (i18n.tr("Cyan"), i18n.tr_plain("Cyan")) == ("Red/Cyan", "Cyan")
    finally:
        i18n.configure("en")
    assert not i18n.digital_names()


@pytest.mark.parametrize("lang", OTHER_LANGUAGES)
def test_every_language_has_every_digital_name(lang: str) -> None:
    english = json.loads(CATALOG.read_text(encoding="utf-8"))
    base = json.loads(CATALOG.with_name(f"{lang}.json").read_text(encoding="utf-8"))
    catalog = json.loads(CATALOG.with_name(f"digital.{lang}.json").read_text(encoding="utf-8"))
    expected = {source for source, text in english.items() if not _ENGLISH_ONLY.search(source + text)}
    assert sorted(expected - catalog.keys()) == []
    # A language may change more texts, where its Digital set uses another word throughout.
    assert catalog.keys() <= _texts() and not {source for source in catalog if _ENGLISH_ONLY.search(source)}
    for source, text in catalog.items():
        assert text and text != base[source], source
        assert i18n.fields(source) == i18n.fields(text), source
        assert re.findall(r"</?[A-Za-z][^>]*>", source) == re.findall(r"</?[A-Za-z][^>]*>", text), source
        for name in re.findall(r"\(Darkroom: ([^)]*)\)", english.get(source, "")):
            assert re.search(rf"[(（]{re.escape(base['Darkroom'])}\s*[:：]\s*{re.escape(base[name])}[)）]", text), (source, base[name])
        assert not _darkroom_words(base, text), source
    for name in catalog:
        for suffix in (" ↑/↓", " Trim", " {value}"):
            if name + suffix in catalog:
                assert catalog[name].casefold() in catalog[name + suffix].casefold(), name + suffix
    for card in _CARDS:
        assert len({catalog.get(name) or base[name] for name in card}) == len(card), card


@pytest.mark.parametrize("lang", ["en", *OTHER_LANGUAGES])
def test_two_texts_get_one_digital_text_only_where_they_name_one_thing(lang: str) -> None:
    catalog = json.loads(CATALOG.with_name(f"digital.{lang}.json").read_text(encoding="utf-8"))
    sources: dict[str, set[str]] = {}
    for source, text in catalog.items():
        sources.setdefault(text, set()).add(source)
    shared = sorted(tuple(sorted(group)) for group in sources.values() if len(group) > 1)
    assert set(shared) <= {("Flash", "Preflash"), ("Grade", "ISO-R Grade")}


def test_the_english_digital_texts_follow_the_spelling_rules() -> None:
    texts = json.loads(CATALOG.read_text(encoding="utf-8")).values()
    assert not [text for text in texts if BRITISH.search(text) or "..." in text or "—" in text]


def _darkroom_words(base: dict[str, str], text: str) -> list[str]:
    """The darkroom names left in a Digital text, outside the brackets that give them on purpose."""
    outside = re.sub(rf"[(（]{re.escape(base['Darkroom'])}\s*[:：][^)）]*[)）]", "", text).casefold()
    return [base[name] for name in _DARKROOM_ONLY if base[name].casefold() in outside]


def test_another_language_changes_its_names_and_numbers_too(qapp) -> None:
    try:
        i18n.configure("de")
        assert (i18n.tr("Print Density"), i18n.digital_names()) == ("Abzugsdichte", False)
        i18n.configure("de", i18n.DIGITAL)
        assert (i18n.tr("Print Density"), i18n.digital_names()) == ("Belichtung", True)
        assert shown_scale("density").shown(0.7) == 0.3
        entry = make_entry("slider", i18n.tr("Print Density"), "", None)
        assert rank([entry], "abzugsdichte") == rank([entry], "belichtung") == [entry]
    finally:
        i18n.configure("en")


def test_every_digital_tooltip_is_short_and_names_the_darkroom_control(digital) -> None:
    panel = RightPanel(FakeController(FakeRepo()))
    panel.apply_shortcut_tooltips()
    controls = panel.controls_panel
    controls.apply_shortcut_tooltips()
    tips = {_plain(w.toolTip()) for w in panel.findChildren(QWidget)} - {""}
    assert not sorted(t for t in tips if len(_WORD.findall(t)) > MAX_WORDS)
    assert not sorted(t for t in tips if "—" in t)
    for slider, name, darkroom in (
        (controls.tone_sidebar.density_slider, "Exposure", "Print Density"),
        (controls.tone_sidebar.grade_slider, "Contrast", "ISO-R Grade"),
        (controls.tone_sidebar.shadow_density_slider, "Shadows", "Shadows Density"),
        (controls.tone_sidebar.highlight_density_slider, "Highlights", "Highlights Density"),
        (controls.tone_sidebar.shadow_grade_slider, "Shadow Contrast", "Shadows Grade"),
        (controls.tone_sidebar.highlight_grade_slider, "Highlight Contrast", "Highlights Grade"),
        (controls.tone_sidebar.preflash_slider, "Highlight Detail", "Preflash"),
        (controls.tone_sidebar.contrast_mask_slider, "Local Tone Mapping", "Contrast Mask"),
        (controls.paper_sidebar.midtone_gamma_slider, "Midtone Contrast", "Snap"),
        (controls.paper_sidebar.toe_slider, "Soft Lows", "Toe"),
        (controls.paper_sidebar.sh_slider, "Soft Highs", "Shoulder"),
        (controls.color_sidebar.cyan_slider, "Red/Cyan", "Cyan"),
        (controls.color_sidebar.magenta_slider, "Green/Magenta", "Magenta"),
        (controls.color_sidebar.yellow_slider, "Blue/Yellow", "Yellow"),
        (controls.paper_sidebar.dye_separation_slider, "Print Saturation", "Dye Separation"),
        (controls.paper_sidebar.dye_separation_trim_slider, "Print Saturation", "Dye Separation"),
        (controls.paper_sidebar.separation_damping_slider, "Color Protection", "Separation Damping"),
        (controls.autocrop_sidebar.rebate_trim_slider, "Border Trim", "Rebate Trim"),
        (controls.lab_sidebar.saturation_slider, "Saturation", "Chroma"),
        (controls.lab_sidebar.clahe_slider, "Clarity", "CLAHE"),
        (controls.finish_sidebar.vignette_burn_slider, "Amount", "Burn"),
        (controls.local_sidebar.grade_slider, "Contrast", "Grade"),
        (controls.local_sidebar.flash_slider, "Highlight Detail", "Flash"),
    ):
        assert slider.label.text() == name
        assert f"(Darkroom: {darkroom})" in _plain(slider.toolTip()), name
    assert controls.local_sidebar.burn_slider.label.text() == "Burn"
    assert controls.lab_sidebar.chroma_denoise_slider.label.text() == "Chroma Denoise"
    assert controls.tone_sidebar.white_point_slider.label.text() == "White Point"


# --- the guide ---


def test_the_digital_guide_follows_its_darkroom_panels(digital) -> None:
    english, digital_panels = _localized_guides("en"), _read_guides(f"negpy/translations/{GUIDE.name}")
    recorded = dict(re.findall(r"^<!--\s*panel:([a-z_]+)\s+src:([0-9a-f]{8})\s*-->$", GUIDE.read_text(encoding="utf-8"), re.M))
    assert recorded.keys() == digital_panels.keys()
    stale = {k: hashlib.sha256(english[k].encode()).hexdigest()[:8] for k in recorded}
    assert recorded == stale, "Update these panels of USER_GUIDE.digital.en.md from docs/USER_GUIDE.md, then their src: hashes"
    names = re.compile(
        r"Print Density|ISO-R|Auto (Density|Grade)|\*\*(Shadows |Highlights )?Grade|Snap|\bToe\b|Shoulder|Preflash|Contrast Mask|\bChroma\b(?! Denoise)|CLAHE"
        r"|Dye Separation|Separation Damping|Filtration|[Rr]ebate"
    )
    for key in english:
        text = guide_markdown(key)
        assert text == digital_panels.get(key, english[key])
        assert not names.search(re.sub(r"Darkroom: [^)]*\)", "", text)), key
        assert len(re.findall(r"[^\W\d_][\w'’-]*", text)) <= 350, key


@pytest.mark.parametrize("lang", [lang for lang in OTHER_LANGUAGES if GUIDE.with_name(f"USER_GUIDE.{lang}.md").exists()])
def test_every_language_with_a_guide_has_the_digital_one(lang: str) -> None:
    english = _read_guides(f"negpy/translations/{GUIDE.name}")
    path = GUIDE.with_name(f"USER_GUIDE.digital.{lang}.md")
    panels = _read_guides(f"negpy/translations/{path.name}")
    recorded = dict(re.findall(r"^<!--\s*panel:([a-z_]+)\s+src:([0-9a-f]{8})\s*-->$", path.read_text(encoding="utf-8"), re.M))
    # Auto Crop's only new name is Border Trim, which the other languages have already (_ENGLISH_ONLY).
    assert panels.keys() == english.keys() - {"autocrop"}
    current = {key: hashlib.sha256(english[key].encode()).hexdigest()[:8] for key in panels}
    assert recorded == current, f"Update these panels from {GUIDE.name}, then their src: hashes"
    base = json.loads(CATALOG.with_name(f"{lang}.json").read_text(encoding="utf-8"))
    darkroom = _read_guides(f"negpy/translations/USER_GUIDE.{lang}.md")
    for key, text in panels.items():
        assert not _darkroom_words(base, text), key
        assert text != darkroom[key], key
        assert len(_ITEM.findall(text)) == len(_ITEM.findall(english[key])), key


def test_a_panel_without_new_names_stays_in_its_language() -> None:
    assert _localized_guides("de", True)["autocrop"] == _localized_guides("de")["autocrop"] != _localized_guides("en", True)["autocrop"]


def test_a_language_without_a_guide_shows_the_english_digital_one() -> None:
    assert not GUIDE.with_name("USER_GUIDE.vi.md").exists()
    assert _localized_guides("vi", True) == _localized_guides("en", True) != _localized_guides("en")


# --- the numbers ---


def test_every_scale_is_checked_here() -> None:
    trims = {
        f"{f}_trim_{c}"
        for f in ("grade", "shadow_grade", "highlight_grade", "white_point", "black_point")
        for c in ("red", "green", "blue")
    }
    assert _SCALES.keys() == _ENDS.keys() | trims
    for trim in trims:  # a layer's trim shows the numbers of its slider; only the overall Contrast's runs over less
        field = trim.split("_trim_")[0]
        same_as = {"grade": "grade_trim_red", "white_point": "white_point_offset", "black_point": "black_point_offset"}.get(field, field)
        assert _SCALES[trim] is _SCALES[same_as], trim


def test_every_panel_slider_runs_over_its_digital_ends(digital) -> None:
    controls = RightPanel(FakeController(FakeRepo())).controls_panel
    tone, local = controls.tone_sidebar, controls.local_sidebar
    sliders = {
        "density": tone.density_slider,
        "grade": tone.grade_slider,
        "grade_trim_red": tone.grade_trim_slider,
        "shadow_density": tone.shadow_density_slider,
        "highlight_density": tone.highlight_density_slider,
        "shadow_grade": tone.shadow_grade_slider,
        "highlight_grade": tone.highlight_grade_slider,
        "white_point_offset": tone.white_point_slider,
        "black_point_offset": tone.black_point_slider,
        "contrast_mask_strength": tone.contrast_mask_slider,
        "preflash": tone.preflash_slider,
        "diffusion": tone.diffusion_slider,
        "vignette_stops": controls.finish_sidebar.vignette_burn_slider,
        "mask_grade": local.grade_slider,
        "mask_flash": local.flash_slider,
    }
    assert sliders.keys() == _ENDS.keys()
    for field, slider in sliders.items():
        low, high = sorted(_ENDS[field][2:4])
        scale = shown_scale(field)
        track = 10**scale.decimals
        assert [slider.slider.minimum(), slider.slider.maximum()] == [low * track, high * track], field
        slider.slider.setValue(slider.slider.maximum())
        assert slider.value() == scale.stored(high), field
        assert slider.spin.text() == f"{high:.{scale.decimals}f}" + (" st" if field == "vignette_stops" else ""), field
        slider.timer.stop()  # a waiting value would go out in a later test
        slider.max_wait.stop()


@pytest.mark.parametrize("field", _ENDS)
def test_a_slider_shows_round_ends_and_every_shown_number_comes_back(digital, field: str) -> None:
    low, high, shown_low, shown_high, step, key_step = _ENDS[field]
    scale = shown_scale(field)
    assert (scale.step, scale.key_step) == (step, key_step)
    assert (scale.shown(low), scale.shown(high)) == (shown_low, shown_high)
    ends = sorted((shown_low, shown_high))
    for i in range(round(ends[0] * 10**scale.decimals), round(ends[1] * 10**scale.decimals) + 1):
        shown = i / 10**scale.decimals
        stored = scale.stored(shown)
        assert low <= stored <= high
        assert scale.shown(stored) == shown


def test_an_untouched_edit_shows_zero(digital) -> None:
    for config in (ExposureConfig(), WorkspaceConfig().process, FinishConfig()):
        for f in fields(config):
            if (scale := shown_scale(f.name)) is not None:
                assert scale.text(getattr(config, f.name)) in ("0", "0.00"), f.name


def _grade() -> CompactSlider:
    return CompactSlider("ISO-R Grade", 50.0, 180.0, 115.0, step=1.0, inverted=True, unit=" R", scale=shown_scale("grade"))


def _density() -> CompactSlider:
    return CompactSlider("Print Density", -1.0, 3.0, 1.0, scale=shown_scale("density"))


def _type(slider: CompactSlider, text: str) -> None:
    slider.spin.lineEdit().setText(text)
    QTest.keyClick(slider.spin, Qt.Key.Key_Return)


def test_right_and_plus_raise_the_shown_number(digital) -> None:
    slider = _density()
    assert slider.slider.right_raises and not slider.slider.invertedAppearance()
    slider.slider.setValue(slider.slider.maximum())  # the right end
    assert (slider.value(), slider.spin.text()) == (-1.0, "2.00")
    slider.replace_value(1.0)
    slider.step(1)
    assert (slider.value(), slider.spin.text()) == (0.99, "0.01")
    slider.spin.stepUp()
    assert (slider.value(), slider.spin.text()) == (0.98, "0.02")
    grade = _grade()
    grade.step(1)
    assert (grade.value(), grade.spin.text()) == (114.35, "1")


def test_a_step_stops_at_the_end(digital) -> None:
    slider = _density()
    slider.setValue(-1.0)
    slider.step(1)
    assert slider.value() == -1.0
    slider.spin.stepUp()
    assert slider.value() == -1.0
    slider.spin.stepDown()
    assert slider.value() == -0.99


@pytest.mark.parametrize(
    "text,stored,shown", [("25", 98.75, "25"), ("-40", 141.0, "-40"), ("+10", 108.5, "10"), ("300", 50.0, "100"), ("-300", 180.0, "-100")]
)
def test_a_typed_number_is_read_in_the_shown_units(digital, text: str, stored: float, shown: str) -> None:
    slider = _grade()
    committed = MagicMock()
    slider.valueCommitted.connect(committed)
    _type(slider, text)
    assert (slider.value(), slider.spin.text()) == (stored, shown)
    committed.assert_called_once_with(stored)


def test_a_number_with_its_unit_is_read(digital) -> None:
    slider = CompactSlider("Amount", -2.0, 2.0, 0.0, unit=" st", scale=shown_scale("vignette_stops"))
    _type(slider, "0.50 st")
    assert (slider.value(), slider.spin.text()) == (-0.5, "0.50 st")
    assert slider.spin.validate("- st", 1)[0] == QValidator.State.Intermediate  # the first key of a negative number


def test_a_click_on_a_sign_draws_one_step_and_saves_it(digital) -> None:
    slider = _grade()
    drawn, saved = [], []
    slider.valueChanged.connect(drawn.append)
    slider.valueCommitted.connect(saved.append)
    slider.slider.stepPressed.emit(1)
    slider.timer.timeout.emit()  # what the step scheduled
    assert (slider.timer.isActive() or slider.max_wait.isActive(), drawn, saved) == (True, [114.35], [])
    slider.slider.stepReleased.emit()
    assert (slider.spin.text(), saved) == ("1", [114.35])


def test_wheel_and_keys_move_by_the_shown_step(digital, monkeypatch) -> None:
    mask = CompactSlider("Grade", -40.0, 40.0, 0.0, step=5.0, precision=1, unit=" R", inverted=True, scale=shown_scale("mask_grade"))
    for slider, notch in ((_grade(), "3"), (_density(), "0.03"), (mask, "10")):
        monkeypatch.setattr(slider.slider, "hasFocus", lambda: True)
        _slow_notch(slider, 1)
        assert slider.spin.text() == notch
        slider.timer.stop()  # a waiting value would go out in a later test
        slider.max_wait.stop()
    mask.setValue(0.0)
    QTest.keyClick(mask.slider, Qt.Key.Key_Right)
    assert mask.spin.text() == "5"
    end = _density()
    end.setValue(-1.0)
    QTest.keyClick(end.spin, Qt.Key.Key_Down)
    assert end.spin.text() == "1.99"


def test_a_number_past_the_end_can_be_typed(digital) -> None:
    slider = _grade()
    slider.spin.selectAll()
    QTest.keyClicks(slider.spin, "300")
    QTest.keyClick(slider.spin, Qt.Key.Key_Return)
    assert slider.value() == 50.0


def test_shift_moves_ten_shown_steps(digital, monkeypatch) -> None:
    monkeypatch.setattr("negpy.desktop.view.widgets.sliders.QApplication.keyboardModifiers", lambda: Qt.KeyboardModifier.ShiftModifier)
    slider = _grade()
    slider.step(1)
    assert slider.spin.text() == "10"


@pytest.mark.parametrize("text", ["", "-", "abc", "nan", "1e5"])
def test_text_that_is_no_number_changes_nothing(digital, text: str) -> None:
    slider = _grade()
    slider.setValue(108.5)
    _type(slider, text)
    assert (slider.value(), slider.spin.text()) == (108.5, "10")


def test_a_comma_is_read_as_a_point(digital) -> None:
    slider = _density()
    _type(slider, "0,25")
    assert slider.value() == 0.75


def test_a_value_between_two_shown_numbers_survives_enter(digital) -> None:
    slider = _grade()
    slider.setValue(108.37)
    committed = MagicMock()
    slider.valueCommitted.connect(committed)
    assert slider.spin.text() == "10"
    QTest.keyClick(slider.spin, Qt.Key.Key_Return)
    _type(slider, "10")
    assert slider.value() == 108.37
    committed.assert_not_called()


@pytest.mark.parametrize("field, text, value, shown", [("white_point_offset", "0.4", 0.0, "0"), ("density", "0.128", 0.87, "0.13")])
def test_a_typed_number_is_stored_as_it_shows(digital, field: str, text: str, value: float, shown: str) -> None:
    low, high = _ENDS[field][:2]
    slider = CompactSlider("", low, high, 1.0 if field == "density" else 0.0, scale=shown_scale(field))
    _type(slider, text)
    assert (slider.value(), slider.spin.text()) == (value, shown)


@pytest.mark.parametrize("names", [i18n.DARKROOM, i18n.DIGITAL])
def test_values_between_two_shown_numbers_are_saved_only_when_edited(qapp, names: str) -> None:
    try:
        i18n.configure("en", names)
        saved = []

        def slider(value: float) -> CompactSlider:
            row = _density()
            row.setValue(value)
            row.valueCommitted.connect(saved.append)
            return row

        # Another photo's value that shows the same number, then the focus leaves the box.
        other = slider(0.8627)
        other.setValue(0.8601)
        other.spin.editingFinished.emit()
        QTest.keyClick(other.spin, Qt.Key.Key_Return)
        assert saved == []
        # A reset, although the number shown is the default's already.
        reset = slider(1.003)
        reset._reset_to_default()
        assert saved.pop() == 1.0 and not saved
        # A held step onto the meter's own value: the render brings that value while the sign is down.
        held = slider(0.87 if names == i18n.DIGITAL else 0.85)
        held.slider.stepPressed.emit(1)
        held.timer.stop()
        held._emit_value()
        held.setValue(0.8627)
        held.slider.stepReleased.emit()
        assert saved == [held.value()] and round(saved[0], 2) == 0.86
    finally:
        i18n.configure("en")


def test_an_automatic_value_at_its_default_reads_unedited(digital) -> None:
    slider = _density()
    slider.set_default(0.9341)
    slider.setValue(0.9341)
    assert slider.property("edited") is False
    slider.step(1)
    assert slider.property("edited") is True
    slider._reset_to_default()
    assert slider.is_default(0.9341) and slider.property("edited") is False


def test_a_clone_shows_and_sends_the_same_numbers(digital) -> None:
    source = _grade()
    source.setValue(89.0)
    clone = clone_slider(source)
    clone.setValue(source.value())
    assert clone.spin.text() == source.spin.text() == "40"
    clone.step(1)
    source.mirror_value(clone.value(), commit=True)
    assert (source.value(), source.spin.text()) == (88.35, "41")


# --- one edit under both sets ---

_EDIT = dict(
    density=0.8137,
    grade=93.0,
    shadow_density=-0.45,
    highlight_density=0.203,
    shadow_grade=-12.0,
    highlight_grade=7.0,
    grade_trim_red=4.0,
    preflash=0.123,
    diffusion=0.31,
    contrast_mask_strength=0.42,
    auto_exposure=False,
    auto_normalize_contrast=False,
)


def _grade_at(value: float, scale) -> tuple[CompactSlider, list[float]]:
    slider = CompactSlider("ISO-R Grade", 50.0, 180.0, 115.0, value=value, step=1.0, precision=1, inverted=True, scale=scale)
    saved: list[float] = []
    slider.valueCommitted.connect(saved.append)
    return slider, saved


def _send(slider: CompactSlider) -> None:
    slider.timer.stop()
    slider._on_trailing()


@pytest.mark.parametrize("copy", [False, True])
@pytest.mark.parametrize("limit", [133.0, 133.6])
@pytest.mark.parametrize("scale", [None, _SCALES["grade"]], ids=["darkroom", "digital"])
def test_a_held_step_that_the_render_stops_at_a_limit_is_saved(qapp, scale, limit: float, copy: bool) -> None:
    """The render answers with the photo's softest grade while the sign is still down, here or on a copy."""
    source, saved = _grade_at(130.0, scale)
    held = clone_slider(source) if copy else source
    if copy:
        held.setValue(130.0)
        held.valueChanged.connect(lambda value: source.mirror_value(value, commit=False))
        held.valueCommitted.connect(lambda value: source.mirror_value(value, commit=True))
    for _ in range(2):  # the second hold starts at the limit and changes nothing
        held.slider.press_at(2, Qt.KeyboardModifier.NoModifier)
        for _ in range(5):
            held.step(1 if scale is None else -1)  # softer, and Contrast falls
            _send(held)
            answer = min(held.value(), limit)
            source.setValue(answer)
            held.setValue(answer)
        held.slider.release()
        assert saved and saved[0] == pytest.approx(limit, abs=0.5)
        source.setValue(limit)
        held.setValue(limit)
    if scale is not None or limit == 133.0:  # Darkroom's box rounds 133.6, and that commit is older
        assert len(saved) == 1


@pytest.mark.parametrize("scale", [None, _SCALES["grade"]], ids=["darkroom", "digital"])
def test_a_wheel_step_leaves_nothing_to_save_on_the_next_photo(qapp, scale) -> None:
    """The session saves a wheel step itself, when Undo or another photo ends it."""
    slider, saved = _grade_at(100.0, scale)
    slider.step(1)
    _send(slider)
    assert slider.value() != 100.0
    slider.setValue(142.37)  # Undo, or the next photo
    handle = slider.slider._handle_x()
    slider.slider.press_at(handle, Qt.KeyboardModifier.NoModifier)
    slider.slider.release()
    slider.spin.editingFinished.emit()
    QTest.keyClick(slider.spin, Qt.Key.Key_Return)
    assert saved == [] and not slider.timer.isActive()


def test_a_held_step_leaves_nothing_to_save_on_the_other_sliders(qapp) -> None:
    held, _ = _grade_at(100.0, None)
    other, saved = _grade_at(120.0, None)
    held.slider.press_at(2, Qt.KeyboardModifier.NoModifier)
    _send(held)
    other.setValue(125.37)  # an automatic value that moves with the held one
    held.slider.release()
    other.slider.press_at(other.slider._handle_x(), Qt.KeyboardModifier.NoModifier)
    other.slider.release()
    assert saved == []


@pytest.mark.parametrize("by_wheel", [True, False])
def test_a_slider_that_a_held_step_moves_saves_its_way_back(qapp, by_wheel: bool) -> None:
    """Temperature moves Magenta. The step that Magenta sent before belongs to no hold any more."""
    slider, saved = _grade_at(100.0, None)
    held, _ = _grade_at(120.0, None)
    if by_wheel:
        slider.step(1)
        _send(slider)
    else:
        slider.slider.press_at(2, Qt.KeyboardModifier.NoModifier)
        _send(slider)
        slider.slider.release()
    before = 100.0 if by_wheel else slider.value()
    saved.clear()
    held.slider.press_at(2, Qt.KeyboardModifier.NoModifier)
    _send(held)
    slider.setValue(107.0)
    held.slider.release()
    _type(slider, f"{before:.0f}")
    assert saved == [before]


@pytest.mark.parametrize("held", [True, False])
def test_a_sign_pressed_at_the_end_of_a_copy_counts_for_that_press_only(qapp, held: bool) -> None:
    source, saved = _grade_at(100.0, None)
    other, _ = _grade_at(120.0, None)
    copy = clone_slider(source)
    copy.setValue(100.0)
    copy.valueChanged.connect(lambda value: source.mirror_value(value, commit=False))
    copy.valueCommitted.connect(lambda value: source.mirror_value(value, commit=True))
    source.step(80)  # the wheel, to the end of the track
    _send(source)
    assert source.value() == 180.0
    copy.setValue(180.0)
    copy.slider.press_at(2, Qt.KeyboardModifier.NoModifier)
    _send(copy)
    copy.slider.release()
    assert saved == []
    if held:  # the other slider moves this one
        other.slider.press_at(2, Qt.KeyboardModifier.NoModifier)
        _send(other)
    source.setValue(179.0)
    other.slider.release()
    _type(source, "100")
    assert saved == [100.0]


def test_a_copy_dragged_away_and_back_leaves_nothing_to_save(qapp) -> None:
    slider = CompactSlider("Print Density", 0.0, 2.0, 1.0, value=0.8)
    saved = []
    slider.valueCommitted.connect(saved.append)
    slider.mirror_value(1.2, commit=False)
    slider.mirror_value(0.8, commit=False)
    slider.setValue(0.5613)  # the next photo
    slider.spin.editingFinished.emit()
    assert saved == []


@pytest.mark.parametrize("names", [i18n.DARKROOM, i18n.DIGITAL])
def test_opening_an_edit_writes_nothing_back(qapp, names: str) -> None:
    try:
        i18n.configure("en", names)
        controller = MagicMock()
        controller.state = AppState()
        config = controller.state.config
        config = replace(
            config,
            exposure=replace(config.exposure, **_EDIT),
            process=replace(config.process, white_point_offset=0.0337, black_point_offset=-0.12),
        )
        controller.state.config = config
        sidebar = ToneSidebar(controller)
        for channel in range(4):
            sidebar.ch_btn.setCurrentIndex(channel)
            sidebar.sync_ui()
        sidebar.ch_btn.setCurrentIndex(0)
        for slider in sidebar.findChildren(CompactSlider):
            sent = []
            slider.valueChanged.connect(sent.append)
            slider.valueCommitted.connect(sent.append)
            slider.spin.editingFinished.emit()  # the focus leaves
            QTest.keyClick(slider.spin, Qt.Key.Key_Return)
            assert not slider.timer.isActive() and sent == [], (slider.label.text(), sent)
        controller.apply_config.assert_not_called()
        if names == i18n.DIGITAL:
            assert sidebar.grade_slider.value() == 93.0
            assert sidebar.density_slider.value() == 0.8137
            assert sidebar.white_point_slider.value() == 0.0337
    finally:
        i18n.configure("en")


def test_a_presets_list_of_settings_uses_the_names_of_the_set(qapp) -> None:
    preset = {"density": 0.7, "wb_cyan": 0.2, "clahe_strength": 0.3}
    assert preset_summary(preset) == "Tone: Print Density\nFiltration: Cyan\nLab: CLAHE"
    try:
        i18n.configure("en", i18n.DIGITAL)
        assert preset_summary(preset) == "Tone: Exposure\nColor: Red/Cyan\nLab: Clarity"
        i18n.configure("de")
        assert "Print Density" not in preset_summary(preset)
    finally:
        i18n.configure("en")


def test_the_same_edit_reads_in_each_sets_own_units(qapp) -> None:
    preset = {"density": 0.7, "grade": 102.0, "grade_trim_red": -3.0, "white_point_offset": 0.05, "vignette_stops": 0.5, "saturation": 1.2}
    darkroom = dict(preset_values(preset))
    assert darkroom["Print Density"] == "0.7" and darkroom["ISO-R Grade"] == "102" and darkroom["Vignette Burn"] == "0.5"
    try:
        i18n.configure("en", i18n.DIGITAL)
        values = {i18n.tr(label): value for label, value in preset_values(preset)}
        assert values["Exposure"] == "0.30"
        assert values["Contrast"] == "20"
        assert values["Contrast Trim"] == "R10 G0 B0"
        assert values["White Point"] == "10"
        assert values["Vignette Amount"] == "-0.50"
        assert values["Saturation"] == "1.2"
    finally:
        i18n.configure("en")


def _record() -> tuple[ExposureConfig, LocalAdjustmentsConfig, FinishConfig]:
    exposure = ExposureConfig(
        density=0.7, grade=102.0, shadow_density=-0.2, highlight_density=0.1, shadow_grade=-5.0, highlight_grade=10.0,
        preflash=0.3, toe=0.1, midtone_gamma=0.2, auto_exposure=False, auto_normalize_contrast=False,
    )  # fmt: skip
    masks = (LocalMask(vertices=SQUARE, stops=0.5, grade=-13.0), LocalMask(vertices=SQUARE, flash=0.25))
    return exposure, LocalAdjustmentsConfig(masks=masks), FinishConfig(vignette_stops=0.5)


def test_printing_notes_use_the_shown_names_and_numbers(digital) -> None:
    lines = recipe_lines(*_record())
    assert lines[1:-1] == [
        "Exposure 0.30",
        "Shadows +20 · Highlights -10",
        "Contrast 20 · shadows +10, highlights -20",
        "Soft Lows +0.10 · Soft Highs +0.00",
        "Midtone Contrast +0.20",
        "Highlight Detail 30",
        "Vignette −½ stop",
    ]
    exposure, local, _ = _record()
    burn, flash = mask_notes(local, exposure.grade)
    assert burn.summary == "1 Burn +½ Contrast +32"  # a mask's Burn keeps its direction; its contrast is its slider's
    assert mask_notes(local)[0].badge == "1 +½ Contrast +32"
    assert (flash.summary, flash.badge) == ("2 Highlight Detail 25", "2 Highlight Detail 25")  # its name once
    masks = (LocalMask(vertices=SQUARE, grade=-10.0), LocalMask(vertices=SQUARE, grade=-10.0, flash=0.25))
    assert [note.summary for note in mask_notes(LocalAdjustmentsConfig(masks=masks))] == [
        "1 Contrast +25",
        "2 Contrast +25 Highlight Detail 25",
    ]


def test_printing_notes_keep_the_darkroom_record(qapp) -> None:
    lines = recipe_lines(*_record())
    assert lines[1:-1] == [
        "Print Density 0.70",
        "Zone density: shadows -0.20 · highlights +0.10",
        "Grade ISO-R 102 · split -5/+10",
        "Toe +0.10 · Shoulder +0.00",
        "Snap +0.20",
        "Preflash 0.30 of threshold",
        "Edge burn +½ stop",
    ]


def test_the_test_strip_shows_the_sliders_names_and_numbers(digital, proof_canvas) -> None:  # noqa: F811
    proof = _open(proof_canvas)
    view, state = proof_canvas.proof_view, proof_canvas.state
    state.config = replace(state.config, exposure=replace(ExposureConfig(), grade=103.0, density=0.89))
    view.sync()
    at = [cell.slot for cell in proof.cells]
    assert {at[i]: words for i, *words in view._columns} == {
        (0, 0): ["Contrast", "18"],
        (-1, 0): ["Softer", "-15"],
        (1, 0): ["Harder", "+15"],
    }
    assert {at[i]: words for i, *words in view._rows} == {
        (0, 0): ["Exposure", "0.11"],
        (0, -1): ["Lighter", "+0.2"],
        (0, 1): ["Darker", "-0.2"],
    }


def test_the_distance_from_the_start_ends_on_the_sliders_numbers(digital, proof_canvas) -> None:  # noqa: F811
    _open(proof_canvas)
    exposure = replace(proof_canvas.state.config.exposure, grade=109.0, density=1.0)
    proof_canvas.state.config = replace(proof_canvas.state.config, exposure=exposure)
    # The slider shows 19 for 102.5. Rounded as a grade first, it would read 20.
    _pick(proof_canvas, grade=102.5, density=0.8)
    assert proof_canvas.overlay.proof_moves() == ["Exposure 0.00 → 0.20", "Contrast 9 → 19"]


def test_the_picker_names_its_steps(digital) -> None:
    old = WorkspaceConfig()
    new = replace(old, exposure=replace(old.exposure, grade=old.exposure.grade - 13.0))
    assert move_summary(old, new, start_pick_better(old)) == "Contrast +20"
    assert shown_change("density", 0.1) == -0.1
    # The smallest steps still show that the print moved.
    assert (shown_change("density", -0.004), shown_change("preflash", 0.003), shown_change("grade", 0.0)) == (0.004, 0.3, 0.0)
    assert shown_text("wb_cyan", 0.5, "+.2f") == "+0.50"  # a field with one number for both sets
    assert (shown_text("mask_grade", 0.0, "+.0f"), str(shown_change("density", 0.0))) == ("0", "0.0")  # no sign


def test_a_mask_row_names_each_value_once(digital) -> None:
    from negpy.desktop.view.widgets.elided_label import ElidedLabel

    controller = MagicMock()
    controller.state = AppState()
    sidebar = LocalSidebar(controller)
    texts = {
        "1.  Burn   +0.50 st  Contrast +25  Highlight Detail 30": LocalMask(vertices=SQUARE, stops=0.5, grade=-10.0, flash=0.3),
        "1.  Contrast   +25": LocalMask(vertices=SQUARE, grade=-10.0),
        "1.  Contrast   +25  Highlight Detail 30": LocalMask(vertices=SQUARE, grade=-10.0, flash=0.3),
        "1.  Highlight Detail   30": LocalMask(vertices=SQUARE, flash=0.3),
    }
    for text, mask in texts.items():
        controller.state.config = replace(controller.state.config, local=LocalAdjustmentsConfig(masks=(mask,)))
        row = sidebar._build_mask_row(0, mask)
        label = row.findChild(ElidedLabel)
        assert label.text() == text
        assert label.minimumSizeHint().width() == 0  # a narrow panel ends it in … and shows all of it on hover
    picked = MagicMock()
    row.clicked.connect(picked)
    row.resize(300, 30)
    row.show()
    QTest.mouseClick(label, Qt.MouseButton.LeftButton)
    picked.assert_called_once()


# --- finding and choosing ---


@pytest.mark.parametrize("lang", ["en", *OTHER_LANGUAGES])
def test_find_takes_the_name_of_either_set(qapp, lang: str) -> None:
    catalog = json.loads(CATALOG.with_name(f"digital.{lang}.json").read_text(encoding="utf-8"))
    base = json.loads(CATALOG.with_name(f"{lang}.json").read_text(encoding="utf-8")) if lang != "en" else {}
    names = {source: (base.get(source, source), text) for source, text in catalog.items() if len(source) <= 25 and "{" not in source}
    assert {"Print Density", "Cyan", "Dye Separation", "Separation Damping", "Filtration", "Printing Aids"} <= names.keys()
    try:
        for names_set in (i18n.DARKROOM, i18n.DIGITAL):
            i18n.configure(lang, names_set)
            for source, queries in names.items():
                entry = make_entry("slider", i18n.tr(source), "", None)
                for query in queries:
                    assert rank([entry], query) == [entry], (names_set, source, query)
    finally:
        i18n.configure("en")


def test_find_puts_an_old_name_before_texts_that_only_hold_it(digital) -> None:
    exposure = make_entry("slider", "Exposure", "Exposure › Tone", None)
    probe = make_entry("action", "Probe at cursor (zone, print density…)", "", "probe")
    assert rank([probe, exposure], "print density") == [exposure, probe]
    scan, tone = (make_entry("slider", "Exposure", "", s) for s in (CompactSlider("Exposure", 0.0, 1.0, 0.5), _density()))
    assert rank([scan, tone], "print density")[0] is tone
    vignette = CompactSlider("Amount", 0.0, 1.0, 0.5)
    vignette.find_words = "Burn"
    amount = make_entry("slider", "Amount", "Finish › Finishing", vignette)
    other = make_entry("slider", "Amount", "Setup › Calibration", None)
    burn = make_entry("slider", "Burn", "Exposure › Dodge & Burn", None)
    assert rank([amount, other, burn], "burn") == [burn, amount]


@pytest.mark.parametrize("lang", ["en", "de"])
@pytest.mark.parametrize("names,shown", [(i18n.DARKROOM, "Burn"), (i18n.DIGITAL, "Amount")])
def test_find_takes_the_vignettes_other_name(qapp, lang: str, names: str, shown: str) -> None:
    try:
        i18n.configure(lang, names)
        panel = RightPanel(FakeController(FakeRepo()))
        slider = panel.controls_panel.finish_sidebar.vignette_burn_slider
        entry = make_entry("slider", slider.label.text(), "", slider)
        assert slider.label.text() == i18n.tr(shown)
        assert rank([entry], i18n.tr("Burn")) == rank([entry], i18n.tr("Amount")) == [entry]
    finally:
        i18n.configure("en")


def test_the_digital_names_leave_the_order_of_find_alone(qapp) -> None:
    proof, shoulder = make_entry("action", "Soft Proof", "", "soft_proof"), make_entry("slider", "Shoulder", "", None)
    assert rank([shoulder, proof], "soft") == [proof, shoulder]
    assert rank([proof, shoulder], "soft hi") == [shoulder]
    # The Digital "Blue/Yellow" and "Color" come after what this set calls Blue and Color.
    layer = make_entry("slider", "Black Point (Blue)", "", None, control="Black Point")
    yellow = make_entry("slider", "Yellow (Global)", "", None, control="Yellow")
    assert rank([yellow, layer], "blue") == [layer, yellow]
    card, clip = make_entry("card", "Filtration", "", None), make_entry("slider", "Color Clip", "", None)
    assert rank([card, clip], "color") == [clip, card]
    point = make_entry("slider", "White Point", "Exposure › Tone", None)
    mask = make_entry("slider", "Contrast Mask", "Exposure › Printing Aids", None)
    assert rank([mask, point], "tone") == [point, mask]  # "Local Tone Mapping"


def test_the_tours_guides_use_the_cards_names(digital) -> None:
    from negpy.desktop.view.widgets import section_help_dialog
    from negpy.desktop.view.widgets.tutorial_overlay import TutorialOverlay

    titles = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(section_help_dialog, "SectionHelpDialog", lambda _key, title, **_: titles.append(title) or MagicMock())
        TutorialOverlay._read_more(MagicMock(_idx=0, _steps=[MagicMock(guide=("color", "Filtration"))]))
    assert titles == ["Color"]


def test_preferences_save_the_choice_and_wait_for_a_restart(qapp) -> None:
    repo = FakeRepo()
    dialog = PreferencesDialog(FakeController(repo), None, pinned_keys=set())
    assert dialog.names_choice.currentData() == i18n.DARKROOM
    assert "Print Density" in dialog.names_hint.text()
    dialog.names_choice.setCurrentIndex(1)
    assert repo.data["ui_names"] == i18n.DIGITAL
    assert "Exposure" in dialog.names_hint.text()
    assert not dialog._restart_hint.isHidden()
    assert not i18n.digital_names()
    reopened = PreferencesDialog(FakeController(repo), None, pinned_keys=set())
    assert reopened.names_choice.currentData() == i18n.DIGITAL


def test_an_unknown_saved_choice_is_darkroom(qapp) -> None:
    repo = FakeRepo()
    repo.data["ui_names"] = "chemical"
    assert PreferencesDialog(FakeController(repo), None, pinned_keys=set()).names_choice.currentData() == i18n.DARKROOM
    i18n.configure("en", "chemical")
    assert not i18n.digital_names()


_SHORTCUTS = """
from negpy.kernel.system.i18n import configure
configure('en', 'digital')
from PyQt6.QtWidgets import QApplication
app = QApplication([])
from negpy.desktop.view.shortcut_registry import REGISTRY, default_slider_steps
from negpy.desktop.view.slider_shortcut_groups import SLIDER_GROUP_BY_ID, sign_for_action
from negpy.desktop.view.widgets.shortcut_editor import ShortcutEditorDialog
from negpy.desktop.view.shortcut_registry import default_bindings
from negpy.desktop.view.widgets.shortcuts_overlay import _format_step_value
from negpy.desktop.view.widgets.sliders import CompactSlider
from negpy.features.exposure.shown_units import shown_scale

assert REGISTRY['density_up'].description == 'Exposure up'
slider = CompactSlider('x', 50.0, 180.0, 115.0, scale=shown_scale('grade'))
slider.adjust_by(default_slider_steps()['grade'] * sign_for_action('grade_up'))
assert slider.spin.text() == '10', slider.spin.text()
for gid, inc in (('density', 'density_up'), ('shadow_density', 'shadow_density_inc'), ('vignette_str', 'vignette_str_inc')):
    assert sign_for_action(inc) == -1.0, gid
for gid, inc in (('white_point', 'white_point_inc'), ('preflash', 'preflash_inc'), ('contrast_mask', 'contrast_mask_inc')):
    assert sign_for_action(inc) == 1.0 and SLIDER_GROUP_BY_ID[gid].scale is not None, gid
assert all(sign_for_action(g.dec_action) == -sign_for_action(g.inc_action) for g in SLIDER_GROUP_BY_ID.values())
grade = SLIDER_GROUP_BY_ID['grade']
assert _format_step_value(grade, grade.default_step) == '10'
assert _format_step_value(SLIDER_GROUP_BY_ID['preflash'], 0.05) == '5'

steps = default_slider_steps()
steps['grade'] = 7.0  # saved in the Darkroom set: 7 R is no whole number here
dialog = ShortcutEditorDialog(default_bindings(), steps)
assert dialog.slider_steps() == steps
assert (dialog._step_edits['grade'].value(), dialog._step_edits['grade'].singleStep()) == (11, 10)
dialog._step_edits['grade'].setValue(20)
assert dialog.slider_steps()['grade'] == 13.0
dialog._reset_all()
assert (dialog.slider_steps(), dialog._step_edits['grade'].value()) == ({}, 10)
dialog._step_edits['grade'].setValue(20)
assert dialog.slider_steps() == {'grade': 13.0}
shown = {gid: round(g.shown_step(g.default_step), 6) for gid, g in SLIDER_GROUP_BY_ID.items() if g.scale is not None}
assert shown == {
    'density': 0.01, 'vignette_str': 0.01, 'grade': 10, 'diffusion': 2, 'shadow_density': 1, 'highlight_density': 1,
    'shadow_grade': 1, 'highlight_grade': 1, 'white_point': 1, 'black_point': 1, 'contrast_mask': 1, 'preflash': 1,
}, shown

print('checked')
"""


@pytest.mark.parametrize("names", [i18n.DARKROOM, i18n.DIGITAL])
def test_a_step_of_the_other_set_survives_an_untouched_save(qapp, names: str) -> None:
    """The shortcut groups keep the set of their import, so this checks Darkroom's boxes and either set's saved steps."""
    repo = FakeRepo()
    # 2.5 shows as 3 where Python rounds it to 2.
    foreign = {"grade": 0.65, "shadow_grade": 2.5, "white_point": 0.015, "density": default_slider_steps()["density"]}
    repo.data["shortcut_slider_steps"] = dict(foreign)
    dialog = ShortcutEditorDialog(default_bindings(), load_slider_steps(repo))
    save_slider_steps(repo, dialog.slider_steps())
    assert repo.data["shortcut_slider_steps"] == foreign
    dialog._step_edits["grade"].setValue(4)
    assert dialog.slider_steps()["grade"] == 4.0
    # Typed back to this set's default, a step is no longer saved.
    dialog._step_edits["grade"].setValue(default_slider_steps()["grade"])
    save_slider_steps(repo, dialog.slider_steps())
    assert repo.data["shortcut_slider_steps"].keys() == foreign.keys() - {"grade"}
    # A reset clears the steps of both sets, also one that is this set's default.
    repo.data["shortcut_slider_steps"] = {"white_point": default_slider_steps()["white_point"]}
    dialog = ShortcutEditorDialog(default_bindings(), load_slider_steps(repo))
    dialog._reset_all()
    save_slider_steps(repo, dialog.slider_steps())
    assert repo.data["shortcut_slider_steps"] == {}


def test_shortcuts_step_in_the_shown_units(tmp_path) -> None:
    _run(_SHORTCUTS, tmp_path)


_FIRST_START = """
import os, sys, time, traceback
from PyQt6.QtCore import QEvent, QEventLoop, QProcess, QTimer
from PyQt6.QtWidgets import QApplication, QDialog
answer, user = sys.argv[1], sys.argv[2]
from negpy.desktop.view.widgets import control_names_dialog
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.system.config import APP_CONFIG

def open_repo():
    repo = StorageRepository(APP_CONFIG.edits_db_path, APP_CONFIG.settings_db_path)
    repo.initialize()
    return repo

names = 'Print Density'
if user != 'new':
    os.makedirs(os.path.dirname(APP_CONFIG.settings_db_path), exist_ok=True)
    repo = open_repo()  # all that a start leaves behind that ended at the question
    if user == 'existing':
        repo.save_global_setting('tutorial_seen', True)
    if user == 'saved':
        repo.save_global_setting('ui_names', answer)
    if user == 'killed':  # another language, which the answer keeps
        repo.save_global_setting('ui_language', 'de')
        names = 'Abzugsdichte'
asked = []

def choose(self):
    asked.append(self.choice.currentData())
    assert not {m for m in sys.modules if m.endswith(('.controller', '.shortcut_registry', '.slider_shortcut_groups', '.main_window'))}
    self.choice.setCurrentIndex(self.choice.findData(answer))
    assert (names in self.example.text()) == (answer == 'darkroom')
    if user == 'quits':
        app = QApplication.instance()
        QTimer.singleShot(0, lambda: app.sendEvent(app, QEvent(QEvent.Type.Quit)))
        return QDialog.exec(self)
    # A second launch now finds this one, and its files wait for the window.
    second = 'from negpy.desktop.launch import *; from negpy.kernel.system.config import BASE_USER_DIR; import sys;' \
        'print("taken", hand_off(server_name(BASE_USER_DIR), parse_launch_args(sys.argv[1:])))'
    for files in (['pyproject.toml'], []):
        process = QProcess()
        process.start(sys.executable, ['-c', second, *files])
        while process.state() != QProcess.ProcessState.NotRunning:
            app = QApplication.instance()
            app.processEvents(QEventLoop.ProcessEventsFlag.WaitForMoreEvents, 50)
        assert b'taken True' in bytes(process.readAllStandardOutput().data()), bytes(process.readAllStandardError().data())
    return 0

control_names_dialog.ControlNamesDialog.exec = choose

def report(*_):
    from negpy.desktop.view.slider_shortcut_groups import SLIDER_GROUP_BY_ID
    from negpy.desktop.view.main_window import MainWindow

    window = next(w for w in QApplication.topLevelWidgets() if isinstance(w, MainWindow))
    opened = []
    window.file_browser.restore_hot_folder = window._schedule_onboarding = lambda *_: None
    window.controller.open_launch_request = lambda paths, recipe: opened.append(([os.path.basename(p) for p in paths], recipe.started_app))
    wanted = [(['README.md'], True)] + ([(['pyproject.toml'], False), ([], False)] if asked else [])
    end = time.monotonic() + 10
    while len(opened) < len(wanted) and time.monotonic() < end:
        QApplication.instance().processEvents()
    assert opened == wanted, opened
    name = window.controls_panel.tone_sidebar.density_slider.label.text()
    print('checked', *asked or ['unasked'], name, '|', SLIDER_GROUP_BY_ID['density'].label, '|', open_repo().get_global_setting('ui_names', None), flush=True)
    os._exit(0)

QApplication.exec = report
sys.argv = ['negpy', 'README.md']
from negpy.desktop.main import main
try:
    main()
except SystemExit:
    print('checked', 'quit', open_repo().get_global_setting('ui_names', None), flush=True)
    os._exit(0)
except BaseException:  # the app's threads would keep a failed start alive
    traceback.print_exc()
    os._exit(1)
"""


@pytest.mark.parametrize(
    "answer,user,expected",
    [
        ("darkroom", "new", "checked darkroom Print Density | Print Density ↑/↓ | darkroom"),
        ("digital", "existing", "checked unasked Print Density | Print Density ↑/↓ | None"),
        ("digital", "saved", "checked unasked Exposure | Exposure ↑/↓ | digital"),
        ("digital", "killed", "checked darkroom Belichtung | Belichtung ↑/↓ | digital"),
        ("digital", "quits", "checked quit None"),
    ],
)
def test_only_a_first_start_asks_and_the_answer_needs_no_restart(tmp_path, answer: str, user: str, expected: str) -> None:
    assert expected in _run(_FIRST_START, tmp_path, answer, user)
