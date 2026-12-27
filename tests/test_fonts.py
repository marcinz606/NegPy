"""The macOS system font: even digits, and a semibold in every script a name can be in."""

import sys
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import QChar
from PyQt6.QtGui import QFont, QFontDatabase, QFontMetricsF, QPalette, QTextLayout
from PyQt6.QtWidgets import QLabel, QListWidget, QPushButton

from negpy.desktop.view.styles import fonts, templates

macos_only = pytest.mark.skipif(sys.platform != "darwin", reason="San Francisco ships with macOS only")
SCRIPTS = (QChar.Script.Script_Latin, *fonts._CJK_SCRIPTS, *fonts._MAC_SCRIPT_FONTS)


@pytest.fixture
def app_font(qapp):
    saved = qapp.font()
    yield qapp
    qapp.setFont(saved)
    for script in SCRIPTS:
        QFontDatabase.setApplicationFallbackFontFamilies(script, [])


def _digit_widths(widget) -> set[float]:
    widget.setStyleSheet(f'font-family: "{fonts.ui_font_family()}"; font-size: 13px;')
    widget.ensurePolished()
    metrics = QFontMetricsF(widget.font())
    return {metrics.horizontalAdvance(digit) for digit in "0123456789"}


def _faces(text: str) -> set[str]:
    """The faces that draw *text* at the semibold weight. A raw font's weight is only the one asked for."""
    font = QFont(fonts.ui_font_family())
    font.setPixelSize(13)
    font.setWeight(QFont.Weight.DemiBold)
    layout = QTextLayout(text, font)
    layout.beginLayout()
    layout.createLine()
    layout.endLayout()
    return {run.rawFont().styleName() for run in layout.glyphRuns()}


@macos_only
@pytest.mark.parametrize("kind", (QLabel, QPushButton, QListWidget))
def test_macos_uses_the_system_font_with_even_digits(app_font, kind):
    assert fonts.ui_font_family() == fonts.MAC_SYSTEM_FONT
    # The macOS platform theme gives these a font of their own, which the offscreen one does not.
    app_font.setFont(app_font.font(), kind.__name__)
    assert len(_digit_widths(kind())) > 1
    fonts.complete_mac_font(app_font)
    assert len(_digit_widths(kind())) == 1


@macos_only
@pytest.mark.parametrize(
    "name", ("東京の写真", "フィルム", "Kyoto（京都）", "胶片冲洗", "서울", "צילום", "صور", "ภาพถ่าย", "तस्वीरें", "ছবি", "ფოტო")
)
def test_macos_draws_a_semibold_name_in_any_script(app_font, name):
    assert "Regular" in _faces(name)
    fonts.complete_mac_font(app_font)
    assert _faces(name) <= {"Semibold", "SemiBold", "Bold", "W5", "W6"}


@pytest.mark.parametrize(
    "languages, first",
    (
        (("en", "en-US"), "PingFang SC"),
        (("ja", "en-US"), "Hiragino Sans"),
        (("en", "en-US", "ja-JP"), "Hiragino Sans"),
        (("zh_CN", "ja-JP"), "PingFang SC"),
        (("en", "zh-Hant-HK"), "PingFang HK"),
        (("en", "zh-Hant-TW"), "PingFang TC"),
        (("en", "yue-Hant-HK"), "PingFang HK"),
        (("en", "ko-KR", "ja-JP"), "PingFang SC"),
        (("en", "kok-IN"), "PingFang SC"),
    ),
)
def test_the_readers_language_picks_the_han_glyphs(languages, first):
    families = fonts._mac_cjk_fonts(languages)
    assert families[0] == first
    assert {"PingFang SC", "Hiragino Sans", "Apple SD Gothic Neo"} <= set(families)
    assert len(families) == len(set(families))


@pytest.mark.parametrize("interface, system", (("ja", ["zh-Hant-HK"]), ("en", ["en-US", "ja-JP"])))
def test_the_interface_language_comes_before_the_system_ones(app_font, monkeypatch, interface, system):
    monkeypatch.setattr(fonts, "ui_font_family", lambda: fonts.MAC_SYSTEM_FONT)
    monkeypatch.setattr(fonts, "language", lambda: interface)
    monkeypatch.setattr(fonts, "QLocale", MagicMock(**{"system.return_value.uiLanguages.return_value": system}))
    fonts.complete_mac_font(app_font)
    for script in fonts._CJK_SCRIPTS:
        assert QFontDatabase.applicationFallbackFontFamilies(script)[:2] == ["Hiragino Sans", "Hiragino Sans GB"]
    assert QFontDatabase.applicationFallbackFontFamilies(QChar.Script.Script_Latin)[:2] == ["Arial", "Hiragino Sans"]


def test_another_interface_font_is_left_alone(app_font, monkeypatch):
    monkeypatch.setattr(fonts, "ui_font_family", lambda: "Segoe UI")
    before = app_font.font()
    fonts.complete_mac_font(app_font)
    assert app_font.font() == before
    assert not any(QFontDatabase.applicationFallbackFontFamilies(script) for script in SCRIPTS)


def test_the_font_is_set_after_the_style_sheet_that_resets_it(app_font, monkeypatch):
    monkeypatch.setattr(fonts, "ui_font_family", lambda: fonts.MAC_SYSTEM_FONT)
    app = MagicMock()
    app.font.return_value, app.palette.return_value = QFont(), QPalette()
    templates.apply_theme(app)
    setters = [call[0] for call in app.method_calls if call[0].startswith("set")]
    assert setters == ["setStyleSheet", "setFont", "setPalette"]
