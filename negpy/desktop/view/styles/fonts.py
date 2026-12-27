"""UI and monospace font stacks resolved against the installed families.

Qt gives a family name it cannot find to the alias table, and populating that
table walks every installed font — a visible part of startup. Resolve each stack
to a name the system has, once, and give Qt only that. Resolution needs a live
QApplication, so it must not run at import time.
"""

from collections.abc import Iterable
from functools import lru_cache

from PyQt6.QtCore import QChar, QLocale
from PyQt6.QtGui import QFont, QFontDatabase
from PyQt6.QtWidgets import QApplication

from negpy.kernel.system.i18n import language

# San Francisco, under the name Qt lists it by. Only macOS has it.
MAC_SYSTEM_FONT = ".AppleSystemUIFont"
UI_STACK = (MAC_SYSTEM_FONT, "Inter", "Segoe UI", "Roboto", "Arial")
MONO_STACK = ("Consolas", "SF Mono", "Menlo", "DejaVu Sans Mono", "Courier New")

# The first prefix that a language tag matches, so the longest comes first.
_MAC_CJK_FONTS = {
    "zh-Hant-HK": ("PingFang HK",),
    "zh-Hant": ("PingFang TC",),
    "zh": ("PingFang SC",),
    "yue": ("PingFang HK",),
    "ja": ("Hiragino Sans", "Hiragino Sans GB"),
    # Apple SD Gothic Neo lacks many Han characters, so it would share a name with another font.
    "ko": ("PingFang SC",),
}
_CJK_SCRIPTS = (
    QChar.Script.Script_Han,
    QChar.Script.Script_Hiragana,
    QChar.Script.Script_Katakana,
    QChar.Script.Script_Bopomofo,
    QChar.Script.Script_Hangul,
)
_MAC_SCRIPT_FONTS = {
    QChar.Script.Script_Hebrew: "Arial",
    QChar.Script.Script_Arabic: "Arial",
    QChar.Script.Script_Thai: "Thonburi",
    QChar.Script.Script_Devanagari: "Kohinoor Devanagari",
    QChar.Script.Script_Bengali: "Kohinoor Bangla",
    QChar.Script.Script_Georgian: "Helvetica",
}


@lru_cache(maxsize=None)
def _resolve(stack: tuple[str, ...], fallback: QFontDatabase.SystemFont) -> str:
    installed = set(QFontDatabase.families())
    for family in stack:
        if family in installed:
            return family
    return QFontDatabase.systemFont(fallback).family()


def ui_font_family() -> str:
    return _resolve(UI_STACK, QFontDatabase.SystemFont.GeneralFont)


def mono_font_family() -> str:
    return _resolve(MONO_STACK, QFontDatabase.SystemFont.FixedFont)


def _mac_cjk_fonts(languages: Iterable[str]) -> list[str]:
    """The CJK fonts, the reader's first: they draw some shared Han characters differently."""
    tags = [tag.replace("_", "-") + "-" for tag in languages]
    first = next((own for tag in tags for prefix, own in _MAC_CJK_FONTS.items() if tag.startswith(prefix + "-")), ())
    return list(dict.fromkeys((*first, "PingFang SC", "Hiragino Sans", "Apple SD Gothic Neo")))


def complete_mac_font(app: QApplication) -> None:
    """Give San Francisco even digits, so a value does not move while it changes, and a semibold in
    other scripts, where Qt finds only the Regular face of its own fallback fonts.

    Call it after setStyleSheet, which gives labels, buttons and lists their own macOS fonts;
    setFont clears those, and they take this one."""
    if ui_font_family() != MAC_SYSTEM_FONT:
        return
    cjk = _mac_cjk_fonts((language(), *QLocale.system().uiLanguages()))
    for script in _CJK_SCRIPTS:
        QFontDatabase.setApplicationFallbackFontFamilies(script, cjk)
    # Qt counts a full-width bracket after a Latin word as Latin. Arial comes first for the quotes and
    # middle dot, which San Francisco leaves to a fallback under some system languages.
    QFontDatabase.setApplicationFallbackFontFamilies(QChar.Script.Script_Latin, ["Arial", *cjk])
    for script, family in _MAC_SCRIPT_FONTS.items():
        QFontDatabase.setApplicationFallbackFontFamilies(script, [family])
    font = app.font()
    font.setFeature(QFont.Tag(b"tnum"), 1)
    app.setFont(font)
