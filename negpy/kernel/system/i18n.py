"""UI language, message catalogs and formatting; set the language at startup."""

import json
import logging
from functools import lru_cache
from pathlib import Path
from string import Formatter
from typing import TYPE_CHECKING, Any

from negpy.kernel.system.paths import get_resource_path

if TYPE_CHECKING:
    from PyQt6.QtCore import QCoreApplication, QTranslator


def mark(source: str) -> str:
    """Mark source text in static catalogs; call tr when displaying it."""
    return source


LANGUAGES = (
    ("system", mark("System Default")),
    ("en", "English"),
    ("zh_CN", "简体中文"),
    ("ja", "日本語"),
    ("ko", "한국어"),
    ("de", "Deutsch"),
    ("vi", "Tiếng Việt"),
    ("nb", "Norsk bokmål"),
    ("it", "Italiano"),
)
DARKROOM, DIGITAL = "darkroom", "digital"
# The two sets of control names. Digital renames controls as photo editors do; see features/exposure/shown_units.py.
NAME_SETS = ((DARKROOM, mark("Darkroom")), (DIGITAL, mark("Digital")))
_language = "en"
_messages: dict[str, str] = {}
_digital: dict[str, str] = {}
_formatter = Formatter()
_qt_translator: "QTranslator | None" = None


def resolve_language(choice: str, system_languages: list[str] | None = None) -> str:
    """Resolve the UI language, with English fallback for unsupported languages."""
    if choice == "system":
        if system_languages is None:
            from PyQt6.QtCore import QLocale

            system_languages = QLocale.system().uiLanguages()
        choice = next(iter(system_languages), "en")
    tag = choice.replace("-", "_").lower()
    if tag in {"zh", "zh_cn", "zh_sg", "zh_hans", "zh_hans_cn", "zh_hans_sg"}:
        return "zh_CN"
    base = tag.split("_", 1)[0]
    if base in {"no", "nn"}:
        # Systems tag Norwegian as macrolanguage "no" or as Nynorsk; Bokmål is the one catalog.
        base = "nb"
    supported = {locale.lower(): locale for locale, _ in LANGUAGES if locale != "system"}
    return supported.get(tag, supported.get(base, "en"))


def fields(text: str) -> list[tuple[str, str, str | None]]:
    """Keep placeholder counts, formats and conversions for catalog validation."""
    placeholders = [(name, spec or "", conversion) for _, name, spec, conversion in _formatter.parse(text) if name is not None]
    return sorted(placeholders, key=lambda value: (value[0], value[1], value[2] or ""))


def _catalog(name: str) -> dict[str, str]:
    messages: dict[str, str] = {}
    try:
        raw = json.loads(Path(get_resource_path(f"negpy/translations/{name}.json")).read_text(encoding="utf-8"))
        for source, translated in raw.items():
            try:
                if isinstance(translated, str) and translated and fields(source) == fields(translated):
                    messages[source] = translated
            except ValueError:
                logging.getLogger(__name__).warning("Invalid translation format: %s", source)
    except (OSError, ValueError, AttributeError, TypeError):
        logging.getLogger(__name__).warning("Translation catalog unavailable: %s", name, exc_info=True)
    return messages


@lru_cache(maxsize=1)
def _digital_catalog(language: str) -> dict[str, str]:
    return _catalog(f"digital.{language}")


def configure(choice: str = "system", names: str = DARKROOM) -> str:
    """Load the catalogs before UI imports fix the language and the names of module constants."""
    global _language, _messages, _digital
    language = resolve_language(choice)
    messages = _catalog(language) if language != "en" else {}
    digital = _digital_catalog(language) if names == DIGITAL else {}
    _language, _messages, _digital = language, messages, digital
    return language


def language() -> str:
    return _language


def digital_names() -> bool:
    return bool(_digital)


def other_names(text: str) -> tuple[str, ...]:
    """What the set of names not in use calls the control named *text*."""
    pairs = ((_messages.get(source, source), digital) for source, digital in _digital_catalog(_language).items())
    if _digital:
        return tuple(darkroom for darkroom, digital in pairs if digital == text)
    return tuple(digital for darkroom, digital in pairs if darkroom == text)


def tr(source: str, /, **values: Any) -> str:
    """Translate the template first; insert file names, paths and user text as values."""
    text = _digital.get(source) or _messages.get(source, source)
    return text.format(**values) if values else text


def tr_plain(source: str) -> str:
    """tr without the Digital names, for a word that also means something else: a chart patch is Cyan in both sets."""
    return _messages.get(source, source)


def install_qt_translations(app: "QCoreApplication") -> None:
    """Use the application language for Qt's standard buttons and file dialogs."""
    global _qt_translator
    from PyQt6.QtCore import QLibraryInfo, QTranslator

    if _qt_translator is not None:
        app.removeTranslator(_qt_translator)
        _qt_translator = None
    if _language == "en":
        return
    translator = QTranslator(app)
    directory = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    # Qt ships no Bokmål catalog. Its Nynorsk one is close enough for the standard buttons and file dialogs.
    names = (f"qtbase_{_language}", "qtbase_nn") if _language == "nb" else (f"qtbase_{_language}",)
    if any(translator.load(name, directory) for name in names):
        app.installTranslator(translator)
        _qt_translator = translator
