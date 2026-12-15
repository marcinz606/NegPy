"""A film stock's carton face: the colors and the word its 135 box prints.

The colors are product data, so they live beside the stock and not in the UI theme.
A stock that names no carton takes the one its film type prints.
"""

from __future__ import annotations

from typing import Optional

from negpy.features.metadata.gear_models import Carton, FilmColorType, FilmStock

# The film type's carton: (face, band, brand ink).
_FAMILY_CARTON = {
    FilmColorType.COLOR_NEGATIVE: ("#F2F1EC", "#7C4E9E", "#C8202E"),
    FilmColorType.COLOR_SLIDE: ("#1F4E79", "#F2F1EC", "#F2F1EC"),
    FilmColorType.BW_NEGATIVE: ("#E9E6DE", "#3D4149", "#171717"),
    FilmColorType.BW_SLIDE: ("#D8D5CD", "#5A6068", "#171717"),
    FilmColorType.OTHER: ("#3F3F3F", "#6B6B6B", "#F2F1EC"),
}

# The maker's wordmark: its ink and weight, as the real carton prints it.
_MAKER_MARK = {
    "kodak": ("Kodak", "#D2212B", 800),
    "fujifilm": ("FUJIFILM", "#00A44F", 800),
    "ilford": ("ILFORD", None, 800),
    "kentmere": ("KENTMERE", None, 700),
    "cinestill": ("CineStill", "#E4002B", 800),
    "lucky": ("LUCKY", "#D11A1A", 800),
    "foma": ("FOMA", "#1B3F94", 800),
}

# The family chip's label and color, as the summary bar shows it.
FAMILY_CHIPS = {
    FilmColorType.COLOR_NEGATIVE: ("Color Negative", "#C0392B"),
    FilmColorType.COLOR_SLIDE: ("Color Slide", "#1E7A46"),
    FilmColorType.BW_NEGATIVE: ("B&W Negative", "#3D4149"),
    FilmColorType.BW_SLIDE: ("B&W Slide", "#5A6068"),
}

# The process a film type is developed in, as a carton prints it.
PROCESSES = {
    FilmColorType.COLOR_NEGATIVE: "C-41",
    FilmColorType.COLOR_SLIDE: "E-6",
    FilmColorType.BW_NEGATIVE: "B&W",
    FilmColorType.BW_SLIDE: "B&W",
}

EXPOSURES = "36"

# The band's text: dark on a bright band, light on a dark one.
INK_ON_BRIGHT = "#171717"
INK_ON_DARK = "#F7F7F7"


def shade(hex_color: str, amount: float) -> str:
    """*hex_color* scaled by ``1 + amount``; a negative amount darkens it."""
    raw = hex_color.strip().lstrip("#")
    if len(raw) != 6:
        return hex_color
    value = int(raw, 16)
    factor = 1 + amount

    def channel(shift: int) -> str:
        scaled = round(min(255, max(0, ((value >> shift) & 0xFF) / 255 * factor * 255)))
        return f"{scaled:02X}"

    return f"#{channel(16)}{channel(8)}{channel(0)}"


def band_ink(band: str) -> str:
    """The text color for a band of *band*'s brightness."""
    raw = band.strip().lstrip("#")
    if len(raw) != 6:
        return INK_ON_DARK
    value = int(raw, 16)
    r, g, b = ((value >> 16) & 0xFF) / 255, ((value >> 8) & 0xFF) / 255, (value & 0xFF) / 255
    return INK_ON_BRIGHT if 0.299 * r + 0.587 * g + 0.114 * b > 0.55 else INK_ON_DARK


def carton_colors(stock: FilmStock) -> tuple[str, str, str]:
    """The stock's (face, band, brand ink); the film type's carton when it names none."""
    fallback = _FAMILY_CARTON.get(stock.color_type, _FAMILY_CARTON[FilmColorType.OTHER])
    carton: Optional[Carton] = getattr(stock, "carton", None)
    if carton is None:
        return fallback
    return (
        carton.face or fallback[0],
        carton.band or fallback[1],
        carton.brand or fallback[2],
    )


def maker_mark(stock: FilmStock, face: str, brand_ink: str) -> tuple[str, str, int]:
    """The wordmark's (word, ink, weight); the maker's own ink when it has one."""
    word, ink, weight = _MAKER_MARK.get(stock.manufacturer.strip().lower(), (stock.manufacturer, brand_ink, 700))
    return word, ink or face, weight


def model_word(stock: FilmStock) -> str:
    """The word the carton prints large: the stock's own name, upper-cased.

    A carton prints a short word ("PORTRA", "GOLD"), so a renamed stock prints the
    name it still sells under, and a trailing exposure number is left to the band.
    """
    name = stock.stock_name or stock.display_name or ""
    if "(formerly " in (stock.display_name or ""):
        name = stock.display_name.split("(formerly ", 1)[1].rstrip(")").strip()
    else:
        name = name.split(" (formerly ")[0].strip()
        for maker in ("Kodak ", "Fujifilm ", "Ilford ", "CineStill "):
            if name.startswith(maker):
                name = name[len(maker) :]
                break
    name = name.upper()
    if " " in name and name.rsplit(" ", 1)[1].isdigit():
        name = name.rsplit(" ", 1)[0]
    return name


def process_label(stock: FilmStock) -> str:
    """The stock's process, as a carton prints it."""
    return PROCESSES.get(stock.color_type, "")


def format_label(stock: FilmStock) -> str:
    """The stock's format, as a carton prints it."""
    return "135" if str(stock.format.value) in {"35mm", "135"} else str(stock.format.value)


def family_chip(stock: FilmStock) -> tuple[str, str]:
    """The family chip's (label, color); empty when the type has none."""
    return FAMILY_CHIPS.get(stock.color_type, ("", ""))
