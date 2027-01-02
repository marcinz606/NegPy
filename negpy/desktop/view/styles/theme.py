from dataclasses import dataclass, field
from typing import Dict


@dataclass(frozen=True)
class ThemeConfig:
    """
    Centralized UI styling constants.
    """

    # Fonts (families are resolved at runtime in styles/fonts.py). Four roles, in px:
    # small = caption/hint, base = body (also the QSS global), header = section, title = dialog.
    font_size_small: int = 12
    font_size_base: int = 13
    font_size_header: int = 14
    font_size_title: int = 16
    # Chart axis and swatch captions only: the one size below the reading scale.
    font_size_micro: int = 10

    # Colors. Surfaces.
    # A scope and the Metadata Preview: a recessed well on the panel ground.
    bg_well: str = "#131317"
    # A list inside a card, and an empty cell of a chart strip.
    bg_inset: str = "#18181D"
    # bg_dark is also the macOS window background (view/mac_window.py).
    bg_dark: str = "#1C1C20"
    bg_panel: str = "#1C1C20"
    bg_input: str = "#2E2E35"
    bg_card: str = "#25252A"
    bg_header: str = "#2B2B31"
    bg_selected: str = "#3A3A40"
    bg_hover: str = "#3E3E45"
    bg_menu_selected: str = "#46464E"
    # A checked toggle and a segmented control's current choice; also the Scan button's tint
    # while it cannot start or while it reads Stop.
    bg_checked: str = "#504242"
    bg_checked_hover: str = "#5B4544"
    border_checked: str = "#714A4A"
    border_checked_hover: str = "#865050"
    # The open frame's line on the Film Strip, the Light Table and the Strip Preview; any other selected frame
    # takes border_checked_hover.
    border_open: str = "#C47C7C"
    # The primary action: the strongest button on a panel.
    bg_primary: str = "#8E4C4B"
    bg_primary_hover: str = "#9E5251"
    # The name of an edited control. A warning takes a sign in warn_amber.
    mark_edited: str = "#FFFFFF"
    # The canvas strip's job bar: it takes the red that stands out more from the canvas background.
    progress_fill: str = "#9C3B3B"
    progress_fill_light: str = "#C47C7C"
    bg_accent_muted: str = "#3F3939"
    border_well: str = "#2B2B34"
    border_input: str = "#34343C"
    border_primary: str = "#3B3B44"
    border_color: str = "#484852"
    border_hover: str = "#585864"
    # Keyboard focus: a neutral edge, as hover and the arrow-key row are neutral.
    border_focus: str = "#898989"
    border_indicator: str = "#696969"
    slider_disabled: str = "#7C7C7C"
    text_on_accent: str = "#FFFFFF"
    # Buttons of the canvas bar on a light canvas background.
    text_on_light: str = "#1C1C20"
    text_primary: str = "#E4E4E4"
    text_secondary: str = "#BCBCBC"
    # hint = readable secondary copy (6.8:1 on bg_panel); muted = disabled widgets only, and
    # too dim (4:1, less on a card) for text a user must read.
    text_hint: str = "#A4A4A4"
    # The Off of a command in Find: as dim as a hint, but 4.5:1 on a selected row too.
    text_off: str = "#A4A4A4"
    text_muted: str = "#7A7A7A"
    text_unit: str = "#8B8B8B"
    warn_amber: str = "#C79A3A"
    # Marks drawn over the photo: white on a dark edge or plate, which reads on any picture.
    mark_photo: str = "#FFFFFF"
    # The dark edge or plate under a photo mark; each site sets its own alpha (templates.with_alpha).
    mark_shadow: str = "#000000"
    # Errors and invalid input. Error copy takes the lighter tier, as the channel colors do: error
    # falls under 4.5:1 on a card, and a lighter error would dim the white mark on a failed-frame badge.
    error: str = "#D32F2F"
    error_text: str = "#FF6868"

    # Spacing scale (px)
    space_xs: int = 2
    space_sm: int = 4
    space_md: int = 6
    space_lg: int = 8
    space_xl: int = 12
    space_2xl: int = 16

    # Radius scale (px)
    radius_sm: int = 3
    radius_md: int = 4
    radius_lg: int = 6
    radius_xl: int = 8

    # Surface overlay tokens (rgba). Integer alpha where a widget sheet reads it.
    surface_scrim: str = "rgba(5, 5, 5, 115)"
    surface_pill: str = "rgba(0, 0, 0, 140)"
    surface_reveal_flash: str = "rgba(134, 80, 80, 0.35)"  # border_checked_hover, faint
    surface_hover_faint: str = "#0CFFFFFF"  # #AARRGGBB: QColor reads it, not rgba()
    surface_overlay: str = "rgba(50,50,50,0.88)"
    surface_overlay_hover: str = "rgba(72,72,72,0.88)"

    # Font weight scale
    weight_regular: int = 400
    weight_medium: int = 500
    weight_semibold: int = 600
    weight_bold: int = 700

    # Channel colors: fills (histogram, chart bands) and a lighter tier for text, dots and
    # slider handles, where the fill tier falls under 4.5:1 on the panel.
    channel_red: str = "#D32F2F"
    channel_green: str = "#388E3C"
    channel_blue: str = "#1976D2"
    channel_red_text: str = "#FF6868"
    channel_green_text: str = "#5ADC78"
    channel_blue_text: str = "#6398FF"
    # Subtractive filtration sliders.
    filter_cyan: str = "#00B1B1"
    filter_magenta: str = "#B100B1"
    filter_yellow: str = "#B1B100"
    # What the Temperature slider's handle turns to at its cool and warm ends.
    temp_cool: str = "#6F92FF"
    temp_warm: str = "#FF9A3C"
    # A slider's line, and the one gray of all on it: the part from the default to the handle
    # and the ticks. Translucent (#AARRGGBB: QColor reads it, not rgba()), so they keep their
    # contrast on any surface.
    slider_line: str = "#25000000"
    slider_fill: str = "#33FFFFFF"
    # Dodge & Burn: the same amber and blue on the overlay, the mask list and the printing notes.
    dodge: str = "#E8C84A"
    burn: str = "#4A8FE8"
    # Contrast Mask band on the Analysis chart.
    chart_mask: str = "#AF8CFF"
    # Film-mode chips: orange mask, silver grey, slide blue.
    mode_c41: str = "#E08A3C"
    mode_bw: str = "#8C8C8C"
    mode_e6: str = "#4FB0D8"

    # Canvas background swatches, equal CIE L* steps from black to white.
    canvas_bg_black: str = "#070707"
    canvas_bg_dark_grey: str = "#3A3A3A"
    canvas_bg_mid_grey: str = "#6F6F6F"
    canvas_bg_light_grey: str = "#AAAAAA"
    canvas_bg_white: str = "#E8E8E8"

    # Status semantic
    status_success: str = "#33AD83"

    sidebar_expanded_defaults: Dict[str, bool] = field(
        default_factory=lambda: {
            "baseline": True,
            "process": False,
            "color": True,
            "tone": True,
            "paper": True,
            "geometry": True,
            "autocrop": True,
            "optics": False,
            "assembly": False,
            "lab": True,
            "retouch": True,
        }
    )


THEME = ThemeConfig()
DEFAULT_SCHEME = "dark"
# The tokens each scheme changes; a token that is not listed is the same in all of them.
SCHEMES: Dict[str, Dict[str, str]] = {
    DEFAULT_SCHEME: {},
    "gray": {
        "bg_well": "#2F2F2F",
        "bg_inset": "#2F2F2F",
        "bg_dark": "#323232",
        "bg_panel": "#323232",
        "bg_input": "#2F2F2F",
        "bg_card": "#3A3A3A",
        "bg_header": "#414141",
        "bg_selected": "#484848",
        "bg_hover": "#4C4C4C",
        "bg_menu_selected": "#545454",
        "border_well": "#4C4C4C",
        "border_input": "#3F3F3F",
        "border_primary": "#4C4C4C",
        "border_color": "#595959",
        "border_hover": "#606060",
        "text_off": "#BCBCBC",
        "warn_amber": "#D0A243",
        "error_text": "#FF8080",
    },
}


def use_scheme(key: str) -> None:
    """Set the colors of ``THEME`` in place. Call it before the UI is imported: many widgets, and
    some modules, read a color once."""
    for name in {name for scheme in SCHEMES.values() for name in scheme}:
        object.__setattr__(THEME, name, SCHEMES.get(key, {}).get(name, getattr(ThemeConfig, name)))


# Scene marks cycle through existing tokens; red is left out because it reads as an error or the selection mat.
SCENE_COLORS = (THEME.channel_blue, THEME.status_success, THEME.warn_amber, THEME.filter_magenta, THEME.filter_cyan, THEME.mode_c41)


def scene_color(ordinal: int) -> str:
    return SCENE_COLORS[(ordinal - 1) % len(SCENE_COLORS)]
