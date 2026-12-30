import qtawesome as qta
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import QToolButton

from negpy.desktop.view.shortcut_registry import tooltip_with_shortcut
from negpy.desktop.view.styles.templates import bar_inks, ink_on, wrap_tooltip
from negpy.desktop.view.styles.theme import THEME

# The width of a panel's edge beside the photo, and the length of the arrow in its middle.
EDGE_WIDTH = 12
_ARROW_LENGTH = 56


class EdgeArrow(QToolButton):
    """The arrow in the middle of a panel's edge: a click hides the panel or brings it back.
    It lies on the canvas background and points to where the panel goes."""

    def __init__(self, tooltip: str, action_id: str, upright: bool) -> None:
        super().__init__()
        self._tooltip, self._action_id = tooltip, action_id
        self._to = "right" if upright else "down"
        self.setFixedSize(QSize(EDGE_WIDTH, _ARROW_LENGTH) if upright else QSize(_ARROW_LENGTH, EDGE_WIDTH))
        self.setIconSize(QSize(EDGE_WIDTH, EDGE_WIDTH))
        self.setAutoRaise(True)  # The icon takes its active color on hover.
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.apply_shortcut_tooltip()
        self.set_ground(THEME.bg_dark)

    def apply_shortcut_tooltip(self) -> None:
        self.setToolTip(wrap_tooltip(tooltip_with_shortcut(self._tooltip, self._action_id)))

    def point(self, to: str) -> None:
        """*to* is left, right, up or down."""
        self._to = to
        self._draw_icon()

    def set_ground(self, ground: str) -> None:
        self._ground, inks = ground, bar_inks(ground)
        self.setStyleSheet(
            "QToolButton { background: transparent; border: none; padding: 0; }"
            f"QToolButton:hover {{ background: {inks.track}; }}"
            f"QToolButton:focus {{ border: 1px solid {THEME.border_focus}; }}"
        )
        self._draw_icon()

    def _draw_icon(self) -> None:
        inks = bar_inks(self._ground)
        self.setIcon(qta.icon(f"ph.caret-{self._to}-bold", color=ink_on(THEME.text_hint, self._ground), color_active=inks.ink))
