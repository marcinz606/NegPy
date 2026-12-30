from PyQt6.QtCore import QEvent
from PyQt6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QLabel, QVBoxLayout

from negpy.desktop.view.styles.templates import hint_label, pin_button_box
from negpy.desktop.view.styles.theme import THEME
from negpy.desktop.view.widgets.segmented_choice import SegmentedChoice
from negpy.kernel.system.i18n import DARKROOM, DIGITAL, NAME_SETS, tr

_ICONS = {DARKROOM: "ph.lightbulb", DIGITAL: "np.sliders"}


def names_choice() -> SegmentedChoice:
    return SegmentedChoice(
        tuple((_ICONS[key], tr(label)) for key, label in NAME_SETS),
        tr("Control names: words of the darkroom, or words that other photo editors use."),
        data=tuple(key for key, _ in NAME_SETS),
    )


def names_example(key: str) -> str:
    if key == DIGITAL:
        return tr("As in other photo editors: Exposure, Contrast, Highlights, Shadows, Saturation. Higher is lighter.")
    return tr("As in a darkroom: Print Density, ISO-R Grade, Toe, Shoulder, Chroma. Lower is lighter.")


class ControlNamesDialog(QDialog):
    """The first start's one question. It opens before the interface loads, so the answer needs no restart."""

    quitting = False  # the user quit NegPy instead of answering

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Welcome to NegPy"))
        self.setFixedWidth(440)

        root = QVBoxLayout(self)
        root.setContentsMargins(THEME.space_xl, THEME.space_xl, THEME.space_xl, THEME.space_xl)
        root.setSpacing(THEME.space_lg)
        root.addWidget(QLabel(tr("Which names do you want for the controls?")))
        self.choice = names_choice()
        root.addWidget(self.choice)
        self.example = QLabel()
        self.example.setWordWrap(True)
        root.addWidget(self.example)
        root.addWidget(hint_label(tr("Both sets give the same pictures. You can change this later in Preferences.")))

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(self.accept)
        pin_button_box(buttons)
        root.addWidget(buttons)

        QApplication.instance().installEventFilter(self)
        self.choice.currentChanged.connect(self._sync_example)
        self._sync_example()

    def eventFilter(self, obj, event) -> bool:
        # Quit only closes this window: the app's own event loop, which it would end, has not started.
        self.quitting = self.quitting or event.type() == QEvent.Type.Quit
        return super().eventFilter(obj, event)

    def _sync_example(self, _index: int = 0) -> None:
        self.example.setText(names_example(self.names()))

    def names(self) -> str:
        return self.choice.currentData()
