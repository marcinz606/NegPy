from PyQt6.QtCore import QSignalBlocker, pyqtSignal
from PyQt6.QtWidgets import QLineEdit


class SavedLineEdit(QLineEdit):
    """A text box whose owner saves it when it is left. Esc leaves it without saving, so the owner
    puts the saved text back on ``typing_canceled``."""

    typing_canceled = pyqtSignal()

    def cancel_typing(self) -> None:
        self.typing_canceled.emit()
        with QSignalBlocker(self):
            self.clearFocus()
