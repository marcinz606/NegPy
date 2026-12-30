"""The saved color scheme is in place before any part of the interface reads a color."""

import os
import subprocess
import sys
from dataclasses import fields
from pathlib import Path

from negpy.desktop.view.styles.theme import DEFAULT_SCHEME, SCHEMES, THEME, ThemeConfig, use_scheme


def test_every_scheme_changes_only_colors_the_theme_has():
    names = {f.name for f in fields(ThemeConfig) if f.type is str or f.type == "str"}
    assert {name for tokens in SCHEMES.values() for name in tokens} <= names
    assert SCHEMES[DEFAULT_SCHEME] == {}, "the default scheme is the token file itself"


def test_a_scheme_changes_the_theme_in_place_and_back():
    try:
        use_scheme("gray")
        assert THEME.bg_panel == SCHEMES["gray"]["bg_panel"] != ThemeConfig.bg_panel
        use_scheme("a scheme that is gone")
        assert THEME == ThemeConfig()
    finally:
        use_scheme(DEFAULT_SCHEME)


_START = """
import sys
from PyQt6.QtWidgets import QApplication
from negpy.infrastructure.storage.repository import StorageRepository
from negpy.kernel.system.config import APP_CONFIG

repo = StorageRepository(APP_CONFIG.edits_db_path, APP_CONFIG.settings_db_path)
repo.initialize()
repo.save_global_setting("ui_color_scheme", "gray")
repo.save_global_setting("tutorial_seen", True)

def report(*_):
    from negpy.desktop.view.canvas import printing_notes
    from negpy.desktop.view.styles.theme import SCHEMES
    from negpy.desktop.view.widgets.collapsible import roll_revert_icon

    gray = SCHEMES["gray"]
    assert roll_revert_icon.__defaults__ == (gray["bg_card"],)
    assert printing_notes._CARD_BG.name() == gray["bg_input"].lower()
    assert gray["bg_panel"] in QApplication.instance().styleSheet()
    print("checked", flush=True)
    import os
    os._exit(0)

QApplication.exec = report
sys.argv = ["negpy"]
from negpy.desktop.main import main
main()
"""


def test_a_start_reads_the_saved_scheme_before_the_interface(tmp_path):
    run = subprocess.run(
        [sys.executable, "-c", _START],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=Path(__file__).parent.parent,
        env={**os.environ, "QT_QPA_PLATFORM": "offscreen", "NEGPY_USER_DIR": str(tmp_path), "ORT_DISABLE_TELEMETRY": "1"},
    )
    assert "checked" in run.stdout, run.stderr
