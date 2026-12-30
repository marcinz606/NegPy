"""Camera labels keep a decimal point whatever the desktop's region (issue #1741)."""

import locale
import os
import subprocess
import sys

import pytest

from negpy.services.assets.migrations.capture_labels import migrate_capture_labels


def _comma_locale() -> str | None:
    before = locale.setlocale(locale.LC_NUMERIC)
    try:
        for name in ("de_DE.UTF-8", "da_DK.UTF-8", "fr_FR.UTF-8"):
            try:
                locale.setlocale(locale.LC_NUMERIC, name)
            except locale.Error:
                continue
            if locale.localeconv()["decimal_point"] == ",":
                return name
        return None
    finally:
        locale.setlocale(locale.LC_NUMERIC, before)


@pytest.mark.skipif(sys.platform == "win32", reason="Qt reads LC_ALL on Unix only")
def test_the_app_keeps_a_decimal_point_in_a_comma_region():
    """Qt takes over the desktop's number format, which libgphoto2 then prints its labels in."""
    region = _comma_locale()
    if region is None:
        pytest.skip("no decimal-comma locale is installed")
    code = (
        "import locale\n"
        "from negpy.desktop.main import _create_app\n"
        "app = _create_app(['negpy'])\n"
        "print(locale.localeconv()['decimal_point'])\n"
    )
    env = {**os.environ, "LC_ALL": region, "QT_QPA_PLATFORM": "offscreen"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[-1] == "."


class _Repo:
    def __init__(self, data):
        self.data, self.saves = data, 0

    def get_global_setting(self, key, default=None):
        return self.data.get(key, default)

    def save_global_setting(self, key, value):
        self.data[key] = value
        self.saves += 1


def test_saved_comma_labels_become_the_labels_the_camera_offers():
    repo = _Repo(
        {
            "scanlight_settings": {"shutter_r": "0,0062s", "shutter_ir": "1,0000s", "aperture": "f/5,6", "port": "a,1,2"},
            "scanlight_presets": {"Gold 1,5": {"shutter_r": "0,4000s", "aperture": "f/8", "r_level": 200}, "bad": "x"},
        }
    )
    migrate_capture_labels(repo)
    assert repo.data["scanlight_settings"] == {"shutter_r": "0.0062s", "shutter_ir": "1.0000s", "aperture": "f/5.6", "port": "a,1,2"}
    assert repo.data["scanlight_presets"] == {"Gold 1,5": {"shutter_r": "0.4000s", "aperture": "f/8", "r_level": 200}, "bad": "x"}
    assert repo.saves == 2
    migrate_capture_labels(repo)
    assert repo.saves == 2  # nothing left to rewrite
