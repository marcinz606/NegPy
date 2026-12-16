"""Create a thin ``.app`` bundle that starts NegPy from the working tree.

Computer Use binds to a process with a bundle identifier. ``uv run python
desktop.py`` has none, so CUA cannot reach it. This bundle keeps the bundle id
and starts the same source tree, so a GUI test runs the current code without a
PyInstaller build.
"""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BUNDLE_ID = "com.negpy.cualauncher"
APP_NAME = "NegPyCUA"

INFO_PLIST = """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>CFBundleExecutable</key><string>{name}</string>
	<key>CFBundleIdentifier</key><string>{bundle_id}</string>
	<key>CFBundleName</key><string>{name}</string>
	<key>CFBundlePackageType</key><string>APPL</string>
	<key>CFBundleShortVersionString</key><string>0.0.1</string>
</dict>
</plist>
"""

LAUNCHER = """#!/bin/bash
cd {repo}
exec .venv/bin/python3 desktop.py "$@"
"""


def build(target: Path) -> Path:
    """Write the bundle under ``target`` and return the ``.app`` path."""
    contents = target / f"{APP_NAME}.app" / "Contents"
    macos = contents / "MacOS"
    macos.mkdir(parents=True, exist_ok=True)
    launcher = macos / APP_NAME
    launcher.write_text(LAUNCHER.format(repo=REPO_ROOT))
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    (contents / "Info.plist").write_text(INFO_PLIST.format(name=APP_NAME, bundle_id=BUNDLE_ID))
    return target / f"{APP_NAME}.app"


def main() -> int:
    if sys.platform != "darwin":
        print("The launcher bundle exists on macOS only.")
        return 1
    target = Path(os.environ.get("NEGPY_CUA_BUNDLE_DIR") or REPO_ROOT / "build" / "cua")
    app = build(target)
    print(f"Launcher bundle: {app}")
    print(f"Bundle id: {BUNDLE_ID}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
