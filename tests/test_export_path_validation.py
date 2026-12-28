"""Both export path checks treat the same placeholder paths as no destination."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtWidgets import QFileDialog

from negpy.desktop.controller import AppController
from negpy.domain.models import ExportConfig, ExportPreset, ExportPresetOutputMode, WorkspaceConfig

_PLACEHOLDERS = ("", "  ", "export", "/export", "Export")


def _picker(answer: str):
    return staticmethod(lambda *_a, **_k: answer)


def _no_prompt():
    return staticmethod(lambda *_a, **_k: pytest.fail("prompted"))


def _absolute_preset(path: str) -> ExportPreset:
    return ExportPreset(name="p", output_mode=ExportPresetOutputMode.ABSOLUTE, output_path=path)


def _preset_controller() -> SimpleNamespace:
    return SimpleNamespace(session=SimpleNamespace(save_export_presets=MagicMock()))


def _export_controller(path: str) -> SimpleNamespace:
    export = ExportConfig(output_mode=ExportPresetOutputMode.ABSOLUTE, export_path=path)
    config = replace(WorkspaceConfig(), export=export)
    return SimpleNamespace(state=SimpleNamespace(config=config), session=SimpleNamespace(update_config=MagicMock()))


@pytest.mark.parametrize("path", _PLACEHOLDERS)
def test_preset_placeholder_path_prompts_for_a_folder(monkeypatch, path: str) -> None:
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", _picker("/picked"))
    controller = _preset_controller()
    preset = _absolute_preset(path)
    assert AppController._validate_preset_paths(controller, [preset]) is True
    assert preset.output_path == "/picked"
    controller.session.save_export_presets.assert_called_once()


def test_preset_prompt_cancel_stops_the_export(monkeypatch) -> None:
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", _picker(""))
    controller = _preset_controller()
    preset = _absolute_preset("export")
    assert AppController._validate_preset_paths(controller, [preset]) is False
    assert preset.output_path == "export"
    controller.session.save_export_presets.assert_not_called()


def test_preset_folder_path_needs_no_prompt(monkeypatch) -> None:
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", _no_prompt())
    controller = _preset_controller()
    assert AppController._validate_preset_paths(controller, [_absolute_preset("/abs/out")]) is True


@pytest.mark.parametrize("path", _PLACEHOLDERS)
def test_export_placeholder_path_prompts_for_a_folder(monkeypatch, path: str) -> None:
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", _picker("/picked"))
    controller = _export_controller(path)
    assert AppController._ensure_valid_export_path(controller) == "/picked"
    controller.session.update_config.assert_called_once()


def test_export_prompt_cancel_stops_the_export(monkeypatch) -> None:
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", _picker(""))
    controller = _export_controller("export")
    assert AppController._ensure_valid_export_path(controller) is None


def test_export_folder_path_needs_no_prompt(monkeypatch) -> None:
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", _no_prompt())
    controller = _export_controller("/abs/out")
    assert AppController._ensure_valid_export_path(controller) == "/abs/out"
