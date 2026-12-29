from conftest import FakeController, FakeRepo

import negpy.desktop.view.shortcut_registry as registry
from negpy.desktop.view.sidebar.export import ExportSidebar
from negpy.domain.models import WorkspaceConfig


def test_the_export_menu_opens_the_contact_sheet_and_keeps_its_scope():
    controller = FakeController(repo=FakeRepo())
    sidebar = ExportSidebar(controller)
    scope = sidebar._export_scope
    action = sidebar._export_menu.actions()[-1]
    assert action.text() == "Contact Sheet…"
    action.trigger()
    controller.request_contact_sheet.assert_called_once_with()
    assert sidebar._export_scope == scope


def test_contact_sheet_tooltip_carries_its_bound_key(monkeypatch):
    sidebar = ExportSidebar(FakeController(repo=FakeRepo()))
    rebound = registry.display_key("Ctrl+Shift+K")
    assert rebound not in sidebar.contact_sheet_action.toolTip()
    monkeypatch.setattr(registry, "key_for", lambda action_id, bindings=None: "Ctrl+Shift+K" if action_id == "contact_sheet" else "")
    sidebar.apply_shortcut_tooltips()
    assert rebound in sidebar.contact_sheet_action.toolTip()


def test_the_action_is_registered_without_a_default_key():
    entry = registry.REGISTRY["contact_sheet"]
    assert entry.default_key == ""
    assert entry.description == "Contact Sheet…"


def test_retired_grid_settings_drop_silently(caplog):
    old = WorkspaceConfig().to_dict()
    old.update(
        {
            "contact_sheet_cell_px": 800,
            "contact_sheet_template": "Tight 35mm",
            "contact_sheet_default_label_color": "#ffffff",
            "contact_sheet_output_path": "/kept",
        }
    )
    with caplog.at_level("WARNING"):
        config = WorkspaceConfig.from_flat_dict(old)
    assert config.export.contact_sheet_output_path == "/kept"
    assert "Dropping unknown config keys" not in caplog.text
