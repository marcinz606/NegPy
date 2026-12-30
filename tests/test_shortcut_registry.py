import sys

import pytest
from PyQt6.QtGui import QKeySequence

from negpy.desktop.view.keyboard_shortcuts import _sequences

from negpy.desktop.view.shortcut_registry import (
    REGISTRY,
    EditorRowSlider,
    category_editor_rows,
    clash_scope,
    default_bindings,
    default_slider_steps,
    display_key,
    label_with_shortcut,
    load_bindings,
    load_slider_steps,
    merge_bindings,
    save_bindings,
    save_slider_steps,
    tooltip_with_shortcut,
)
from negpy.desktop.view.slider_shortcut_groups import SLIDER_GROUP_BY_ACTION, SLIDER_GROUPS


class _Repo:
    def __init__(self):
        self.data = {}

    def get_global_setting(self, key, default=None):
        return self.data.get(key, default)

    def save_global_setting(self, key, value):
        self.data[key] = value


def test_merge_bindings_applies_known_overrides_only():
    bindings = merge_bindings({"density_up": "Ctrl+Alt+D", "unknown": "Ctrl+U"})

    assert bindings["density_up"] == "Ctrl+Alt+D"
    assert "unknown" not in bindings


def test_a_users_key_wins_over_a_new_default_on_the_same_key():
    bindings = merge_bindings({"density_up": "+"})

    assert bindings["density_up"] == "+"
    assert bindings["light_table_zoom_in"] == ""
    assert bindings["light_table_zoom_out"] == "-"


def test_a_renamed_action_keeps_its_saved_key():
    assert merge_bindings({"toggle_left_panel": "Ctrl+Alt+F"})["toggle_film_strip"] == "Ctrl+Alt+F"


def test_save_bindings_only_persists_overrides():
    repo = _Repo()
    bindings = default_bindings()
    bindings["density_up"] = "Ctrl+Alt+D"

    save_bindings(repo, bindings)

    assert repo.data["shortcut_bindings"] == {"density_up": "Ctrl+Alt+D"}


def test_load_bindings_merges_saved_overrides():
    repo = _Repo()
    repo.data["shortcut_bindings"] = {"density_up": "Ctrl+Alt+D"}

    bindings = load_bindings(repo)

    assert bindings["density_up"] == "Ctrl+Alt+D"
    assert bindings["grade_up"] == default_bindings()["grade_up"]


def test_cyan_defaults_empty_but_bindable():
    # #406: Cyan ships with no default binding, yet stays assignable via the editor.
    defaults = default_bindings()
    assert defaults["cyan_inc"] == ""
    assert defaults["cyan_dec"] == ""

    bindings = merge_bindings({"cyan_inc": "Alt+C", "cyan_dec": "Alt+Shift+C"})
    assert bindings["cyan_inc"] == "Alt+C"
    assert bindings["cyan_dec"] == "Alt+Shift+C"


def test_tooltip_with_multiple_shortcuts_renders_all_keys():
    tooltip = tooltip_with_shortcut("Density", ["density_up", "density_down"], {"density_up": "Q", "density_down": "A"})

    assert "Density" in tooltip
    assert "Q" in tooltip
    assert "A" in tooltip


def test_tooltip_places_shortcut_on_its_own_right_aligned_line():
    tooltip = tooltip_with_shortcut("Density up", "density_up", {"density_up": "Q"})

    # Shortcut sits on its own right-aligned line below the text, as a bordered keycap.
    text_part, sep, shortcut_part = tooltip.partition('<table align="right"')
    assert text_part == "Density up"
    assert sep == '<table align="right"'
    # The key renders as a bordered <td> so it reads like a physical keyboard key.
    assert "border:1px solid" in shortcut_part
    assert "<td" in shortcut_part
    assert "Q" in shortcut_part


def test_tooltip_joins_two_shortcuts_with_ampersand():
    tooltip = tooltip_with_shortcut("Density", ["density_up", "density_down"], {"density_up": "Q", "density_down": "A"})

    assert '<table align="right"' in tooltip
    assert "&amp;" in tooltip


def test_tooltip_without_binding_returns_plain_text():
    tooltip = tooltip_with_shortcut("Cyan up", "cyan_inc", {"cyan_inc": ""})

    assert tooltip == "Cyan up"
    assert "<div" not in tooltip


def test_default_slider_steps_match_current_keyboard_behavior():
    steps = default_slider_steps()
    assert steps["density"] == 0.01
    assert steps["grade"] == 10.0
    assert steps["offset"] == 1.0
    assert steps["temperature"] == 50.0
    assert len(steps) == len(SLIDER_GROUPS)


def test_save_slider_steps_only_persists_overrides():
    repo = _Repo()
    steps = default_slider_steps()
    steps["density"] = 0.05

    save_slider_steps(repo, steps)

    assert repo.data["shortcut_slider_steps"] == {"density": 0.05}


def test_load_slider_steps_merges_saved_overrides():
    repo = _Repo()
    repo.data["shortcut_slider_steps"] = {"grade": 5.0}

    steps = load_slider_steps(repo)

    assert steps["grade"] == 5.0
    assert steps["density"] == 0.01


def test_category_editor_rows_merge_slider_pairs():
    exposure_items = [(action_id, entry) for action_id, entry in REGISTRY.items() if entry.category == "Exposure"]
    rows = category_editor_rows(exposure_items)
    labels = [row.group.label if isinstance(row, EditorRowSlider) else row.entry.description for row in rows]

    assert "Print Density ↑/↓" in labels
    assert "Density up" not in labels
    assert "Density down" not in labels
    assert "Magenta ↑/↓" in labels


def test_no_two_actions_claim_the_same_default_key():
    # Two actions on one key makes Qt fire activatedAmbiguously and both go dead.
    keys = [(clash_scope(action_id, entry.default_key), entry.default_key) for action_id, entry in REGISTRY.items() if entry.default_key]
    assert len(keys) == len(set(keys))


def test_every_slider_action_has_a_group():
    slider_actions = {group.inc_action for group in SLIDER_GROUPS} | {group.dec_action for group in SLIDER_GROUPS}
    for action_id in slider_actions:
        assert action_id in REGISTRY
        assert action_id in SLIDER_GROUP_BY_ACTION


def test_display_key_uses_the_platform_notation():
    # Qt binds portable "Ctrl" to ⌘ on macOS, so the label has to follow the binding.
    expected = "⇧⌘C" if sys.platform == "darwin" else "Ctrl+Shift+C"
    assert display_key("Ctrl+Shift+C") == expected
    assert display_key("") == ""


def test_redo_uses_ctrl_shift_z_on_macos_and_ctrl_y_elsewhere():
    entry = REGISTRY["redo"]
    assert entry.platform_keys == ("Ctrl+Y", "Ctrl+Shift+Z")
    expected_default = "Ctrl+Shift+Z" if sys.platform == "darwin" else "Ctrl+Y"
    assert entry.default_key == expected_default
    assert default_bindings()["redo"] == expected_default
    for mac in (False, True):
        platform_keys = {action_id: e.platform_keys[mac] if e.platform_keys else e.default_key for action_id, e in REGISTRY.items()}
        keys = [(clash_scope(action_id, key), key) for action_id, key in platform_keys.items() if key]
        assert len(keys) == len(set(keys))


def test_display_key_keeps_an_unparsable_binding():
    assert display_key("not a key") == "not a key"


def test_label_with_shortcut_appends_the_current_binding():
    bindings = default_bindings()
    label = label_with_shortcut("Copy Settings", "copy", bindings)

    assert label.startswith("Copy Settings  ")
    assert label.endswith(display_key(bindings["copy"]))


def test_label_with_shortcut_leaves_an_unbound_action_plain():
    bindings = merge_bindings({"copy": ""})
    assert label_with_shortcut("Copy Settings", "copy", bindings) == "Copy Settings"


def test_a_command_chord_clashes_across_windows():
    assert clash_scope("live_view_scan", "S") == "live_view"
    assert clash_scope("live_view_scan", "Ctrl+E") == "main"
    assert clash_scope("live_view_scan", "Meta+E") == "main"
    assert clash_scope("export", "Ctrl+E") == "main"


def test_every_default_key_parses(qapp):
    """A key string Qt cannot parse binds nothing, and the tooltip shows the raw text."""
    from negpy.desktop.view.shortcut_registry import REGISTRY

    bad = [
        (action, key)
        for action, entry in REGISTRY.items()
        for key in ({entry.default_key, *(entry.platform_keys or ())} - {""})
        if not QKeySequence(key).toString(QKeySequence.SequenceFormat.PortableText)
    ]
    assert bad == []


@pytest.mark.parametrize(
    "key, taken, keys",
    [
        ("Ctrl++", ["Ctrl++"], ["Ctrl++", "Ctrl+="]),
        ("Ctrl++", ["Ctrl++", "Ctrl+="], ["Ctrl++"]),
        ("Ctrl+-", ["Ctrl+-"], ["Ctrl+-"]),
        ("+", ["+"], ["+"]),
    ],
)
def test_the_larger_page_also_takes_the_plus_key_without_shift(key, taken, keys):
    assert _sequences(key, taken) == [QKeySequence(k) for k in keys]
