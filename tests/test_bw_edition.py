"""The B&W fork's lock: every path into a config lands on B&W Negative."""

from dataclasses import replace

import numpy as np
import pytest

from negpy.edition import bw_only
from negpy.features.process.logic import detect_process_and_source
from negpy.features.process.models import ProcessConfig, ProcessMode, with_process_mode
from negpy.kernel.system.config import DEFAULT_WORKSPACE_CONFIG

pytestmark = pytest.mark.bw_edition


def test_the_lock_is_on_in_the_fork():
    assert bw_only()


def test_a_new_frame_is_bw():
    assert ProcessConfig().process_mode == ProcessMode.BW
    # Every config the app builds passes through __post_init__, the default workspace's included.
    assert replace(DEFAULT_WORKSPACE_CONFIG.process).process_mode == ProcessMode.BW


@pytest.mark.parametrize("saved", ["Color Negative", "Transparency", "C41", "E-6", "B&W", "garbage"])
def test_a_saved_color_or_slide_edit_reads_as_bw(saved):
    assert ProcessConfig(process_mode=saved).process_mode == ProcessMode.BW


def test_slide_only_flags_drop_with_the_mode():
    proc = ProcessConfig(process_mode=ProcessMode.E6, positive_source=True, slide_bw=True)
    assert (proc.process_mode, proc.positive_source, proc.slide_bw) == (ProcessMode.BW, False, False)


@pytest.mark.parametrize("mode", list(ProcessMode))
def test_switching_mode_stays_bw(mode):
    assert with_process_mode(DEFAULT_WORKSPACE_CONFIG, mode).process.process_mode == ProcessMode.BW


def test_detection_is_bw_but_still_measures_a_color_source():
    rng = np.random.default_rng(0)
    # Orange-masked, decorrelated channels: a color negative.
    color = np.clip(rng.random((256, 256, 3)) * np.array([0.9, 0.5, 0.3]) + np.array([0.1, 0.05, 0.02]), 0, 1).astype(np.float32)
    mode, source_color = detect_process_and_source(color)
    assert mode == ProcessMode.BW
    assert source_color


def test_detection_on_a_silver_negative():
    rng = np.random.default_rng(1)
    gray = rng.random((256, 256, 1)).astype(np.float32)
    mode, source_color = detect_process_and_source(np.repeat(gray, 3, axis=2) * 0.8 + 0.1)
    assert mode == ProcessMode.BW
    assert not source_color


def test_the_fork_keeps_its_own_user_folder(tmp_path):
    from negpy.kernel.system.paths import _usable_user_dir

    # Separate from upstream NegPy's folder, so the lock never rewrites an upstream install's edits.
    assert _usable_user_dir(tmp_path) == str((tmp_path / "NegPy Silver Edition").absolute())


def test_the_fork_names_itself_and_its_repository():
    from negpy.edition import app_name, github_repo

    assert app_name() == "NegPy Silver Edition"
    assert github_repo() == "nsolarz/negpy-silver-edition"
