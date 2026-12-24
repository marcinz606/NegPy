"""NegPy's own demosaic: what it guarantees, its three sources, its fallbacks and where the app uses it."""

import os
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import rawpy
from core_oracle import cv2_oracle as libraw_x86_oracle
from test_ahd_parity import CFA, FIXED, SETTINGS, mosaic, write_cfa_dng

from xtrans_cfa import XTRANS_CFA, write_xtrans_dng

from negpy.domain.models import WorkspaceConfig
from negpy.features.process.logic import demosaic_token, triplet_demosaic
from negpy.features.process.models import DemosaicMode
from negpy.features.rgbscan.models import RgbScanConfig
from negpy.infrastructure.loaders import ahd, negpy_demosaic
from negpy.infrastructure.loaders.ahd import NEGPY_ALGORITHM
from negpy.infrastructure.loaders.helpers import fast_postprocess, resolve_demosaic, supported_demosaic_modes

NEGPY = dict(FIXED, demosaic_algorithm=NEGPY_ALGORITHM)
LINEAR = dict(FIXED, demosaic_algorithm=rawpy.DemosaicAlgorithm.LINEAR)
PER_CELL = (200, 260, 310, 290)


def decode(path, settings, f32=False):
    with rawpy.imread(str(path)) as raw:
        return (ahd.postprocess_f32 if f32 else ahd.postprocess)(raw, str(path), **settings)


def own_samples(rgb, cfa):
    """The channel each photosite measured, from an HxWx3 image."""
    h, w = rgb.shape[:2]
    pattern = np.array(cfa)
    side = int(pattern.size**0.5)
    channel = np.tile(pattern.reshape(side, side), (h // side + 1, w // side + 1))[:h, :w]
    return np.take_along_axis(rgb, channel[..., None], axis=2)[..., 0]


@pytest.fixture
def routes(monkeypatch):
    """The kernel entry points a decode uses, in order."""
    used = []
    for name in ("ahd_from_sensor", "ahd_from_cells", "negpy_from_mosaic"):
        for full in (name, f"{name}_f32"):
            real = getattr(negpy_demosaic.negpy_core, full)
            monkeypatch.setattr(negpy_demosaic.negpy_core, full, lambda *a, real=real, name=name: used.append(name) or real(*a))
    return used


@pytest.mark.parametrize("cfa", list(CFA))
@pytest.mark.parametrize("size", [(37, 53), (318, 507)])
@pytest.mark.parametrize("black", [(256,), PER_CELL])
def test_measured_samples_stay_and_the_scale_is_libraws(tmp_path, cfa, size, black):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", *size), CFA[cfa], black=black)
    for kw in SETTINGS.values():
        want = own_samples(decode(path, dict(LINEAR, **kw)), CFA[cfa])
        got = decode(path, dict(NEGPY, **kw))
        assert got.dtype == np.uint16 and got.shape == (*size, 3)
        np.testing.assert_array_equal(own_samples(got, CFA[cfa]), want)


# LibRaw's floating point is the reference only where its compiler fuses nothing. One tile covers
# these sizes: where tiles meet, LibRaw's own output depends on the order of its threads.
@libraw_x86_oracle
@pytest.mark.parametrize("size", [(512, 512), (515, 518), (518, 513)])
@pytest.mark.parametrize("content", ["random", "edges"])
def test_markesteijn_port_matches_libraw(tmp_path, size, content):
    path = tmp_path / "s.dng"
    write_xtrans_dng(path, mosaic(content, *size))
    kw = dict(use_camera_wb=True)
    with rawpy.imread(str(path)) as raw:
        rgb_cam = ahd.libraw_rgb_cam(raw, str(path))
        want = raw.postprocess(**FIXED, **kw)
    linear = np.ascontiguousarray(decode(path, dict(LINEAR, **kw)))
    got = negpy_demosaic.negpy_core.negpy_xtrans(linear, XTRANS_CFA.tolist(), rgb_cam)
    # LibRaw leaves a color that a corner's neighbors lack at 0.
    for y, x in ((0, 0), (0, -1), (-1, 0), (-1, -1)):
        want[y, x] = got[y, x]
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("margins", [(0, 0), (6, 0), (4, 2), (0, 14)])
@pytest.mark.parametrize("size", [(120, 97), (331, 420)])
@pytest.mark.parametrize("mode", [rawpy.HighlightMode.Clip, rawpy.HighlightMode.Blend])
def test_xtrans_keeps_its_measured_samples(tmp_path, margins, size, mode):
    path = tmp_path / "s.dng"
    write_xtrans_dng(path, mosaic("edges", *size), margins)
    with rawpy.imread(str(path)) as raw:
        assert resolve_demosaic(raw, "NegPy") == (NEGPY_ALGORITHM, "NegPy")
    kw = dict(use_camera_wb=True, highlight_mode=mode.value)
    got = decode(path, dict(NEGPY, **kw))
    assert got.shape == (*size, 3) and got.dtype == np.uint16
    np.testing.assert_array_equal(own_samples(got, XTRANS_CFA), own_samples(decode(path, dict(LINEAR, **kw)), XTRANS_CFA))
    f32 = decode(path, dict(NEGPY, **kw), f32=True)
    assert f32.dtype == np.float32
    np.testing.assert_allclose(f32 * 65535, got, atol=0.51)


@pytest.mark.parametrize("margins", [(0, 0), (4, 2), (0, 14)])
@pytest.mark.parametrize("content", ["edges", "random", "black"])
@pytest.mark.parametrize("balance", [{"use_camera_wb": True}, {"user_wb": [1, 1, 1, 1]}, {"user_wb": [1.7, 1, 2.3, 1], "user_sat": 9000}])
def test_xtrans_is_the_same_from_the_sensor_and_from_linear(tmp_path, monkeypatch, margins, content, balance):
    path = tmp_path / "s.dng"
    data = np.zeros((301, 290), np.uint16) if content == "black" else mosaic(content, 301, 290)
    write_xtrans_dng(path, data, margins)
    taken = []
    real = negpy_demosaic._xtrans_from_sensor
    monkeypatch.setattr(negpy_demosaic, "_xtrans_from_sensor", lambda *a: taken.append(real(*a)) or taken[-1])
    got = [decode(path, dict(NEGPY, **balance), f32=f32) for f32 in (False, True)]
    assert len(taken) == 2 and all(rgb is not None for rgb in taken)
    monkeypatch.setattr(negpy_demosaic, "_xtrans_from_sensor", lambda *a: None)
    for f32, rgb in zip((False, True), got):
        np.testing.assert_array_equal(rgb, decode(path, dict(NEGPY, **balance), f32=f32))


def raf(tmp_path, black, tag=0xF00A):
    """The parts of a RAF that hold its black levels."""
    start = 160
    ifd = struct.pack("<2sHI", b"II", 42, 8) + struct.pack("<HHHIII", 1, 0xF000, 13, 1, 26, 0)
    ifd += struct.pack("<HHHIII", 1, tag, 4, len(black), 44, 0) + struct.pack(f"<{len(black)}I", *black)
    path = tmp_path / "s.raf"
    path.write_bytes(bytes(100) + struct.pack(">I", start) + bytes(start - 104) + ifd)
    return str(path)


def test_a_raf_needs_one_black_level(tmp_path):
    assert ahd._raf_has_one_black(raf(tmp_path, [1022] * 36))
    assert not ahd._raf_has_one_black(raf(tmp_path, [1022] * 35 + [1023]))
    assert not ahd._raf_has_one_black(raf(tmp_path, [1022] * 36, tag=0xF00B))
    (tmp_path / "s.raf").write_bytes(b"FUJIFILMCCD-RAW ")
    assert not ahd._raf_has_one_black(str(tmp_path / "s.raf"))


def test_xtrans_flat_color_stays_flat(tmp_path):
    path = tmp_path / "s.dng"
    write_xtrans_dng(path, np.array([3000, 6000, 9000], dtype=np.uint16)[np.tile(XTRANS_CFA, (30, 30))], (4, 2))
    got = decode(path, NEGPY).reshape(-1, 3).astype(int)
    assert (np.ptp(got, axis=0) <= 5).all()


def test_a_reduced_xtrans_decode_stays_binned(tmp_path):
    path = tmp_path / "s.dng"
    write_xtrans_dng(path, mosaic("edges", 120, 120))
    with rawpy.imread(str(path)) as raw:
        assert fast_postprocess(raw, str(path), **NEGPY, user_wb=[1, 1, 1, 1]).shape == (40, 40, 3)


@pytest.mark.parametrize("content", ["random", "edges"])
def test_the_three_sources_give_one_image(tmp_path, monkeypatch, routes, content):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic(content, 301, 403), CFA["GRBG"])
    settings = dict(NEGPY, use_camera_wb=True)
    images = []
    for blocked in ((), ("_sensor",), ("_sensor", "_cells")):
        for name in blocked:
            monkeypatch.setattr(ahd, name, lambda *_: None)
        images.append((decode(path, settings), decode(path, settings, f32=True)))
    assert routes == ["ahd_from_sensor"] * 2 + ["ahd_from_cells"] * 2 + ["negpy_from_mosaic"] * 2
    for u16, f32 in images[1:]:
        np.testing.assert_array_equal(u16, images[0][0])
        np.testing.assert_array_equal(f32, images[0][1])
    assert images[0][1].dtype == np.float32
    np.testing.assert_allclose(images[0][1] * 65535, images[0][0], atol=0.51)


def test_white_balance_of_one_channel_moves_only_that_channel(tmp_path):
    path = tmp_path / "s.dng"
    yy, xx = np.mgrid[0:200, 0:300]
    write_cfa_dng(path, (3000 + 2000 * np.sin(xx / 30) * np.cos(yy / 20)).astype(np.uint16), CFA["RGGB"])
    # LibRaw divides by the smallest gain, so both balances keep green at 1. The offset near black
    # bends the code of a scaled channel a little, which can turn a tie between the directions.
    a, b = (decode(path, dict(NEGPY, user_wb=[gain, 1, 1, 1])).astype(float) for gain in (1, 2))
    np.testing.assert_allclose(b[..., 1:], a[..., 1:], rtol=5e-3, atol=2)
    np.testing.assert_allclose(b[..., 0], 2 * a[..., 0], rtol=5e-3, atol=4)


@pytest.mark.parametrize("mode", [rawpy.HighlightMode.Blend, rawpy.HighlightMode.ReconstructDefault])
def test_highlight_modes_start_from_a_linear_decode(tmp_path, routes, mode):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 90, 120), CFA["RGGB"])
    kw = dict(use_camera_wb=True, highlight_mode=mode.value, bright=2.0)
    got = decode(path, dict(NEGPY, **kw))
    assert routes == ["negpy_from_mosaic"]
    np.testing.assert_array_equal(own_samples(got, CFA["RGGB"]), own_samples(decode(path, dict(LINEAR, **kw)), CFA["RGGB"]))


def test_a_wide_black_pattern_starts_from_a_linear_decode(tmp_path, routes):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 90, 120), CFA["RGGB"], black=tuple(range(200, 680, 30)), black_dim=(4, 4))
    got = decode(path, NEGPY)
    assert routes == ["negpy_from_mosaic"]
    np.testing.assert_array_equal(own_samples(got, CFA["RGGB"]), own_samples(decode(path, LINEAR), CFA["RGGB"]))


def test_what_the_kernel_cannot_do_decodes_with_ahd(tmp_path, monkeypatch):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 90, 120), CFA["RGGB"])
    want = decode(path, FIXED)
    half = decode(path, dict(FIXED, half_size=True))
    np.testing.assert_array_equal(decode(path, dict(NEGPY, half_size=True)), half)
    with rawpy.imread(str(path)) as raw:
        np.testing.assert_array_equal(fast_postprocess(raw, str(path), **NEGPY), half)
    np.testing.assert_array_equal(
        decode(path, dict(NEGPY, output_bps=8)), decode(path, dict(FIXED, output_bps=8)), err_msg="settings of no linear decode"
    )
    monkeypatch.setattr(negpy_demosaic, "supports", lambda _raw: False)
    np.testing.assert_array_equal(decode(path, NEGPY), want)


def test_a_linear_decode_of_another_shape_falls_back_to_ahd(tmp_path, monkeypatch):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 90, 120), CFA["RGGB"])
    want = decode(path, FIXED)
    for name in ("_sensor", "_cells"):
        monkeypatch.setattr(ahd, name, lambda *_: None)
    monkeypatch.setattr(ahd, "_layout", lambda _raw: ((91, 120), [[0, 1], [3, 2]]))
    np.testing.assert_array_equal(decode(path, NEGPY), want)


def test_the_label_says_what_runs(tmp_path):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", 64, 80), CFA["RGGB"])
    with rawpy.imread(str(path)) as raw:
        assert resolve_demosaic(raw, "NegPy") == (NEGPY_ALGORITHM, "NegPy")
        assert resolve_demosaic(raw, "Auto") == (NEGPY_ALGORITHM, "NegPy")
        assert resolve_demosaic(raw, "AHD") == (rawpy.DemosaicAlgorithm.AHD, "AHD")
    write_cfa_dng(path, mosaic("edges", 64, 80), CFA["RGGB"], extra=((50718, "2I", 2, (2, 1, 1, 1), True),))
    with rawpy.imread(str(path)) as raw:
        for mode in ("NegPy", "Auto"):
            assert resolve_demosaic(raw, mode) == (rawpy.DemosaicAlgorithm.AHD, "AHD"), "wide pixels"


def test_modes_list_auto_then_negpy():
    assert supported_demosaic_modes()[:3] == [DemosaicMode.AUTO, DemosaicMode.NEGPY, DemosaicMode.LINEAR]
    assert DemosaicMode("NegPy") is DemosaicMode.NEGPY


def test_the_tokens_of_modes_that_run_it_carry_the_version(monkeypatch):
    before = {mode: demosaic_token(mode) for mode in DemosaicMode}
    monkeypatch.setattr("negpy.features.process.logic.NEGPY_DEMOSAIC_VERSION", 99)
    changed = [mode for mode in DemosaicMode if demosaic_token(mode) != before[mode]]
    assert changed == [DemosaicMode.AUTO, DemosaicMode.NEGPY] and demosaic_token("NegPy") == demosaic_token(DemosaicMode.NEGPY)
    assert before[DemosaicMode.AHD] == "|dm:AHD"


def test_the_choice_survives_a_saved_edit():
    config = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, demosaic_export=DemosaicMode.NEGPY))
    assert config.to_dict()["demosaic_export"] == "NegPy"
    assert WorkspaceConfig.from_flat_dict(config.to_dict()).process.demosaic_export == DemosaicMode.NEGPY


def test_the_choice_travels_as_roll_default_sticky_setting_and_catalog_row(tmp_path):
    from negpy.desktop.settings_catalog import apply_selected_fields, rows_for_fields, selected_flat_dict
    from negpy.desktop.sticky import STICKY_CONFIG_KEY, load_sticky_config, sticky_snapshot
    from negpy.infrastructure.storage.repository import StorageRepository
    from negpy.services.assets.rolls import create_virtual_roll, resolve_roll_config, set_roll_defaults

    repo = StorageRepository(str(tmp_path / "edits.db"), str(tmp_path / "settings.db"))
    repo.initialize()
    plain = WorkspaceConfig()
    chosen = replace(plain, process=replace(plain.process, demosaic_export=DemosaicMode.NEGPY))

    roll = create_virtual_roll(repo, "Portra", [])
    set_roll_defaults(repo, roll, demosaic_export=DemosaicMode.NEGPY)
    assert resolve_roll_config(repo, roll, "h1", plain).process.demosaic_export == "NegPy"

    repo.save_global_setting(STICKY_CONFIG_KEY, sticky_snapshot(chosen))
    sticky = load_sticky_config(repo)
    assert sticky is not None and sticky.process.demosaic_export == "NegPy"

    rows = rows_for_fields(["demosaic_export"])
    assert selected_flat_dict(chosen, rows) == {"demosaic_export": "NegPy"}
    assert apply_selected_fields(chosen, plain, rows).process.demosaic_export == "NegPy"


@pytest.mark.parametrize("mode", ["NegPy", "Auto"])
def test_the_app_decodes_use_it_except_capture_and_trichrome(tmp_path, monkeypatch, mode):
    from negpy.infrastructure.capture.raw_demosaic import linear_demosaic
    from negpy.services.export.linear_output import _decode_camera_raw_buffer, _decode_camera_raw_triplet
    from negpy.services.rendering.image_processor import ImageProcessor
    from negpy.services.rendering.preview_manager import PreviewManager

    paths = [str(tmp_path / f"{c}.dng") for c in "rgb"]
    for p in paths:
        write_cfa_dng(Path(p), mosaic("edges", 301, 402), CFA["RGGB"])
    path = paths[0]
    taken = []
    real = negpy_demosaic.negpy_postprocess
    monkeypatch.setattr(negpy_demosaic, "negpy_postprocess", lambda *a, **k: taken.append(1) or real(*a, **k))
    process = replace(WorkspaceConfig().process, demosaic_export=mode, demosaic_preview=mode)
    config = replace(WorkspaceConfig(), process=process)
    triplet = RgbScanConfig(enabled=True, green_path=paths[1], blue_path=paths[2], align=False)

    uses = {
        "render": lambda: ImageProcessor()._decode_sensor_rgb(path, linear_raw=False, demosaic=mode),
        "export": lambda: ImageProcessor()._load_source_f32(path, config),
        "preview": lambda: PreviewManager().load_linear_preview(path, full_resolution=True, demosaic=mode),
        "linear export": lambda: _decode_camera_raw_buffer(path, mode),
    }
    for name, run in uses.items():
        taken.clear()
        run()
        assert len(taken) == 1, name
    taken.clear()
    linear_demosaic(path)
    ImageProcessor()._load_source_f32(path, replace(config, rgbscan=triplet))
    for full in (False, True):
        PreviewManager().load_linear_preview_rgb(path, triplet, full_resolution=full, demosaic=mode)
    meta = _decode_camera_raw_triplet(path, triplet, mode)[3]
    assert not taken
    assert meta.demosaic == "AHD"
    assert triplet_demosaic("VNG") == "VNG"


@pytest.mark.parametrize("size", [(64, 80), (301, 402)])
def test_a_reduced_bayer_decode_is_the_same_for_every_mode(tmp_path, size):
    path = tmp_path / "s.dng"
    write_cfa_dng(path, mosaic("edges", *size), CFA["RGGB"])
    out = []
    for settings in (NEGPY, FIXED):
        with rawpy.imread(str(path)) as raw:
            out.append(fast_postprocess(raw, str(path), **settings, user_wb=[1, 1, 1, 1]))
    np.testing.assert_array_equal(*out)


def test_auto_keeps_the_fast_preview(tmp_path, monkeypatch):
    from negpy.services.rendering import preview_manager

    paths = [str(tmp_path / f"{c}.dng") for c in "rgb"]
    for p in paths:
        write_cfa_dng(Path(p), mosaic("edges", 301, 402), CFA["RGGB"])
    fast = []
    real = preview_manager.fast_postprocess
    monkeypatch.setattr(preview_manager, "fast_postprocess", lambda *a, **k: fast.append(1) or real(*a, **k))
    monkeypatch.setattr(negpy_demosaic, "negpy_postprocess", lambda *a, **k: pytest.fail("a full-size decode"))
    preview_manager.PreviewManager().load_linear_preview(paths[0], demosaic="Auto")
    assert len(fast) == 1
    triplet = RgbScanConfig(enabled=True, green_path=paths[1], blue_path=paths[2], align=False)
    preview_manager.PreviewManager().load_linear_preview_rgb(paths[0], triplet, demosaic="Auto")
    assert len(fast) == 4


CORPUS = os.environ.get("NEGPY_RAW_CORPUS")


@pytest.mark.skipif(not CORPUS, reason="set NEGPY_RAW_CORPUS to a folder of camera raws")
def test_camera_raws_keep_their_samples_from_every_source(monkeypatch):
    checked = 0
    for p in sorted(p for p in Path(CORPUS or ".").iterdir() if p.is_file()):
        try:
            with rawpy.imread(str(p)) as raw:
                if not negpy_demosaic.supports(raw):
                    continue
                xtrans = negpy_demosaic._xtrans_cell(raw)
                cfa = np.array(xtrans) if xtrans else [1 if c == 3 else int(c) for c in raw.raw_pattern.flat]
        except rawpy.LibRawError:
            continue
        settings = dict(NEGPY, use_camera_wb=True)
        got = decode(p, settings)
        linear = decode(p, dict(LINEAR, use_camera_wb=True))
        np.testing.assert_array_equal(own_samples(got, cfa), own_samples(linear, cfa), err_msg=p.name)
        checked += 1
        if xtrans:
            with monkeypatch.context() as m:
                m.setattr(negpy_demosaic, "_xtrans_from_sensor", lambda *a: None)
                np.testing.assert_array_equal(got, decode(p, settings), err_msg=p.name)
            continue
        with monkeypatch.context() as m:
            m.setattr(ahd, "_sensor", lambda *_: None)
            np.testing.assert_array_equal(decode(p, settings), got, err_msg=f"{p.name}, cells")
            m.setattr(ahd, "_cells", lambda *_: None)
            np.testing.assert_array_equal(decode(p, settings), got, err_msg=f"{p.name}, linear")
    assert checked, "NEGPY_RAW_CORPUS has no Bayer or X-Trans raws"
