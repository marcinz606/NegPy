import sys
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
import tifffile

from negpy.domain.models import WorkspaceConfig
from negpy.features.process.models import ProcessMode
from negpy.features.retouch import ice as ice_module
from negpy.features.retouch.ice import ICE_CLEANED, ICE_FAILED, ICE_MISSING, ice_available, ice_clean
from negpy.features.retouch.models import ICE_THRESHOLD, IR_ICE, IR_STANDARD, IceSettings, RetouchConfig
from negpy.features.stitch.models import StitchConfig
from negpy.infrastructure.loaders.coolscan import ScanOrigin, canoscan_info, coolscan_info, read_coolscan_scan, read_scan_origin
from negpy.infrastructure.loaders.source_kind import with_ir_default
from negpy.infrastructure.loaders.tiff_loader import TiffLoader
from negpy.infrastructure.scanners.result import ScanResult
from negpy.services.export.linear_output import export_linear_output
from negpy.services.rendering.ice import ice_settings
from negpy.services.rendering.image_processor import ImageProcessor
from negpy.services.rendering.preview_manager import PreviewManager
from negpy.services.rendering.source_identity import source_token
from negpy.services.scanning.writer import write_tiff_16bit

SCAN = ScanOrigin("LS-5000", "negative", 4000)


def _frame(h: int = 300, w: int = 420) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    light = np.ones((h, w))
    light[:, 200:203] = 0.7
    light[100:106, 50:56] = 0.3
    rgb = np.stack([level * light * (1 + 0.01 * rng.uniform(-1, 1, (h, w))) for level in (30000, 20000, 15000)], axis=-1)
    return rgb.astype(np.uint16), (55000 * light * (1 + 0.002 * rng.uniform(-1, 1, (h, w)))).astype(np.uint16)


def test_a_scan_names_its_scanner_film_and_resolution(tmp_path) -> None:
    rgb, ir = _frame()
    info = coolscan_info("LS-5000", SCAN.film, SCAN.dpi)
    path = write_tiff_16bit(ScanResult(rgb=rgb, ir=ir, dpi=4000, device_model="x", capture_info=info), str(tmp_path / "a"))
    assert read_coolscan_scan(path) == SCAN


@pytest.mark.parametrize(
    "description, expected",
    [
        (b"LS5000_N v4.0.0.3000", SCAN),
        (b"LS9000_MN v4.0.0.3000", ScanOrigin("LS-9000", "mono", 4000)),
        (b"Adobe RGB (1998)", None),
    ],
)
def test_an_older_scan_is_known_by_its_nikon_profile(tmp_path, description, expected) -> None:
    path = str(tmp_path / "a.tif")
    icc = b"\x00" * 140 + b"desc\x00\x00\x00\x00" + description + b"\x00"
    tifffile.imwrite(path, _frame()[0], photometric="rgb", iccprofile=icc, resolution=(4000, 4000), resolutionunit="INCH")
    assert read_coolscan_scan(path) == expected


@pytest.mark.skipif(not ice_available(), reason="nkscan has no clean_dust")
def test_a_saved_scan_cleans_to_the_same_bytes(tmp_path) -> None:
    import nkscan

    rgb, ir = _frame()
    names = ("red", "green", "blue")
    settings = nkscan.DustSettings(SCAN.model, SCAN.dpi, film=SCAN.film)
    direct = nkscan.clean_dust({n: rgb[..., i] for i, n in enumerate(names)}, ir, settings)

    path = write_tiff_16bit(ScanResult(rgb=rgb, ir=ir, dpi=4000, device_model="x"), str(tmp_path / "a"))
    ctx, metadata = TiffLoader().load(path, linear_raw=True)
    with ctx as raw:
        cleaned, mask, calibration = ice_clean(
            raw.postprocess(gamma=(1, 1), no_auto_bright=True, user_wb=[1, 1, 1, 1], output_bps=16), metadata["ir"], SCAN
        )

    np.testing.assert_array_equal(cleaned, np.stack([direct.colors[n] for n in names], axis=-1))
    np.testing.assert_array_equal(mask, direct.mask)
    assert calibration == direct.calibration
    assert mask[100:106, 50:56].all()
    assert not (cleaned != rgb).any(axis=-1)[~mask].any()


@pytest.mark.skipif(not ice_available(), reason="nkscan has no clean_dust")
def test_a_higher_threshold_rebuilds_less() -> None:
    rgb, ir = _frame()
    assert ice_clean(rgb, ir, SCAN, threshold=0.5)[1].sum() < ice_clean(rgb, ir, SCAN)[1].sum()


needs_ice = pytest.mark.skipif(not ice_available(), reason="nkscan has no clean_dust")
ICE_ON = replace(WorkspaceConfig(), retouch=RetouchConfig(ir_dust_remove=True, ir_engine=IR_ICE))


def _scan(tmp_path, film: str = "negative", ir: bool = True, name: str = "a") -> str:
    rgb, plane = _frame()
    info = coolscan_info("LS-5000", film, SCAN.dpi)
    result = ScanResult(rgb=rgb, ir=plane if ir else None, dpi=4000, device_model="x", capture_info=info)
    return write_tiff_16bit(result, str(tmp_path / name))


def _nikon(threshold=None) -> np.ndarray:
    return ice_clean(*_frame(), SCAN, threshold=threshold)[0]


def test_the_default_is_nikons() -> None:
    nkscan = pytest.importorskip("nkscan")
    assert RetouchConfig().ice_threshold == ICE_THRESHOLD == 0.02 and not RetouchConfig().ice_fine
    if ice_available():
        stock = nkscan.DustSettings(SCAN.model, SCAN.dpi, film=SCAN.film).margin
        assert np.float32(1.0 - ICE_THRESHOLD) == np.float32(stock)


@needs_ice
def test_the_preview_and_the_export_hold_nikons_pixels(tmp_path) -> None:
    path = _scan(tmp_path)
    expected = _nikon().astype(np.float32) / np.float32(65535.0)
    shown, _dims, meta = PreviewManager().load_linear_preview(path, full_resolution=True, ice=ice_settings(ICE_ON))
    exported, ir, _cs = ImageProcessor()._load_source_f32(path, ICE_ON)
    np.testing.assert_array_equal(shown, expected)
    np.testing.assert_array_equal(exported, expected)
    assert ir is None, "the standard repair must not run on top of ICE"
    assert meta["ice_status"] == ICE_CLEANED and meta["ir_preview"] is not None


@needs_ice
def test_a_positive_scan_is_cleaned_before_its_encoding_is_decoded(tmp_path) -> None:
    path = _scan(tmp_path, "positive")
    loader = TiffLoader()
    scan = replace(SCAN, film="positive")
    cleaned = ice_clean(*_frame(), scan)[0]
    tifffile.imwrite(tmp_path / "b.tif", cleaned, photometric="rgb")
    decode = {"gamma": (1, 1), "no_auto_bright": True, "output_bps": 16}
    with loader.load(path, positive_decode="Adobe RGB", ice=IceSettings())[0] as raw:
        got = raw.postprocess(**decode)
    with loader.load(str(tmp_path / "b.tif"), positive_decode="Adobe RGB")[0] as raw:
        np.testing.assert_array_equal(got, raw.postprocess(**decode))


@needs_ice
def test_the_mark_is_strong_on_dust_and_follows_the_photo(tmp_path) -> None:
    path = _scan(tmp_path)
    half = (1, 0.5, None, 0.0, "x")
    _raw, _dims, meta = PreviewManager().load_linear_preview(path, full_resolution=True, ice=IceSettings(), half_slice=half)
    amount = meta["ice_preview"]
    assert amount.shape == (300, 210)
    assert amount[100:106, 50:56].min() > 0.9
    assert np.median(amount) < 0.2


@needs_ice
def test_linear_output_cleans_with_ice(tmp_path) -> None:
    path = _scan(tmp_path)
    out = str(tmp_path / "out.tiff")
    export_linear_output(path, out, apply_ice=True, retouch=ICE_ON.retouch)
    np.testing.assert_array_equal(tifffile.imread(out), _nikon())


def test_a_decode_is_cached_per_ice_setting() -> None:
    tokens = {
        source_token(replace(ICE_ON, retouch=replace(ICE_ON.retouch, **change)))
        for change in ({}, {"ice_threshold": 0.1}, {"ice_fine": True}, {"ir_dust_remove": False})
    }
    assert len(tokens) == 4
    standard = replace(ICE_ON.retouch, ir_engine="standard")
    assert source_token(replace(ICE_ON, retouch=standard)) == source_token(WorkspaceConfig())


def test_a_stitch_takes_the_standard_repair() -> None:
    assert ice_settings(ICE_ON) == IceSettings()
    assert ice_settings(replace(ICE_ON, stitch=StitchConfig(stitch_enabled=True, stitch_paths=("b.tif",)))) is None


def test_without_nkscan_the_scan_stays_as_it_was_and_says_so(tmp_path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "nkscan", None)
    path = _scan(tmp_path)
    raw, _dims, meta = PreviewManager().load_linear_preview(path, full_resolution=True, ice=IceSettings())
    np.testing.assert_array_equal(raw, _frame()[0].astype(np.float32) / np.float32(65535.0))
    assert meta["ice_status"] == ICE_MISSING
    assert ImageProcessor()._load_source_f32(path, ICE_ON)[1] is None, "Standard must not stand in for ICE"


def test_a_scan_ice_refuses_stays_as_it_was(tmp_path, monkeypatch) -> None:
    def refuse(*_args, **_kwargs):
        raise ValueError("no clear film")

    monkeypatch.setattr(ice_module, "ice_available", lambda: True)
    monkeypatch.setattr(ice_module, "ice_clean", refuse)
    _raw, _dims, meta = PreviewManager().load_linear_preview(_scan(tmp_path), full_resolution=True, ice=IceSettings())
    assert meta["ice_status"] == ICE_FAILED and meta["ice_preview"] is None


@pytest.mark.parametrize(
    "film, ir, on",
    [("negative", True, True), ("positive", True, True), ("kodachrome", True, False), ("mono", True, False), ("negative", False, False)],
)
def test_a_new_coolscan_scan_opens_with_ice(tmp_path, monkeypatch, film, ir, on) -> None:
    monkeypatch.setattr("negpy.infrastructure.loaders.source_kind.ice_available", lambda: True)
    path = _scan(tmp_path, film, ir)
    config = with_ir_default(WorkspaceConfig(), path).retouch
    assert (config.ir_dust_remove, config.ir_engine == IR_ICE) == (on, on)
    assert config.ice_threshold == ICE_THRESHOLD


@pytest.mark.parametrize("ice", [True, False])
@pytest.mark.parametrize(
    "film, ir, on",
    [("negative", True, True), ("positive", True, True), ("kodachrome", True, False), ("mono", True, False), ("negative", False, False)],
)
def test_a_new_canoscan_9000f_scan_opens_with_standard_ir_removal(tmp_path, monkeypatch, film, ir, on, ice) -> None:
    monkeypatch.setattr("negpy.infrastructure.loaders.source_kind.ice_available", lambda: ice)
    rgb, plane = _frame()
    result = ScanResult(rgb=rgb, ir=plane if ir else None, dpi=600, device_model="x", capture_info=canoscan_info(film, 600))
    path = write_tiff_16bit(result, str(tmp_path / "a"))
    fresh = replace(WorkspaceConfig(), retouch=replace(WorkspaceConfig().retouch, ir_engine=IR_ICE, ir_attenuation=False))
    config = with_ir_default(fresh, path)
    assert (config is fresh) != on
    if on:
        assert (config.retouch.ir_dust_remove, config.retouch.ir_attenuation, config.retouch.ir_engine) == (True, True, IR_STANDARD)


def test_other_files_open_without_ice(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("negpy.infrastructure.loaders.source_kind.ice_available", lambda: True)
    path = str(tmp_path / "a.tif")
    tifffile.imwrite(path, np.dstack(_frame()), photometric="rgb")
    config = replace(WorkspaceConfig(), process=replace(WorkspaceConfig().process, process_mode=ProcessMode.C41))
    assert with_ir_default(config, path) is config
    assert with_ir_default(config, str(tmp_path / "camera.nef")) is config


def test_the_edit_keeps_its_ice_settings() -> None:
    config = replace(ICE_ON, retouch=replace(ICE_ON.retouch, ice_threshold=0.1, ice_fine=True))
    assert WorkspaceConfig.from_flat_dict(config.to_dict()).retouch == config.retouch


def _other_scan(tmp_path, ir_gain: float = 1.0, name: str = "other", **tags: Any) -> str:
    rgb, ir = _frame()
    ir = np.rint(ir * ir_gain).astype(np.uint16)
    path = str(tmp_path / f"{name}.tif")
    tags = {"resolution": (3200, 3200), "resolutionunit": "INCH", **tags}
    tifffile.imwrite(path, np.dstack([rgb, ir]), photometric="rgb", extrasamples=["unspecified"], **tags)
    return path


def _config(mode: ProcessMode) -> WorkspaceConfig:
    return replace(ICE_ON, process=replace(ICE_ON.process, process_mode=mode))


@pytest.mark.parametrize(
    "tags, dpi",
    [
        ({}, 3200),
        ({"resolution": (1260, 1260), "resolutionunit": "CENTIMETER"}, 3200),
        ({"resolution": (72, 72)}, 4000),
    ],
)
def test_another_scanner_is_known_by_its_resolution_alone(tmp_path, tags, dpi) -> None:
    assert read_scan_origin(_other_scan(tmp_path, **tags)) == ScanOrigin(None, "", dpi)


@needs_ice
@pytest.mark.parametrize("ir_gain", [1.0, 0.5, 0.25])
def test_another_scanner_is_cleaned_however_dim_its_infrared(tmp_path, ir_gain) -> None:
    path = _other_scan(tmp_path, ir_gain)
    shown, _dims, meta = PreviewManager().load_linear_preview(path, full_resolution=True, ice=ice_settings(ICE_ON))
    exported, _ir, _cs = ImageProcessor()._load_source_f32(path, ICE_ON)
    np.testing.assert_array_equal(shown, exported)
    assert meta["ice_status"] == ICE_CLEANED
    dust = shown[100:106, 50:56, 1].mean() * 65535.0
    assert dust == pytest.approx(20000, rel=0.05)

    out = str(tmp_path / "out.tiff")
    export_linear_output(path, out, apply_ice=True, retouch=ICE_ON.retouch)
    np.testing.assert_array_equal(tifffile.imread(out).astype(np.float32) / np.float32(65535.0), shown)


@needs_ice
def test_thick_dust_in_dim_infrared_is_rebuilt() -> None:
    rgb, ir = _frame()
    rgb[200:206, 300:306] //= 10
    ir[200:206, 300:306] //= 10
    dim = (ir // 2).astype(np.uint16)
    unknown = ScanOrigin(None, "negative", 4000)
    assert ice_clean(rgb, dim, unknown)[0][200:206, 300:306, 1].mean() == pytest.approx(20000, rel=0.1)


@needs_ice
def test_a_film_holder_does_not_set_the_infrared_level() -> None:
    _rgb, ir = _frame()
    ir = ir // 2
    ir[:, 210:] = 200
    assert np.median(ice_module._metered_ir(ir, None)[:, :190]) == pytest.approx(0.85 * 65535, rel=0.02)


def test_infrared_that_is_not_real_is_no_dust() -> None:
    _rgb, ir = _frame()
    valid = np.ones(ir.shape, bool)
    ir[:, :20], valid[:, :20] = 0, False
    assert ice_module._metered_ir(ir, valid)[:, :20].min() > 50000


def test_ice_is_not_offered_on_display_encoded_samples(tmp_path) -> None:
    from PIL import ImageCms

    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    assert TiffLoader().load(_other_scan(tmp_path), linear_raw=True)[1]["ice_scan"] is not None
    assert TiffLoader().load(_other_scan(tmp_path, name="srgb", iccprofile=srgb), linear_raw=True)[1]["ice_scan"] is None


def test_a_black_and_white_frame_takes_the_standard_repair(tmp_path) -> None:
    path = _other_scan(tmp_path)
    config = _config(ProcessMode.BW)
    _raw, _dims, meta = PreviewManager().load_linear_preview(path, full_resolution=True, ice=ice_settings(config))
    assert not meta.get("ice_status")
    assert ImageProcessor()._load_source_f32(path, config)[1] is not None
    assert source_token(config) != source_token(ICE_ON)


def test_another_scanner_opens_on_standard(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr("negpy.infrastructure.loaders.source_kind.ice_available", lambda: True)
    assert with_ir_default(WorkspaceConfig(), _other_scan(tmp_path)) == WorkspaceConfig()
