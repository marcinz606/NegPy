import os
import sys
import time

import numpy as np
import pytest

from negpy.features.flatfield import logic as ff
from negpy.features.flatfield.models import FlatFieldConfig
from negpy.services.assets import flatfield as ffstore
from negpy.services.assets.flatfield import FlatFieldProfiles


_EVEN = ff.Evenness(low=-0.01, high=0.01, color=0.005, clipped=False)


def _gain(h=24, w=32) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    g = 1.0 + 0.5 * (xx / w) + 0.25 * (yy / h)
    return np.repeat(g[:, :, None], 3, axis=2).astype(np.float32)


@pytest.fixture
def store_dir(tmp_path, monkeypatch):
    """Point the profile store at a temp dir and stub the RAW decode/bake."""
    monkeypatch.setattr(ffstore.APP_CONFIG, "flatfield_dir", str(tmp_path / "flatfield"), raising=False)
    monkeypatch.setattr(FlatFieldProfiles, "_bake_gain", staticmethod(lambda path: ffstore.Baked(_gain(), _EVEN, _gain() * 0.4)))
    return tmp_path


def test_import_and_load_round_trip(store_dir):
    gain = _gain()
    pid = FlatFieldProfiles.import_gain(gain, name="Rig A", k1=-0.08, source="/refs/flat.dng")

    loaded, token, _ = FlatFieldProfiles.load_gain(pid)
    assert np.array_equal(loaded, gain)
    assert token == ff.gain_token(gain)

    prof = FlatFieldProfiles.get(pid)
    assert (prof.id, prof.name, prof.k1, prof.source) == (pid, "Rig A", -0.08, "/refs/flat.dng")


def test_opaque_ids_are_unique_per_profile(store_dir):
    a = FlatFieldProfiles.import_gain(_gain(), name="dup")
    b = FlatFieldProfiles.import_gain(_gain(), name="dup")
    assert a != b  # same display name, distinct ids
    assert {n for _, n in FlatFieldProfiles.list_profiles()} == {"dup"}
    assert sorted(i for i, _ in FlatFieldProfiles.list_profiles()) == sorted([a, b])


def test_list_profiles_sorted_by_name(store_dir):
    FlatFieldProfiles.import_gain(_gain(), name="Zeta")
    FlatFieldProfiles.import_gain(_gain(), name="alpha")
    assert [n for _, n in FlatFieldProfiles.list_profiles()] == ["alpha", "Zeta"]


def test_legacy_k1_still_readable(store_dir):
    # A rig profile written before distortion moved to GeometryConfig; session.py seeds
    # the geometry field from it once.
    pid = FlatFieldProfiles.import_gain(_gain(), name="rig", k1=0.12)
    assert FlatFieldProfiles.get(pid).k1 == 0.12


def test_delete_and_missing(store_dir):
    pid = FlatFieldProfiles.import_gain(_gain(), name="rig")
    FlatFieldProfiles.delete(pid)
    assert FlatFieldProfiles.load_gain(pid) is None
    assert FlatFieldProfiles.get(pid) is None
    FlatFieldProfiles.delete(pid)  # idempotent, no raise


def test_create_bakes_and_activates_via_provider(store_dir):
    pid = FlatFieldProfiles.create("rig", "/refs/flat.dng")
    assert pid is not None

    ff.set_gain_provider(FlatFieldProfiles.load_gain)
    try:
        stored = FlatFieldProfiles.load_gain(pid).gain
        img = np.full((24, 32, 3), 0.5, dtype=np.float32)
        out = ff.apply_flatfield(img, FlatFieldConfig(apply=True, profile_id=pid), orientation=1)
        assert np.allclose(out, img * stored)  # provider resolved the baked gain and applied it
    finally:
        ff.set_gain_provider(None)


def test_create_returns_none_when_reference_unreadable(store_dir, monkeypatch):
    monkeypatch.setattr(FlatFieldProfiles, "_bake_gain", staticmethod(lambda path: None))
    assert FlatFieldProfiles.create("rig", "/gone.dng") is None


def test_a_profile_is_read_once_until_its_file_changes(store_dir, monkeypatch):
    """Every frame of a roll asks for its profile each time its settings are read."""
    pid = FlatFieldProfiles.import_gain(_gain(), name="Rig A", k1=-0.08)
    opened = []
    read = FlatFieldProfiles._read
    monkeypatch.setattr(FlatFieldProfiles, "_read", staticmethod(lambda *a: opened.append(a) or read(*a)))

    assert [FlatFieldProfiles.get(pid).name for _ in range(3)] == ["Rig A"] * 3
    assert len(opened) == 1

    FlatFieldProfiles._write(pid, _gain(), name="Rig B", k1=0.0, source="")
    assert (FlatFieldProfiles.get(pid).name, FlatFieldProfiles.get(pid).k1) == ("Rig B", 0.0)

    if sys.platform != "win32":  # there, ctime is when the file was made
        time.sleep(0.02)  # Linux can stamp two changes within one clock tick alike
        os.chmod(FlatFieldProfiles._path_for_id(pid), 0o600)
        before = len(opened)
        FlatFieldProfiles.get(pid)
        assert len(opened) == before + 1  # its access rights changed, so it may not open any more

    FlatFieldProfiles.delete(pid)
    assert FlatFieldProfiles.get(pid) is None


@pytest.mark.parametrize("damaged", ["", "a\0b", "\ud800"])
def test_an_id_no_file_can_have_is_no_profile(store_dir, damaged):
    assert FlatFieldProfiles.get(damaged) is None


def test_a_profile_that_could_not_be_read_is_tried_again(store_dir, monkeypatch):
    pid = FlatFieldProfiles.import_gain(_gain(), name="Rig A")
    with monkeypatch.context() as broken:
        broken.setattr(FlatFieldProfiles, "_read", staticmethod(lambda *a: None))
        assert FlatFieldProfiles.get(pid) is None
    assert FlatFieldProfiles.get(pid).name == "Rig A"


def test_metadata_reads_do_not_require_the_gain(store_dir):
    # A file with metadata but no gain member: get()/list_profiles must still work,
    # proving the sidebar's per-sync list build never decompresses the gain array.
    directory = ffstore.APP_CONFIG.flatfield_dir
    os.makedirs(directory, exist_ok=True)
    np.savez_compressed(os.path.join(directory, "meta-only.npz"), name="MetaOnly", k1=0.05, source="/x.dng")

    prof = FlatFieldProfiles.get("meta-only")
    assert prof is not None and prof.name == "MetaOnly" and prof.k1 == 0.05
    assert ("meta-only", "MetaOnly") in FlatFieldProfiles.list_profiles()
    assert FlatFieldProfiles.load_gain("meta-only") is None  # no gain member to resolve


def test_create_checked_returns_the_reference_check(store_dir):
    baked = FlatFieldProfiles.create_checked("rig", "/fake/ref.dng")
    assert baked is not None
    pid, check = baked
    assert FlatFieldProfiles.get(pid) is not None
    assert check == _EVEN


def test_a_checked_profile_stores_its_reference_copy_and_check(store_dir):
    pid, _ = FlatFieldProfiles.create_checked("rig", "/fake/ref.dng")
    stored = FlatFieldProfiles.load_check(pid)
    assert stored is not None
    np.testing.assert_allclose(stored.reference, _gain() * 0.4, rtol=1e-3)
    assert stored.check == pytest.approx(_EVEN)


def test_an_imported_gain_has_no_reference_copy(store_dir):
    pid = FlatFieldProfiles.import_gain(_gain(), name="old")
    stored = FlatFieldProfiles.load_check(pid)
    assert stored is not None and stored.reference is None and stored.check is None


def test_load_check_of_a_missing_profile_is_none(store_dir):
    assert FlatFieldProfiles.load_check("ghost") is None


def test_a_reference_is_baked_in_sensor_layout(tmp_path, monkeypatch):
    from negpy.kernel.image.logic import apply_exif_orientation
    from negpy.services.rendering.preview_manager import PreviewManager

    monkeypatch.setattr(ffstore.APP_CONFIG, "flatfield_dir", str(tmp_path / "flatfield"), raising=False)
    sensor = _gain(48, 64) * 0.4
    reference_path = tmp_path / "flat.arw"
    reference_path.write_bytes(b"")
    monkeypatch.setattr(
        PreviewManager,
        "load_linear_preview",
        lambda self, path, **kw: (apply_exif_orientation(sensor, 6), (48, 64), {"orientation": 6}),
    )

    pid = FlatFieldProfiles.create("rig", str(reference_path))

    gain = FlatFieldProfiles.load_gain(pid).gain
    np.testing.assert_allclose(gain, ff.compute_gain(sensor), rtol=1e-5)
    assert FlatFieldProfiles.load_check(pid).reference.shape[:2] == ff.check_copy(sensor).shape[:2]
    assert str(FlatFieldProfiles._read(pid, ("layout",))["layout"]) == ffstore.SENSOR_LAYOUT


def _falloff(h: int, w: int, cx: float, cy: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return 1.0 - 0.25 * ((xx / w - cx) ** 2 + (yy / h - cy) ** 2)


# Each LED sits in its own place, so each band falls off about its own center.
_BANDS = {0: _falloff(96, 144, 0.1, 0.2), 1: _falloff(96, 144, 0.5, 0.5), 2: _falloff(96, 144, 0.9, 0.8)}


def _unevenness(plane: np.ndarray) -> float:
    """1st to 99th percentile over the mean, the range Check Flat Field reports."""
    low, high = np.percentile(plane, (1, 99))
    return float((high - low) / plane.mean())


def _bare_shot(band: int, leak: float = 0.3) -> np.ndarray:
    """One LED alone: its own channel reads it in full, the other two a share of it."""
    response = np.full(3, leak, dtype=np.float32)
    response[band] = 1.0
    return (0.8 * _BANDS[band][:, :, None] * response).astype(np.float32)


@pytest.fixture
def bare_shots(tmp_path, monkeypatch):
    """Reference files by name, decoded from memory; returns a function that adds one."""
    from negpy.kernel.image.logic import apply_exif_orientation
    from negpy.services.rendering.preview_manager import PreviewManager

    monkeypatch.setattr(ffstore.APP_CONFIG, "flatfield_dir", str(tmp_path / "flatfield"), raising=False)
    decoded = {}

    def add(name: str, image: np.ndarray, orientation: int = 1) -> str:
        path = str(tmp_path / name)
        open(path, "wb").close()
        decoded[path] = (apply_exif_orientation(image, orientation), image.shape[:2], {"orientation": orientation})
        return path

    monkeypatch.setattr(PreviewManager, "load_linear_preview", lambda self, path, **kw: decoded[path])
    return add


def test_a_trichrome_reference_evens_out_each_color(bare_shots):
    paths = tuple(bare_shots(f"{band}.arw", _bare_shot(band)) for band in range(3))

    pid, check = FlatFieldProfiles.create_checked("tri", paths)

    frame = np.stack([_BANDS[0], _BANDS[1], _BANDS[2]], axis=-1) * 0.5  # a merged frame of clear film
    corrected = ff.self_corrected(frame, FlatFieldProfiles.load_gain(pid).gain)
    for channel in range(3):
        assert _unevenness(corrected[..., channel]) < 0.02 < 0.1 < _unevenness(frame[..., channel])
    assert check.spread < ff.UNEVEN_LIMIT
    assert FlatFieldProfiles.get(pid).source == os.pathsep.join(paths)


def test_one_shot_of_all_three_lights_leaves_a_trichrome_frame_uneven(bare_shots):
    """The reason for three shots: the channels overlap, so one shot mixes the falloffs."""
    single = bare_shots("white.arw", sum(_bare_shot(band) for band in range(3)) / 2)
    pid, _ = FlatFieldProfiles.create_checked("single", single)

    red = (np.stack([_BANDS[0]] * 3, axis=-1) * FlatFieldProfiles.load_gain(pid).gain)[..., 0]
    assert _unevenness(red) > 0.05


def test_trichrome_shots_take_their_own_orientation(bare_shots):
    paths = tuple(bare_shots(f"{band}.arw", _bare_shot(band), orientation) for band, orientation in ((0, 1), (1, 6), (2, 3)))

    pid, _ = FlatFieldProfiles.create_checked("tri", paths)

    merged = np.stack([_bare_shot(band)[..., band] for band in range(3)], axis=-1)
    np.testing.assert_allclose(FlatFieldProfiles.load_gain(pid).gain, ff.compute_gain(merged), rtol=1e-4)


@pytest.mark.parametrize("bands, wrong", [((0, 1, 1), (2,)), ((0, 0, 0), (1, 2)), ((1, 0, 2), (0, 1))])
def test_a_shot_of_another_color_is_named_and_saves_nothing(bare_shots, bands, wrong):
    paths = tuple(bare_shots(f"{i}.arw", _bare_shot(band)) for i, band in enumerate(bands))
    with pytest.raises(ffstore.MisplacedShots) as caught:
        FlatFieldProfiles.create_checked("tri", paths)
    assert caught.value.channels == wrong
    assert FlatFieldProfiles.list_profiles() == []


def test_a_missing_trichrome_shot_is_unreadable(bare_shots):
    assert FlatFieldProfiles.create_checked("tri", (bare_shots("r.arw", _bare_shot(0)), "/gone_g.arw", "/gone_b.arw")) is None
