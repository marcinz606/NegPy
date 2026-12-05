import math

import numpy as np
import pytest
import rawpy
import tifffile

from negpy.infrastructure.capture.raw_demosaic import _user_sat
from negpy.infrastructure.loaders.factory import loader_factory
from negpy.infrastructure.loaders.helpers import camera_wb_multipliers, camera_xyz_matrix, is_scanned_dng
from negpy.services.capture import pixel_shift_dng
from negpy.services.capture.pixel_shift_dng import DngVerifyError, RawColor, raw_color, write_linear_dng

COLOR = RawColor(
    black=(512.0, 512.0, 512.0),
    white=16383,
    color_matrix=(0.82, -0.2976, -0.0719, -0.4296, 1.2053, 0.2532, -0.0429, 0.1282, 0.5774),
    as_shot_neutral=(0.4, 1.0, 0.6),
    make="SONY",
    model="ILCE-7RM5",
)


def _image():
    # Well under the white level: a brightest pixel at white hides a wrong white level.
    return np.random.default_rng(0).integers(600, 8000, (64, 96, 3), np.uint16)


def _decode(raw):
    return raw.postprocess(
        output_color=rawpy.ColorSpace.raw,
        gamma=(1, 1),
        no_auto_bright=True,
        output_bps=16,
        user_wb=[1, 1, 1, 1],
        adjust_maximum_thr=0.0,  # as NegPy decodes: the file's white level, never the frame's maximum
        user_sat=_user_sat(raw),
    )


def _scaled(rgb):
    black = np.array(COLOR.black)
    return (rgb - black) / (COLOR.white - black) * 65535


def test_libraw_reads_pixels_and_color(tmp_path):
    rgb, path = _image(), str(tmp_path / "merged.dng")
    write_linear_dng(rgb, COLOR, path, 4)
    with tifffile.TiffFile(path) as tif:
        assert len(tif.pages) == 1
        assert int(tif.pages[0].photometric) == 34892
        assert 338 not in tif.pages[0].tags
        assert tif.pages[0].tags[254].value == 0  # Adobe's reader takes no DNG without NewSubfileType
    np.testing.assert_array_equal(tifffile.imread(path), rgb)
    with rawpy.imread(path) as raw:
        np.testing.assert_allclose(_decode(raw), _scaled(rgb), atol=1)
        np.testing.assert_allclose(camera_xyz_matrix(raw), np.reshape(COLOR.color_matrix, (3, 3)), atol=1e-3)
        np.testing.assert_allclose(camera_wb_multipliers(raw, path), (2.5, 1.0, 1 / 0.6), rtol=1e-3)
    assert list(tmp_path.iterdir()) == [tmp_path / "merged.dng"]


def test_negpy_loader_opens_it_as_a_camera_file(tmp_path):
    rgb, path = _image(), str(tmp_path / "merged.dng")
    write_linear_dng(rgb, COLOR, path, 4)
    assert not is_scanned_dng(path)
    context, _ = loader_factory.get_loader(path)
    with context as raw:
        np.testing.assert_allclose(_decode(raw), _scaled(rgb), atol=1)


def test_failed_read_back_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(pixel_shift_dng, "_reads_back", lambda _path, _rgb: False)
    with pytest.raises(DngVerifyError):
        write_linear_dng(_image(), COLOR, str(tmp_path / "merged.dng"), 4)
    assert not list(tmp_path.iterdir())


# Sizes around one tile: LibRaw reads a tile wider than the image wrong, and an edge tile is padded.
_SIZES = [(32, 32), (64, 96), (600, 100), (100, 600), (511, 511), (512, 512), (513, 513), (530, 1100)]


@pytest.mark.parametrize("size", _SIZES)
def test_every_reader_gets_the_written_pixels_at_any_size(tmp_path, size):
    rgb = np.random.default_rng(1).integers(600, 8000, (*size, 3), np.uint16)
    path = str(tmp_path / "merged.dng")
    write_linear_dng(rgb, COLOR, path, 4)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert int(page.compression) == 7 and int(page.photometric) == 34892
        assert page.is_tiled == (size[1] >= 512)
    np.testing.assert_array_equal(tifffile.imread(path), rgb)
    with rawpy.imread(path) as raw:
        np.testing.assert_array_equal(raw.raw_image_visible[..., :3], rgb - 512)  # less the black level


@pytest.mark.parametrize("fill", [0, 65535, None])
def test_the_whole_sample_range_reads_back(tmp_path, fill):
    """Flat fields compress to almost nothing and noise does not compress: both must decode."""
    shape = (520, 700, 3)
    rgb = np.random.default_rng(2).integers(0, 65536, shape).astype(np.uint16) if fill is None else np.full(shape, fill, np.uint16)
    path = str(tmp_path / "merged.dng")
    write_linear_dng(rgb, COLOR, path, 16)
    np.testing.assert_array_equal(tifffile.imread(path), rgb)
    with rawpy.imread(path) as raw:
        np.testing.assert_array_equal(raw.raw_image_visible[..., :3], np.clip(rgb.astype(np.int32) - 512, 0, None))


def test_the_read_back_finds_a_changed_pixel_and_a_changed_size(tmp_path):
    rgb = np.random.default_rng(4).integers(600, 8000, (530, 1100, 3), np.uint16)
    path = str(tmp_path / "merged.dng")
    write_linear_dng(rgb, COLOR, path, 4)
    assert pixel_shift_dng._reads_back(path, rgb)
    other = rgb.copy()
    other[529, 1099, 2] += 1  # the last sample of the padded corner tile
    assert not pixel_shift_dng._reads_back(path, other)
    assert not pixel_shift_dng._reads_back(path, rgb[:, :1000])


def test_a_damaged_tile_fails_the_read_back(tmp_path):
    rgb = np.random.default_rng(5).integers(600, 8000, (530, 1100, 3), np.uint16)
    path = tmp_path / "merged.dng"
    write_linear_dng(rgb, COLOR, str(path), 4)
    with tifffile.TiffFile(path) as tif:
        offset, count = tif.pages[0].dataoffsets[1], tif.pages[0].databytecounts[1]
    data = bytearray(path.read_bytes())
    data[offset + count // 2] ^= 0xFF
    path.write_bytes(data)
    assert not pixel_shift_dng._reads_back(str(path), rgb)


class _FakeRaw:
    black_level_per_channel = [512, 512, 510, 513]
    white_level = 16383
    camera_white_level_per_channel = None
    camera_whitebalance = [2560.0, 1024.0, 1280.0, 1024.0]
    rgb_xyz_matrix = np.array([*np.reshape(COLOR.color_matrix, (3, 3)), [0, 0, 0]])

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


def test_raw_color_of_a_camera_file(tmp_path, monkeypatch):
    source = tmp_path / "shot.arw"
    tifffile.imwrite(source, np.zeros((8, 8), np.uint16), extratags=[(271, "s", 0, "SONY", True), (272, "s", 0, "ILCE-7RM5", True)])
    monkeypatch.setattr(pixel_shift_dng.rawpy, "imread", lambda _path: _FakeRaw())
    color = raw_color(str(source))
    assert color.black == (512.0, 512.5, 510.0)
    assert color.white == 16383
    assert color.color_matrix == pytest.approx(COLOR.color_matrix)
    assert color.as_shot_neutral == pytest.approx((0.4, 1.0, 0.8))
    assert (color.make, color.model) == ("SONY", "ILCE-7RM5")


def test_the_rgb_frame_probe_reads_a_merged_file(tmp_path):
    """A merged set has no mosaic; the probe that groups R, G and B exposures must still name its color."""
    from negpy.features.rgbscan.logic import classify_channel, probe_frame

    rgb = np.random.default_rng(3).integers(600, 900, (64, 96, 3)).astype(np.uint16)
    rgb[..., 2] += 4000  # a frame lit blue
    path = str(tmp_path / "blue.dng")
    write_linear_dng(rgb, COLOR, path, 4)
    probe = probe_frame(path)
    assert classify_channel(probe.means) == 2
    assert probe.signature.ndim == 2


def test_the_info_panel_reads_what_the_frame_was_shot_with(tmp_path):
    from dataclasses import replace

    from negpy.features.metadata.exif_read import extract_scan_from_exif
    from negpy.infrastructure.loaders.helpers import read_exif_from_file

    shot = replace(
        COLOR,
        exposure_time=(1, 30),
        f_number=(56, 10),
        iso=100,
        focal_length=(90, 1),
        lens_model="FE 90mm F2.8 Macro G OSS",
        datetime="2026:11:27 10:00:00",
    )
    path = str(tmp_path / "frame.dng")
    write_linear_dng(_image(), shot, path, 4)
    scan = extract_scan_from_exif(read_exif_from_file(path))
    assert (scan.exposure, scan.iso, scan.aperture, scan.focal_length_mm) == ("1/30s  f/5.6  ISO 100", 100, 5.6, 90.0)
    assert scan.lens_model == "FE 90mm F2.8 Macro G OSS" and scan.camera_model == "ILCE-7RM5"
    assert scan.datetime_original
    with rawpy.imread(path) as raw:  # the appended block leaves the pixels readable
        np.testing.assert_array_equal(raw.raw_image_visible[..., :3], _image() - 512)  # less the black level


def test_a_manual_lens_leaves_no_aperture_entry(tmp_path):
    from negpy.features.metadata.exif_read import extract_scan_from_exif
    from negpy.infrastructure.loaders.helpers import read_exif_from_file

    path = str(tmp_path / "frame.dng")
    write_linear_dng(_image(), COLOR, path, 4)
    scan = extract_scan_from_exif(read_exif_from_file(path))
    assert scan.aperture is None and scan.exposure == ""


def test_a_merged_file_names_its_shot_count(tmp_path):
    from negpy.services.capture.pixel_shift_dng import merged_shots

    merged, other, plain = str(tmp_path / "m.dng"), str(tmp_path / "o.dng"), str(tmp_path / "p.ARW")
    write_linear_dng(_image(), COLOR, merged, 16)
    tifffile.imwrite(other, _image(), software="a camera")
    open(plain, "w").close()
    assert [merged_shots(p) for p in (merged, other, plain, str(tmp_path / "missing.dng"))] == [16, 0, 0, 0]


def _large():
    """A ramp across tiles with noise on it, so a tile in the wrong place or a wrong edge crop shows."""
    y, x = np.mgrid[0:1101, 0:1603]
    noise = np.random.default_rng(6).integers(0, 200, (1101, 1603, 3))
    return (np.stack([600 + 4 * x, 600 + 6 * y, 600 + 2 * x + 3 * y], axis=2) + noise).astype(np.uint16)


def _libraw_samples(path):
    with rawpy.imread(path) as raw:
        return raw.raw_image_visible[..., :3].copy()


def test_the_tiles_decode_a_few_at_once_in_file_order(tmp_path):
    from negpy.infrastructure.loaders.helpers import decoded_segments, segment_decode_batch

    path = str(tmp_path / "merged.dng")
    write_linear_dng(_large(), COLOR, path, 4)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        assert segment_decode_batch(page) > 1
        batched, serial = list(decoded_segments(page)), list(page.segments(maxworkers=1))
    assert len(batched) == len(serial) == 12
    for (tile, position, shape), (expected, expected_position, expected_shape) in zip(batched, serial):
        assert position == expected_position and shape == expected_shape
        np.testing.assert_array_equal(tile, expected)


@pytest.mark.parametrize("step", [1, 2, 3, 4, 7])
def test_the_tile_reader_gives_what_libraw_gives(tmp_path, step):
    from negpy.infrastructure.loaders.helpers import pixel_shift_raw

    path = str(tmp_path / "merged.dng")
    write_linear_dng(_large(), COLOR, path, 4)
    samples, white = pixel_shift_raw(path, step)
    np.testing.assert_array_equal(samples, _libraw_samples(path)[::step, ::step])
    assert white == COLOR.white - 512


def test_the_tile_reader_reads_a_one_strip_file(tmp_path):
    from negpy.infrastructure.loaders.helpers import pixel_shift_raw

    path = str(tmp_path / "merged.dng")
    write_linear_dng(_large()[:700, :300], COLOR, path, 4)
    np.testing.assert_array_equal(pixel_shift_raw(path, 3)[0], _libraw_samples(path)[::3, ::3])


def test_unequal_channel_blacks_stay_with_libraw(tmp_path):
    from dataclasses import replace

    from negpy.features.rgbscan.logic import probe_frame
    from negpy.infrastructure.capture.raw_demosaic import linear_demosaic
    from negpy.infrastructure.loaders.helpers import pixel_shift_raw

    path = str(tmp_path / "merged.dng")
    write_linear_dng(_large(), replace(COLOR, black=(512.0, 510.0, 515.0)), path, 4)
    assert pixel_shift_raw(path) is None
    with rawpy.imread(path) as raw:
        np.testing.assert_array_equal(linear_demosaic(path), _decode(raw))
        black = float(np.mean(raw.black_level_per_channel))
        assert probe_frame(path).means == pytest.approx(
            tuple(raw.raw_image_visible[::4, ::4, :3].reshape(-1, 3).mean(axis=0) - black), rel=1e-4
        )


def test_an_uncompressed_merged_file_stays_with_libraw(tmp_path):
    from negpy.infrastructure.loaders.helpers import pixel_shift_raw

    rgb, path = _image(), str(tmp_path / "old.dng")
    write_linear_dng(rgb, COLOR, path, 4)
    with tifffile.TiffFile(path) as tif:
        tags = [(t.code, t.dtype, t.count, t.value, True) for t in tif.pages[0].tags if t.code in (254, 50706, 50712, 50714, 50717)]
    tifffile.imwrite(path, rgb, photometric="rgb", metadata=None, extratags=tags, rowsperstrip=16, software="NegPy Pixel Shift 4")
    with tifffile.TiffFile(path, mode="r+") as tif:
        tif.pages[0].tags["PhotometricInterpretation"].overwrite(34892)
    assert pixel_shift_dng.merged_shots(path) == 4 and pixel_shift_raw(path) is None


def test_the_tile_reader_takes_no_other_file(tmp_path):
    from negpy.infrastructure.loaders.helpers import pixel_shift_raw

    path = str(tmp_path / "other.dng")
    tifffile.imwrite(path, _image(), photometric="rgb", tile=(64, 64), compression="jpeg", compressionargs={"lossless": True})
    assert pixel_shift_raw(path) is None
    assert pixel_shift_raw(str(tmp_path / "missing.dng")) is None


def _no_libraw_decode():
    from unittest.mock import patch

    return patch("rawpy.imread", side_effect=AssertionError("libraw decode"))


_PLENTY = lambda: 1 << 40  # noqa: E731
_APP_DECODE = dict(gamma=(1, 1), no_auto_bright=True, use_camera_wb=True, output_bps=16, output_color=rawpy.ColorSpace.raw)


@pytest.mark.parametrize("highlight_mode", [0, 2])
def test_libraw_develops_the_copy_as_it_develops_the_file(tmp_path, highlight_mode):
    """The canvas and the export take libraw's develop, Highlight Reconstruction included, from tifffile's decode."""
    from unittest.mock import patch

    from negpy.infrastructure.loaders.helpers import uncompressed_pixel_shift
    from negpy.infrastructure.loaders.rawpy_loader import RawpyLoader

    rgb, path = _large(), str(tmp_path / "merged.dng")
    rgb[300:700, 500:900, 0] = 65535  # red past the white level, across tile edges
    write_linear_dng(rgb, replace_orientation(COLOR, 6), path, 4)
    with rawpy.imread(path) as raw:
        expected = raw.postprocess(highlight_mode=highlight_mode, **_APP_DECODE)
        flip, wb = raw.sizes.flip, list(raw.camera_whitebalance)
    assert uncompressed_pixel_shift(path, _PLENTY) is not None
    for edge in (None, 400):
        free = patch("negpy.infrastructure.loaders.rawpy_loader.available_system_memory_bytes", return_value=1 << 40)
        with patch("rawpy.imread", wraps=rawpy.imread) as imread, free:
            context, metadata = RawpyLoader().load(path, preview_max_edge=edge)
        assert not isinstance(imread.call_args.args[0], str)  # the copy, never the file
        with context as raw:
            assert isinstance(raw, rawpy.RawPy) and raw.sizes.flip == flip and list(raw.camera_whitebalance) == wb
            np.testing.assert_array_equal(raw.postprocess(highlight_mode=highlight_mode, **_APP_DECODE), expected)
            np.testing.assert_allclose(camera_xyz_matrix(raw), np.reshape(COLOR.color_matrix, (3, 3)), atol=1e-3)
        assert metadata["orientation"] == 6


def replace_orientation(color, orientation):
    from dataclasses import replace

    return replace(color, orientation=orientation)


def test_the_copy_is_skipped_when_memory_is_short_or_the_file_is_another(tmp_path):
    from negpy.infrastructure.loaders.helpers import uncompressed_pixel_shift

    rgb, path = _large(), str(tmp_path / "merged.dng")
    write_linear_dng(rgb, COLOR, path, 4)
    assert uncompressed_pixel_shift(path, lambda: 6 * rgb.nbytes) is not None
    assert uncompressed_pixel_shift(path, lambda: 6 * rgb.nbytes - 1) is None
    assert uncompressed_pixel_shift(path, lambda: None) is None  # unknown memory does not fit
    other = str(tmp_path / "other.dng")
    tifffile.imwrite(other, rgb, photometric="rgb", tile=(512, 512), compression="jpeg", compressionargs={"lossless": True})
    assert uncompressed_pixel_shift(other, _PLENTY) is None
    small = str(tmp_path / "strip.dng")
    write_linear_dng(rgb[:, :300], COLOR, small, 4)
    assert uncompressed_pixel_shift(small, _PLENTY) is None


def test_a_cancelled_load_stops_between_tiles(tmp_path):
    from negpy.infrastructure.loaders.helpers import uncompressed_pixel_shift

    path = str(tmp_path / "merged.dng")
    write_linear_dng(_large(), COLOR, path, 4)
    with pytest.raises(InterruptedError):
        uncompressed_pixel_shift(path, _PLENTY, lambda: True)


def test_the_capture_decode_and_the_probe_match_libraw(tmp_path):
    from negpy.features.rgbscan.logic import _full_color_probe, probe_frame
    from negpy.infrastructure.capture.raw_demosaic import linear_demosaic

    rgb, path = _large(), str(tmp_path / "merged.dng")
    rgb[:40, :40] = 65535  # past the white level: the decode clips it
    write_linear_dng(rgb, COLOR, path, 4)
    with rawpy.imread(path) as raw:
        expected = _decode(raw)
    samples = _libraw_samples(path)
    with _no_libraw_decode():
        np.testing.assert_array_equal(linear_demosaic(path, half_size=True), expected)
        probe = probe_frame(path)
    reference = _full_color_probe(samples[::4, ::4].astype(np.float32), 0.0)
    assert probe.means == reference.means
    np.testing.assert_array_equal(probe.signature, reference.signature)


def test_the_thumbnail_reads_the_tiles(tmp_path):
    from negpy.infrastructure.loaders.helpers import dng_bounded_preview

    rgb, path = _large(), str(tmp_path / "merged.dng")
    write_linear_dng(rgb, COLOR, path, 4)
    handled, image = dng_bounded_preview(path, 256)
    assert handled and image.size == (256, 176)
    thumb = np.asarray(image).astype(np.int32)
    assert (np.diff(thumb[88, :, 0][::16]) > 0).all() and (np.diff(thumb[:, 128, 1][::16]) > 0).all()  # the ramps, tile to tile


def test_a_cut_off_file_fails_the_read_back(tmp_path):
    rgb, path = _large(), tmp_path / "merged.dng"
    write_linear_dng(rgb, COLOR, str(path), 4)
    whole = path.read_bytes()
    for keep in (0, 100, len(whole) // 2):
        path.write_bytes(whole[:keep])
        assert not pixel_shift_dng._reads_back(str(path), rgb)


def test_a_disk_backed_merge_writes_the_same_file(tmp_path):
    rgb = _large()
    mapped = np.memmap(tmp_path / "merge.bin", dtype=np.uint16, mode="w+", shape=rgb.shape)
    mapped[:] = rgb
    write_linear_dng(mapped, COLOR, str(tmp_path / "mapped.dng"), 4)
    np.testing.assert_array_equal(tifffile.imread(tmp_path / "mapped.dng"), rgb)


def test_libraw_reads_the_file_when_it_refuses_the_copy(tmp_path):
    from unittest.mock import patch

    from negpy.infrastructure.loaders.rawpy_loader import RawpyLoader

    path, real = str(tmp_path / "merged.dng"), rawpy.imread
    write_linear_dng(_large(), COLOR, path, 4)

    def imread(source):
        if not isinstance(source, str):
            raise rawpy.LibRawIOError("copy refused")
        return real(source)

    with (
        patch("rawpy.imread", side_effect=imread) as opened,
        patch("negpy.infrastructure.loaders.rawpy_loader.available_system_memory_bytes", return_value=1 << 40),
    ):
        context, _ = RawpyLoader().load(path)
    with context as raw:
        assert isinstance(raw, rawpy.RawPy) and opened.call_count == 2


def test_the_decoded_size_and_the_scan_exposure_come_without_a_pixel_decode(tmp_path):
    from unittest.mock import patch

    from negpy.infrastructure.loaders.helpers import pixel_shift_image_bytes
    from negpy.services.export.contact_sheet_roll import read_scan_ev

    from dataclasses import replace

    rgb, path = _large(), str(tmp_path / "merged.dng")
    write_linear_dng(rgb, replace(COLOR, exposure_time=(1, 30), f_number=(56, 10), iso=100), path, 4)
    assert pixel_shift_image_bytes(path) == rgb.nbytes
    with rawpy.imread(path) as raw:
        other = raw.other
        expected = math.log2(other.shutter_speed * other.iso_speed / other.aperture**2)
    with patch("rawpy.imread", side_effect=AssertionError("libraw decodes the tiles")):
        assert read_scan_ev(path) == pytest.approx(expected, abs=1e-6)
