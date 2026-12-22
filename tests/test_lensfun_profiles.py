"""Lensfun is the fallback for camera RAW files with no embedded lens correction."""

import shutil

import numpy as np
import piexif
from PIL import Image

from negpy.features.lens.logic import apply_lens
from negpy.features.lens.models import LensCorrections, LensMetadata
from negpy.features.lens.warps import LensfunWarp, SonyWarp
from negpy.infrastructure.loaders import lens_metadata
from negpy.infrastructure.loaders.lens_metadata import read_lens_metadata


def _camera_dng(path, *, make, model, lens_model, focal):
    # A camera-raw extension with enough EXIF for Lensfun to match. The lens data is
    # deliberately absent, so the fallback is what supplies it.
    exif = {
        "0th": {piexif.ImageIFD.Make: make.encode(), piexif.ImageIFD.Model: model.encode()},
        "Exif": {piexif.ExifIFD.LensModel: lens_model.encode(), piexif.ExifIFD.FocalLength: (focal, 1)},
        "GPS": {},
        "1st": {},
        "Interop": {},
    }
    Image.fromarray(np.zeros((64, 96, 3), dtype=np.uint8)).save(path, format="TIFF", exif=piexif.dump(exif))
    return str(path)


def test_a_sony_camera_raw_gets_the_lensfun_profile(tmp_path):
    path = _camera_dng(tmp_path / "sony.dng", make="SONY", model="ILCE-1", lens_model="FE 90mm F2.8 Macro G OSS", focal=90)
    lens = read_lens_metadata(path)
    assert lens.available
    assert lens.source == "Lensfun (Sony FE 90mm f/2.8 Macro G OSS)"
    assert lens.distortion and lens.ca
    assert isinstance(lens.warps[0], LensfunWarp)
    assert lens.warps[0].focal_length == 90.0


def test_camera_and_fuzzy_lens_names_still_match(tmp_path):
    path = _camera_dng(
        tmp_path / "nikon.dng",
        make="NIKON CORPORATION",
        model="NIKON D850",
        lens_model="AF-S VR Micro-Nikkor 105mm f/2.8G IF-ED",
        focal=105,
    )
    lens = read_lens_metadata(path)
    assert lens.available
    assert lens.source.startswith("Lensfun (Nikon AF-S VR Micro-Nikkor 105mm")
    assert lens.warps[0].focal_length == 105.0


def test_embedded_correction_is_preferred_over_lensfun(tmp_path, monkeypatch):
    embedded = LensMetadata(
        "DNG WarpRectilinear",
        (SonyWarp(distortion=(0.0, 0.0, 3.0, 6.0, 12.0, 19.0, 27.0, 36.0, 47.0, 58.0, 70.0, 84.0, 98.0, 112.0, 128.0, 144.0)),),
    )
    path = _camera_dng(
        tmp_path / "embedded.dng",
        make="SONY",
        model="ILCE-1",
        lens_model="FE 90mm F2.8 Macro G OSS",
        focal=90,
    )
    monkeypatch.setattr(lens_metadata, "_read_cached", lambda *_args, **_kwargs: embedded)
    lens = read_lens_metadata(path)
    assert lens.source == "DNG WarpRectilinear"


def test_rendered_images_do_not_get_the_lensfun_fallback(tmp_path):
    raw = _camera_dng(tmp_path / "camera.dng", make="SONY", model="ILCE-1", lens_model="FE 90mm F2.8 Macro G OSS", focal=90)
    rendered = tmp_path / "rendered.tif"
    shutil.copy(raw, rendered)
    lens = read_lens_metadata(str(rendered))
    assert not lens.available
    assert "not supported" in lens.reason


def test_lensfun_profile_runs_through_the_lens_stage(tmp_path):
    path = _camera_dng(tmp_path / "sony.dng", make="SONY", model="ILCE-1", lens_model="FE 90mm F2.8 Macro G OSS", focal=90)
    lens = read_lens_metadata(path)
    ramp = np.tile(np.linspace(0.05, 0.95, 96, dtype=np.float32), (64, 1))
    image = np.stack([ramp, ramp * 0.8, ramp * 0.6], axis=-1)
    corrected = apply_lens(image, lens, corrections=LensCorrections(True, True))
    assert corrected.shape == image.shape
    assert corrected.dtype == np.float32
    assert not np.array_equal(corrected, image)
