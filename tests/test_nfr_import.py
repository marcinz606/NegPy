import json
import zipfile
from pathlib import Path

import pytest

from negpy.features.metadata.capture import parse_capture_date
from negpy.features.metadata.gear_models import FilmStock, GearLibrary
from negpy.features.metadata.models import MetadataConfig
from negpy.services.assets import nfr

ROLL = {
    "format": "negativicer-roll",
    "camera": {"name": "Yashica FX-3", "captureFormat": "35mm_135"},
    "lens": {"name": "Yashica ML", "focalLengthMM": 50, "minAperture": 1.7, "maxAperture": 16},
    "film": {"brand": "AgfaPhoto", "name": "APX400", "boxISO": 400, "stockType": "bw"},
    "frameImages": {"1": "frames/01.jpg"},
    "roll": {
        "exposures": [
            {
                "frameNumber": 1,
                "apertureLabel": "16",
                "shutterSeconds": 0.004,
                "iso": 400,
                "compensationEV": 0.5,
                "timestamp": "2026-11-15T12:49:32Z",
                "gpsLatitude": 51.15,
                "gpsLongitude": 14.99,
                "meteringPoints": [
                    {"evAtISO": 17.2, "x": 0.35, "y": 0.37, "zone": 3},
                    {"evAtISO": 15.5, "x": 0.67, "y": 0.61, "zone": 7},
                ],
            },
            {"frameNumber": 3, "apertureLabel": "8", "shutterSeconds": 2, "meteringPoints": [{"evAtISO": 14.7, "zone": 5}]},
        ],
        "development": {"developer": "Rodinal 1:25", "minutes": 6.5, "temperatureC": 20, "pushPull": 1},
    },
}


class _Repo:
    def __init__(self) -> None:
        self.settings: dict = {}

    def get_global_setting(self, key, default=None):
        return self.settings.get(key, default)

    def save_global_setting(self, key, value) -> None:
        self.settings[key] = value


def _archive(tmp_path, data=ROLL) -> str:
    path = tmp_path / "Rolle-2.negativicer"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("Rolle-2/roll.json", json.dumps(data))
        archive.writestr("Rolle-2/frames/01.jpg", b"")
    return str(path)


def test_the_roll_maps_onto_metadata_fields(tmp_path):
    roll = nfr.read_roll(_archive(tmp_path))
    meta = roll.frames[1].metadata
    assert roll.name == "Rolle-2"
    assert (meta["camera_make"], meta["camera_model"]) == ("Yashica", "FX-3")
    assert meta["max_aperture"] == 1.7
    assert meta["film_color_type"] == "B&W Negative"
    assert meta["format"] == "35mm"
    assert meta["exposure_override"] == "1/250s f/16 ISO 400 -0.5 EV"
    assert meta["capture_frame"] == 1
    assert parse_capture_date(meta["capture_date"]) is not None
    assert roll.frames[3].metadata["exposure_override"] == "2s f/8"


def test_only_spot_readings_become_metering_points(tmp_path):
    roll = nfr.read_roll(_archive(tmp_path))
    assert [(p.x, p.zone) for p in roll.frames[1].points] == [(0.35, 3.0), (0.67, 7.0)]
    assert roll.frames[3].points == ()


def test_a_file_that_is_no_roll_is_refused(tmp_path):
    with pytest.raises(ValueError):
        nfr.read_roll(_archive(tmp_path, {"format": "other"}))


def test_scans_match_by_the_number_their_name_ends_in(tmp_path):
    roll = nfr.read_roll(_archive(tmp_path))
    assets = [{"path": f"/r/{name}", "hash": name} for name in ("roll2_00001.ARW", "roll2_00002.ARW", "flatfile.ARW", "roll2_00003.ARW")]
    assert [(a["path"], f.number) for a, f in nfr.match_frames(roll, assets)] == [
        ("/r/roll2_00001.ARW", 1),
        ("/r/roll2_00003.ARW", 3),
    ]


def test_scans_named_by_a_camera_counter_match_in_order(tmp_path):
    roll = nfr.read_roll(_archive(tmp_path))
    assets = [{"path": f"/r/_A7_{n}.ARW", "hash": str(n)} for n in (2295, 2294)]
    assert sorted((a["path"], f.number) for a, f in nfr.match_frames(roll, assets)) == [
        ("/r/_A7_2294.ARW", 1),
        ("/r/_A7_2295.ARW", 3),
    ]
    assert nfr.match_frames(roll, assets[:1]) == []


def test_the_roll_options_choose_how_scans_pair_with_frames(tmp_path):
    roll = nfr.read_roll(_archive(tmp_path))
    assets = [{"path": f"/r/roll_{n}.ARW", "hash": f"h{n}"} for n in (1, 2)]

    def pairs(**options):
        return sorted((a["hash"], f.number) for a, f in nfr.match_frames(roll, assets, **options))

    assert pairs() == [("h1", 1)]
    assert pairs(mode=nfr.MATCH_ORDER) == [("h1", 1), ("h2", 3)]
    assert pairs(mode=nfr.MATCH_ORDER, first_frame=2) == [("h1", 3)]
    assert pairs(chosen={"h1": 0, "h2": 1}) == [("h2", 1)]


def test_a_roll_link_keeps_its_options():
    repo = _Repo()
    link = nfr.RollLink(archive="x.negativicer", match=nfr.MATCH_ORDER, first_frame=2, measured_shutter=True, frames={"h": 3})
    nfr.save_link(repo, "roll", link)
    assert nfr.roll_link(repo, "roll") == link
    nfr.save_link(repo, "roll", None)
    assert nfr.roll_link(repo, "roll") is None


def test_measured_shutter_speeds_join_the_exposure(tmp_path):
    data = {**ROLL, "camera": {**ROLL["camera"], "shutterMeasurements": [{"nominalSeconds": 0.004, "samples": [0.008, 0.008]}]}}
    roll = nfr.read_roll(_archive(tmp_path, data), measured_shutter=True)
    assert roll.has_measurements
    assert roll.frames[1].metadata["exposure_override"] == "1/250s (measured 1/125s) f/16 ISO 400 -0.5 EV"
    assert roll.frames[3].metadata["exposure_override"] == "2s f/8"


def test_removed_notes_clear_only_their_own_values():
    previous = {"metadata": {"camera_model": "FX-3", "lens_model": "Yashica ML"}}
    cleared = nfr.filled_metadata(MetadataConfig(camera_model="FX-3", lens_model="Typed"), None, previous)
    assert (cleared.camera_model, cleared.lens_model) == ("", "Typed")


def test_the_film_matches_a_catalog_stock_of_the_same_iso():
    stocks = [
        FilmStock(id="fuji400", manufacturer="Fujifilm", stock_name="400", iso=400),
        FilmStock(id="apx100", manufacturer="Agfa", stock_name="APX 100", iso=100),
        FilmStock(id="apx400", manufacturer="AgfaPhoto", stock_name="APX 400", iso=400),
    ]
    assert nfr.match_film_stock(ROLL["film"], stocks) == "apx400"
    assert nfr.match_film_stock(ROLL["film"], stocks[:2]) == ""


def test_notes_fill_only_empty_fields(tmp_path):
    roll = nfr.read_roll(_archive(tmp_path))
    repo = _Repo()
    nfr.remember(repo, "x.negativicer", [({"path": "/r/roll2_00001.ARW", "hash": "abc#roll:7"}, roll.frames[1])])
    notes = nfr.frame_notes(repo, "abc")
    filled = nfr.filled_metadata(MetadataConfig(camera_model="Typed"), notes)
    assert filled.camera_model == "Typed"
    assert filled.lens_model == "Yashica ML"
    assert filled.gps_latitude == pytest.approx(51.15)
    assert [p.zone for p in nfr.metering_points(notes)] == [3.0, 7.0]
    assert nfr.frame_notes(repo, "other") is None


def test_the_preview_reads_from_the_archive_until_it_moves(tmp_path):
    path = _archive(tmp_path)
    roll = nfr.read_roll(path)
    repo = _Repo()
    nfr.remember(repo, path, [({"path": "/r/roll2_00001.ARW", "hash": "abc"}, roll.frames[1])])
    assert nfr.preview_bytes(nfr.frame_notes(repo, "abc")) == b""
    nfr.remember(repo, str(tmp_path / "moved.negativicer"), [({"path": "/r/roll2_00001.ARW", "hash": "abc"}, roll.frames[1])])
    assert nfr.preview_bytes(nfr.frame_notes(repo, "abc")) is None


def test_missing_gear_joins_the_library_and_links_every_frame(tmp_path):
    library = GearLibrary()
    roll, added = nfr.with_gear(nfr.read_roll(_archive(tmp_path)), library)
    assert added
    assert [c.model for c in library.cameras] == ["FX-3"]
    assert [(s.manufacturer, s.stock_name, s.iso) for s in library.film_stocks] == [("AgfaPhoto", "APX400", 400)]
    assert {f.metadata["camera_id"] for f in roll.frames.values()} == {library.cameras[0].id}
    again, added = nfr.with_gear(nfr.read_roll(_archive(tmp_path)), library)
    assert not added
    assert again.frames[1].metadata["film_stock_id"] == library.film_stocks[0].id


def test_the_development_joins_the_library_as_a_process(tmp_path):
    library = GearLibrary()
    roll, _ = nfr.with_gear(nfr.read_roll(_archive(tmp_path)), library)
    (process,) = library.processes
    assert (process.developer, process.dilution, process.push_pull) == ("Rodinal", "1+25", 1)
    assert (process.time_seconds, process.temperature_c) == (390, 20.0)
    assert {f.metadata["process_id"] for f in roll.frames.values()} == {process.id}
    process.dilution = "1:25"
    again, added = nfr.with_gear(nfr.read_roll(_archive(tmp_path)), library)
    assert not added and again.frames[1].metadata["process_id"] == process.id


def test_a_roll_without_a_developer_adds_no_process(tmp_path):
    data = {**ROLL, "roll": {**ROLL["roll"], "development": {"minutes": 6.5}}}
    library = GearLibrary()
    roll, _ = nfr.with_gear(nfr.read_roll(_archive(tmp_path, data)), library)
    assert library.processes == [] and "process_id" not in roll.frames[1].metadata


def test_a_new_import_corrects_its_own_values_but_not_typed_ones():
    meta = MetadataConfig(film_stock_id="fuji400", camera_model="Typed")
    previous = {"metadata": {"film_stock_id": "fuji400", "camera_model": "FX-3"}}
    notes = {"metadata": {"film_stock_id": "apx400", "camera_model": "FX-3"}}
    filled = nfr.filled_metadata(meta, notes, previous)
    assert (filled.film_stock_id, filled.camera_model) == ("apx400", "Typed")


def test_the_development_fills_the_process_fields(tmp_path):
    meta = nfr.read_roll(_archive(tmp_path)).frames[1].metadata
    assert (meta["developer"], meta["process_dilution"]) == ("Rodinal", "1+25")
    assert (meta["process_time_seconds"], meta["process_temperature_c"], meta["push_pull"]) == (390, 20.0, 1)
    filled = nfr.filled_metadata(MetadataConfig(), {"metadata": meta})
    assert (filled.developer, filled.push_pull) == ("Rodinal", 1)


NFR_EXAMPLE = Path(__file__).parent / "fixtures" / "nfr_roll.json"


def _nfr(tmp_path, data=None, name="Roll-42.nfr") -> str:
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("roll.json", json.dumps(data or json.loads(NFR_EXAMPLE.read_text(encoding="utf-8"))))
        archive.writestr("frames/01.jpg", b"not a jpeg")
        archive.writestr("roll.pdf", b"")
    return str(path)


def test_a_plain_nfr_file_maps_onto_metadata_fields():
    roll = nfr.read_roll(str(NFR_EXAMPLE), measured_shutter=True)
    meta = roll.frames[1].metadata
    assert (meta["camera_make"], meta["camera_model"], meta["format"]) == ("Yashica", "FX-3", "35mm")
    assert (meta["lens_make"], meta["lens_model"], meta["max_aperture"]) == ("Yashica", "Yashica ML 50mm f/1.9", 1.9)
    assert (meta["film"], meta["film_iso"], meta["film_color_type"]) == ("Kodak Tri-X 400", 400, "B&W Negative")
    assert (meta["developer"], meta["process_dilution"], meta["push_pull"], meta["process_time_seconds"]) == ("Rodinal", "1+50", 1, 960)
    assert meta["exposure_override"] == "1/250s f/8 ISO 800"
    assert meta["gps_latitude"] == pytest.approx(48.1351)
    assert [p.zone for p in roll.frames[1].points] == [3.0, 7.0]
    assert roll.has_measurements and roll.name == "Roll 42"


def test_a_blank_nfr_frame_keeps_its_number_without_exposure_data():
    frame = nfr.read_roll(str(NFR_EXAMPLE)).frames[2]
    assert frame.metadata["capture_frame"] == 2
    assert "exposure_override" not in frame.metadata and frame.points == ()


def test_an_nfr_archive_imports_with_an_undecodable_preview(tmp_path):
    path = _nfr(tmp_path)
    roll = nfr.read_roll(path)
    assert roll.frames[1].preview == "frames/01.jpg"
    repo = _Repo()
    nfr.remember(repo, path, [({"path": "/r/roll_01.ARW", "hash": "abc"}, roll.frames[1])])
    assert nfr.preview_bytes(nfr.frame_notes(repo, "abc")) == b"not a jpeg"


def test_another_nfr_major_version_is_refused_by_name(tmp_path):
    data = {**json.loads(NFR_EXAMPLE.read_text(encoding="utf-8")), "specVersion": "2.0"}
    with pytest.raises(nfr.UnsupportedVersion, match="2.0"):
        nfr.read_roll(_nfr(tmp_path, data))


def test_unknown_nfr_fields_and_values_are_ignored(tmp_path):
    data = json.loads(NFR_EXAMPLE.read_text(encoding="utf-8"))
    data["specVersion"] = "1.7"
    data["newField"] = {"x": 1}
    data["film"]["type"] = "hologram"
    data["camera"]["format"] = "70mm"
    data["frames"][0]["futureField"] = [1, 2]
    meta = nfr.read_roll(_nfr(tmp_path, data)).frames[1].metadata
    assert "film_color_type" not in meta and "format" not in meta
    assert meta["capture_frame"] == 1


def test_the_nfr_compensation_reads_as_on_a_camera_dial(tmp_path):
    data = json.loads(NFR_EXAMPLE.read_text(encoding="utf-8"))
    data["specVersion"] = "1.1"
    data["frames"][0]["exposureCompensationEV"] = 1
    assert nfr.read_roll(_nfr(tmp_path, data)).frames[1].metadata["exposure_override"].endswith("+1 EV")
    # Negativicer wrote its 1.0 files with the opposite sign
    data.update(specVersion="1.0", generator={"name": "Negativicer", "version": "1.1.3"})
    assert nfr.read_roll(_nfr(tmp_path, data, "old.nfr")).frames[1].metadata["exposure_override"].endswith("-1 EV")
