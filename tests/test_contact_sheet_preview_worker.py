from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from negpy.desktop.workers.contact_sheet import ContactSheetPrepTask, ContactSheetPreviewTask, ContactSheetPreviewWorker
from negpy.domain.models import WorkspaceConfig
from negpy.services.export.contact_sheet_roll import FrameFacts, SheetFrame


def test_prepare_reads_every_frame_and_keeps_asset_order(tmp_path):
    paths = []
    for i, size in enumerate(((300, 200), (200, 300))):
        path = str(tmp_path / f"{i}.jpg")
        Image.new("RGB", size).save(path)
        paths.append(path)
    worker = ContactSheetPreviewWorker()
    results = []
    worker.prepared.connect(lambda generation, facts: results.append((generation, facts)))
    worker.prepare(ContactSheetPrepTask(4, ({"path": paths[0]}, {"path": paths[1]}, {"path": str(tmp_path / "missing.jpg")})))
    generation, facts = results[0]
    assert generation == 4
    assert [f.scan_size for f in facts] == [(300, 200), (200, 300), None]
    assert facts[2] == FrameFacts(birth_time=0.0)


def test_a_cancelled_prepare_stays_silent():
    worker = ContactSheetPreviewWorker()
    results = []
    worker.prepared.connect(lambda *args: results.append(args))
    worker.cancel(5)
    worker.prepare(ContactSheetPrepTask(5, ({"path": "/nowhere.jpg"},)))
    assert results == []


def test_render_emits_one_tile_per_frame_and_stops_when_cancelled():
    worker = ContactSheetPreviewWorker()
    worker._processor = MagicMock()
    tile = np.zeros((20, 30, 3), np.uint8)
    frames = tuple(SheetFrame({"path": "/s/a.tif", "name": f"a{i}", "hash": f"a{i}", "half": i + 1}, WorkspaceConfig()) for i in range(2))
    drawn_with = iter((1, 3))

    def render(*_args, on_rotation, **_kwargs):
        on_rotation(next(drawn_with))
        return tile

    worker._processor.render_display_array.side_effect = render
    tiles = []
    worker.tile_ready.connect(lambda generation, index, t, rotation: tiles.append((generation, index, rotation)))
    worker.render(ContactSheetPreviewTask(8, frames))
    assert tiles == [(8, 0, 1), (8, 1, 3)]
    assert [c.kwargs["keep_source"] for c in worker._processor.render_display_array.call_args_list] == [True, False]
    assert all(c.kwargs["prefer_gpu"] is False for c in worker._processor.render_display_array.call_args_list)

    tiles.clear()
    worker._processor.render_display_array.reset_mock()
    worker.cancel(9)
    worker.render(ContactSheetPreviewTask(9, frames))
    assert tiles == []


def test_a_frame_opened_large_goes_ahead_of_the_rest_of_the_roll():
    worker = ContactSheetPreviewWorker()
    worker._processor = MagicMock()
    frames = tuple(SheetFrame({"path": f"/s/{i}.tif", "name": str(i), "hash": str(i)}, WorkspaceConfig()) for i in range(3))
    worker._processor.render_display_array.return_value = np.zeros((20, 30, 3), np.uint8)
    tiles = []

    def ready(generation, index, _tile):
        if not tiles:
            worker.add_urgent(ContactSheetPreviewTask(9, (frames[2],), long_px=1600))
        tiles.append((generation, index))

    worker.tile_ready.connect(ready)
    worker.render(ContactSheetPreviewTask(8, frames))
    assert tiles == [(8, 0), (9, 0), (8, 1), (8, 2)]
    assert [c.kwargs["target_long_px"] for c in worker._processor.render_display_array.call_args_list] == [320, 1600, 320, 320]

    worker.add_urgent(ContactSheetPreviewTask(10, (frames[0],)))
    worker.cancel(10)
    worker.drain_urgent()
    assert len(tiles) == 4


def test_a_half_frame_split_top_and_bottom_renders_its_own_half():
    worker = ContactSheetPreviewWorker()
    worker._processor = MagicMock()
    asset = {"path": "/s/a.tif", "name": "a", "hash": "a#1", "half": 1, "split_axis": "y"}
    worker.render(ContactSheetPreviewTask(8, (SheetFrame(asset, WorkspaceConfig()),)))
    assert worker._processor.render_display_array.call_args.kwargs["split_axis"] == "y"
