"""The ML AWB model's download and reads. The ONNX session is faked; nothing touches the network."""

import hashlib
import io
import os
import subprocess
import sys
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from negpy.kernel.system.paths import get_resource_path
from negpy.services.assets import white_model as wm
from negpy.services.assets.model_download import ModelDownloadError

DATA = b"weights" * 1000


@pytest.fixture(autouse=True)
def _sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(wm.APP_CONFIG, "cache_dir", str(tmp_path))
    monkeypatch.setattr(wm, "MODEL_BYTES", len(DATA))
    monkeypatch.setattr(wm, "MODEL_SHA256", hashlib.sha256(DATA).hexdigest())


class _Response(io.BytesIO):
    def __exit__(self, *a):
        return False


def _download(data, **kwargs):
    with patch.object(urllib.request, "urlopen", side_effect=lambda request, timeout=None: _Response(data)):
        wm.download_white_model(**kwargs)


class _Session:
    """Reads a fixed share of the light left in the picture, as a pass of the model does."""

    def __init__(self):
        self.runs = 0

    def run(self, _outputs, feed):
        self.runs += 1
        image = feed["image"]
        assert image.shape == (1, 3, 8, 8) and image.dtype == np.float32
        assert 0.0 <= image.min() and image.max() <= 1.0
        return [np.sqrt(image.mean(axis=(2, 3)))]


def _model(session=None):
    model = wm.WhiteModel()
    model._session = session or _Session()
    return model


def _picture(light=(1.0, 0.8, 0.5)):
    return np.broadcast_to(np.asarray(light, dtype=np.float32), (8, 8, 3)).copy()


def test_a_checked_download_makes_the_model_ready():
    assert not wm.white_model_ready() and wm.light_reader() is None
    seen = []

    _download(DATA, on_progress=lambda done, total: seen.append((done, total)))

    assert wm.white_model_ready() and wm.light_reader() is not None
    assert seen[-1] == (len(DATA), len(DATA))


@pytest.mark.parametrize("data", [DATA[:-1], b"x" * len(DATA)])
def test_a_short_or_changed_download_is_refused(data, tmp_path):
    with pytest.raises(ModelDownloadError):
        _download(data)

    assert not wm.white_model_ready()
    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_a_cancelled_download_leaves_nothing(tmp_path):
    with pytest.raises(ModelDownloadError):
        _download(DATA, is_cancelled=lambda: True)

    assert not [p for p in tmp_path.rglob("*") if p.is_file()]


def test_the_passes_multiply_into_the_light():
    model = _model()

    light = model.read_light(_picture())

    assert light.sum() == pytest.approx(1.0)
    # Each pass takes the square root of what is left, so three leave an eighth root of the cast.
    want = np.array([1.0, 0.8, 0.5]) ** (1 - 0.5**3)
    assert light == pytest.approx(want / want.sum(), abs=1e-5)


def test_the_same_picture_is_read_once():
    session = _Session()
    model = _model(session)

    first, again = model.read_light(_picture()), model.read_light(_picture())
    model.read_light(_picture((0.5, 0.8, 1.0)))

    assert np.array_equal(first, again)
    assert session.runs == 2 * wm._PASSES


def test_a_command_makes_the_model_read_the_same_picture_again(monkeypatch):
    session = _Session()
    model = _model(session)
    monkeypatch.setattr(wm, "_MODEL", model)
    first, runs, count = model.read_light(_picture()), session.runs, wm.white_model_runs()

    wm.run_white_model_again()

    assert model.read_light(_picture()) == pytest.approx(first)
    assert session.runs == 2 * runs and wm.white_model_runs() == count + 1


def test_photos_are_read_at_the_same_time_on_one_session(monkeypatch):
    """A roll's strip pictures waited for each other here, which took most of their time."""
    import onnxruntime

    both = threading.Barrier(2, timeout=10)

    class _Together(_Session):
        def run(self, *args):
            both.wait()  # breaks unless the other photo is being read too
            return super().run(*args)

    loads = []
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda path, **_: loads.append(path) or _Together())
    model = wm.WhiteModel()

    with ThreadPoolExecutor(2) as pool:
        lights = list(pool.map(model.read_light, [_picture(), _picture((0.5, 0.8, 1.0))]))
    model._idle.cancel()

    assert len(loads) == 1
    assert lights[0][0] > lights[0][2] and lights[1][0] < lights[1][2]


def test_a_light_that_settled_skips_the_last_pass():
    """Two passes leave a quarter root of a cast: under a degree here, so the third would not show."""
    session = _Session()
    cast = (1.0, 0.95, 0.92)

    light = _model(session).read_light(_picture(cast))

    assert session.runs == 2
    want = np.array(cast) ** (1 - 0.5**2)
    assert light == pytest.approx(want / want.sum(), abs=1e-5)


def test_a_warm_model_is_loaded_before_the_first_read(monkeypatch):
    import onnxruntime

    loads = []
    monkeypatch.setattr(onnxruntime, "InferenceSession", lambda path, **_: loads.append(path) or _Session())
    model = wm.WhiteModel()

    model.warm()
    for thread in [t for t in threading.enumerate() if t.name == "white-model"]:
        thread.join(10)
    assert len(loads) == 1 and model._idle is not None

    model.read_light(_picture())
    model.warm()
    assert len(loads) == 1
    model._idle.cancel()


def test_a_warm_up_that_fails_leaves_the_read_to_report_it(monkeypatch):
    import onnxruntime

    monkeypatch.setattr(onnxruntime, "InferenceSession", MagicMock(side_effect=RuntimeError("bad file")))
    model = wm.WhiteModel()

    model._warm()

    assert model._session is None and model._idle is None
    assert model.read_light(_picture()) is None


def test_onnx_runtime_usage_reports_are_off_before_it_loads():
    code = "import os, sys; from negpy.services.assets import white_model; print(os.environ.get('ORT_DISABLE_TELEMETRY'), 'onnxruntime' in sys.modules)"
    env = {name: value for name, value in os.environ.items() if name != "ORT_DISABLE_TELEMETRY"}

    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)

    assert done.stdout.split() == ["1", "False"]


def test_a_model_that_fails_gives_no_light():
    class _Broken:
        def run(self, *_):
            raise RuntimeError("bad file")

    assert _model(_Broken()).read_light(_picture()) is None


def test_an_idle_model_leaves_memory(monkeypatch):
    model = _model()
    model.read_light(_picture())
    assert model._session is not None and model._idle is not None

    model._idle.cancel()
    model._release()

    assert model._session is None


def test_the_license_ships_with_the_app():
    text = Path(get_resource_path(wm.MODEL_LICENSE)).read_text(encoding="utf-8")

    assert text.startswith("# DINOv3 License")
