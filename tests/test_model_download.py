"""A model download: only a complete file takes the model's name."""

import hashlib
import io
import os
import threading

import pytest

from negpy.services.assets import model_download
from negpy.services.assets.model_download import ModelDownloadError, download_file

BODY = b"model" * 100_000


@pytest.fixture
def served(monkeypatch):
    monkeypatch.setattr(model_download.urllib.request, "urlopen", lambda *_a, **_k: io.BytesIO(BODY))


def test_a_cancelled_download_leaves_the_next_one_alone(served, tmp_path) -> None:
    """The cancelled one can hang in a read, and end while the next one runs."""
    dest = str(tmp_path / "m.onnx")
    hangs, may_end = threading.Event(), threading.Event()

    def cancelled() -> bool:
        hangs.set()
        may_end.wait(10)
        return True

    def first() -> None:
        with pytest.raises(ModelDownloadError):
            download_file("https://x/m", dest, is_cancelled=cancelled)

    def first_ends(_size: int) -> None:
        may_end.set()
        thread.join(10)

    thread = threading.Thread(target=first)
    thread.start()
    assert hangs.wait(10)
    download_file("https://x/m", dest, on_bytes=first_ends, sha256=hashlib.sha256(BODY).hexdigest())

    assert not thread.is_alive() and os.listdir(tmp_path) == ["m.onnx"]
    with open(dest, "rb") as f:
        assert f.read() == BODY


def test_an_altered_download_leaves_no_file(served, tmp_path) -> None:
    with pytest.raises(ModelDownloadError):
        download_file("https://x/m", str(tmp_path / "m.onnx"), sha256="0" * 64)
    assert os.listdir(tmp_path) == []


def test_a_download_that_cannot_take_its_name_says_so(served, tmp_path, monkeypatch) -> None:
    def refuse(*_a) -> None:
        raise PermissionError("in use")

    monkeypatch.setattr(model_download.os, "replace", refuse)
    with pytest.raises(ModelDownloadError, match="in use"):
        download_file("https://x/m", str(tmp_path / "m.onnx"))
    assert os.listdir(tmp_path) == []
