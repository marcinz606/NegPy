import hashlib
import io
import os
import urllib.request

import pytest

from negpy.services.assets.model_download import ModelDownloadError, ModelFile, download_files


class _Response(io.BytesIO):
    headers = {"Content-Length": "4"}


@pytest.fixture
def served(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout=None: _Response(b"data"))


def test_a_file_with_the_right_checksum_is_kept(served, tmp_path):
    dest = str(tmp_path / "new" / "model.onnx")

    download_files([ModelFile("https://host/model.onnx", dest, hashlib.sha256(b"data").hexdigest())])

    with open(dest, "rb") as fh:
        assert fh.read() == b"data"


def test_a_file_with_the_wrong_checksum_is_dropped(served, tmp_path):
    dest = str(tmp_path / "model.onnx")

    with pytest.raises(ModelDownloadError, match="damaged"):
        download_files([ModelFile("https://host/model.onnx", dest, "0" * 64)])

    assert os.listdir(tmp_path) == []
