"""Downloads of the optional ONNX models: one file at a time, cancellable, checked before use."""

import hashlib
import itertools
import os
import urllib.request
from typing import Callable, Optional

from negpy.kernel.system.i18n import tr
from negpy.kernel.system.version import get_app_version

_USER_AGENT = f"NegPy/{get_app_version()} (+https://github.com/marcinz606/NegPy)"
_CHUNK = 256 * 1024
_attempts = itertools.count()


class ModelDownloadError(Exception):
    pass


def download_file(
    url: str,
    dest: str,
    on_bytes: Optional[Callable[[int], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
    sha256: Optional[str] = None,
) -> None:
    """Fetches *url* to *dest* through a `.part` file that is renamed only once complete, so a
    cancelled, broken or altered download never leaves a file that reads as ready. *on_bytes* gets
    the size of each chunk. Raises ModelDownloadError."""
    # A cancelled download can sit in a read for a while, and must not touch the file of the next one.
    tmp = f"{dest}.{next(_attempts)}.part"
    digest = hashlib.sha256()
    try:
        request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(request, timeout=30) as response, open(tmp, "wb") as out:
            while True:
                if is_cancelled is not None and is_cancelled():
                    raise ModelDownloadError(tr("Download cancelled."))
                chunk = response.read(_CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                if sha256 is not None:
                    digest.update(chunk)
                if on_bytes is not None:
                    on_bytes(len(chunk))
        if sha256 is not None and digest.hexdigest() != sha256:
            raise ModelDownloadError(tr("The download is incomplete or changed. Try again."))
        os.replace(tmp, dest)
    except ModelDownloadError:
        _discard(tmp)
        raise
    except Exception as exc:
        _discard(tmp)
        raise ModelDownloadError(tr("Download failed: {value}", value=exc)) from exc


def content_length(url: str) -> int:
    """Best-effort size for the progress bar's total; 0 (unknown) is harmless."""
    try:
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(request, timeout=10) as response:
            return int(response.headers.get("Content-Length") or 0)
    except Exception:
        return 0


def _discard(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass
