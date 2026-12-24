"""On-demand download of model files, shared by every feature whose weights do not ship with the app."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from negpy.kernel.system.i18n import tr
from negpy.kernel.system.version import get_app_version

_USER_AGENT = f"NegPy/{get_app_version()} (+https://github.com/marcinz606/NegPy)"
_CHUNK = 256 * 1024


class ModelDownloadError(Exception):
    pass


@dataclass(frozen=True)
class ModelFile:
    url: str
    dest: str
    sha256: str = ""


def download_files(
    files: Sequence[ModelFile],
    on_progress: Optional[Callable[[int, int], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
) -> None:
    """Fetches every file not yet on disk, atomically per file (a `.part` temp name, renamed only
    once complete and checked) so a cancelled, interrupted or altered download never leaves a file
    that reads as ready. Raises ModelDownloadError.

    `on_progress(done, total)` reports bytes across the whole set, for a single progress bar.
    """
    sizes = [os.path.getsize(f.dest) if os.path.isfile(f.dest) else _content_length(f.url) for f in files]
    total = sum(sizes)
    done = 0
    for file, size in zip(files, sizes):
        if os.path.isfile(file.dest):
            done += size
            if on_progress is not None:
                on_progress(done, total)
            continue
        tmp = f"{file.dest}.part"
        try:
            os.makedirs(os.path.dirname(file.dest), exist_ok=True)
            digest = hashlib.sha256()
            request = urllib.request.Request(file.url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(request, timeout=30) as response, open(tmp, "wb") as out:
                while True:
                    if is_cancelled is not None and is_cancelled():
                        raise ModelDownloadError(tr("Download cancelled."))
                    chunk = response.read(_CHUNK)
                    if not chunk:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    if on_progress is not None:
                        on_progress(done, total)
            if file.sha256 and digest.hexdigest() != file.sha256:
                raise ModelDownloadError(tr("The downloaded file is damaged or incomplete. Try again."))
            os.replace(tmp, file.dest)
        except ModelDownloadError:
            _discard(tmp)
            raise
        except Exception as exc:
            _discard(tmp)
            raise ModelDownloadError(tr("Download failed: {value}", value=exc)) from exc


def _discard(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _content_length(url: str) -> int:
    """Best-effort size for the progress bar's total; 0 (unknown) is harmless."""
    try:
        request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(request, timeout=10) as response:
            return int(response.headers.get("Content-Length") or 0)
    except Exception:
        return 0
