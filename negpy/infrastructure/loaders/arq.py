"""Sony Pixel Shift ARQ decoding.

LibRaw identifies a Sony ARQ as four full-resolution color planes (LibRaw spells the
layout ``RGBG``) and hands them to rawpy as a four-channel Stack image. NegPy's camera
pipeline expects three camera-RGB channels, so this module averages the two green
planes while forwarding every other LibRaw decode option unchanged.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import rawpy

_ARQ_COLOR = "RGB"


def is_arq(file_path: str) -> bool:
    """Whether the file is a Sony Pixel Shift ARQ composite."""
    return os.path.splitext(file_path)[1].lower() == ".arq"


def merge_arq_colors(image: np.ndarray, color_desc: bytes) -> np.ndarray:
    """Merge an ARQ's duplicated color plane into three-channel RGB.

    A four-channel output is the merged Pixel Shift samples; the channel names are in
    LibRaw's ``color_desc`` (``RGBG`` for every ARQ body). A three-channel result, such
    as a rawpy thumbnail decoded straight to sRGB, is already RGB and passes through.
    """
    if image.ndim != 3 or image.shape[2] != 4:
        return image

    desc = color_desc.decode("ascii", errors="ignore").rstrip("\x00")
    if len(desc) != image.shape[2]:
        raise ValueError(f"ARQ color layout {desc!r} does not describe {image.shape[2]} channels")
    groups: dict[str, list[int]] = {letter: [] for letter in _ARQ_COLOR}
    for index, letter in enumerate(desc):
        if letter not in groups:
            raise ValueError(f"ARQ color layout {desc!r} is not an RGB layout")
        groups[letter].append(index)
    if any(not indices for indices in groups.values()):
        raise ValueError(f"ARQ color layout {desc!r} is missing a color plane")

    out = np.empty(image.shape[:2] + (3,), dtype=image.dtype)
    for target, letter in enumerate(_ARQ_COLOR):
        indices = groups[letter]
        if len(indices) == 1:
            out[..., target] = image[..., indices[0]]
            continue
        if len(indices) != 2:
            raise ValueError(f"ARQ color layout {desc!r} has more than two {letter} planes")
        first = image[..., indices[0]]
        second = image[..., indices[1]]
        if np.issubdtype(image.dtype, np.integer):
            # +1 before the shift rounds the average of two samples to the nearest code,
            # and uint32 avoids overflowing a 16-bit sum.
            total = first.astype(np.uint32)
            total += second
            total += 1
            total >>= 1
            out[..., target] = total.astype(image.dtype)
        else:
            out[..., target] = ((first + second) * 0.5).astype(image.dtype)
    return out


class ArqRaw:
    """rawpy-like context manager that merges an ARQ's four color planes to RGB."""

    def __init__(self, raw: rawpy.RawPy) -> None:
        self._raw = raw
        self._color_desc = bytes(raw.color_desc)

    def __enter__(self) -> "ArqRaw":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)

    def close(self) -> None:
        self._raw.close()

    def postprocess(self, **kwargs: Any) -> np.ndarray:
        rgb = self._raw.postprocess(**kwargs)
        return merge_arq_colors(rgb, self._color_desc)
