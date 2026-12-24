"""Frames scanned more than once: rescans of one negative, and copies of one scan.

Byte-identical files never reach the Film Strip (`session.add_files` skips a repeated
content hash). This finds the rest by picture: a coarse fingerprint pairs candidates, a
registered correlation and a correlation of the fine detail confirm them. The fingerprint is
normalized, so the frames' level is compared before it: that keeps a bracket's exposures apart.
"""

import itertools
from dataclasses import dataclass
from typing import Dict, List, Tuple

import negpy_core
import numpy as np

#: Long edge of the image a fingerprint is measured on.
FINGERPRINT_EDGE = 256
#: Coarse similarity a pair needs before it is registered. Loose, because a rescan's offset alone
#: lowers it.
PREFILTER = 0.7
#: Registered correlation that makes a pair one frame. Rescans measure above it and
#: neighbouring frames of one scene below it.
MATCH = 0.95
#: Correlation of the fine detail a pair also needs. The holder's edge and the lamp's falloff are
#: the same in every scan, and on a thin negative they carry the whole-frame correlation alone.
DETAIL_MATCH = 0.8
#: Border left out of the detail, as a fraction of the short side: the holder and the rebate.
_DETAIL_MARGIN = 0.15
#: Blur (fingerprint pixels) whose residue is the detail.
_DETAIL_SIGMA = 10.0
#: Above this the two files hold the same scan (an export, a resized copy), so stacking
#: them averages nothing.
SAME_SCAN = 0.995
#: Aspect ratios further apart than this are different crops of different things.
_MAX_ASPECT_DIFF = 0.08
#: Level difference (log2 of the encoded value) that makes a pair two exposures of one frame.
BRACKET_STEP = 0.3
#: Percentiles of the level a fingerprint keeps. Low, so a bracket's longer exposure has not
#: clipped them.
_LEVEL_PERCENTILES = (10, 30)
#: Spread (log2) between those percentiles below which their slope is not measured.
_MIN_SPREAD = 0.15
#: log2 of the slope between two frames' tones beyond which they are differently encoded (a
#: gamma-encoded copy of a linear scan), not differently exposed.
_MAX_SLOPE_LOG2 = 0.6


@dataclass(frozen=True)
class Fingerprint:
    image: np.ndarray  # log-density, zero mean, unit variance, FINGERPRINT_EDGE long
    detail: np.ndarray  # log2 inside the margin, less its blur, at even local contrast
    coarse: np.ndarray  # 16x16 of the same, unit length
    levels: Tuple[float, float]  # log2 of _LEVEL_PERCENTILES, of full scale


@dataclass(frozen=True)
class DuplicateGroup:
    paths: Tuple[str, ...]
    #: Weakest confirmed link in the group.
    score: float

    @property
    def same_scan(self) -> bool:
        return self.score >= SAME_SCAN


def _detail(plane: np.ndarray) -> np.ndarray:
    log = np.log2(plane + 1.0 / 1024.0)
    h, w = log.shape
    m = int(_DETAIL_MARGIN * min(h, w))
    log = np.ascontiguousarray(log[m : h - m, m : w - m], dtype=np.float32)

    def blur(a: np.ndarray, sigma: float) -> np.ndarray:
        return negpy_core.gaussian_blur(a, (0, 0), sigma, sigma, negpy_core.BORDER_REPLICATE)

    d = log - blur(log, _DETAIL_SIGMA)
    power = blur(d * d, 2.0 * _DETAIL_SIGMA)
    return (d / np.sqrt(power + 0.25 * float(power.mean()) + 1e-9)).astype(np.float32)


def fingerprint(pixels: np.ndarray) -> Fingerprint:
    """Fingerprint of an image (any size, gray or RGB, any bit depth)."""
    src = np.asarray(pixels)
    full = float(np.iinfo(src.dtype).max) if np.issubdtype(src.dtype, np.integer) else 1.0
    a = src.astype(np.float32)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    s = FINGERPRINT_EDGE / max(a.shape[:2])
    if s < 1.0:
        a = negpy_core.resize_area(np.ascontiguousarray(a), (max(1, round(a.shape[1] * s)), max(1, round(a.shape[0] * s))))
    detail = _detail(a / full)
    lo, mid = np.log2(np.percentile(a / full, _LEVEL_PERCENTILES) + 1.0 / 1024.0)
    # Log of the level, so a scan and its gamma-encoded copy compare on the same footing.
    a = np.log1p(a / max(float(a.max()), 1e-6) * 1000.0)
    a = (a - a.mean()) / (a.std() + 1e-6)
    c = negpy_core.resize_area(np.ascontiguousarray(a, dtype=np.float32), (16, 16)).ravel()
    c = c - c.mean()
    return Fingerprint(
        image=np.ascontiguousarray(a, dtype=np.float32),
        detail=detail,
        coarse=(c / (np.linalg.norm(c) + 1e-9)).astype(np.float32),
        levels=(float(lo), float(mid)),
    )


def exposure_step(a: Fingerprint, b: Fingerprint) -> float:
    """How far ``b``'s level sits above ``a``'s, in log2 of the encoded value, when every tone
    moves together as a change of exposure does. 0 when the tones move apart, as they do
    between a linear scan and its gamma-encoded copy."""
    (a_lo, a_mid), (b_lo, b_mid) = a.levels, b.levels
    spread_a, spread_b = a_mid - a_lo, b_mid - b_lo
    if max(spread_a, spread_b) >= _MIN_SPREAD:
        slope = max(spread_b, 1e-3) / max(spread_a, 1e-3)
        if abs(np.log2(slope)) > _MAX_SLOPE_LOG2:
            return 0.0
    return float((b_lo - a_lo + b_mid - a_mid) / 2.0)


def _registered_correlation(ia: np.ndarray, ib: np.ndarray) -> float:
    """Correlation of two planes once ``ib`` is shifted onto ``ia``. -1 when they cannot be the
    same frame (different aspect, or no overlap)."""
    ha, wa = ia.shape
    hb, wb = ib.shape
    if abs(ha / wa - hb / wb) > _MAX_ASPECT_DIFF or min(ha, wa) < 16:
        return -1.0
    if ib.shape != ia.shape:
        resize = negpy_core.resize_area if wb > wa else negpy_core.resize_linear
        ib = resize(ib, (wa, ha))
    (dx, dy), _resp = negpy_core.phase_correlate(ia, ib)
    m = int(max(abs(dx), abs(dy))) + 4
    if 2 * m >= min(ha, wa):
        return -1.0
    shifted = negpy_core.warp_affine(ib, np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]]), (wa, ha))
    x, y = ia[m:-m, m:-m].ravel(), shifted[m:-m, m:-m].ravel()
    if x.std() < 1e-6 or y.std() < 1e-6:
        return -1.0
    return float(np.corrcoef(x, y)[0, 1])


def match_score(a: Fingerprint, b: Fingerprint) -> float:
    """The registered correlation of two frames that hold one picture, else -1."""
    if float(a.coarse @ b.coarse) < PREFILTER or abs(exposure_step(a, b)) >= BRACKET_STEP:
        return -1.0
    score = _registered_correlation(a.image, b.image)
    if score < MATCH or _registered_correlation(a.detail, b.detail) < DETAIL_MATCH:
        return -1.0
    return score


def find_groups(prints: Dict[str, Fingerprint]) -> List[DuplicateGroup]:
    """Groups of paths that hold one frame, in path order. Every pair in a group matches, so a
    chain of near matches cannot join unlike frames."""
    paths = sorted(prints)
    scores = {}
    for p, q in itertools.combinations(paths, 2):
        score = match_score(prints[p], prints[q])
        if score >= MATCH:
            scores[p, q] = scores[q, p] = score

    group = {p: [p] for p in paths}
    for p, q in sorted((k for k in scores if k[0] < k[1]), key=lambda k: -scores[k]):
        a, b = group[p], group[q]
        if a is not b and all((x, y) in scores for x in a for y in b):
            a.extend(b)
            for x in b:
                group[x] = a

    members = {id(g): sorted(g) for g in group.values() if len(g) > 1}.values()
    groups = [DuplicateGroup(tuple(m), min(scores[x, y] for x, y in itertools.combinations(m, 2))) for m in members]
    return sorted(groups, key=lambda g: g.paths)
