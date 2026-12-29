"""Grain Reduction (LabConfig.grain_reduction), baked into the linear source after every repair."""

from typing import Optional

import negpy_core
import numpy as np

# A preview at least this share of the source's long edge still holds the source's grain. A smaller
# one has averaged it away, and reducing what is left would show more than an export does.
FULL_SIZE_SHARE = 0.95


def holds_grain(shape: tuple[int, ...], source_size: tuple[int, ...]) -> bool:
    """Whether a buffer of *shape* shows the grain of a source of *source_size* (height and width in either order)."""
    return max(shape[:2]) >= FULL_SIZE_SHARE * max(source_size[:2])


def grain_token(amount: float) -> str:
    """Identity of the bake, folded into source_hash."""
    return f"|grain{amount:.4f}" if amount > 0.0 else ""


def apply_grain_reduction(img: np.ndarray, amount: float) -> np.ndarray:
    """*img* with *amount* (0 to 1) of its grain taken out, or *img* itself where nothing changes."""
    if amount <= 0.0:
        return img
    out: Optional[np.ndarray] = negpy_core.reduce_grain(np.ascontiguousarray(img, dtype=np.float32), min(float(amount), 1.0))
    return img if out is None else out
