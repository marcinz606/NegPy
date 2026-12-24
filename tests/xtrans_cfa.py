from pathlib import Path

import numpy as np
from test_ahd_parity import write_cfa_dng

# The CFA of an X-T5, as rawpy gives it for the visible area (R=0, G=1, B=2).
XTRANS_CFA = np.array(
    [
        [1, 1, 0, 1, 1, 2],
        [1, 1, 2, 1, 1, 0],
        [2, 0, 1, 0, 2, 1],
        [1, 1, 2, 1, 1, 0],
        [1, 1, 0, 1, 1, 2],
        [0, 2, 1, 2, 0, 1],
    ],
    dtype=np.uint8,
)


def write_xtrans_dng(
    path: Path, mosaic: np.ndarray, margins: tuple[int, int] = (0, 0), neutral: tuple[float, ...] = (0.5, 1.0, 0.7)
) -> None:
    """An X-Trans DNG that LibRaw decodes. `mosaic` is the visible area, whose CFA starts at the
    first photosite; `margins` (top, left) masked photosites go before it."""
    top, left = margins
    h, w = mosaic.shape
    active = (top, left, top + h, left + w)
    write_cfa_dng(
        path,
        np.pad(mosaic, ((top, 0), (left, 0))),
        (0, 1, 1, 2),
        neutral=neutral,
        extra=(
            (33421, "H", 2, (6, 6), True),
            (33422, "B", 36, tuple(int(c) for c in XTRANS_CFA.ravel()), True),
            (50829, "I", 4, active, True),
        ),
    )
