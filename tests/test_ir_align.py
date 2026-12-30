import numpy as np
import pytest

from negpy.features.retouch.ir_align import align_ir, register_ir

_H, _W = 1000, 1500


def _marks(count: int, scale: float, tx: float, ty: float) -> np.ndarray:
    """Transmittance of *count* specks, moved about the frame center."""
    rng = np.random.default_rng(5)
    out = np.ones((_H, _W), np.float32)
    for _ in range(count):
        x, y, r = rng.uniform(20, _W - 20), rng.uniform(20, _H - 20), rng.uniform(1.5, 4.0)
        x, y = (x - _W / 2) * scale + _W / 2 + tx, (y - _H / 2) * scale + _H / 2 + ty
        rows, cols = slice(max(0, int(y) - 8), int(y) + 9), slice(max(0, int(x) - 8), int(x) + 9)
        yy, xx = np.mgrid[0:_H, 0:_W][:, rows, cols]
        out[rows, cols] = np.minimum(out[rows, cols], 1.0 - 0.8 * np.clip(r + 0.5 - np.hypot(xx - x, yy - y), 0, 1))
    return out


def _shots(count: int, scale: float = 1.0, tx: float = 0.0, ty: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(visible, infrared): the picture shows in the visible shot only."""
    rng = np.random.default_rng(1)
    y, x = np.mgrid[0:_H, 0:_W] / _W
    picture = 0.3 + 0.15 * np.sin(20 * x + 7 * y) + 0.1 * (np.hypot(x - 0.4, y - 0.3) < 0.15)
    visible = picture * _marks(count, 1.0, 0.0, 0.0) * (1 + 0.03 * rng.normal(size=(_H, _W)))
    infrared = 0.8 * _marks(count, scale, tx, ty) * (1 + 0.01 * rng.normal(size=(_H, _W)))
    return np.repeat(visible[..., None], 3, axis=2).astype(np.float32), infrared.astype(np.float32)


def _corner_error(fit, scale: float, tx: float, ty: float) -> float:
    s, fx, fy = fit
    corners = np.array([(0, 0), (_W, 0), (0, _H), (_W, _H)], float)
    center = np.array([_W / 2, _H / 2])
    found = s * corners + np.array([fx, fy]) * _W
    return float(np.abs(found - ((corners - center) * scale + center + (tx, ty))).max())


@pytest.mark.parametrize("scale,tx,ty", [(1.0, 0.0, 0.0), (1.0, 9.0, -6.0), (1.006, 4.0, 2.0), (0.992, -8.0, 5.0)])
def test_dust_gives_the_shift_and_the_magnification(scale, tx, ty) -> None:
    visible, infrared = _shots(300, scale, tx, ty)
    fit = register_ir(infrared, visible)
    assert fit is not None and _corner_error(fit, scale, tx, ty) < 1.0


def test_a_few_specks_still_give_the_shift() -> None:
    visible, infrared = _shots(4, 1.0, 7.0, -4.0)
    fit = register_ir(infrared, visible)
    assert fit is not None and _corner_error(fit, 1.0, 7.0, -4.0) < 1.5


def test_clean_film_leaves_the_plane_in_place() -> None:
    visible, infrared = _shots(0)
    assert register_ir(infrared, visible) is None
    assert np.array_equal(align_ir(infrared, visible), infrared)


@pytest.mark.parametrize("step", [1, 2])
def test_an_aligned_plane_puts_its_dips_on_the_visible_dust(step) -> None:
    visible, infrared = _shots(300, 1.006, 6.0, -5.0)
    aligned = align_ir(infrared[::step, ::step], visible)
    assert aligned.shape == visible.shape[:2]
    core = _marks(300, 1.0, 0.0, 0.0) < 0.25
    inside = slice(30, -30)
    dark = aligned[inside, inside][core[inside, inside]] < 0.6
    assert dark.mean() > 0.9
    unmoved = infrared[inside, inside][core[inside, inside]] < 0.6
    assert unmoved.mean() < 0.5
