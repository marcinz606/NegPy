"""Compare NegPy's demosaic with LibRaw's on synthetic film, where the true image is known.

    uv run python scripts/demosaic_eval.py [--crops DIR]

Prints one table per measure. Each value is the mean over the seeds. Lower is better, except PSNR.
Density and chroma errors are RMS x 1000. Grain is the high-frequency power over the true power.
"""

import argparse
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import rawpy

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from test_ahd_parity import CFA, FIXED, write_cfa_dng  # noqa: E402
from xtrans_cfa import XTRANS_CFA, write_xtrans_dng  # noqa: E402

from negpy.infrastructure.loaders import ahd  # noqa: E402
from negpy.infrastructure.loaders.ahd import NEGPY_ALGORITHM  # noqa: E402
from negpy.infrastructure.loaders.helpers import supported_demosaic_modes  # noqa: E402

SIDE = 1024
SEEDS = (1, 2, 3)
BLACK, WHITE = 256, 16383
FULL_WELL = 50000  # Electrons at the white level, for the shot noise.
SENSITIVITY = np.array([0.5, 1.0, 0.7])
# Per film: base density, density range per layer and how each dye (columns) absorbs R, G and B.
FILMS: dict[str, tuple[list[float], float, list[list[float]]]] = {
    "Color negative": ([0.20, 0.60, 0.85], 1.3, [[1.0, 0.10, 0.02], [0.15, 1.0, 0.10], [0.08, 0.20, 1.0]]),
    "B&W negative": ([0.25, 0.25, 0.25], 1.5, [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    "Slide": ([0.10, 0.10, 0.12], 2.6, [[1.0, 0.10, 0.02], [0.20, 1.0, 0.10], [0.10, 0.25, 1.0]]),
}


def layers(rng: np.random.Generator, saturation: float) -> np.ndarray:
    """Dye amounts 0..1 of three layers: overlapping shapes, a ramp and a zone plate."""
    yy, xx = np.mgrid[0:SIDE, 0:SIDE].astype(np.float32) / SIDE
    img = np.repeat((0.2 + 0.5 * xx * yy)[..., None], 3, axis=2).astype(np.float32)
    for _ in range(60):
        gray = rng.uniform(0.05, 0.95)
        color = tuple(float(v) for v in np.clip(gray + saturation * rng.uniform(-0.5, 0.5, 3), 0, 1))
        center = tuple(int(v) for v in rng.integers(0, SIDE, 2))
        axes = tuple(int(v) for v in rng.integers(8, 160, 2))
        cv2.ellipse(img, center, axes, float(rng.uniform(0, 180)), 0, 360, color, -1, cv2.LINE_AA)
    r2 = ((xx - 0.75) ** 2 + (yy - 0.25) ** 2) * SIDE**2
    plate = 0.5 + 0.4 * np.cos(np.pi * r2 / 420)
    img[r2 < 170**2] = plate[r2 < 170**2, None]
    return img


def scene(film: str, ca: float, seed: int) -> np.ndarray:
    """The true transmission, HxWx3, as the lens puts it on the sensor."""
    rng = np.random.default_rng(seed)
    base, span, dyes = FILMS[film]
    amount = layers(rng, 0.0 if film == "B&W negative" else 1.0)
    grain = np.stack([cv2.GaussianBlur(rng.normal(0, 1, (SIDE, SIDE)).astype(np.float32), (0, 0), 0.9) for _ in range(3)], axis=2)
    amount = np.clip(amount + 0.12 * np.sqrt(np.clip(amount, 0.02, 1)) * grain, 0, None)
    transmission = 10.0 ** -(np.array(base) + span * amount @ np.array(dyes).T)
    out = np.empty_like(transmission)
    for c, shift in enumerate((ca, 0.0, -ca)):
        zoom = 1 + shift / (SIDE / 2)
        mid = (SIDE - 1) / 2
        m = np.array([[zoom, 0, mid * (1 - zoom)], [0, zoom, mid * (1 - zoom)]])
        plane = transmission[..., c]
        if shift:
            plane = cv2.warpAffine(plane, m, (SIDE, SIDE), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
        out[..., c] = cv2.GaussianBlur(plane, (0, 0), 0.6)
    return np.clip(out / out.max(), 1e-4, 1)


def shoot(truth: np.ndarray, path: Path, seed: int, sensor: str) -> None:
    """Writes the scene as a DNG with shot noise."""
    rng = np.random.default_rng(seed + 1000)
    cell = XTRANS_CFA if sensor == "X-Trans" else np.array(CFA["RGGB"]).reshape(2, 2)
    channel = np.tile(cell, (SIDE // len(cell) + 1,) * 2)[:SIDE, :SIDE]
    light = np.take_along_axis(truth * SENSITIVITY, channel[..., None], axis=2)[..., 0] * 0.95
    light = rng.poisson(light * FULL_WELL) / FULL_WELL
    raw = np.clip(np.rint(BLACK + light * (WHITE - BLACK)), 0, WHITE).astype(np.uint16)
    if sensor == "X-Trans":
        write_xtrans_dng(path, raw, neutral=tuple(SENSITIVITY))
    else:
        write_cfa_dng(path, raw, CFA["RGGB"], black=(BLACK,), white=WHITE, neutral=tuple(SENSITIVITY))


def high_frequency_power(density: np.ndarray) -> float:
    power = np.abs(np.fft.fft2(density - density.mean())) ** 2
    f = np.hypot(np.fft.fftfreq(density.shape[0])[:, None], np.fft.fftfreq(density.shape[1])[None])
    return float(power[(f >= 0.25) & (f <= 0.5)].sum())


def measure(rgb: np.ndarray, truth: np.ndarray) -> tuple[float, float, float, float]:
    """Density error, chroma error, PSNR and relative grain power."""
    # The lowest gain is 1, and it belongs to green.
    got, want = (a[8:-8, 8:-8] for a in (rgb / 65535 / 0.95 * SENSITIVITY.max(), truth))
    dg, dw = (-np.log10(np.clip(a, 1e-4, None)) for a in (got, want))
    err = dg - dw
    chroma = np.stack([err[..., 0] - err[..., 1], err[..., 2] - err[..., 1]])
    psnr = -10 * np.log10(np.mean((got - want) ** 2))
    grain = np.mean([high_frequency_power(dg[..., c]) / high_frequency_power(dw[..., c]) for c in range(3)])
    return 1000 * float(np.sqrt(np.mean(err**2))), 1000 * float(np.sqrt(np.mean(chroma**2))), float(psnr), float(grain)


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--crops", type=Path, help="write a 1:1 crop per scene and method here")
    crops = args.parse_args().crops
    methods: dict[str, Any] = {"NegPy": NEGPY_ALGORITHM}
    methods |= {str(m): rawpy.DemosaicAlgorithm[m.name] for m in supported_demosaic_modes() if m.name not in ("AUTO", "NEGPY")}
    cases = [(sensor, film, ca) for sensor in ("Bayer", "X-Trans") for ca in (0.0, 1.0) for film in FILMS]

    def run(case: tuple[str, str, float], seed: int) -> dict[str, tuple[float, float, float, float]]:
        sensor, film, ca = case
        truth = scene(film, ca, seed)
        found = {}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scene.dng"
            shoot(truth, path, seed, sensor)
            for name, algorithm in methods.items():
                with rawpy.imread(str(path)) as raw:
                    rgb = ahd.postprocess(raw, str(path), **{**FIXED, "demosaic_algorithm": algorithm}, use_camera_wb=True)
                found[name] = measure(rgb, truth)
                if crops and seed == SEEDS[0]:
                    crops.mkdir(parents=True, exist_ok=True)
                    view = np.clip((-np.log10(np.clip(rgb[200:456, 640:896] / 65535, 1e-4, 1))) / 3, 0, 1)
                    name_of = f"{sensor}_{film.replace(' ', '_').replace('&', 'n')}_ca{ca:.0f}_{name}.png"
                    cv2.imwrite(str(crops / name_of), (view[..., ::-1] * 255).astype(np.uint8))
        return found

    with ThreadPoolExecutor(4) as pool:
        jobs = {case: [pool.submit(run, case, seed) for seed in SEEDS] for case in cases}
        results = {case: [j.result() for j in done] for case, done in jobs.items()}
    for k, title in enumerate(("Density error", "Chroma error", "PSNR (dB)", "Grain power")):
        print(f"\n| {title} | " + " | ".join(methods) + " |\n| --- |" + " --- |" * len(methods))
        for (sensor, film, ca), runs in results.items():
            row = [np.mean([r[name][k] for r in runs]) for name in methods]
            print(
                f"| {sensor}: {film}{', 1 px CA' if ca else ''} | " + " | ".join(f"{v:.2f}" if k == 3 else f"{v:.1f}" for v in row) + " |"
            )


if __name__ == "__main__":
    main()
