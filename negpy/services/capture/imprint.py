"""Inter-frame data imprint stitching and Nikon F6 7-segment EXIF decoding."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple

import negpy_core
import numpy as np
import tifffile
from PIL import Image, ImageFilter

from negpy.features.geometry.logic import AutocropMode, get_autocrop_coords
from negpy.features.stitch.logic import StitchError, build_proxy, register_pair, scale_affine
from negpy.kernel.system.logging import get_logger

logger = get_logger(__name__)

_SHUTTER_DENOMS: frozenset[int] = frozenset(
    {
        8000, 6400, 5000, 4000, 3200, 2500, 2000, 1600, 1250, 1000, 800, 640, 500, 400,
        320, 250, 200, 160, 125, 100, 80, 60, 50, 40, 30, 25, 20, 15, 13, 10, 8, 6, 5, 4, 3, 2,
    }
)
_APERTURES: tuple[float, ...] = (
    1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.5, 2.8, 3.2, 3.5, 4.0, 4.5, 5.0, 5.6,
    6.3, 7.1, 8.0, 9.0, 10.0, 11.0, 13.0, 14.0, 16.0, 18.0, 20.0, 22.0, 25.0, 29.0, 32.0,
)
_APERTURES_SET: frozenset[float] = frozenset(_APERTURES)
_COMMON_FOCAL_LENGTHS: frozenset[int] = frozenset(
    {14, 15, 16, 18, 20, 24, 28, 35, 40, 45, 50, 55, 58, 60, 70, 80, 85, 90, 100, 105, 135, 150, 180, 200, 300, 400}
)
_OCR_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "I": "1", "l": "1", "|": "1", ",": "."})

# 7-segment patterns (a, b, c, d, e, f, g); Nikon F6 uses topless 6 and lower-loop o for trailing zeros.
_SEVEN_SEG_TEMPLATES: dict[str, tuple[int, int, int, int, int, int, int]] = {
    "0": (1, 1, 1, 1, 1, 1, 0),
    "o": (0, 0, 1, 1, 1, 0, 1),
    "1": (0, 1, 1, 0, 0, 0, 0),
    "2": (1, 1, 0, 1, 1, 0, 1),
    "3": (1, 1, 1, 1, 0, 0, 1),
    "4": (0, 1, 1, 0, 0, 1, 1),
    "5": (1, 0, 1, 1, 0, 1, 1),
    "6": (0, 0, 1, 1, 1, 1, 1),
    "6t": (1, 0, 1, 1, 1, 1, 1),
    "7": (1, 1, 1, 0, 0, 0, 0),
    "7f": (1, 1, 1, 0, 0, 1, 0),
    "8": (1, 1, 1, 1, 1, 1, 1),
    "9": (1, 1, 1, 1, 0, 1, 1),
    "9b": (1, 1, 1, 0, 0, 1, 1),
    "L": (0, 0, 0, 1, 1, 1, 0),
    "F": (1, 0, 0, 0, 1, 1, 1),
    "H": (0, 1, 1, 0, 1, 1, 1),
    " ": (0, 0, 0, 0, 0, 0, 0),
}
_SEVEN_SEG_DIGITS: tuple[str, ...] = ("0", "1", "2", "3", "4", "5", "6", "6t", "7", "7f", "8", "9", "9b")


@dataclass(frozen=True)
class ImprintData:
    """Exposure and capture fields decoded from an inter-frame film imprint."""

    raw_text: str = ""
    shutter: str = ""
    aperture: Optional[float] = None
    ev_comp: Optional[float] = None
    focal_length_mm: Optional[float] = None
    capture_date: str = ""
    frame_number: Optional[int] = None

    def exposure_override(self) -> str:
        """Format for `MetadataConfig.exposure_override`."""
        parts: list[str] = []
        if self.shutter:
            parts.append(self.shutter)
        if self.aperture is not None:
            parts.append(f"f/{self.aperture:g}")
        if self.ev_comp is not None:
            sign = "+" if self.ev_comp >= 0 else ""
            parts.append(f"{sign}{self.ev_comp:g}ev")
        return " ".join(parts)

    @property
    def field_count(self) -> int:
        return sum(
            (
                bool(self.shutter),
                self.aperture is not None,
                self.ev_comp is not None,
                self.focal_length_mm is not None,
                bool(self.capture_date),
            )
        )


@dataclass(frozen=True)
class ImprintStitchResult:
    """Stitched negative keeping the inter-frame imprint strip with separate analysis bounds."""

    stitched_rgb: np.ndarray
    picture_rect: Tuple[float, float, float, float]
    crop_rect: Tuple[float, float, float, float]
    imprint_rect: Tuple[float, float, float, float]
    overlap_px: int
    extra_px: int
    imprint_data: ImprintData


def _nearest_aperture(val: float) -> Optional[float]:
    for ap in _APERTURES:
        if abs(val - ap) <= 0.06:
            return ap
    return None


def parse_f6_imprint_text(raw_text: str) -> ImprintData:
    """Parse OCR text from an inter-frame imprint into structured EXIF fields."""
    cleaned = " ".join(raw_text.strip().split())
    if not cleaned:
        return ImprintData()

    shutter = ""
    aperture: Optional[float] = None
    ev_comp: Optional[float] = None
    focal_length_mm: Optional[float] = None
    capture_date = ""
    frame_number: Optional[int] = None
    work = cleaned

    m_iso = re.search(r"\b((?:19|20)\d{2})([-/.])(\d{1,2})\2(\d{1,2})\b", work)
    if m_iso:
        y, mo, d = int(m_iso.group(1)), int(m_iso.group(3)), int(m_iso.group(4))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            capture_date = f"{y:04d}-{mo:02d}-{d:02d}"
            work = work[: m_iso.start()] + " " + work[m_iso.end() :]
    else:
        m_short = re.search(r"(?:(?:'|`)\s*|(?<![\d.])\b)(\d{2})([\s/-])(\d{1,2})\2(\d{1,2})(?![\d.])\b", work)
        if m_short:
            yy, mo, d = int(m_short.group(1)), int(m_short.group(3)), int(m_short.group(4))
            if 1 <= mo <= 12 and 1 <= d <= 31:
                year = 2000 + yy if yy < 70 else 1900 + yy
                capture_date = f"{year:04d}-{mo:02d}-{d:02d}"
                work = work[: m_short.start()] + " " + work[m_short.end() :]

    m_fl = re.search(r"\b(\d{2,3}(?:\.\d+)?)\s*mm\b", work, re.IGNORECASE)
    if m_fl:
        fl = float(m_fl.group(1))
        if 8.0 <= fl <= 1200.0:
            focal_length_mm = fl
            work = work[: m_fl.start()] + " " + work[m_fl.end() :]

    m_ev = re.search(r"(?<![\d/])([+-]\s*\d+(?:\.\d+)?)\s*(?:ev)?\b", work, re.IGNORECASE)
    if m_ev:
        try:
            ev_val = float(m_ev.group(1).replace(" ", ""))
            if -5.0 <= ev_val <= 5.0:
                ev_comp = ev_val
                work = work[: m_ev.start()] + " " + work[m_ev.end() :]
        except ValueError:
            pass

    m_frac = re.search(r"\b1\s*/\s*(\d{1,4})\s*s?\b", work, re.IGNORECASE)
    if m_frac:
        den = int(m_frac.group(1))
        if 1 <= den <= 8000:
            shutter = f"1/{den}s"
            work = work[: m_frac.start()] + " " + work[m_frac.end() :]
    else:
        m_sec = re.search(r'\b(\d{1,2}(?:\.\d)?)\s*(?:"|sec\b|s\b)', work, re.IGNORECASE)
        if m_sec:
            sec = float(m_sec.group(1))
            if 0.1 <= sec <= 30.0:
                shutter = f"{sec:g}s"
                work = work[: m_sec.start()] + " " + work[m_sec.end() :]

    m_ap = re.search(r"\bf\s*/?\s*(\d{1,2}(?:\.\d)?)\b", work, re.IGNORECASE)
    if m_ap:
        ap = _nearest_aperture(float(m_ap.group(1)))
        if ap is not None:
            aperture = ap
            work = work[: m_ap.start()] + " " + work[m_ap.end() :]

    tokens = [t.translate(_OCR_DIGIT_FIX) for t in re.findall(r"[A-Za-z0-9.]+", work)]
    for tok in tokens:
        if not re.fullmatch(r"\d+(?:\.\d)?", tok):
            continue
        if "." in tok:
            fval = float(tok)
            if aperture is None:
                ap = _nearest_aperture(fval)
                if ap is not None:
                    aperture = ap
                    continue
            if ev_comp is None and abs(fval) <= 5.0 and shutter != "" and aperture is not None:
                ev_comp = fval
                continue
        else:
            val = int(tok)
            if shutter == "" and val in _SHUTTER_DENOMS and val >= 15:
                shutter = f"1/{val}s"
                continue
            if aperture is None and _nearest_aperture(float(val)) is not None and shutter != "":
                aperture = _nearest_aperture(float(val))
                continue
            if focal_length_mm is None and shutter != "" and aperture is not None and val in _COMMON_FOCAL_LENGTHS:
                focal_length_mm = float(val)
                continue
            if shutter == "" and val in _SHUTTER_DENOMS:
                shutter = f"1/{val}s"
                continue
            if frame_number is None and 1 <= val <= 38:
                frame_number = val

    return ImprintData(
        raw_text=cleaned,
        shutter=shutter,
        aperture=aperture,
        ev_comp=ev_comp,
        focal_length_mm=focal_length_mm,
        capture_date=capture_date,
        frame_number=frame_number,
    )


def _find_tesseract() -> Optional[str]:
    for candidate in (shutil.which("tesseract"), "/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract"):
        if candidate and os.path.exists(candidate):
            return candidate
    return None


def _run_tesseract(gray_u8: np.ndarray) -> str:
    exe = _find_tesseract()
    if exe is None:
        return ""
    with tempfile.TemporaryDirectory(prefix="negpy-imprint-ocr-") as tmp:
        img_path = os.path.join(tmp, "strip.png")
        Image.fromarray(gray_u8, mode="L").save(img_path)
        proc = subprocess.run(
            [exe, img_path, "stdout", "--psm", "6", "-c", "tessedit_char_whitelist=0123456789./+-'\"fFsSmMeEvV: "],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""


def _find_true_runs(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    in_run = False
    start = 0
    for idx, flag in enumerate(mask):
        if bool(flag) and not in_run:
            start = idx
            in_run = True
        elif not bool(flag) and in_run:
            if idx - start >= min_len:
                runs.append((start, idx))
            in_run = False
    if in_run and len(mask) - start >= min_len:
        runs.append((start, len(mask)))
    return runs


def locate_red_imprint_band(rgb_strip: np.ndarray) -> Optional[tuple[int, int]]:
    """Return `[x_lo, x_hi]` of a vertical red-LED imprint on clear C-41 base, or None."""
    arr = np.asarray(rgb_strip)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] < 64 or arr.shape[1] < 24:
        return None
    h, w = arr.shape[:2]
    step = 2 if h >= 600 else 1
    sub = arr[int(h * 0.10) : int(h * 0.95) : step, :, :].astype(np.float32)
    r_ch, g_ch = sub[..., 0], sub[..., 1]
    g_p75 = np.percentile(g_ch, 75, axis=0)
    g_p15 = np.percentile(g_ch, 15, axis=0)
    g_ref = float(np.percentile(g_p75, 98))
    if not math.isfinite(g_ref) or g_ref <= 1e-5:
        return None
    # Red LED exposes only the cyan dye layer: G stays uniform bright clear base while R/G dips sparsely.
    is_clear_gap = (g_p75 > g_ref * 0.65) & (g_p15 > g_ref * 0.52)
    ratio = r_ch / np.maximum(g_ch, 1e-4)
    col_base = np.percentile(ratio, 75, axis=0)
    dip = np.clip(col_base[None, :] - ratio, 0.0, None)
    col_p985 = np.percentile(dip, 98.5, axis=0)
    col_p80 = np.percentile(dip, 80.0, axis=0)
    base_med = max(0.2, float(np.median(col_base[is_clear_gap])) if bool(np.any(is_clear_gap)) else float(np.median(col_base)))
    sparse = np.clip(col_p985 - 2.0 * col_p80, 0.0, None)
    score = np.where(is_clear_gap & (col_p985 > 0.38 * base_med), sparse, 0.0)
    if float(score.max()) <= 0.18 * base_med:
        return None
    win = max(7, min(w, int(round(h * 0.019))))
    if win % 2 == 0:
        win += 1
    smooth = np.convolve(score, np.ones(win, dtype=np.float32) / float(win), mode="same")
    center_x = int(np.argmax(smooth))
    half = max(24, int(round(win * 1.4)))
    lo, hi = max(0, center_x - half), min(w, center_x + half)
    active = np.where(score[lo:hi] > 0.20 * base_med)[0]
    if len(active) < max(4, win // 5):
        return None
    return (lo + int(active[0]), lo + int(active[-1]))


def _sample_7seg_cell(ink: np.ndarray, x0: float, x1: float, y0: int, y1: int, slant: float = 0.14) -> np.ndarray:
    h, w = ink.shape
    cw, ch = x1 - x0, float(y1 - y0)
    if cw < 5.0 or ch < 10.0:
        return np.zeros(7, dtype=np.float32)
    boxes = (
        (0.42, 0.62, 0.03, 0.14),
        (0.79, 0.94, 0.18, 0.40),
        (0.79, 0.94, 0.60, 0.82),
        (0.42, 0.62, 0.86, 0.97),
        (0.06, 0.21, 0.60, 0.82),
        (0.06, 0.21, 0.18, 0.40),
        (0.42, 0.62, 0.45, 0.55),
    )
    vals = np.zeros(7, dtype=np.float32)
    for idx, (u0, u1, v0, v1) in enumerate(boxes):
        su = slant * (0.5 - 0.5 * (v0 + v1))
        px0, px1 = max(0, int(round(x0 + (u0 + su) * cw))), min(w, int(round(x0 + (u1 + su) * cw)))
        py0, py1 = max(0, int(round(y0 + v0 * ch))), min(h, int(round(y0 + v1 * ch)))
        if px1 > px0 and py1 > py0:
            vals[idx] = float(np.mean(ink[py0:py1, px0:px1]))
    return vals


def _classify_7seg_cell(vec: np.ndarray, allowed: Sequence[str]) -> tuple[str, float]:
    if float(vec.max()) < 0.45:
        return " ", 0.0
    # Red-LED halation lifts unlit segments up to ~0.48 while lit segments stay >= 0.70.
    peak = max(0.70, float(np.percentile(vec, 92)))
    norm_v = np.clip((vec / peak - 0.28) / (0.94 - 0.28), 0.0, 1.0)
    best_ch, best_err = " ", 1e9
    for ch in allowed:
        err = float(np.mean((norm_v - np.asarray(_SEVEN_SEG_TEMPLATES[ch], dtype=np.float32)) ** 2))
        if err < best_err:
            best_err, best_ch = err, ch
    return {"6t": "6", "7f": "7", "9b": "9"}.get(best_ch, best_ch), best_err


def _sample_7seg_sign(ink: np.ndarray, x0: float, x1: float, y0: int, y1: int) -> str:
    h, w = ink.shape
    cw, ch = x1 - x0, float(y1 - y0)
    hx0, hx1 = max(0, int(round(x0 + 0.18 * cw))), min(w, int(round(x0 + 0.82 * cw)))
    hy0, hy1 = max(0, int(round(y0 + 0.43 * ch))), min(h, int(round(y0 + 0.57 * ch)))
    if hx1 <= hx0 or hy1 <= hy0 or float(np.mean(ink[hy0:hy1, hx0:hx1])) < 0.45:
        return ""
    vx0, vx1 = max(0, int(round(x0 + 0.40 * cw))), min(w, int(round(x0 + 0.64 * cw)))
    vt0, vt1 = max(0, int(round(y0 + 0.20 * ch))), min(h, int(round(y0 + 0.37 * ch)))
    vb0, vb1 = max(0, int(round(y0 + 0.63 * ch))), min(h, int(round(y0 + 0.80 * ch)))
    vtop = float(np.mean(ink[vt0:vt1, vx0:vx1])) if vx1 > vx0 and vt1 > vt0 else 0.0
    vbot = float(np.mean(ink[vb0:vb1, vx0:vx1])) if vx1 > vx0 and vb1 > vb0 else 0.0
    return "+" if 0.5 * (vtop + vbot) > 0.45 else "-"


def decode_f6_seven_segment(gray_u8: np.ndarray) -> tuple[ImprintData, float]:
    """Decode a horizontal dark-on-light Nikon F6 7-segment strip; returns `(data, mean_error)`."""
    arr = np.asarray(gray_u8)
    if arr.ndim != 2 or arr.shape[0] < 24 or arr.shape[1] < 120:
        return ImprintData(), 1.0
    ink = 1.0 - (arr.astype(np.float32) / 255.0)
    h, w = ink.shape
    row_score = np.clip(np.percentile(ink, 99.4, axis=1) - 2.0 * np.percentile(ink, 50.0, axis=1), 0.0, None)
    y_runs = _find_true_runs(row_score > 0.42, min_len=max(10, int(h * 0.08)))
    if not y_runs:
        return ImprintData(), 1.0
    y0, y1_end = max(y_runs, key=lambda r: float(row_score[r[0] : r[1]].sum()))
    y1 = y1_end - 1
    char_h = float(y1 - y0)
    if char_h < 14.0 or w < int(char_h * 8.0):
        return ImprintData(), 1.0

    x_runs = _find_true_runs(np.percentile(ink[y0 : y1 + 1, :], 92, axis=0) > 0.42, min_len=max(4, int(char_h * 0.16)))
    if not x_runs:
        return ImprintData(), 1.0

    ev_right: Optional[float] = None
    fl_right: Optional[float] = None
    for idx, (a, _b) in enumerate(x_runs):
        if idx > 0 and (a - x_runs[idx - 1][1]) > 5.0 * char_h:
            ev_right, fl_right = float(x_runs[idx - 1][1]), float(x_runs[-1][1])
            break
    if ev_right is None:
        ev_right = float(x_runs[-1][1])
    if ev_right < 6.0 * char_h:
        return ImprintData(), 1.0

    unit = (fl_right - ev_right) / 13.34 if (fl_right is not None and 11.0 * char_h < (fl_right - ev_right) < 15.5 * char_h) else char_h * 1.01
    cell_w = 0.74 * unit
    errs: list[float] = []

    def _slot(r_end_u: float) -> tuple[float, float]:
        x_end = ev_right + r_end_u * unit
        return x_end - cell_w, x_end

    def _read(x0: float, x1: float, allowed: Sequence[str]) -> str:
        ch, err = _classify_7seg_cell(_sample_7seg_cell(ink, x0, x1, y0, y1), allowed)
        if ch != " ":
            errs.append(err)
        return ch

    e1 = _read(*_slot(0.00), _SEVEN_SEG_DIGITS)
    e0 = _read(*_slot(-0.78), _SEVEN_SEG_DIGITS)
    sign = _sample_7seg_sign(ink, ev_right - 2.35 * unit, ev_right - 1.56 * unit, y0, y1)
    ev_comp: Optional[float] = None
    if e0.isdigit() and e1.isdigit():
        ev_val = int(e0) + int(e1) / 10.0
        if ev_val <= 5.0:
            ev_comp = -ev_val if sign == "-" else ev_val

    f_ch = _read(*_slot(-4.32), ("F", " "))
    a0 = _read(*_slot(-3.55), _SEVEN_SEG_DIGITS + ("L", "H", " "))
    a1 = _read(*_slot(-2.77), _SEVEN_SEG_DIGITS + ("o", " "))
    aperture: Optional[float] = None
    ap_tok = ""
    if a0 == "L" and a1 in ("o", "0"):
        ap_tok = "Lo"
    elif a0 == "H" and a1 in ("1", " "):
        ap_tok = "Hi"
    elif a0.isdigit():
        if a1.isdigit():
            v_dec, v_int = float(f"{a0}.{a1}"), float(f"{a0}{a1}")
            aperture = v_dec if v_dec in _APERTURES_SET else (v_int if v_int in _APERTURES_SET else None)
        else:
            v_single = float(int(a0))
            aperture = v_single if v_single in _APERTURES_SET else None
        if aperture is not None:
            ap_tok = f"F{aperture:g}"

    s_chars = ["0" if ch == "o" else ch for end_u in (-8.35, -7.57, -6.79, -6.01) if (ch := _read(*_slot(end_u), _SEVEN_SEG_DIGITS + ("o", " "))) != " "]
    shutter_raw = "".join(s_chars)
    shutter = f"1/{int(shutter_raw)}s" if shutter_raw.isdigit() and int(shutter_raw) in _SHUTTER_DENOMS else ""

    focal_length_mm: Optional[float] = None
    if fl_right is not None:
        fl_chars = [ch for off in (-1.56, -0.78, 0.00) if (ch := _read(fl_right + off * unit - cell_w, fl_right + off * unit, _SEVEN_SEG_DIGITS + (" ",))) != " "]
        fl_raw = "".join(fl_chars)
        if fl_raw.isdigit() and int(fl_raw) in _COMMON_FOCAL_LENGTHS:
            focal_length_mm = float(int(fl_raw))

    mean_err = float(np.mean(errs)) if errs else 1.0
    if mean_err > 0.14 or (f_ch != "F" and ap_tok not in ("Lo", "Hi")):
        return ImprintData(), mean_err

    raw_parts = [p for p in (shutter_raw, ap_tok, f"{sign}{e0}.{e1}" if ev_comp is not None else "", f"{int(focal_length_mm)}mm" if focal_length_mm else "") if p]
    return ImprintData(raw_text=" ".join(raw_parts), shutter=shutter, aperture=aperture, ev_comp=ev_comp, focal_length_mm=focal_length_mm), mean_err


def _prepare_imprint_gray(imprint_strip: np.ndarray) -> np.ndarray:
    arr = np.asarray(imprint_strip)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        band = locate_red_imprint_band(arr)
        if band is not None:
            pad = max(12, int(round((band[1] - band[0]) * 0.28)))
            arr = arr[:, max(0, band[0] - pad) : min(arr.shape[1], band[1] + pad), :]
        r_ch, g_ch = arr[..., 0].astype(np.float32), arr[..., 1].astype(np.float32)
        ratio = r_ch / np.maximum(g_ch, 1e-4)
        base_col = np.percentile(ratio, 75, axis=0)
        dip = np.clip(base_col[None, :] - ratio, 0.0, None)
        p998 = float(np.percentile(dip, 99.8))
        if math.isfinite(p998) and p998 > 0.18 * max(0.2, float(np.median(base_col))):
            return np.round((1.0 - np.clip(dip / max(1e-4, p998), 0.0, 1.0)) * 255.0).astype(np.uint8)
        gray = 0.5 * r_ch + 0.5 * g_ch
    else:
        gray = arr.astype(np.float32)
    lo, hi = np.percentile(gray, (1.0, 99.0))
    if not math.isfinite(lo) or not math.isfinite(hi) or hi - lo < 1e-5:
        return np.full(gray.shape, 255, dtype=np.uint8)
    return np.round(np.clip((gray - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)


def _fuse_dot_matrix(gray_u8: np.ndarray) -> np.ndarray:
    h, w = gray_u8.shape
    pil = Image.fromarray(np.ascontiguousarray(gray_u8), mode="L")
    scale = 1.0 if h >= 100 else max(2.0, min(4.0, 120.0 / max(1, h)))
    if scale > 1.05:
        pil = pil.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BICUBIC)
    pil = pil.filter(ImageFilter.GaussianBlur(radius=max(1.2, min(4.0, pil.height * 0.018))))
    arr = np.asarray(pil, dtype=np.float32)
    bg, fg = float(np.percentile(arr, 90.0)), float(np.percentile(arr, 1.0))
    if bg - fg < 10.0:
        return np.asarray(pil, dtype=np.uint8)
    return np.where(np.clip((arr - fg) / (bg - fg), 0.0, 1.0) < 0.72, 0, 255).astype(np.uint8)


def read_f6_imprint(
    imprint_strip: np.ndarray,
    *,
    ocr_runner: Optional[Callable[[np.ndarray], str]] = None,
) -> ImprintData:
    """Read inter-frame exposure data across rotated and mirrored views."""
    if not isinstance(imprint_strip, np.ndarray) or min(imprint_strip.shape[:2]) < 16:
        return ImprintData()
    base_gray = _prepare_imprint_gray(imprint_strip)
    orientations = (
        np.rot90(base_gray, 3),
        np.rot90(base_gray, 1),
        np.rot90(base_gray, 3)[:, ::-1],
        np.rot90(base_gray, 1)[:, ::-1],
        base_gray,
    )
    best = ImprintData()
    if ocr_runner is None:
        best_err = 1.0
        for view in orientations:
            decoded, err = decode_f6_seven_segment(view)
            if decoded.field_count > best.field_count or (
                decoded.field_count == best.field_count and decoded.field_count > 0 and err < best_err
            ):
                best, best_err = decoded, err
        if best.field_count >= 2:
            return best

    runner = ocr_runner or _run_tesseract
    for view in orientations:
        for candidate in (view,) if ocr_runner is not None else (_fuse_dot_matrix(view), view):
            try:
                text = runner(np.ascontiguousarray(candidate))
            except Exception:
                logger.debug("imprint OCR failed on orientation", exc_info=True)
                continue
            parsed = parse_f6_imprint_text(text)
            if parsed.field_count > best.field_count or (
                parsed.field_count == best.field_count and len(parsed.raw_text) > len(best.raw_text)
            ):
                best = parsed
                if best.field_count >= 3:
                    return best
    return best


def _correlate_shift_x(ref_rgb: np.ndarray, mov_rgb: np.ndarray, side: str) -> tuple[float, float]:
    h, w = ref_rgb.shape[:2]
    scale = min(1.0, 512.0 / max(h, w))
    pw, ph = max(64, round(w * scale)), max(64, round(h * scale))
    a = negpy_core.resize_area(np.ascontiguousarray(ref_rgb, dtype=np.float32), (pw, ph)).mean(axis=2)
    b = negpy_core.resize_area(np.ascontiguousarray(mov_rgb, dtype=np.float32), (pw, ph)).mean(axis=2)
    y0, y1 = int(ph * 0.12), int(ph * 0.88)
    ga = np.diff(a[y0:y1, :], axis=1)
    gb = np.diff(b[y0:y1, :], axis=1)
    lo, hi = (int(0.02 * pw), int(0.20 * pw)) if side == "right" else (-int(0.20 * pw), -int(0.02 * pw))
    best_dx, best_corr = 0, -1.0
    for dx in range(lo, hi + 1):
        sa = ga[:, dx:] if dx >= 0 else ga[:, : ga.shape[1] + dx]
        sb = gb[:, : gb.shape[1] - dx] if dx >= 0 else gb[:, -dx:]
        if sa.shape[1] < 24:
            continue
        denom = float(np.linalg.norm(sa) * np.linalg.norm(sb))
        if denom <= 1e-6:
            continue
        corr = float(np.sum(sa * sb) / denom)
        if corr > best_corr:
            best_corr, best_dx = corr, dx
    return float(best_dx / scale), best_corr


def _estimate_imprint_shift(main_rgb: np.ndarray, imprint_rgb: np.ndarray, side: str) -> Tuple[float, float]:
    try:
        ref_proxy, ref_scale = build_proxy(main_rgb)
        mov_proxy, mov_scale = build_proxy(imprint_rgb)
        matrix, _ = register_pair(ref_proxy, mov_proxy, min_inliers=40)
        full = scale_affine(matrix, ref_scale, mov_scale)
        dx, dy = float(full[0, 2]), float(full[1, 2])
        if math.isfinite(dx) and math.isfinite(dy) and abs(dy) < main_rgb.shape[0] * 0.08:
            return dx, dy
    except StitchError:
        pass
    dx_fb, corr = _correlate_shift_x(main_rgb, imprint_rgb, side)
    if corr < 0.25:
        raise StitchError("Could not align the imprint frame with the main frame")
    return dx_fb, 0.0


def _detect_gap_outer_bound(strip_rgb: np.ndarray, *, side: str, min_px: int, max_px: int) -> int:
    h, w = strip_rgb.shape[:2]
    band = strip_rgb[int(h * 0.14) : int(h * 0.86), :, :].mean(axis=2)
    col_p80 = np.percentile(band, 80, axis=0)
    col_spread = np.percentile(band, 94, axis=0) - np.percentile(band, 74, axis=0)
    if side == "left":
        col_p80, col_spread = col_p80[::-1], col_spread[::-1]
    limit = min(w, max(min_px, max_px))
    if limit <= min_px:
        return limit
    base = float(np.percentile(col_p80[: min(limit, max(min_px, limit // 2))], 95))
    if not math.isfinite(base) or base <= 1e-5:
        return min(limit, max_px)
    p80_floor, spread_cap = base * 0.88, max(0.03, base * 0.08)
    for x in range(min_px, limit):
        if col_p80[x] < p80_floor or col_spread[x] > spread_cap:
            return max(min_px, x)
    return limit


def stitch_frame_with_imprint(
    main_rgb: np.ndarray,
    imprint_rgb: np.ndarray,
    *,
    side: str = "left",
    max_extra_ratio: float = 0.046,
    ocr_runner: Optional[Callable[[np.ndarray], str]] = None,
) -> ImprintStitchResult:
    """Stitch `main_rgb` with `imprint_rgb` into a wider negative keeping the inter-frame imprint."""
    main = np.ascontiguousarray(main_rgb, dtype=np.float32)
    mov = np.ascontiguousarray(imprint_rgb, dtype=np.float32)
    h, w = main.shape[:2]
    dx, dy = _estimate_imprint_shift(main, mov, side)
    shift_x, shift_y = int(round(dx)), int(round(dy))

    if side == "right" and shift_x <= 4:
        raise StitchError("Imprint frame did not extend past the right edge of the main frame")
    if side == "left" and shift_x >= -4:
        raise StitchError("Imprint frame did not extend past the left edge of the main frame")

    overlap_w = w - abs(shift_x)
    if overlap_w < max(64, int(w * 0.40)):
        raise StitchError("Overlap between main frame and imprint frame is too small")

    y0_m, y1_m = max(0, shift_y), min(h, h + shift_y)
    y0_v = max(0, -shift_y)
    y1_v = y0_v + (y1_m - y0_m)
    ref_ov = main[y0_m:y1_m, shift_x:w] if side == "right" else main[y0_m:y1_m, :overlap_w]
    mov_ov = mov[y0_v:y1_v, :overlap_w] if side == "right" else mov[y0_v:y1_v, -shift_x:w]
    ov_mask = np.ones(ref_ov.shape[:2], dtype=bool)
    mov_adj = mov.copy()
    gains = negpy_core.compensation_gains(
        np.ascontiguousarray(ref_ov, dtype=np.float32),
        ov_mask,
        np.ascontiguousarray(mov_ov, dtype=np.float32),
        ov_mask,
        1000,
    )
    if gains is not None:
        mov_adj *= np.clip(np.asarray(gains, dtype=np.float32), 0.7, 1.4)[None, None, :]

    if shift_y != 0:
        shifted_mov = np.empty_like(mov_adj)
        if shift_y > 0:
            shifted_mov[:shift_y], shifted_mov[shift_y:] = mov_adj[0:1], mov_adj[: h - shift_y]
        else:
            shifted_mov[: h + shift_y], shifted_mov[h + shift_y :] = mov_adj[-shift_y:], mov_adj[-1:]
        mov_adj = shifted_mov

    min_extra = max(16, int(round(w * 0.025)))
    max_extra = min(abs(shift_x), max(min_extra + 8, int(round(w * max_extra_ratio))))
    feather = min(32, max(8, overlap_w // 12))
    alpha = np.linspace(0.0, 1.0, feather, dtype=np.float32)[None, :, None]

    if side == "right":
        extra_px = _detect_gap_outer_bound(mov_adj[:, overlap_w : overlap_w + max_extra], side="right", min_px=min_extra, max_px=max_extra)
        out_w = w + extra_px
        canvas = np.empty((h, out_w, 3), dtype=np.float32)
        canvas[:, : w - feather] = main[:, : w - feather]
        canvas[:, w - feather : w] = (1.0 - alpha) * main[:, w - feather : w] + alpha * mov_adj[:, overlap_w - feather : overlap_w]
        canvas[:, w:] = mov_adj[:, overlap_w : overlap_w + extra_px]
        main_x0 = 0
    else:
        raw_start = max(0, (-shift_x) - max_extra)
        extra_px = _detect_gap_outer_bound(mov_adj[:, raw_start : -shift_x], side="left", min_px=min_extra, max_px=max_extra)
        out_w = w + extra_px
        canvas = np.empty((h, out_w, 3), dtype=np.float32)
        src_start = (-shift_x) - extra_px
        canvas[:, :extra_px] = mov_adj[:, src_start : -shift_x]
        canvas[:, extra_px : extra_px + feather] = (1.0 - alpha) * mov_adj[:, -shift_x : -shift_x + feather] + alpha * main[:, :feather]
        canvas[:, extra_px + feather :] = main[:, feather:]
        main_x0 = extra_px

    py1, py2, px1, px2 = get_autocrop_coords(main, offset_px=0, scale_factor=1.0, target_ratio_str="3:2", mode=AutocropMode.IMAGE)
    pic_x1, pic_x2 = main_x0 + px1, main_x0 + px2
    picture_rect = (pic_x1 / out_w, py1 / h, pic_x2 / out_w, py2 / h)

    if side == "right":
        crop_x1, crop_x2 = pic_x1, max(pic_x2 + 4, out_w - 2)
        band = locate_red_imprint_band(canvas[py1:py2, pic_x2:crop_x2])
        if band is not None:
            crop_x2 = min(crop_x2, pic_x2 + band[1] + max(16, int(round((band[1] - band[0]) * 0.25))))
        imp_x1, imp_x2 = pic_x2, crop_x2
    else:
        crop_x1, crop_x2 = min(pic_x1 - 4, 2), pic_x2
        band = locate_red_imprint_band(canvas[py1:py2, crop_x1:pic_x1])
        if band is not None:
            crop_x1 = max(crop_x1, crop_x1 + band[0] - max(16, int(round((band[1] - band[0]) * 0.25))))
        imp_x1, imp_x2 = crop_x1, pic_x1

    crop_rect = (crop_x1 / out_w, py1 / h, crop_x2 / out_w, py2 / h)
    imprint_rect = (imp_x1 / out_w, py1 / h, imp_x2 / out_w, py2 / h)
    imprint_data = read_f6_imprint(canvas[py1:py2, imp_x1:imp_x2], ocr_runner=ocr_runner)
    return ImprintStitchResult(
        stitched_rgb=canvas,
        picture_rect=picture_rect,
        crop_rect=crop_rect,
        imprint_rect=imprint_rect,
        overlap_px=overlap_w,
        extra_px=extra_px,
        imprint_data=imprint_data,
    )


def _decode_capture_paths(paths: Sequence[str]) -> np.ndarray:
    from negpy.infrastructure.capture.raw_demosaic import linear_demosaic

    if len(paths) == 3:
        rgb = np.stack(
            [
                linear_demosaic(paths[0])[..., 0].astype(np.float32),
                linear_demosaic(paths[1])[..., 1].astype(np.float32),
                linear_demosaic(paths[2])[..., 2].astype(np.float32),
            ],
            axis=-1,
        )
    else:
        rgb = linear_demosaic(paths[0]).astype(np.float32)
    if float(rgb.max()) > 2.0:
        rgb /= 65535.0
    return rgb


def build_imprint_tiff_from_captures(
    main_paths: Sequence[str],
    imprint_paths: Sequence[str],
    out_path: str,
    *,
    side: str = "left",
    ocr_runner: Optional[Callable[[np.ndarray], str]] = None,
) -> ImprintStitchResult:
    """Decode centered + shifted captures, write a 16-bit linear imprint TIFF, and read EXIF."""
    result = stitch_frame_with_imprint(
        _decode_capture_paths(main_paths),
        _decode_capture_paths(imprint_paths),
        side=side,
        ocr_runner=ocr_runner,
    )
    u16 = np.round(np.clip(result.stitched_rgb, 0.0, 1.0) * 65535.0).astype(np.uint16)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    tifffile.imwrite(out_path, u16, photometric="rgb", compression="zlib", description="NegPy linear imprint negative")
    return result
