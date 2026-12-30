"""
Negative statistics for the Analysis panel.

Pure presentation logic: turns the metrics already measured every render
(density range, metered anchor, histogram clipping) into read-out rows.
No pipeline math here — just formatting.

Densities are *relative* (normalized decode), meaningful for contrast and across
a roll, not absolute scanner D.
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

from negpy.features.exposure.models import EXPOSURE_CONSTANTS
from negpy.kernel.system.i18n import mark, tr

_CLIP_WARN = 0.01  # >1% of a channel clipped flags a warning
_REPAIR_WARN = 0.05  # a route rewriting >5% of the scan is repairing the picture, not the dust
_GAMUT_WARN = 0.02  # >2% unprintable is worth a look before you print

# Negative character: measured range vs default_grade_range().
_DIAG_FLAT = 0.80
_DIAG_CONTRASTY = 1.25

_EMPTY = "—"


@dataclass(frozen=True)
class StatRow:
    """One labelled read-out row."""

    name: str
    value: str
    warn: bool = False
    detail: str = ""  # lines the row's hover adds under its fixed explanation
    per_channel: bool = False  # the value is R · G · B, which the read-out colors per channel
    label: str = ""  # its name on the line of facts, translated; empty names it by `name`
    short_label: str = ""  # that name in a narrow panel, where empty leaves the value alone


_LOG10_2 = 0.30103  # one stop in log10-density


_NO_BASE = mark(
    "Dmax, Dmed and Dmin need a film base. Click the clear rebate with the Film Base tool; without one, the base is read from the rebate when the scan shows a film edge."
)
_SOURCE = {
    "picked": mark("Above the film base set with the Film Base tool"),
    "read": mark("Above the clear base read from the rebate"),
}
_READ_CAVEAT = mark("The rebate reader can take bare light or a neighbor frame for the base; the Film Base tool pins it.")
_DENSITY_EXPLAINED = mark(
    "Dmin and Dmax are the bounds the frame is normalized with, before the White and Black Point trims "
    "(the roll's under Roll Analysis); Dmed is the metered median. A Dmin below zero means the metered area "
    "holds something thinner than the base: bare light through a perforation or past the film's edge. "
    "An estimate from the scan: flare reads dense areas low."
)
_NEGATIVE_WORDS = {
    "Flat": (mark("Flat negative."), mark("Flat negative"), mark("Flat")),
    "Contrasty": (mark("Contrasty negative."), mark("Contrasty negative"), mark("Contrasty")),
    "Normal": (mark("Normal negative."), mark("Normal negative"), mark("Normal")),
}
_REPAIR_LABELS = (mark("IR"), mark("dust"), mark("painted"))


def _density_detail(density_above_base: Optional[Tuple[float, float, float]], base_source: str) -> str:
    if density_above_base is None:
        return tr(_NO_BASE)
    dmin, dmed, dmax = (float(v) for v in density_above_base)
    return (
        f"{tr(_SOURCE.get(base_source, _SOURCE['read']))}: Dmax {dmax:.2f} · Dmed {dmed:.2f} · Dmin {dmin:.2f}. "
        + tr(_DENSITY_EXPLAINED)
        + (" " + tr(_READ_CAVEAT) if base_source != "picked" else "")
    )


def _negative_row(
    norm_density_range: Optional[float], density_above_base: Optional[Tuple[float, float, float]] = None, base_source: str = ""
) -> StatRow:
    detail = _density_detail(density_above_base, base_source)
    if not norm_density_range:
        return StatRow("Negative", _EMPTY, detail=detail)
    from negpy.features.exposure.logic import default_grade_range

    ratio = float(norm_density_range) / default_grade_range()
    word = "Flat" if ratio < _DIAG_FLAT else "Contrasty" if ratio > _DIAG_CONTRASTY else "Normal"
    sentence, label, short = (tr(text) for text in _NEGATIVE_WORDS[word])
    return StatRow("Negative", f"Δ{float(norm_density_range):.2f}", detail=f"{sentence} {detail}", label=label, short_label=short)


def _exposure_row(metered_anchor: Optional[float], norm_density_range: Optional[float], assumed_anchor: Optional[float] = None) -> StatRow:
    if metered_anchor is None or not norm_density_range:
        return StatRow("Exposure", _EMPTY, label=tr("Midtones"))
    dev = float(metered_anchor) - float(EXPOSURE_CONSTANTS["assumed_anchor"] if assumed_anchor is None else assumed_anchor)
    # Express the midtone offset as stops, scaling the normalized deviation by the negative's
    # density range. Positive is brighter (high-key). Approximate.
    ev = dev * float(norm_density_range) / _LOG10_2
    return StatRow("Exposure", f"{ev:+.1f} EV", label=tr("Midtones"))


def _lost_row(name: str, share: Optional[float]) -> StatRow:
    if share is None:
        return StatRow(name, _EMPTY, short_label=tr(name))
    percent = share * 100
    text = f"{percent:.0f}%" if percent >= 10 or percent < 0.05 else f"{percent:.1f}%"
    return StatRow(name, text, warn=share > _CLIP_WARN, short_label=tr(name))


def clipping_row(clip_low: Optional[float], clip_high: Optional[float], compact: bool = False, proofed: bool = False) -> StatRow:
    """The Clipping row: worst-channel shares at the black and white ends, warning above 1%.
    `compact` drops the Sh and Hi names into the hover, for the Analysis read-out. `proofed`:
    the ends are the proofed paper's black and white, which the hover says."""
    if clip_low is None or clip_high is None:
        return StatRow("Clipping", _EMPTY)
    lo, hi = float(clip_low), float(clip_high)
    warn = lo > _CLIP_WARN or hi > _CLIP_WARN
    proof_line = tr("Measured at the black and white of the proofed paper") if proofed else ""
    if compact:
        detail = tr("Shadows {lo}% · highlights {hi}%", lo=f"{lo * 100:.1f}", hi=f"{hi * 100:.1f}")
        return StatRow(
            "Clipping",
            f"{lo * 100:.1f} · {hi * 100:.1f}%",
            warn=warn,
            detail=f"{detail}\n{proof_line}" if proof_line else detail,
        )
    return StatRow("Clipping", tr("Sh {lo}% · Hi {hi}%", lo=f"{lo * 100:.1f}", hi=f"{hi * 100:.1f}"), warn=warn, detail=proof_line)


def _scan_clip_row(scan_clip: Optional[Tuple[float, float, float]]) -> StatRow:
    if scan_clip is None:
        return StatRow("Scan clip", _EMPTY)
    r, g, b = (float(v) for v in scan_clip)
    warn = max(r, g, b) > float(EXPOSURE_CONSTANTS["scan_clip_warn"])
    return StatRow(
        "Scan clip",
        f"{r * 100:.1f} · {g * 100:.1f} · {b * 100:.1f}%",
        warn=warn,
        detail=tr("Red {r}% · green {g}% · blue {b}%", r=f"{r * 100:.1f}", g=f"{g * 100:.1f}", b=f"{b * 100:.1f}"),
        per_channel=True,
    )


def _repair_row(repair: Optional[Tuple[float, float, float]]) -> StatRow:
    if repair is None:
        return StatRow("Repair", _EMPTY)
    parts = [f"{tr(label)} {frac * 100:.2f}%" for label, frac in zip(_REPAIR_LABELS, repair) if frac > 0.0]
    if not parts:
        return StatRow("Repair", tr("none"))
    return StatRow("Repair", " · ".join(parts), warn=max(repair) > _REPAIR_WARN)


def _gamut_row(gamut: Optional[float]) -> StatRow:
    """Blank when nothing is being proofed: with no output profile there is no gamut to be
    outside of."""
    if gamut is None:
        return StatRow("Gamut", _EMPTY)
    return StatRow("Gamut", f"{gamut * 100:.1f}%", warn=gamut > _GAMUT_WARN)


# The rows the Analysis card shows on its line of facts; the others are behind its fold.
FACT_ROWS = 4


def negative_statistics(
    norm_density_range: Optional[float],
    metered_anchor: Optional[float],
    clip_low: Optional[float],
    clip_high: Optional[float],
    scan_clip: Optional[Tuple[float, float, float]] = None,
    repair: Optional[Tuple[float, float, float]] = None,
    gamut: Optional[float] = None,
    density_above_base: Optional[Tuple[float, float, float]] = None,
    base_source: str = "",
    clip_proofed: bool = False,
    lost: Optional[Tuple[float, float]] = None,
    assumed_anchor: Optional[float] = None,
) -> List[StatRow]:
    """
    Negative read-out, in display order. Every row is always present, so the
    panel height stays fixed. `scan_clip` is the per-channel sensor-white clipped
    fraction of the source scan. `repair` is the (IR, dust, painted) share each
    repair route rewrote. `gamut` is the share the proofed output profile cannot print.
    `density_above_base` is (Dmin, Dmed, Dmax) above the clear base, for the Negative row's hover;
    `base_source` says whether that base was "picked" with the Film Base tool or "read" from the rebate.
    `clip_proofed`: the clipping shares are the proofed print's (Proof Scopes).
    `lost` is the (black, white) share of the negative that prints with no detail.
    `assumed_anchor` is the reference tone the anchor was metered against, a new negative's by default.
    """
    return [
        _negative_row(norm_density_range, density_above_base, base_source),
        _exposure_row(metered_anchor, norm_density_range, assumed_anchor),
        _lost_row(mark("Black"), None if lost is None else lost[0]),
        _lost_row(mark("White"), None if lost is None else lost[1]),
        clipping_row(clip_low, clip_high, compact=True, proofed=clip_proofed),
        _scan_clip_row(scan_clip),
        _repair_row(repair),
        _gamut_row(gamut),
    ]
