"""The numbers the Digital control names show. An edit always stores the darkroom value, so the two
sets of names share every edit, preset and shortcut step."""

from dataclasses import dataclass

from negpy.kernel.system.i18n import digital_names


@dataclass(frozen=True)
class ShownScale:
    zero: float  # the stored value that shows as 0
    unit: float  # the stored change of each shown 1; negative where the two run opposite ways
    decimals: int = 0
    step: float = 1.0  # one step of the slider, in shown units
    key_step: float = 1.0  # one press of the shortcut, in shown units
    suffix: str = ""

    def shown(self, stored: float) -> float:
        return round((stored - self.zero) / self.unit, self.decimals) + 0.0  # no -0

    def stored(self, shown: float) -> float:
        return round(self.zero + shown * self.unit, 6)

    def stored_step(self, shown: float) -> float:
        return round(shown * abs(self.unit), 6)

    def shown_step(self, stored: float) -> float:
        return stored / abs(self.unit)

    def text(self, stored: float, signed: bool = False) -> str:
        shown = self.shown(stored)
        return f"{shown:{'+' if signed and shown else ''}.{self.decimals}f}"


_DENSITY = ShownScale(1.0, -1.0, 2, 0.01, 0.01)
_ZONE_DENSITY = ShownScale(0.0, -0.01)
_GRADE = ShownScale(115.0, -0.65, key_step=10.0)
_GRADE_TRIM = ShownScale(0.0, -0.3)
_ZONE_GRADE = ShownScale(0.0, -0.5)
_POINT = ShownScale(0.0, 0.005)
_SHARE = ShownScale(0.0, 0.01)
_CHANNELS = ("red", "green", "blue")

_SCALES: dict[str, ShownScale] = {
    "density": _DENSITY,
    "shadow_density": _ZONE_DENSITY,
    "highlight_density": _ZONE_DENSITY,
    "grade": _GRADE,
    "shadow_grade": _ZONE_GRADE,
    "highlight_grade": _ZONE_GRADE,
    "white_point_offset": _POINT,
    "black_point_offset": _POINT,
    "contrast_mask_strength": _SHARE,
    "preflash": _SHARE,
    "diffusion": ShownScale(0.0, 0.01, key_step=2.0),
    "vignette_stops": ShownScale(0.0, -1.0, 2, 0.01, 0.01, " st"),
    # A Dodge & Burn mask's own.
    "mask_grade": ShownScale(0.0, -0.4, step=5.0),
    "mask_flash": _SHARE,
}
for _ch in _CHANNELS:
    _SCALES[f"grade_trim_{_ch}"] = _GRADE_TRIM
    for _field in ("shadow_grade", "highlight_grade"):
        _SCALES[f"{_field}_trim_{_ch}"] = _ZONE_GRADE
    for _field in ("white_point", "black_point"):
        _SCALES[f"{_field}_trim_{_ch}"] = _POINT


def shown_scale(field: str) -> ShownScale | None:
    """How *field* shows under the chosen names; None shows it as stored."""
    return _SCALES.get(field) if digital_names() else None


def shown_text(field: str, stored: float, spec: str) -> str:
    """*stored* as the sliders show it: in *spec* where the names keep the stored number."""
    scale = shown_scale(field)
    return format(stored, spec) if scale is None else scale.text(stored, signed=spec.startswith("+"))


def as_shown(field: str, stored: float, decimals: int) -> float:
    """*stored* rounded to what its slider shows: to *decimals* where the names keep the stored number."""
    scale = shown_scale(field)
    return round(stored, decimals) if scale is None else scale.stored(scale.shown(stored))


def shown_change(field: str, change: float) -> float:
    """A stored change of *field*, in shown units. A change too small for the shown digits gets one more."""
    scale = shown_scale(field)
    if scale is None:
        return change
    shown = change / scale.unit
    return (round(shown, scale.decimals) or round(shown, scale.decimals + 1)) + 0.0
