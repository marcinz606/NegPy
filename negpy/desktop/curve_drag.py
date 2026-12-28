"""A drag on the Curve chart: which Tone slider moves the tone it holds, and to what value."""

from dataclasses import dataclass, replace
from typing import Any, Mapping, Tuple

import numpy as np

from negpy.desktop.auto_sliders import stored_value
from negpy.domain.models import WorkspaceConfig
from negpy.features.exposure.analysis import zone_of_encoded
from negpy.features.exposure.bw_filter import printed_exposure
from negpy.features.exposure.placement import predicted_zone

# Zones 0 to II and VII to X, where Shadows and Highlights Density have their weight.
_SHADOWS_BELOW = 2.5
_HIGHLIGHTS_FROM = 6.5
_STEPS = 61


def drag_field(zone: float) -> str:
    """The exposure field that moves a tone printed in `zone`."""
    if zone < _SHADOWS_BELOW:
        return "shadow_density"
    return "highlight_density" if zone >= _HIGHLIGHTS_FROM else "density"


@dataclass(frozen=True)
class CurveDrag:
    """The zone the held tone prints in at each value of one slider, measured once per drag."""

    values: np.ndarray
    zones: np.ndarray

    def value_at(self, tone: float) -> float:
        """The slider value that prints the held tone at `tone` (0..1 encoded), or the nearest end."""
        return float(np.interp(float(zone_of_encoded(tone)), self.zones[::-1], self.values[::-1]))


def held_zone(config: WorkspaceConfig, metrics: Mapping[str, Any], val: float) -> float:
    return predicted_zone(printed_exposure(config.process, config.exposure), config.process.process_mode, metrics, val)


def measure_drag(
    config: WorkspaceConfig, meters: Mapping[str, Any], metrics: Mapping[str, Any], field: str, val: float, limits: Tuple[float, float]
) -> CurveDrag:
    """`val` is the held tone's normalized log value, `limits` the slider's range in shown values."""
    values = np.linspace(*limits, _STEPS)
    zones = [
        held_zone(
            replace(config, exposure=replace(config.exposure, **{field: stored_value(config, meters, field, float(v))})), metrics, val
        )
        for v in values
    ]
    # Auto Grade's Highlight Hold can turn the response back for a few steps; np.interp needs one direction.
    return CurveDrag(values, np.minimum.accumulate(zones))
