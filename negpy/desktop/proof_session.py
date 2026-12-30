"""The proof view while it is open. Session state only: the edit itself follows the center."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from PyQt6.QtGui import QImage

from negpy.features.exposure.models import ExposureConfig
from negpy.features.pickbetter.models import PickBetterProgress
from negpy.features.proof.logic import MEDIUM, ProofCell, ProofKind


@dataclass
class ProofSession:
    kind: ProofKind
    step: int = MEDIUM
    region: int = 0  # Ring-around: 0 global, 1 shadows, 2 highlights
    progress: Optional[PickBetterProgress] = None
    title: str = ""  # Pick Better: the round and its control
    order: Tuple[str, ...] = ()  # Paper Test Strip: the papers as the user put them; empty for the groups of the list
    cells: List[ProofCell] = field(default_factory=list)
    # Each picture in the colors of `display`, then its halves as far as they were needed.
    frames: Dict[ExposureConfig, List[QImage]] = field(default_factory=dict)
    display: Optional[tuple] = None  # AppController.display_transform_params
    # (exposure, progress, order) before each pick, and before each new order.
    picks: List[Tuple[ExposureConfig, Optional[PickBetterProgress], Tuple[str, ...]]] = field(default_factory=list)

    def frame(self, index: int) -> Optional[List[QImage]]:
        return self.frames.get(self.cells[index].exposure) if 0 <= index < len(self.cells) else None

    @property
    def up(self) -> bool:
        """True once the center has a picture, so the view can take the canvas."""
        return self.frame(0) is not None
