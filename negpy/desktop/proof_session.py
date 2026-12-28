"""The proof view while it is open. Session state only: the edit itself follows the center."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from negpy.features.exposure.models import ExposureConfig
from negpy.features.pickbetter.models import PickBetterProgress
from negpy.features.proof.logic import MEDIUM, ProofCell, ProofKind


@dataclass
class ProofSession:
    kind: ProofKind
    step: int = MEDIUM
    region: int = 0  # Ring-around: 0 global, 1 shadows, 2 highlights
    papers: Tuple[str, ...] = ()  # print stocks by cell, the center first
    progress: Optional[PickBetterProgress] = None
    title: str = ""  # Pick Better: the round and its control
    cells: List[ProofCell] = field(default_factory=list)
    frames: Dict[ExposureConfig, np.ndarray] = field(default_factory=dict)
    # (exposure, papers, progress) before each pick.
    picks: List[Tuple[ExposureConfig, Tuple[str, ...], Optional[PickBetterProgress]]] = field(default_factory=list)

    def frame(self, index: int) -> Optional[np.ndarray]:
        return self.frames.get(self.cells[index].exposure) if 0 <= index < len(self.cells) else None

    @property
    def up(self) -> bool:
        """True once the center has a picture, so the view can take the canvas."""
        return self.frame(0) is not None
