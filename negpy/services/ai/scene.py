"""What kind of scene a frame shows.

CLIP embeds the picture and a set of short prompts into one vector space, so the
picture can be matched against the prompts by their angle. The prompt vectors are
computed once and cached next to the model.

Two pieces of evidence decide a scene:

* the CLIP scores, which need a clear winner: a high score alone is not enough
  when the runner-up is close,
* the light of the picture, which confirms what CLIP is unsure about. A frame
  CLIP calls night but that is bright and neutral is not a night frame.

When the evidence disagrees the scene stays unknown. The panel says so instead of
guessing, because a portrait graded like a landscape looks wrong.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from negpy.kernel.system.config import APP_CONFIG
from negpy.kernel.system.logging import get_logger
from negpy.services.assets.semantic_model import MODEL_VERSION, ClipModel, clip_model_ready

logger = get_logger(__name__)

# The prompt sets, one per group. The groups are mutually exclusive.
PROMPT_GROUPS: Dict[str, List[Tuple[str, str]]] = {
    "location": [
        ("outdoor", "a photo taken outdoors"),
        ("indoor", "a photo taken indoors"),
    ],
    "theme": [
        ("landscape", "a landscape photograph of nature"),
        ("street", "an urban street photograph"),
        ("portrait", "a portrait photograph of a person"),
        ("closeup", "a close-up photograph of one subject"),
    ],
    "time": [
        ("daylight", "a photograph taken in daylight"),
        ("golden_hour", "a photograph taken outdoors at sunset or dusk"),
        ("night", "a photograph taken at night"),
    ],
}

# The cache file name. The model version is part of it, so a retired model never
# passes for the current one.
_CACHE_NAME = f"scene-prompts-{MODEL_VERSION}.json"

# A label needs this much score and this much lead over the runner-up.
MIN_CONFIDENCE = 0.55
MIN_MARGIN = 0.04

# The lower score a time-of-day label needs, because the light has to agree with it.
MIN_TIME_CONFIDENCE = 0.40
MIN_TIME_MARGIN = 0.02


@dataclass
class SceneLabel:
    """One scene label with the score behind it."""

    group: str
    id: str
    label: str
    confidence: float
    margin: float
    is_known: bool


@dataclass
class SceneAssessment:
    """The scene of a frame."""

    labels: List[SceneLabel] = field(default_factory=list)
    evidence: List[str] = field(default_factory=list)


@dataclass
class LightStats:
    """The light of the picture."""

    median_luma: float
    p95_luma: float
    bright_fraction: float
    dark_fraction: float
    warm_fraction: float
    upper_warm_fraction: float


def _cache_path() -> str:
    return os.path.join(APP_CONFIG.cache_dir, "ai", _CACHE_NAME)


def _embed_prompts(model: ClipModel) -> Dict[str, List[List[float]]]:
    """The prompt vectors of every group, computed once and cached."""
    path = _cache_path()
    if os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                cached = json.load(handle)
            if cached.get("model_version") == MODEL_VERSION:
                return cached["groups"]
        except (OSError, ValueError, KeyError):
            logger.warning("The scene prompt cache is unreadable; it will be rebuilt.")
    groups = {group: [model.embed_text(prompt).tolist() for _, prompt in prompts] for group, prompts in PROMPT_GROUPS.items()}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"model_version": MODEL_VERSION, "groups": groups}, handle)
    except OSError as error:
        logger.warning(f"Cannot write the scene prompt cache: {error}")
    return groups


def _softmax(logits: Sequence[float]) -> List[float]:
    largest = max(logits)
    exponentials = [float(np.exp(value - largest)) for value in logits]
    total = sum(exponentials) or 1.0
    return [value / total for value in exponentials]


def measure_light(image: np.ndarray) -> LightStats:
    """The light of a picture, read from the positive (not the negative)."""
    pixels = np.asarray(image, dtype=np.float32)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("needs an HxWx3 image")
    red = pixels[:, :, 0]
    green = pixels[:, :, 1]
    blue = pixels[:, :, 2]
    luma = 0.2126 * red + 0.7152 * green + 0.0722 * blue
    warm = (luma > 0.08) & (red > blue * 1.12) & (red > green * 1.02)
    upper_rows = max(1, pixels.shape[0] // 3)
    return LightStats(
        median_luma=float(np.median(luma)),
        p95_luma=float(np.percentile(luma, 95)),
        bright_fraction=float((luma > 0.75).mean()),
        dark_fraction=float((luma < 0.15).mean()),
        warm_fraction=float(warm.mean()),
        upper_warm_fraction=float(warm[:upper_rows].mean()),
    )


def _display_scene(identifier: str) -> str:
    return {
        "outdoor": "Outdoor",
        "indoor": "Indoor",
        "landscape": "Landscape",
        "street": "Street",
        "portrait": "Portrait",
        "closeup": "Close-up",
        "daylight": "Daylight",
        "golden_hour": "Golden hour",
        "night": "Night",
    }.get(identifier, identifier)


def _time_verdict(
    best_id: Optional[str],
    confidence: float,
    margin: float,
    stats: LightStats,
) -> Tuple[str, str, float, float, bool]:
    """The time of day the picture and the CLIP scores agree on."""
    if best_id is None:
        return "unknown", "Unknown", 0.0, 0.0, False
    if best_id == "night" and stats.median_luma < 0.25 and (stats.bright_fraction < 0.25 or stats.median_luma < 0.08):
        time_id = "night"
    elif best_id == "golden_hour" and stats.warm_fraction > 0.10 and stats.upper_warm_fraction > 0.08 and stats.median_luma > 0.08:
        time_id = "golden_hour"
    elif best_id == "daylight" and stats.median_luma > 0.18 and stats.bright_fraction > 0.02:
        time_id = "daylight"
    else:
        time_id = "unknown"
    known = time_id != "unknown" and confidence >= MIN_TIME_CONFIDENCE and margin >= MIN_TIME_MARGIN
    return time_id, _display_scene(time_id), confidence, margin, known


def _normalized(vector: Sequence[float]) -> np.ndarray:
    array = np.asarray(vector, dtype=np.float32)
    norm = float(np.sqrt((array * array).sum()))
    return array / max(norm, 1e-12)


def _as_image(image: np.ndarray):
    """The picture as a PIL image, which is what the CLIP model takes."""
    from PIL import Image

    pixels = np.asarray(image, dtype=np.float32)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("needs an HxWx3 image")
    clipped = np.clip(pixels * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(clipped, mode="RGB")


def assess(image: np.ndarray, model: Optional[ClipModel] = None) -> SceneAssessment:
    """The scene of a picture.

    `model` is the CLIP model; one is built when it is not given.
    """
    result = SceneAssessment()
    if not clip_model_ready():
        result.evidence.append("The CLIP model is not downloaded, so the scene is unknown.")
        return result
    if model is None:
        model = ClipModel()
    try:
        groups = _embed_prompts(model)
        embedding = model.embed_image(_as_image(image))
    except Exception as error:
        logger.warning(f"Scene recognition failed: {error}")
        result.evidence.append(f"Scene recognition failed: {error}")
        return result
    stats = measure_light(image)
    scores_by_group: Dict[str, List[Tuple[str, float]]] = {}
    for group, prompts in PROMPT_GROUPS.items():
        vectors = groups.get(group, [])
        if len(vectors) != len(prompts):
            continue
        logits = [100.0 * float(np.dot(embedding, _normalized(vector))) for vector in vectors]
        probabilities = _softmax(logits)
        identifiers = [identifier for identifier, _ in prompts]
        ranked = sorted(
            zip(identifiers, probabilities),
            key=lambda item: item[1],
            reverse=True,
        )
        scores_by_group[group] = ranked
    for group, ranked in scores_by_group.items():
        if group == "time" or not ranked:
            continue
        best_id, best_score = ranked[0]
        margin = best_score - (ranked[1][1] if len(ranked) > 1 else 0.0)
        known = best_score >= MIN_CONFIDENCE and margin >= MIN_MARGIN
        result.labels.append(
            SceneLabel(
                group=group,
                id=best_id if known else "unknown",
                label=_display_scene(best_id) if known else "Unknown",
                confidence=best_score,
                margin=margin,
                is_known=known,
            )
        )
        result.evidence.append(f"CLIP {group}: {best_id} {best_score:.3f}, ahead by {margin:.3f}")
    time_ranked = scores_by_group.get("time", [])
    if time_ranked:
        best_id, best_score = time_ranked[0]
        margin = best_score - (time_ranked[1][1] if len(time_ranked) > 1 else 0.0)
    else:
        best_id, best_score, margin = None, 0.0, 0.0
    time_id, time_label, confidence, time_margin, known = _time_verdict(best_id, best_score, margin, stats)
    result.labels.append(
        SceneLabel(
            group="time",
            id=time_id,
            label=time_label,
            confidence=confidence,
            margin=time_margin,
            is_known=known,
        )
    )
    result.evidence.append(
        "Light: median {:.3f} / p95 {:.3f} / bright {:.1f}% / dark {:.1f}% / warm {:.1f}%".format(
            stats.median_luma,
            stats.p95_luma,
            stats.bright_fraction * 100.0,
            stats.dark_fraction * 100.0,
            stats.warm_fraction * 100.0,
        )
    )
    return result
