"""Bundled film-stock looks for Quick Process.

These are creative starting points, not film-stock identification: the look is applied
over the frame's existing conversion and never changes its Film Mode. Values are tuned
against NegPy's print pipeline, where a lower ISO-R grade is more contrast.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from negpy.domain.models import WorkspaceConfig


@dataclass(frozen=True)
class FilmLook:
    """One named stock look, with the config fields that define it."""

    id: str
    name: str
    subtitle: str
    fields: Mapping[str, Any]


# Keep the familiar names; the gear catalog's newer stock names are metadata, not the look.
FILM_LOOKS: tuple[FilmLook, ...] = (
    FilmLook(
        "portra-400",
        "Portra 400",
        "Kodak · warm, soft, skin-friendly",
        {
            "paper_profile": "kodak_portra_endura",
            "grade": 125.0,
            "saturation": 0.96,
            "shadow_density": -0.04,
            "wb_yellow": 0.06,
            "dye_separation": 0.98,
        },
    ),
    FilmLook(
        "gold-200",
        "Gold 200",
        "Kodak · golden consumer color",
        {
            "paper_profile": "kodak_endura",
            "grade": 115.0,
            "saturation": 1.08,
            "shadow_density": -0.03,
            "highlight_density": 0.02,
            "wb_yellow": 0.18,
            "wb_magenta": 0.04,
            "dye_separation": 1.05,
        },
    ),
    FilmLook(
        "ektar-100",
        "Ektar 100",
        "Kodak · vivid, clean, high saturation",
        {
            "paper_profile": "kodak_supra_endura",
            "grade": 100.0,
            "saturation": 1.25,
            "shadow_density": 0.02,
            "highlight_density": 0.02,
            "wb_cyan": 0.03,
            "dye_separation": 1.15,
        },
    ),
    FilmLook(
        "colorplus-200",
        "ColorPlus 200",
        "Kodak · warm, relaxed, nostalgic",
        {
            "paper_profile": "kodak_endura",
            "grade": 120.0,
            "saturation": 1.0,
            "shadow_density": -0.05,
            "highlight_density": 0.02,
            "wb_yellow": 0.12,
            "diffusion": 0.04,
        },
    ),
    FilmLook(
        "ultramax-400",
        "UltraMax 400",
        "Kodak · punchy, warm all-rounder",
        {
            "paper_profile": "kodak_supra_endura",
            "grade": 110.0,
            "saturation": 1.12,
            "shadow_density": -0.02,
            "wb_yellow": 0.12,
            "dye_separation": 1.08,
        },
    ),
    FilmLook(
        "superia-400",
        "Superia X-TRA 400",
        "Fujifilm · cool greens, vivid color",
        {
            "paper_profile": "fuji_crystal",
            "grade": 108.0,
            "saturation": 1.12,
            "wb_cyan": 0.07,
            "wb_magenta": 0.03,
            "dye_separation": 1.05,
        },
    ),
    FilmLook(
        "pro-400h",
        "Pro 400H",
        "Fujifilm · pastel, airy, cool-toned",
        {
            "paper_profile": "fuji_crystal",
            "grade": 125.0,
            "saturation": 0.92,
            "shadow_density": -0.06,
            "highlight_density": -0.04,
            "wb_cyan": 0.10,
            "wb_magenta": 0.05,
            "diffusion": 0.05,
        },
    ),
    FilmLook(
        "cinestill-800t",
        "CineStill 800T",
        "CineStill · tungsten blue, glowing halation",
        {
            "paper_profile": "kodak_supra_endura",
            "grade": 110.0,
            "saturation": 1.05,
            "shadow_density": -0.03,
            "wb_cyan": 0.30,
            "wb_magenta": 0.10,
            "dye_separation": 1.05,
            "halation_strength": 0.65,
            "glow_amount": 0.15,
        },
    ),
    FilmLook(
        "vision3-500t",
        "Vision3 500T",
        "Kodak · cinematic tungsten, soft halation",
        {
            "paper_profile": "kodak_supra_endura",
            "grade": 112.0,
            "saturation": 1.05,
            "wb_cyan": 0.24,
            "wb_magenta": 0.08,
            "dye_separation": 1.05,
            "halation_strength": 0.5,
            "glow_amount": 0.10,
        },
    ),
    FilmLook(
        "velvia-50",
        "Velvia 50",
        "Fujifilm · deep color, high contrast",
        {
            "paper_profile": "neutral",
            "grade": 95.0,
            "saturation": 1.35,
            "shadow_density": 0.03,
            "highlight_density": 0.02,
            "dye_separation": 1.2,
        },
    ),
    FilmLook(
        "provia-100f",
        "Provia 100F",
        "Fujifilm · neutral, crisp slide color",
        {
            "paper_profile": "neutral",
            "grade": 105.0,
            "saturation": 1.15,
            "wb_cyan": 0.03,
            "dye_separation": 1.08,
        },
    ),
    FilmLook(
        "ektachrome-e100",
        "Ektachrome E100",
        "Kodak · clean, balanced, modern slide",
        {
            "paper_profile": "neutral",
            "grade": 100.0,
            "saturation": 1.10,
            "wb_cyan": 0.04,
            "dye_separation": 1.05,
            "highlight_density": 0.02,
        },
    ),
    FilmLook(
        "tri-x-400",
        "Tri-X 400",
        "Kodak · contrasty black-and-white",
        {
            "paper_profile": "ilford_fb_classic",
            "grade": 95.0,
            "saturation": 0.0,
            "shadow_density": 0.03,
            "contrast_mask_strength": 0.1,
            "skin_protection": 0.0,
        },
    ),
    FilmLook(
        "hp5-plus-400",
        "HP5 Plus 400",
        "Ilford · softer, versatile black-and-white",
        {
            "paper_profile": "ilford_mg_rc",
            "grade": 108.0,
            "saturation": 0.0,
            "shadow_density": -0.03,
            "diffusion": 0.03,
            "skin_protection": 0.0,
        },
    ),
)


def build_look_config(look: FilmLook) -> WorkspaceConfig:
    """The look over the defaults used for the look-layer fields it stores."""
    data = WorkspaceConfig().to_dict()
    data.update(look.fields)
    return WorkspaceConfig.from_flat_dict(data)
