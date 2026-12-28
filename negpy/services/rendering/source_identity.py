"""Identity of an assembled source buffer.

Two configs with the same `source_token` decode to the same pixels, before any pipeline
stage runs. That makes it the one thing every source cache is keyed on, and the one test
for whether a config change needs a re-decode or only a re-render.

Source assembly happens in more than one place (the full-res decode, the export path, the
preview service), and each used to build its own cache key by hand. A key that forgot a
field served the previous buffer for a setting the user had just changed.
"""

import re

from negpy.domain.models import WorkspaceConfig
from negpy.features.flatfield.logic import flatfield_token
from negpy.features.hdr.models import hdr_token
from negpy.features.process.logic import (
    demosaic_token,
    effective_highlight_reconstruction,
    effective_linear_raw,
    highlight_reconstruction_bakes_wb,
)
from negpy.features.process.path import positive_decode
from negpy.features.rgbscan.logic import rgbscan_token
from negpy.features.stitch.models import stitch_token
from negpy.services.rendering.ice import ice_settings, ice_token
from negpy.services.rendering.lens import lens_decode_token, metadata_lens_corrections


def source_token(config: WorkspaceConfig) -> str:
    """What the decode reads, folded into one string."""
    parts = [
        # Decides use_camera_wb, so it changes the decoded numbers themselves.
        f"|lr{int(effective_linear_raw(config.process))}",
        # Reconstruction level, resolved through the same gate the decode reads — changes
        # the decoded numbers on a slide's blown highlights.
        f"|hr{effective_highlight_reconstruction(config.process)}",
        # Whether that reconstruction bakes real white balance into the decode instead of
        # folding it downstream — changes the decoded numbers too, see should_fold_camera_wb.
        f"|hrwb{int(highlight_reconstruction_bakes_wb(config.process))}",
        # Preview only: folding the export choice in would re-decode the open frame whenever
        # an export setting moved.
        demosaic_token(config.process.demosaic_preview),
        rgbscan_token(config.rgbscan),
        stitch_token(config.stitch),
        hdr_token(config.hdr),
        lens_decode_token(metadata_lens_corrections(config), config.flatfield),
        ice_token(ice_settings(config)),
    ]
    if decode := positive_decode(config.process):
        # A Positive TIFF decodes by its Source Encoding instead.
        parts.append(f"|pd{decode}")
    if config.stitch.stitch_enabled:
        # Stitch flat-fields each part before assembly; embedded lens mode carries this
        # dependency in lens_decode_token. Other frames flat-field at render time.
        parts.append(flatfield_token(config.flatfield))
    return "".join(parts)


def size_token(width: int, height: int) -> str:
    return f"|res{width}x{height}"


def without_size(source_key: str) -> str:
    """`source_key` for what does not depend on the resolution, as a normalized rect."""
    return re.sub(r"\|res\d+x\d+", "", source_key)
