from typing import TYPE_CHECKING, Optional

from negpy.features.hdr.models import hdr_active
from negpy.features.process.models import ProcessMode
from negpy.features.retouch.models import IR_ICE, IceSettings
from negpy.features.rgbscan.models import is_rgb_triplet
from negpy.features.stitch.models import stitch_active

if TYPE_CHECKING:
    from negpy.domain.models import WorkspaceConfig


_FILMS = {ProcessMode.C41: "negative", ProcessMode.BW: "mono", ProcessMode.E6: "positive"}


def ice_film(process_mode: str) -> str:
    return _FILMS[ProcessMode(process_mode)]


def ice_settings(config: "WorkspaceConfig") -> Optional[IceSettings]:
    """The ICE run the decode of *config* makes, or None. A composite takes the standard IR Removal."""
    ret = config.retouch
    if not ret.ir_dust_remove or ret.ir_engine != IR_ICE:
        return None
    if stitch_active(config.stitch) or hdr_active(config.hdr) or is_rgb_triplet(config.rgbscan):
        return None
    return IceSettings(ret.ice_threshold, ret.ice_fine, ice_film(config.process.process_mode))


def ice_token(ice: Optional[IceSettings]) -> str:
    return f"|ice{ice.threshold:.6g}-{int(ice.fine)}-{ice.film}" if ice else ""
