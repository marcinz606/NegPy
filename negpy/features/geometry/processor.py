from typing import Optional

from negpy.domain.interfaces import PipelineContext
from negpy.domain.types import ImageBuffer
from negpy.features.exposure.normalization import downsample_for_meters
from negpy.features.geometry.models import GeometryConfig
from negpy.kernel.image.logic import apply_geometry_orientation
from negpy.features.geometry.logic import (
    apply_fine_rotation,
    apply_keystone,
    apply_radial_distortion,
    crop_roi,
    is_warped,
    warp_window,
)


class GeometryProcessor:
    """
    Rotates and detects crop. The warps are bilinear, as detectors read them, or `sharp`, for a picture. `meter_size`
    also leaves the meters their bilinear frame, at most that long, in `context.metered`.
    """

    def __init__(self, config: GeometryConfig, sharp: bool = False, meter_size: Optional[int] = None):
        self.config = config
        self.sharp = sharp
        self.meter_size = meter_size

    def process(self, image: ImageBuffer, context: PipelineContext) -> ImageBuffer:
        img = image

        img = apply_geometry_orientation(img, self.config.rotation, self.config.flip_horizontal, self.config.flip_vertical)

        warped = is_warped(self.config)
        context.metered = downsample_for_meters(img, self.meter_size, self.config) if warped and self.meter_size is not None else None
        if self.sharp:
            img = warp_window(img, self.config)
        else:
            if self.config.fine_rotation != 0.0:
                img = apply_fine_rotation(img, self.config.fine_rotation)

            if self.config.distortion_k1 != 0.0:
                img = apply_radial_distortion(img, self.config.distortion_k1)

            # Last in the forward chain: a plane projectivity cannot be fitted to a frame that
            # still carries barrel distortion.
            img = apply_keystone(img, self.config.converge_v, self.config.converge_h)

        context.metrics["geometry_params"] = {
            "rotation": self.config.rotation,
            "fine_rotation": self.config.fine_rotation,
            "flip_horizontal": self.config.flip_horizontal,
            "flip_vertical": self.config.flip_vertical,
            "converge_v": self.config.converge_v,
            "converge_h": self.config.converge_h,
        }
        # Downstream coordinate mappers (retouch/local) need the same correction.
        context.metrics["distortion_k1"] = self.config.distortion_k1

        # Drawn or detected, the rect is already in crop_rect: ImageProcessor resolves
        # detection before the engines, never here.
        context.active_roi = crop_roi(self.config, img.shape[:2], context.scale_factor)

        context.metrics["active_roi"] = context.active_roi
        return img


class CropProcessor:
    """
    Executes final crop.
    """

    def __init__(self, config: GeometryConfig):
        self.config = config

    def process(self, image: ImageBuffer, context: PipelineContext) -> ImageBuffer:
        if context.active_roi:
            y1, y2, x1, x2 = context.active_roi
            return image[y1:y2, x1:x2]
        return image
