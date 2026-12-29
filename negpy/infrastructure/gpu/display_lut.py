"""The working-space → display LUT as a GPU texture, for every pass that puts a print on the screen."""

from typing import Any, Optional, Tuple

import numpy as np
import wgpu  # type: ignore

from negpy.infrastructure.display.icc_lut import DEFAULT_LUT_SIZE


def display_lut_texture(device: Any, lut: Optional[np.ndarray]) -> Tuple[Any, int]:
    """The texture with its grid size; None uploads an identity, which passes colors through.

    Stored as rgba16float: 8-bit texels would quantize the proof away, and f32 is not filterable in
    core WebGPU.
    """
    if lut is None:
        # Identity ramp: texel value == its normalized coordinate.
        axis = np.linspace(0.0, 1.0, DEFAULT_LUT_SIZE, dtype=np.float32)
        lut = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    n = lut.shape[0]
    # Reordered to (b, g, r, c), so the fastest data axis (r) maps to texture width.
    rgba = np.ones((n, n, n, 4), dtype=np.float16)
    rgba[..., :3] = lut.transpose(2, 1, 0, 3)
    texture = device.create_texture(
        size=(n, n, n),
        dimension=wgpu.TextureDimension.d3,
        format=wgpu.TextureFormat.rgba16float,
        usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
    )
    device.queue.write_texture({"texture": texture}, rgba, {"bytes_per_row": n * 8, "rows_per_image": n}, (n, n, n))
    return texture, n
