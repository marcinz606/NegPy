"""Draws the sharp parts of the photo over the soft one, pixel for pixel where it was printed for this zoom. A
comparison has parts on each side of its divider."""

import math
import struct
from typing import Any, List, Optional, Sequence, Tuple

import wgpu  # type: ignore

_SHADER = """
struct Layer {
    at: vec4<f32>,    // x, y, width, height on the canvas, in its pixels
    size: vec4<f32>,  // xy: the canvas, z: LUT grid size, w: 1 when a texel is a pixel, 2 for the scan's own pixels
    cut: vec4<f32>,   // left, top, right, bottom: the pixels of the canvas left out at each edge
};
@group(0) @binding(0) var<uniform> layer: Layer;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var lut_tex: texture_3d<f32>;
@group(0) @binding(3) var lut_samp: sampler;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let corner = vec2<f32>(f32(i & 1u), f32(i >> 1u));
    let px = layer.at.xy + layer.cut.xy + corner * (layer.at.zw - layer.cut.xy - layer.cut.zw);
    return vec4<f32>(px.x / layer.size.x * 2.0 - 1.0, 1.0 - px.y / layer.size.y * 2.0, 0.0, 1.0);
}

fn cubic(v: f32) -> f32 {
    let x = abs(v);
    if (x < 1.0) { return 1.5 * x * x * x - 2.5 * x * x + 1.0; }
    if (x < 2.0) { return -0.5 * x * x * x + 2.5 * x * x - 4.0 * x + 2.0; }
    return 0.0;
}

fn tent(v: f32) -> f32 {
    return max(0.0, 1.0 - abs(v));
}

// A square texel, `zoom` pixels wide, with edges one pixel soft.
fn square(v: f32, zoom: f32) -> f32 {
    return clamp((0.5 - abs(v)) * zoom + 0.5, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(tex));
    var col = vec3<f32>(0.0);
    if (layer.size.w == 1.0) {
        col = textureLoad(tex, clamp(vec2<i32>(floor(pos.xy - layer.at.xy)), vec2<i32>(0), dims - 1), 0).rgb;
    } else {
        let zoom = layer.at.z / f32(dims.x);
        // Far enlarged, the pixels of the scan show as they are.
        let squares = select(0.0, smoothstep(3.0, 5.0, zoom), layer.size.w > 1.5);
        let p = (pos.xy - layer.at.xy) / layer.at.zw * vec2<f32>(dims) - 0.5;
        let base = floor(p);
        for (var y = -1; y <= 2; y++) {
            for (var x = -1; x <= 2; x++) {
                let o = vec2<f32>(f32(x), f32(y));
                let d = o - (p - base);
                let smooth_w = select(tent(d.x) * tent(d.y), cubic(d.x) * cubic(d.y), zoom >= 1.0);
                let w = mix(smooth_w, square(d.x, zoom) * square(d.y, zoom), squares);
                col += textureLoad(tex, clamp(vec2<i32>(base + o), vec2<i32>(0), dims - 1), 0).rgb * w;
            }
        }
    }
    let n = layer.size.z;
    let at = (0.5 + clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)) * (n - 1.0)) / n;
    return vec4<f32>(textureSampleLevel(lut_tex, lut_samp, at, 0.0).rgb, 1.0);
}
"""

# A part printed for this zoom comes out this close to a texel per pixel.
_SAME_SIZE = 0.001


Rect = Tuple[float, float, float, float]  # x, y, width, height


def same_size(rect: Rect, size: Tuple[int, int]) -> bool:
    """Whether a part was printed for its size on the canvas."""
    return all(abs(a - b) <= max(1.0, _SAME_SIZE * b) for a, b in zip(rect[2:], size))


def snapped(
    rect: Rect, size: Tuple[int, int], middle: Tuple[float, float], beside: Optional[Tuple[Rect, Rect]] = None
) -> Tuple[Rect, bool]:
    """The rect on the canvas, moved to whole pixels where the part has their size, and whether it was. The difference
    in size adds up from part to part, so it starts from the `middle` of the canvas. `beside`: the rect of another part,
    and where that went. Where both are of one print, this one keeps its distance to it: rounded each by itself, they
    could end up a pixel apart."""
    (x, y, w, h), (tw, th) = rect, size
    if not same_size(rect, size):
        return rect, False
    if beside is None or not math.isclose(w / tw, beside[0][2] / beside[1][2], rel_tol=1e-6):
        mx, my = middle
        return (float(round(mx + (x - mx) * tw / w)), float(round(my + (y - my) * th / h)), float(tw), float(th)), True
    (from_x, from_y, _w, _h), (to_x, to_y, _tw, _th) = beside
    return (to_x + round((x - from_x) * tw / w), to_y + round((y - from_y) * th / h), float(tw), float(th)), True


Edges = Tuple[int, int, int, int]  # left, top, right, bottom


def outside(gaps: Sequence[Edges], area: Edges) -> List[Edges]:
    """`area` without `gaps`, in rectangles."""
    rest = [area]
    for a, b, c, d in gaps:
        cut = []
        for left, top, right, bottom in rest:
            y0, y1 = min(max(b, top), bottom), max(min(d, bottom), top)
            if a >= right or c <= left or y0 >= y1:
                cut.append((left, top, right, bottom))
                continue
            cut += [(left, top, right, y0), (left, y1, right, bottom), (left, y0, max(a, left), y1), (min(c, right), y0, right, y1)]
        rest = [r for r in cut if r[0] < r[2] and r[1] < r[3]]
    return rest


class SharpLayer:
    def __init__(self, device: Any, target_format: str) -> None:
        self._device = device
        self._uniforms: List[Any] = []  # a buffer for each part
        self._draws: List[Tuple[Any, List[Tuple[int, int, int, int]]]] = []  # bind group, the pixels it may touch
        shader = device.create_shader_module(code=_SHADER)
        self._pipeline = device.create_render_pipeline(
            layout="auto",
            vertex={"module": shader, "entry_point": "vs_main"},
            primitive={"topology": wgpu.PrimitiveTopology.triangle_strip, "strip_index_format": wgpu.IndexFormat.uint32},
            fragment={"module": shader, "entry_point": "fs_main", "targets": [{"format": target_format}]},
        )

    def prepare(
        self,
        parts: Sequence[Sequence[Tuple[Any, Tuple[float, float, float, float], Tuple[int, int, int, int], bool]]],
        divider: int,
        canvas: Tuple[int, int],
        lut: Tuple[Any, Any, int],
        gaps: Sequence[Edges] = (),
    ) -> None:
        """Set up the next draw. `parts`: those of the edit, from the column `divider` on, and those of the other print,
        up to it. Each is (texture, rect on the canvas, its pixels left out at each edge, whether they are the scan's own).
        Those of the edit leave `gaps` of the canvas free."""
        (width, height), (lut_view, lut_sampler, lut_n) = canvas, lut
        divider = min(max(divider, 0), width)
        self._draws = []
        for side, (left, right), free in zip(parts, ((divider, width), (0, divider)), (gaps, ())):
            areas = [(x0, y0, x1 - x0, y1 - y0) for x0, y0, x1, y1 in outside(free, (left, 0, right, height))]
            beside = None
            for texture, at, cut, scan in side:
                rect, exact = snapped(at, (texture.width, texture.height), (width / 2, height / 2), beside)
                if exact:
                    beside = at, rect
                if min(rect[0] + rect[2], right) <= max(rect[0], left) or rect[1] >= height or rect[1] + rect[3] <= 0:
                    continue
                if len(self._uniforms) == len(self._draws):
                    usage = wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
                    self._uniforms.append(self._device.create_buffer(size=48, usage=usage))
                uniforms = self._uniforms[len(self._draws)]
                kx, ky = rect[2] / texture.width, rect[3] / texture.height
                mode = 1.0 if exact else 2.0 if scan else 0.0
                left_out = cut[0] * kx, cut[1] * ky, cut[2] * kx, cut[3] * ky
                self._device.queue.write_buffer(uniforms, 0, struct.pack("12f", *rect, *canvas, float(lut_n), mode, *left_out))
                bind_group = self._device.create_bind_group(
                    layout=self._pipeline.get_bind_group_layout(0),
                    entries=[
                        {"binding": 0, "resource": {"buffer": uniforms, "offset": 0, "size": 48}},
                        {"binding": 1, "resource": texture.view},
                        {"binding": 2, "resource": lut_view},
                        {"binding": 3, "resource": lut_sampler},
                    ],
                )
                self._draws.append((bind_group, areas))

    def draw(self, render_pass: Any) -> None:
        render_pass.set_pipeline(self._pipeline)
        for bind_group, areas in self._draws:
            render_pass.set_bind_group(0, bind_group)
            for pixels in areas:
                render_pass.set_scissor_rect(*pixels)
                render_pass.draw(4, 1, 0, 0)
        self._draws = []
