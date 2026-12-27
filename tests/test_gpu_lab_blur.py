"""The sharpen and Chroma Denoise blurs, as run from workgroup memory, against a plain convolution."""

import re
from pathlib import Path

import numpy as np
import pytest
import wgpu

import negpy.features.lab.logic as lab_logic
from negpy.features.lab.logic import gaussian_kernel_1d
from negpy.infrastructure.gpu.device import GPUDevice
from negpy.infrastructure.gpu.resources import GPUBuffer, GPUTexture

TO_XYZ = np.array(
    [[0.5767309, 0.1855540, 0.1881852], [0.2973769, 0.6273491, 0.0752741], [0.0270343, 0.0706872, 0.9911085]], dtype=np.float64
)


def _lab(encoded: np.ndarray) -> np.ndarray:
    xyz = (encoded.astype(np.float64) ** 2.19921875) @ TO_XYZ.T / (0.95047, 1.0, 1.08883)
    x, y, z = np.moveaxis(np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0), -1, 0)
    return np.stack([116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)], axis=-1)


def _blur(plane: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    n = plane.shape[axis]
    r = len(kernel) // 2
    out = np.zeros_like(plane)
    for i, weight in enumerate(kernel):
        # As reflect_101 in the shaders, which folds once and then clamps.
        at = np.abs(np.arange(n) + i - r)
        at = np.clip(np.where(at >= n, 2 * (n - 1) - at, at), 0, n - 1)
        out += float(weight) * np.take(plane, at, axis=axis)
    return out


@pytest.mark.parametrize("shader", ["lab_blur_h", "lab_blur_v"])
def test_the_run_holds_the_longest_kernel(shader):
    """Reading past workgroup memory can go unnoticed on one GPU and give garbage on another."""
    source = (Path(lab_logic.__file__).parent / "shaders" / f"{shader}.wgsl").read_text()
    reach = int(re.search(r"const REACH: i32 = (\d+);", source)[1])
    assert reach >= len(gaussian_kernel_1d(1e6)) // 2


@pytest.mark.skipif(not GPUDevice.get().is_available, reason="GPU not available")
@pytest.mark.parametrize("blur", ["lab_blur", "sharpen_blur", "chroma_blur"])
@pytest.mark.parametrize(
    "size, sharpen_sigma, chroma_sigma",
    [
        ((130, 257), 1.0, 2.5),  # a pixel or two past a whole number of runs
        ((300, 90), 3.0, 14.0),
        ((270, 40), 1.0, 400.0),  # the longest reach, past the whole short side
        ((1, 1), 1.0, 2.5),
    ],
)
def test_blurs_match_a_plain_convolution(blur, size, sharpen_sigma, chroma_sigma):
    from negpy.services.rendering.gpu_engine import GPUEngine

    h, w = size
    img = np.random.default_rng(5).uniform(0.0, 1.0, (h, w, 3)).astype(np.float32)
    sharpen_k, chroma_k = gaussian_kernel_1d(sharpen_sigma), gaussian_kernel_1d(chroma_sigma)
    params = np.zeros(16, np.float32)
    params[6], params[10] = len(sharpen_k) // 2, len(chroma_k) // 2
    usage = wgpu.TextureUsage.STORAGE_BINDING | wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_SRC
    usage |= wgpu.TextureUsage.COPY_DST
    storage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
    engine = GPUEngine()
    engine._init_resources()
    source, half, sharpen_out, chroma_out = (GPUTexture(w, h, usage=usage) for _ in range(4))
    uniform = GPUBuffer(params.nbytes, wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
    kernels = [GPUBuffer(4096, storage) for _ in range(2)]
    try:
        source.upload(img)
        # An output that its blur does not write keeps what it held.
        for out in (sharpen_out, chroma_out):
            out.upload(np.full((h, w, 3), 7.0, np.float32))
        for buffer, data in zip([uniform, *kernels], [params, sharpen_k, chroma_k]):
            buffer.upload(data)
        taps = [(2, uniform), (3, kernels[0]), (4, kernels[1])]
        enc = engine.gpu.device.create_command_encoder()
        engine._dispatch_pass(enc, f"{blur}_h", [(0, source.view), (1, half.view), *taps], w, h)
        engine._dispatch_pass(enc, f"{blur}_v", [(0, half.view), (1, sharpen_out.view), *taps, (5, chroma_out.view)], w, h)
        engine.gpu.device.queue.submit([enc.finish()])
        got_l, got_ab = sharpen_out.readback()[..., :2], chroma_out.readback()[..., :2]
    finally:
        for resource in (source, half, sharpen_out, chroma_out, uniform, *kernels):
            resource.destroy()
        engine.destroy_all()

    lab = _lab(img)
    want_l, want_ab = np.full_like(got_l, 7.0), np.full_like(got_ab, 7.0)
    if blur != "chroma_blur":
        want_l = np.stack([_blur(_blur(lab[..., 0], sharpen_k, 1), sharpen_k, 0), lab[..., 0]], axis=-1)
    if blur != "sharpen_blur":
        want_ab = _blur(_blur(lab[..., 1:], chroma_k, 1), chroma_k, 0)
    np.testing.assert_allclose(got_l, want_l, rtol=0, atol=5e-3)
    np.testing.assert_allclose(got_ab, want_ab, rtol=0, atol=5e-3)
