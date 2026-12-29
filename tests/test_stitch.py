from dataclasses import replace
from unittest import mock

import numpy as np
import pytest

import cv2

import negpy_core
import negpy.features.stitch.logic as stitch_logic

from negpy.features.rgbscan.models import RgbScanConfig
from negpy.features.stitch.logic import (
    StitchError,
    build_proxy,
    register_pair,
    register_parts,
    scale_affine,
    scale_transforms,
    stitch_composite,
    warp_into_canvas,
)
from negpy.features.stitch.models import StitchConfig, stitch_hash, stitch_token
from negpy.services.assets.composites import COMPOSITES_KEY

_H, _W = 900, 2000
_P0_W, _P1_W = 1200, 1280


def _scene(h=_H, w=_W, seed=7):
    """Textured scene with enough detail for SIFT to lock onto."""
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random((h, w), dtype=np.float32), (0, 0), 1.5)
    grad = np.linspace(0.0, 0.3, w, dtype=np.float32)[None, :]
    mono = np.clip(0.1 + 0.6 * base + grad, 0.0, 1.0)
    scene = np.stack([mono, mono * 0.9, mono * 1.1], axis=-1)
    return np.clip(scene, 0.0, 1.0).astype(np.float32)


def _true_affine(tx=720.0, ty=6.0, angle_deg=0.4, scale=0.998):
    """Ground truth mapping part1 coords -> scene (== part0) coords."""
    a = np.deg2rad(angle_deg)
    c, s = scale * np.cos(a), scale * np.sin(a)
    return np.array([[c, -s, tx], [s, c, ty]], dtype=np.float64)


def _parts(scene=None):
    scene = _scene() if scene is None else scene
    part0 = scene[:, :_P0_W].copy()
    t = _true_affine()
    part1 = cv2.warpAffine(
        scene,
        t.astype(np.float32),
        (_P1_W, _H),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
    )
    return scene, part0, part1, t


def test_register_pair_recovers_known_affine():
    _, part0, part1, t = _parts()
    p0, s0 = build_proxy(part0)
    p1, s1 = build_proxy(part1)
    m_proxy, inliers = register_pair(p0, p1)
    assert inliers > 100
    m = scale_affine(m_proxy, s0, s1)
    ang_est = np.degrees(np.arctan2(m[1, 0], m[0, 0]))
    ang_true = np.degrees(np.arctan2(t[1, 0], t[0, 0]))
    assert abs(ang_est - ang_true) < 0.05
    assert abs(np.hypot(m[0, 0], m[1, 0]) - 0.998) < 0.002
    assert abs(m[0, 2] - t[0, 2]) < 2.0
    assert abs(m[1, 2] - t[1, 2]) < 2.0


def test_register_pair_finds_a_faint_overlap_beside_a_dark_band():
    """A faint texture high in the range, and an unlit band in one part that pulls its low
    percentile down: the proxy keeps the overlap above SIFT's contrast threshold."""
    rng = np.random.default_rng(3)
    tex = cv2.GaussianBlur(rng.random((1500, 1400), dtype=np.float32), (0, 0), 1.5)
    scene = (0.6 + 0.03 * (tex - tex.mean()) / tex.std()).astype(np.float32)
    part0, part1 = scene[:1000].copy(), scene[500:].copy()
    part1[-250:] = 0.03
    (p0, s0), (p1, s1) = (build_proxy(np.repeat(p[..., None], 3, -1)) for p in (part0, part1))
    m_proxy, inliers = register_pair(p0, p1)
    assert inliers > 1000
    m = scale_affine(m_proxy, s0, s1)
    np.testing.assert_allclose(m, [[1.0, 0.0, 0.0], [0.0, 1.0, 500.0]], atol=0.05)


def test_register_pair_unrelated_raises():
    rng = np.random.default_rng(1)
    a = (rng.random((400, 400)) * 255).astype(np.uint8)
    b = (rng.random((400, 400)) * 255).astype(np.uint8)
    with pytest.raises(StitchError):
        register_pair(a, b)


def _registered_config(part0, part1):
    transforms, canvas, k1 = register_parts([part0, part1])
    return StitchConfig(
        stitch_enabled=True,
        stitch_paths=("/p1",),
        stitch_transforms=tuple(tuple(float(v) for v in m.ravel()) for m in transforms),
        stitch_canvas=canvas,
        stitch_sizes=((part0.shape[1], part0.shape[0]), (part1.shape[1], part1.shape[0])),
        stitch_k1=k1,
    )


def test_register_parts_and_composite_seam():
    scene, part0, part1, _ = _parts()
    cfg = _registered_config(part0, part1)
    cw, ch = cfg.stitch_canvas
    assert abs(cw - _W) < 20
    assert abs(ch - _H) < 20

    rgb, ir = stitch_composite([part0, part1], [None, None], cfg)
    assert ir is None
    assert rgb.shape[:2] == (ch, cw)
    # Part0 is the reference: canvas offset is its (pure translation) transform.
    m0 = np.array(cfg.stitch_transforms[0], dtype=np.float64).reshape(2, 3)
    ox, oy = int(round(m0[0, 2])), int(round(m0[1, 2]))
    inner = (slice(oy + 20, oy + _H - 20), slice(ox + 20, ox + _W - 20))
    scene_inner = scene[20:-20, 20:-20]
    rms = float(np.sqrt(np.mean((rgb[inner] - scene_inner) ** 2)))
    assert rms < 0.02


def _overlap_detail(rgb, scene, masks, offset):
    """Detail kept in the overlap, against the same region of the source scene.

    A ghost is two copies of an edge a few px apart, which acts as a comb filter and
    takes high-frequency energy out. Comparing the same scene content in both terms
    keeps the ratio about the blend; comparing two regions of the canvas would
    measure the scene.
    """
    ox, oy = offset
    band = masks[0] & masks[1]
    band[:8], band[-8:], band[:, :8], band[:, -8:] = False, False, False, False
    ys, xs = np.nonzero(band)
    sy, sx = ys - oy, xs - ox
    inside = (sy >= 0) & (sy < scene.shape[0]) & (sx >= 0) & (sx < scene.shape[1])
    ys, xs, sy, sx = ys[inside], xs[inside], sy[inside], sx[inside]
    blended = cv2.Laplacian(rgb.mean(axis=2), cv2.CV_32F) ** 2
    truth = cv2.Laplacian(scene.mean(axis=2), cv2.CV_32F) ** 2
    return float(blended[ys, xs].mean() / max(truth[sy, sx].mean(), 1e-12))


def test_seam_cut_keeps_a_misregistered_overlap_sharp():
    """The blend must not average detail the registration could not line up.

    Film that is not flat between shots leaves a few px of local disagreement that no
    global transform removes, and averaging that draws every edge twice.
    """
    scene, part0, part1, _ = _parts()
    cfg = _registered_config(part0, part1)
    shifted = list(cfg.stitch_transforms[1])
    shifted[2] += 5.0
    shifted[5] += 3.0
    off = replace(cfg, stitch_transforms=(cfg.stitch_transforms[0], tuple(shifted)))

    transforms, canvas = scale_transforms(off, [(p.shape[1], p.shape[0]) for p in (part0, part1)])
    masks = [warp_into_canvas(p, t, canvas)[1] for p, t in zip((part0, part1), transforms)]
    m0 = np.array(off.stitch_transforms[0], dtype=np.float64).reshape(2, 3)
    offset = (int(round(m0[0, 2])), int(round(m0[1, 2])))

    cut, _ = stitch_composite([part0.copy(), part1.copy()], [None, None], off)
    with mock.patch.object(stitch_logic, "find_seams", return_value=None):
        averaged, _ = stitch_composite([part0.copy(), part1.copy()], [None, None], off)

    smeared = _overlap_detail(averaged, scene, masks, offset)
    sharp = _overlap_detail(cut, scene, masks, offset)
    assert smeared < 0.65, "averaging the full overlap should visibly smear"
    assert sharp > 0.75, "a seam cut should keep most of the overlap's detail"
    assert sharp > smeared * 1.3, "the cut must beat the average it replaces"


def test_seam_masks_partition_every_covered_pixel():
    """An unassigned pixel has no weight to normalize against and renders black."""
    scene, part0, part1, _ = _parts()
    cfg = _registered_config(part0, part1)
    transforms, canvas = scale_transforms(cfg, [(p.shape[1], p.shape[0]) for p in (part0, part1)])
    warped, masks = zip(*(warp_into_canvas(p, t, canvas) for p, t in zip((part0, part1), transforms)))
    seams = stitch_logic.find_seams(list(warped), list(masks), canvas)
    assert seams is not None
    covered = masks[0] | masks[1]
    assigned = seams[0] | seams[1]
    assert np.array_equal(covered, assigned)
    assert not (seams[0] & seams[1]).any()


def test_gain_compensation_removes_cast():
    scene, part0, part1, _ = _parts()
    cast = np.array([1.02, 0.98, 1.01], dtype=np.float32)
    cfg = _registered_config(part0, part1 * cast)
    rgb, _ = stitch_composite([part0, np.clip(part1 * cast, 0, 1)], [None, None], cfg)
    m0 = np.array(cfg.stitch_transforms[0], dtype=np.float64).reshape(2, 3)
    ox, oy = int(round(m0[0, 2])), int(round(m0[1, 2]))
    inner = (slice(oy + 20, oy + _H - 20), slice(ox + 20, ox + _W - 20))
    rms = float(np.sqrt(np.mean((rgb[inner] - scene[20:-20, 20:-20]) ** 2)))
    assert rms < 0.02


def test_gain_compensation_is_exact_on_a_full_res_overlap():
    """An export-sized overlap must get the same per-channel gain as a preview-sized one."""
    n = 2048
    ref = np.empty((n, n, 3), np.float32)
    ref[...] = (0.45, 0.1, 0.1)
    mov = ref * np.float32(1.4)
    mask = np.ones((n, n), bool)
    stitch_logic.gain_compensate(ref, mask, mov, mask)
    np.testing.assert_allclose(mov[0, 0], ref[0, 0], rtol=1e-5)


def test_ir_blended_only_when_all_present():
    _, part0, part1, t = _parts()
    cfg = _registered_config(part0, part1)

    rgb, ir = stitch_composite([part0, part1], [np.ones(part0.shape[:2], np.float32), None], cfg)
    assert ir is None

    ir0 = np.ones(part0.shape[:2], np.float32)
    ir1 = np.ones(part1.shape[:2], np.float32)
    # Film dust: the same scene spot in both parts, so whichever part owns the pixel
    # carries it and it must survive.
    sx, sy = 800, 450
    inv = cv2.invertAffineTransform(t)
    px, py = cv2.transform(np.array([[[sx, sy]]], np.float64), inv)[0, 0]
    ir0[sy - 4 : sy + 4, sx - 4 : sx + 4] = 0.1
    ir1[int(py) - 6 : int(py) + 6, int(px) - 6 : int(px) + 6] = 0.1
    # Camera-side speck: part0 only, inside the overlap.
    ir0[440:460, 1000:1020] = 0.1

    _, ir_out = stitch_composite([part0, part1], [ir0, ir1], cfg)
    assert ir_out is not None
    m0 = np.array(cfg.stitch_transforms[0], dtype=np.float64).reshape(2, 3)
    ox, oy = int(round(m0[0, 2])), int(round(m0[1, 2]))
    assert ir_out[oy + sy, ox + sx] < 0.5
    # Canvas corners outside every part are clean (1.0) by convention.
    assert ir_out[0, -1] > 0.99


def test_ir_follows_the_seam_partition():
    """The mask has to describe what the cut actually put on the canvas.

    A camera-side speck lands in one part only. Flagging it when the other part owns
    the pixel would repair clean film; not flagging it when its own part owns the
    pixel leaves it on the canvas at full strength with nothing to remove it.
    """
    _, part0, part1, _ = _parts()
    cfg = _registered_config(part0, part1)
    transforms, canvas = scale_transforms(cfg, [(p.shape[1], p.shape[0]) for p in (part0, part1)])
    warped, masks = zip(*(warp_into_canvas(p, t, canvas) for p, t in zip((part0, part1), transforms)))
    seams = stitch_logic.find_seams(list(warped), list(masks), canvas)
    assert seams is not None

    speck = (slice(440, 460), slice(1000, 1020))
    ir0 = np.ones(part0.shape[:2], np.float32)
    ir0[speck] = 0.1
    ir1 = np.ones(part1.shape[:2], np.float32)
    _, ir_out = stitch_composite([part0.copy(), part1.copy()], [ir0, ir1], cfg)
    assert ir_out is not None

    m0 = np.array(cfg.stitch_transforms[0], dtype=np.float64).reshape(2, 3)
    ox, oy = int(round(m0[0, 2])), int(round(m0[1, 2]))
    ys, xs = np.mgrid[440:460, 1000:1020]
    cy, cx = ys.ravel() + oy, xs.ravel() + ox
    owned = seams[0][cy, cx]
    assert owned.any() or (~owned).any()
    # Flagged exactly where part0 owns the canvas, clean exactly where part1 does.
    assert np.all(ir_out[cy[owned], cx[owned]] < 0.5)
    assert np.all(ir_out[cy[~owned], cx[~owned]] > 0.9)


def test_scale_transforms_half_scale():
    _, part0, part1, _ = _parts()
    cfg = _registered_config(part0, part1)
    full, _ = stitch_composite([part0, part1], [None, None], cfg)

    halves = [cv2.resize(p, (p.shape[1] // 2, p.shape[0] // 2), interpolation=cv2.INTER_AREA) for p in (part0, part1)]
    transforms, (cw, ch) = scale_transforms(cfg, [(p.shape[1], p.shape[0]) for p in halves])
    assert abs(cw - cfg.stitch_canvas[0] / 2) <= 1
    assert abs(ch - cfg.stitch_canvas[1] / 2) <= 1

    half_cfg = StitchConfig(
        stitch_enabled=True,
        stitch_paths=cfg.stitch_paths,
        stitch_transforms=tuple(tuple(float(v) for v in m.ravel()) for m in transforms),
        stitch_canvas=(cw, ch),
        stitch_sizes=tuple((p.shape[1], p.shape[0]) for p in halves),
    )
    half = stitch_composite(halves, [None, None], half_cfg)[0]
    ref = cv2.resize(full, (cw, ch), interpolation=cv2.INTER_AREA)
    rms = float(np.sqrt(np.mean((half[20:-20, 20:-20] - ref[20:-20, 20:-20]) ** 2)))
    assert rms < 0.03


def test_stitch_hash_stable_and_order_sensitive():
    from negpy.services.assets.half_frame import base_hash

    h1 = stitch_hash(["aaa", "bbb"])
    assert h1 == stitch_hash(["aaa", "bbb"])
    assert h1 != stitch_hash(["bbb", "aaa"])
    assert h1.endswith("#stitch")
    assert base_hash(h1) == h1.split("#", 1)[0]


def test_workspace_config_roundtrip_preserves_stitch():
    import json
    from dataclasses import replace

    from negpy.domain.models import WorkspaceConfig

    stitch = StitchConfig(
        stitch_enabled=True,
        stitch_paths=("/p1.nef",),
        stitch_transforms=((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 50.5, 0.0, 1.0, 2.5)),
        stitch_canvas=(4000, 3000),
        stitch_sizes=((3000, 2000), (3000, 2000)),
    )
    cfg = replace(WorkspaceConfig(), stitch=stitch)
    # JSON round-trip turns tuples into lists; from_flat_dict must coerce back
    # or the frozen config loses hashability/equality.
    data = json.loads(json.dumps(cfg.to_dict()))
    restored = WorkspaceConfig.from_flat_dict(data)
    assert restored.stitch == stitch
    hash(restored.stitch)


def test_load_source_f32_stitches_composite(tmp_path):
    """Decode funnel must assemble the composite (translation-only fixture: exact content)."""
    import tifffile
    from dataclasses import replace

    from negpy.domain.models import WorkspaceConfig
    from negpy.services.rendering.image_processor import ImageProcessor

    rng = np.random.default_rng(3)
    scene = (rng.random((80, 120, 3)) * 60000).astype(np.uint16)
    p0 = tmp_path / "part0.tif"
    p1 = tmp_path / "part1.tif"
    tifffile.imwrite(str(p0), scene[:, :80])
    tifffile.imwrite(str(p1), scene[:, 40:])

    stitch = StitchConfig(
        stitch_enabled=True,
        stitch_paths=(str(p1),),
        stitch_transforms=((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 40.0, 0.0, 1.0, 0.0)),
        stitch_canvas=(120, 80),
        stitch_sizes=((80, 80), (80, 80)),
    )
    params = replace(WorkspaceConfig(), stitch=stitch)
    proc = ImageProcessor()
    f32, ir, _ = proc._load_source_f32(str(p0), params)
    assert ir is None
    assert f32.shape == (80, 120, 3)
    assert np.allclose(f32, scene.astype(np.float32) / 65535.0, atol=1e-3)

    again, _, _ = proc._load_source_f32(str(p0), params)
    assert again is f32  # decode cache hit
    moved = replace(
        params,
        stitch=replace(stitch, stitch_transforms=((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 41.0, 0.0, 1.0, 0.0))),
    )
    fresh, _, _ = proc._load_source_f32(str(p0), moved)
    assert fresh is not f32  # geometry change must invalidate the decode cache


def test_load_linear_preview_stitch(tmp_path):
    """Preview path must assemble the composite and cache it under the stitch identity."""
    import tifffile

    from negpy.services.rendering.preview_manager import PreviewManager

    rng = np.random.default_rng(4)
    scene = (rng.random((80, 120, 3)) * 60000).astype(np.uint16)
    p0 = tmp_path / "part0.tif"
    p1 = tmp_path / "part1.tif"
    tifffile.imwrite(str(p0), scene[:, :80])
    tifffile.imwrite(str(p1), scene[:, 40:])
    stitch = StitchConfig(
        stitch_enabled=True,
        stitch_paths=(str(p1),),
        stitch_transforms=((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 40.0, 0.0, 1.0, 0.0)),
        stitch_canvas=(120, 80),
        stitch_sizes=((80, 80), (80, 80)),
    )
    pm = PreviewManager()
    out, dims, meta = pm.load_linear_preview_stitch(str(p0), stitch, "Adobe RGB", use_camera_wb=False, file_hash="abc#stitch")
    assert out.shape == (80, 120, 3)
    assert dims == (80, 120)
    assert meta.get("ir_preview") is None
    assert np.allclose(out, scene.astype(np.float32) / 65535.0, atol=1e-3)

    again, _, _ = pm.load_linear_preview_stitch(str(p0), stitch, "Adobe RGB", use_camera_wb=False, file_hash="abc#stitch")
    assert again is out  # composite preview cache hit


def _worker(monkeypatch, buffers):
    from negpy.desktop.workers.stitch import StitchWorker

    worker = StitchWorker()
    monkeypatch.setattr(
        worker._processor,
        "_decode_oriented_f32",
        lambda path, params, fast_decode=False: (buffers[path], None, "Adobe RGB"),
    )
    return worker


def _worker_task(paths):
    from dataclasses import replace as _r

    from negpy.desktop.workers.stitch import StitchTask
    from negpy.domain.models import WorkspaceConfig

    files = tuple({"name": p.strip("/"), "path": p, "hash": f"h{i}"} for i, p in enumerate(paths))
    return StitchTask(files=files, params_by_path={p: _r(WorkspaceConfig()) for p in paths})


def test_stitch_worker_emits_registered_payload(monkeypatch):
    _, part0, part1, _ = _parts()
    worker = _worker(monkeypatch, {"/a.nef": part0, "/b.nef": part1})
    results, errors = [], []
    worker.registered.connect(results.append)
    worker.error.connect(errors.append)
    worker.run(_worker_task(["/a.nef", "/b.nef"]))
    assert not errors
    payload = results[0]
    assert [f["path"] for f in payload["files"]] == ["/a.nef", "/b.nef"]
    assert len(payload["transforms"]) == 2 and len(payload["transforms"][0]) == 6
    assert payload["sizes"] == ((_P0_W, _H), (_P1_W, _H))
    assert abs(payload["canvas"][0] - _W) < 20


def test_stitch_worker_error_on_unrelated(monkeypatch):
    rng = np.random.default_rng(2)
    a = np.clip(rng.random((300, 300, 3)), 0, 1).astype(np.float32)
    b = np.clip(rng.random((300, 300, 3)), 0, 1).astype(np.float32)
    worker = _worker(monkeypatch, {"/a.nef": a, "/b.nef": b})
    results, errors = [], []
    worker.registered.connect(results.append)
    worker.error.connect(errors.append)
    worker.run(_worker_task(["/a.nef", "/b.nef"]))
    assert not results
    assert errors and "overlap" in errors[0]


def test_stitch_worker_cancel_between_decodes(monkeypatch):
    _, part0, part1, _ = _parts()
    worker = _worker(monkeypatch, {"/a.nef": part0, "/b.nef": part1})

    real_decode = worker._processor._decode_oriented_f32

    def decode_then_cancel(path, params, fast_decode=False):
        worker._cancel.set()
        return real_decode(path, params, fast_decode)

    monkeypatch.setattr(worker._processor, "_decode_oriented_f32", decode_then_cancel)
    results, cancels = [], []
    worker.registered.connect(results.append)
    worker.cancelled.connect(lambda: cancels.append(True))
    worker.run(_worker_task(["/a.nef", "/b.nef"]))
    assert cancels and not results


def test_attach_restored_stitches_rebuilds_asset(tmp_path):
    """Session restore must rebuild a composite from the saved registration, not re-register."""
    from negpy.desktop.workers.render import AssetDiscoveryWorker

    p0 = tmp_path / "part0.nef"
    p1 = tmp_path / "part1.nef"
    for f in (p0, p1):
        f.write_bytes(b"x")
    assets = [{"name": "part0.nef", "path": str(p0), "hash": "h0"}]
    stitches = {
        str(p0): {
            "paths": [str(p1)],
            "transforms": [[1, 0, 0, 0, 1, 0], [1, 0, 40, 0, 1, 0]],
            "canvas": [120, 80],
            "sizes": [[80, 80], [80, 80]],
            "hash": "digest#stitch",
        }
    }
    out = AssetDiscoveryWorker()._attach_restored_stitches(assets, stitches)
    assert out[0]["hash"] == "digest#stitch"
    assert out[0]["stitch_paths"] == (str(p1),)
    assert out[0]["name"].endswith("(Stitch)")
    # A part gone missing on disk restores as a plain asset.
    stitches[str(p0)]["paths"] = [str(tmp_path / "gone.nef")]
    plain = AssetDiscoveryWorker()._attach_restored_stitches([dict(assets[0])], stitches)
    assert "stitch_paths" not in plain[0]


def test_the_lens_k1_survives_the_composite_store(tmp_path):
    """The k1 is part of the registration: a restored composite straightens its parts as the
    fresh one did."""
    from negpy.desktop.session import resolve_asset_stitch
    from negpy.desktop.workers.render import AssetDiscoveryWorker
    from negpy.domain.models import WorkspaceConfig
    from negpy.services.assets.composites import composite_entry

    p0, p1 = tmp_path / "part0.nef", tmp_path / "part1.nef"
    for f in (p0, p1):
        f.write_bytes(b"x")
    asset = {
        "path": str(p0),
        "hash": "digest#stitch",
        "stitch_paths": (str(p1),),
        "stitch_transforms": ((1, 0, 0, 0, 1, 0), (1, 0, 40, 0, 1, 0)),
        "stitch_canvas": (120, 80),
        "stitch_sizes": ((80, 80), (80, 80)),
        "stitch_k1": 0.023,
    }
    entry = composite_entry(asset)
    restored = AssetDiscoveryWorker()._attach_restored_stitches([{"name": "part0.nef", "path": str(p0), "hash": "h0"}], {str(p0): entry})[0]
    assert resolve_asset_stitch(WorkspaceConfig(), restored).stitch.stitch_k1 == 0.023
    flat = WorkspaceConfig.from_flat_dict(resolve_asset_stitch(WorkspaceConfig(), restored).to_dict())
    assert flat.stitch.stitch_k1 == 0.023


def test_resolve_asset_stitch_injects_and_resets():
    from dataclasses import replace

    from negpy.desktop.session import resolve_asset_stitch
    from negpy.domain.models import WorkspaceConfig

    asset = {
        "path": "/p0",
        "stitch_paths": ["/p1"],
        "stitch_transforms": [[1, 0, 0, 0, 1, 0], [1, 0, 40, 0, 1, 0]],
        "stitch_canvas": [120, 80],
        "stitch_sizes": [[80, 80], [80, 80]],
    }
    out = resolve_asset_stitch(WorkspaceConfig(), asset)
    assert out.stitch.stitch_enabled
    assert out.stitch.stitch_paths == ("/p1",)
    assert out.stitch.stitch_canvas == (120, 80)
    hash(out.stitch)  # lists from JSON/session must arrive as tuples

    leaked = replace(WorkspaceConfig(), stitch=out.stitch)
    reset = resolve_asset_stitch(leaked, {"path": "/other"})
    assert reset.stitch == StitchConfig()


def test_apply_stitch_replaces_parts_with_composite():
    from unittest.mock import MagicMock

    from negpy.desktop.session import DesktopSessionManager
    from negpy.infrastructure.storage.repository import StorageRepository

    repo = MagicMock(spec=StorageRepository)
    repo.load_file_settings.return_value = None
    repo.load_file_settings_by_path.return_value = None
    repo.get_global_setting.side_effect = lambda key, default=None: default
    repo.load_file_marks.return_value = {}
    repo.load_auto_wb_marks.return_value = {}
    repo.get_max_history_index.return_value = 0
    session = DesktopSessionManager(repo)
    session.state.uploaded_files = [
        {"name": "other.nef", "path": "/other", "hash": "hx"},
        {"name": "a.nef", "path": "/a", "hash": "ha"},
        {"name": "b.nef", "path": "/b", "hash": "hb"},
    ]
    composite = {
        "name": "a+b (Stitch)",
        "path": "/a",
        "hash": "digest#stitch",
        "stitch_paths": ("/b",),
        "stitch_transforms": ((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 40.0, 0.0, 1.0, 0.0)),
        "stitch_canvas": (120, 80),
        "stitch_sizes": ((80, 80), (80, 80)),
    }
    session.apply_composite([1, 2], composite)
    files = session.state.uploaded_files
    assert [f["path"] for f in files] == ["/other", "/a"]
    assert files[1]["hash"] == "digest#stitch"
    assert session.state.selected_file_idx == 1
    saved = {c.args[0]: c.args[1] for c in repo.save_global_setting.call_args_list}
    assert "/a" in saved.get(COMPOSITES_KEY, {})


def test_stitch_real_panorama_samples():
    """End-to-end registration on the real camera-scan pair from discussion #555."""
    import os

    p0 = os.path.join("samples", "panorama", "Img427.nef")
    p1 = os.path.join("samples", "panorama", "Img428.nef")
    if not (os.path.exists(p0) and os.path.exists(p1)):
        pytest.skip("panorama samples not present")

    from negpy.domain.models import WorkspaceConfig
    from negpy.services.rendering.image_processor import ImageProcessor

    proc = ImageProcessor()
    params = WorkspaceConfig()
    parts = [proc._decode_oriented_f32(p, params, fast_decode=True)[0] for p in (p0, p1)]

    proxies = [build_proxy(p) for p in parts]
    _, inliers = register_pair(proxies[0][0], proxies[1][0])
    assert inliers > 1000

    transforms, (cw, ch), _ = register_parts(parts)
    h, w = parts[0].shape[:2]
    assert w <= cw < 2 * w + 20
    assert h <= ch < 2 * h + 20

    cfg = StitchConfig(
        stitch_enabled=True,
        stitch_paths=(p1,),
        stitch_transforms=tuple(tuple(float(v) for v in m.ravel()) for m in transforms),
        stitch_canvas=(cw, ch),
        stitch_sizes=tuple((p.shape[1], p.shape[0]) for p in parts),
    )
    rgb, ir = stitch_composite(parts, [None, None], cfg)
    assert rgb.shape == (ch, cw, 3)
    assert ir is None
    assert float(rgb.max()) <= 1.0 and float(rgb.min()) >= 0.0


def test_stitch_token_identity(tmp_path):
    assert stitch_token(StitchConfig()) == ""
    p1 = tmp_path / "a.nef"
    p1.write_bytes(b"x")
    base = dict(
        stitch_enabled=True,
        stitch_paths=(str(p1),),
        stitch_transforms=((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 50.0, 0.0, 1.0, 0.0)),
        stitch_canvas=(100, 100),
        stitch_sizes=((60, 100), (60, 100)),
    )
    tok = stitch_token(StitchConfig(**base))
    # Versioned: an assembly change with no config field to carry it invalidates here.
    assert tok.startswith("|stitch-v3:")
    moved = StitchConfig(**{**base, "stitch_transforms": ((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 60.0, 0.0, 1.0, 0.0))})
    assert stitch_token(moved) != tok
    # Missing part file -> inactive token (same convention as rgbscan_token).
    gone = StitchConfig(**{**base, "stitch_paths": (str(tmp_path / "missing.nef"),)})
    assert stitch_token(gone) == ""


# ── RGB-scan triplet parts ────────────────────────────────────────────


def _triplet_tifs(tmp_path, tag, values, width=80, offset=0):
    """Three constant-color exposures; each carries its own channel at ``values``."""
    import tifffile

    paths = []
    for i, name in enumerate("rgb"):
        frame = np.zeros((80, width, 3), np.uint16)
        frame[..., i] = values[i]
        frame[..., (i + 1) % 3] = offset + i  # decoy: must not reach the composite
        p = tmp_path / f"{tag}_{name}.tif"
        tifffile.imwrite(str(p), frame)
        paths.append(str(p))
    return paths


def _side_by_side_triplet_config(part0, part1):
    """Two 80px parts laid out edge to edge — under _MIN_OVERLAP_PX, so no gain
    compensation smears one part's values into the other's."""
    return StitchConfig(
        stitch_enabled=True,
        stitch_paths=(part1[0],),
        stitch_transforms=((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 80.0, 0.0, 1.0, 0.0)),
        stitch_canvas=(160, 80),
        stitch_sizes=((80, 80), (80, 80)),
        stitch_triplets=((part0[1], part0[2]), (part1[1], part1[2])),
        stitch_align=False,
    )


def test_stitch_token_covers_triplets(tmp_path):
    """Swapping a part's green/blue exposure must invalidate every render cache."""
    part = tmp_path / "a.nef"
    green = tmp_path / "a_g.nef"
    blue = tmp_path / "a_b.nef"
    for f in (part, green, blue):
        f.write_bytes(b"x")
    base = dict(
        stitch_enabled=True,
        stitch_paths=(str(part),),
        stitch_transforms=((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 50.0, 0.0, 1.0, 0.0)),
        stitch_canvas=(100, 100),
        stitch_sizes=((60, 100), (60, 100)),
    )
    plain = stitch_token(StitchConfig(**base))
    with_triplet = stitch_token(StitchConfig(**base, stitch_triplets=(("", ""), (str(green), str(blue)))))
    assert with_triplet != plain
    unaligned = stitch_token(StitchConfig(**base, stitch_triplets=(("", ""), (str(green), str(blue))), stitch_align=False))
    assert unaligned != with_triplet
    # A vanished exposure is as fatal as a vanished part -> inactive token.
    gone = stitch_token(StitchConfig(**base, stitch_triplets=(("", ""), (str(tmp_path / "no.nef"), str(blue)))))
    assert gone == ""


def test_workspace_config_roundtrip_preserves_stitch_triplets():
    from dataclasses import replace

    from negpy.domain.models import WorkspaceConfig

    stitch = StitchConfig(
        stitch_enabled=True,
        stitch_paths=("/p1",),
        stitch_transforms=((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 40.0, 0.0, 1.0, 0.0)),
        stitch_canvas=(120, 80),
        stitch_sizes=((80, 80), (80, 80)),
        stitch_triplets=(("/p0g", "/p0b"), ("/p1g", "/p1b")),
        stitch_align=False,
    )
    restored = WorkspaceConfig.from_flat_dict(replace(WorkspaceConfig(), stitch=stitch).to_dict())
    assert restored.stitch == stitch
    hash(restored.stitch)


def test_load_source_f32_merges_each_part_with_its_own_triplet(tmp_path):
    """Each part merges with its own green/blue exposures, never the primary's."""
    from dataclasses import replace

    from negpy.domain.models import WorkspaceConfig
    from negpy.features.rgbscan.models import RgbScanConfig
    from negpy.services.rendering.image_processor import ImageProcessor

    part0 = _triplet_tifs(tmp_path, "p0", (1000, 2000, 3000))
    part1 = _triplet_tifs(tmp_path, "p1", (1100, 2100, 3100), offset=7)
    stitch = _side_by_side_triplet_config(part0, part1)
    params = replace(
        WorkspaceConfig(),
        stitch=stitch,
        rgbscan=RgbScanConfig(enabled=True, green_path=part0[1], blue_path=part0[2], align=False),
    )

    f32, _, _ = ImageProcessor()._load_source_f32(part0[0], params)
    assert f32.shape == (80, 160, 3)
    left = f32[:, 5:75].reshape(-1, 3).mean(axis=0) * 65535.0
    right = f32[:, 85:155].reshape(-1, 3).mean(axis=0) * 65535.0
    assert np.allclose(left, (1000, 2000, 3000), atol=2)
    assert np.allclose(right, (1100, 2100, 3100), atol=2)


def test_load_linear_preview_stitch_merges_triplet_parts(tmp_path):
    """Preview path must route each triplet part through the RGB merge too."""
    from negpy.services.rendering.preview_manager import PreviewManager

    part0 = _triplet_tifs(tmp_path, "p0", (1000, 2000, 3000))
    part1 = _triplet_tifs(tmp_path, "p1", (1100, 2100, 3100), offset=7)
    stitch = _side_by_side_triplet_config(part0, part1)

    out, dims, _ = PreviewManager().load_linear_preview_stitch(part0[0], stitch, "Adobe RGB", use_camera_wb=False)
    assert dims == (80, 160)
    arr = np.asarray(out)
    assert np.allclose(arr[:, 5:75].reshape(-1, 3).mean(axis=0) * 65535.0, (1000, 2000, 3000), atol=2)
    assert np.allclose(arr[:, 85:155].reshape(-1, 3).mean(axis=0) * 65535.0, (1100, 2100, 3100), atol=2)


def test_resolve_asset_stitch_carries_triplets():
    from negpy.desktop.session import resolve_asset_stitch
    from negpy.domain.models import WorkspaceConfig

    asset = {
        "path": "/p0",
        "stitch_paths": ["/p1"],
        "stitch_transforms": [[1, 0, 0, 0, 1, 0], [1, 0, 40, 0, 1, 0]],
        "stitch_canvas": [120, 80],
        "stitch_sizes": [[80, 80], [80, 80]],
        "stitch_triplets": [["/p0g", "/p0b"], ["/p1g", "/p1b"]],
        "stitch_align": False,
    }
    out = resolve_asset_stitch(WorkspaceConfig(), asset)
    assert out.stitch.stitch_triplets == (("/p0g", "/p0b"), ("/p1g", "/p1b"))
    assert out.stitch.stitch_align is False
    hash(out.stitch)


def test_attach_restored_stitches_needs_the_triplet_exposures(tmp_path):
    from negpy.desktop.workers.render import AssetDiscoveryWorker

    files = {n: tmp_path / n for n in ("p0.nef", "p1.nef", "p1_g.nef", "p1_b.nef")}
    for f in files.values():
        f.write_bytes(b"x")
    assets = [{"name": "p0.nef", "path": str(files["p0.nef"]), "hash": "h0"}]
    entry = {
        "paths": [str(files["p1.nef"])],
        "transforms": [[1, 0, 0, 0, 1, 0], [1, 0, 40, 0, 1, 0]],
        "canvas": [120, 80],
        "sizes": [[80, 80], [80, 80]],
        "triplets": [["", ""], [str(files["p1_g.nef"]), str(files["p1_b.nef"])]],
        "align": False,
        "hash": "digest#stitch",
    }
    out = AssetDiscoveryWorker()._attach_restored_stitches([dict(assets[0])], {str(files["p0.nef"]): entry})
    assert out[0]["stitch_triplets"] == (("", ""), (str(files["p1_g.nef"]), str(files["p1_b.nef"])))
    assert out[0]["stitch_align"] is False

    entry["triplets"][1][0] = str(tmp_path / "gone.nef")
    plain = AssetDiscoveryWorker()._attach_restored_stitches([dict(assets[0])], {str(files["p0.nef"]): entry})
    assert "stitch_paths" not in plain[0]


def _mock_controller(files, selected):
    from unittest.mock import MagicMock

    from negpy.desktop.session import AppState

    c = MagicMock()
    c.state = AppState()
    c.session.state = c.state
    c.state.uploaded_files = files
    c.state.selected_indices = selected
    c.state.selected_file_idx = selected[0] if selected else -1
    c._batch_busy.return_value = False
    c._begin_batch.return_value = 1
    return c


def _triplet_asset(tag, align=True):
    return {
        "name": f"{tag} (RGB)",
        "path": f"/{tag}_r.raf",
        "hash": f"h_{tag}",
        "green_path": f"/{tag}_g.raf",
        "blue_path": f"/{tag}_b.raf",
        "align": align,
    }


def test_request_stitch_selected_accepts_triplets():
    from negpy.desktop.controller import AppController

    c = _mock_controller([_triplet_asset("a"), _triplet_asset("b")], [0, 1])
    AppController.request_stitch_selected(c)
    task = c.stitch_requested.emit.call_args.args[0]
    assert [f["path"] for f in task.files] == ["/a_r.raf", "/b_r.raf"]


def test_on_stitch_registered_stores_per_part_triplets():
    from negpy.desktop.controller import AppController

    c = _mock_controller([_triplet_asset("a"), _triplet_asset("b")], [0, 1])
    payload = {
        "files": [_triplet_asset("a"), _triplet_asset("b")],
        "transforms": ((1.0, 0.0, 0.0, 0.0, 1.0, 0.0), (1.0, 0.0, 40.0, 0.0, 1.0, 0.0)),
        "canvas": (120, 80),
        "sizes": ((80, 80), (80, 80)),
    }
    AppController._on_stitch_registered(c, payload)
    composite = c.session.apply_composite.call_args.args[1]
    assert composite["stitch_triplets"] == (("/a_g.raf", "/a_b.raf"), ("/b_g.raf", "/b_b.raf"))
    assert composite["stitch_align"] is True
    assert composite["green_path"] == "/a_g.raf" and composite["blue_path"] == "/a_b.raf"


def test_request_unstitch_restores_triplet_assets():
    from negpy.desktop.controller import AppController

    composite = {
        "name": "a+b (Stitch)",
        "path": "/a_r.raf",
        "hash": "digest#stitch",
        "stitch_paths": ("/b_r.raf",),
        "stitch_triplets": (("/a_g.raf", "/a_b.raf"), ("/b_g.raf", "/b_b.raf")),
        "stitch_align": True,
    }
    c = _mock_controller([composite], [0])
    AppController.request_unstitch(c)
    paths, kwargs = c.request_asset_discovery.call_args.args[0], c.request_asset_discovery.call_args.kwargs
    assert set(paths) == {"/a_r.raf", "/b_r.raf", "/a_g.raf", "/a_b.raf", "/b_g.raf", "/b_b.raf"}
    assert kwargs["restore_triplets"] == {
        "/a_r.raf": ["/a_g.raf", "/a_b.raf", True],
        "/b_r.raf": ["/b_g.raf", "/b_b.raf", True],
    }


def test_component_paths_decomposes_composites():
    from negpy.desktop.controller import _component_paths

    composite = {
        "path": "/a_r.raf",
        "green_path": "/a_g.raf",
        "blue_path": "/a_b.raf",
        "stitch_paths": ("/b_r.raf",),
        "stitch_triplets": (("/a_g.raf", "/a_b.raf"), ("/b_g.raf", "/b_b.raf")),
    }
    assert set(_component_paths([composite])) == {
        "/a_r.raf",
        "/a_g.raf",
        "/a_b.raf",
        "/b_r.raf",
        "/b_g.raf",
        "/b_b.raf",
    }


def test_stitch_real_rgb_triplet_samples():
    """End-to-end on the real narrowband capture: two overlapping parts, three
    exposures each (samples/stitch/Roll001_Frame00{1,2}_{R,G,B}.raf)."""
    import os

    from negpy.services.rendering.preview_manager import PreviewManager

    def triplet(frame):
        return [os.path.join("samples", "stitch", f"Roll001_Frame{frame}_{ch}.raf") for ch in "RGB"]

    part0, part1 = triplet("001"), triplet("002")
    if not all(os.path.exists(p) for p in (*part0, *part1)):
        pytest.skip("RGB-triplet stitch samples not present")

    pm = PreviewManager()
    merged = [
        np.asarray(
            pm.load_linear_preview_rgb(r, RgbScanConfig(enabled=True, green_path=g, blue_path=b), "Adobe RGB", use_camera_wb=False)[0],
            dtype=np.float32,
        )
        for r, g, b in (part0, part1)
    ]
    transforms, (cw, ch), _ = register_parts(merged)
    h, w = merged[0].shape[:2]
    assert w < cw < 2 * w  # the parts overlap, so the canvas is wider than one and narrower than two

    cfg = StitchConfig(
        stitch_enabled=True,
        stitch_paths=(part1[0],),
        stitch_transforms=tuple(tuple(float(v) for v in m.ravel()) for m in transforms),
        stitch_canvas=(cw, ch),
        stitch_sizes=tuple((p.shape[1], p.shape[0]) for p in merged),
        stitch_triplets=((part0[1], part0[2]), (part1[1], part1[2])),
    )
    out, dims, _ = pm.load_linear_preview_stitch(part0[0], cfg, "Adobe RGB", use_camera_wb=False)
    arr = np.asarray(out, dtype=np.float32)
    assert arr.shape == (ch, cw, 3)
    assert 0.0 <= float(arr.min()) and float(arr.max()) <= 1.0
    # A red-only merge collapses the three channels onto each other.
    means = [float(arr[..., i].mean()) for i in range(3)]
    assert max(means) - min(means) > 0.01


# Fixed light: the camera and the light window stay while the film moves. A part is lit only
# inside its window, the same place in every part, and shows the holder elsewhere.
_FL_W, _FL_H = 800, 800
_FL_WINDOW = (200, 760)
_FL_RAMP = 20
_FL_SCALE = 4  # the parts are a preview at 1/4 of the registered size


def _fixed_light_scene(h, w, slide, seed=11):
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random((h, w), dtype=np.float32), (0, 0), 3.0)
    if slide:
        mono = 0.05 + 0.7 * base
        # Rebate and a dense shadow touching it, darker than the holder.
        mono[:40] = 0.0005
        mono[40:420, 600:700] = 0.0005
    else:
        mono = 0.2 + 0.6 * base
    scene = np.stack([mono, mono * 0.9, mono * 1.1], axis=-1)
    return np.clip(scene, 0.0, 1.0).astype(np.float32)


def _window(lit=True):
    x = np.arange(_FL_W, dtype=np.float32)
    if not lit:
        return np.ones(_FL_W, np.float32)
    x0, x1 = _FL_WINDOW
    return np.clip((x - x0) / _FL_RAMP, 0, 1) * np.clip((x1 - x) / _FL_RAMP, 0, 1)


def _fixed_light_case(offsets=((0, 0), (360, 6)), slide=False, lit_window=True, window=None, holder=0.002):
    """Parts of one scene at canvas ``offsets``, with the config that places them."""
    w = max(x for x, _ in offsets) + _FL_W
    h = max(y for _, y in offsets) + _FL_H
    scene = _fixed_light_scene(h, w, slide)
    profile = (_window(lit_window) if window is None else window)[None, :, None]
    parts = []
    for x, y in offsets:
        crop = scene[y : y + _FL_H, x : x + _FL_W]
        parts.append(np.ascontiguousarray(crop * profile + holder * (1 - profile), dtype=np.float32))
    s = _FL_SCALE
    cfg = StitchConfig(
        stitch_enabled=True,
        stitch_paths=tuple(f"/p{i}" for i in range(1, len(offsets))),
        stitch_transforms=tuple((1.0, 0.0, float(x * s), 0.0, 1.0, float(y * s)) for x, y in offsets),
        stitch_canvas=(w * s, h * s),
        stitch_sizes=tuple((_FL_W * s, _FL_H * s) for _ in offsets),
    )
    return scene, parts, cfg


def _warped(parts, cfg):
    transforms, canvas = scale_transforms(cfg, [(p.shape[1], p.shape[0]) for p in parts])
    warped, masks = zip(*(warp_into_canvas(p, t, canvas) for p, t in zip(parts, transforms)))
    return list(warped), list(masks), canvas, canvas[0] / cfg.stitch_canvas[0]


def _reference_composite(parts, cfg):
    """The assembly without lit coverage: gains, cut and blend over the full masks."""
    warped, masks, canvas, decoded = _warped(parts, cfg)
    feather = stitch_logic._SEAM_FEATHER_PX * decoded
    for i in range(1, len(warped)):
        for j in range(i):
            if stitch_logic.negpy_core.mask_overlap(masks[j], masks[i]) >= stitch_logic._MIN_OVERLAP_PX:
                stitch_logic.gain_compensate(warped[j], masks[j], warped[i], masks[i])
                break
    seams = stitch_logic.find_seams(warped, masks, canvas)
    blended = stitch_logic.seam_blend(warped, masks, seams, feather)
    return np.clip(blended, 0.0, 1.0)


def _wrong_fraction(rgb, scene, offsets, margin=48):
    """Share of the lit picture that shows something other than the film: the holder of a
    part that was unlit there."""
    lit = np.zeros(scene.shape[:2], bool)
    for x, y in offsets:
        lit[y : y + _FL_H, x + _FL_WINDOW[0] + _FL_RAMP + margin : x + _FL_WINDOW[1] - _FL_RAMP - margin] = True
    lit[:10], lit[-10:] = False, False
    # Film darker than the holder cannot show a swap by brightness.
    lit &= scene[..., 1] > 0.01
    got, want = rgb[..., 1][lit], scene[..., 1][lit]
    return float(np.mean((got < 0.5 * want) | (got > 2.0 * want)))


@pytest.mark.parametrize("slide", [False, True], ids=["negative", "slide"])
def test_fixed_light_stitch_shows_film_not_holder(slide):
    offsets = ((0, 0), (360, 6))
    scene, parts, cfg = _fixed_light_case(offsets, slide=slide, holder=0.003 if slide else 0.002)
    rgb, _ = stitch_composite([p.copy() for p in parts], [None, None], cfg)
    assert _wrong_fraction(rgb, scene, offsets) < 0.001
    with mock.patch.object(stitch_logic, "lit_coverage", lambda warped, masks, *a: list(masks)):
        full_masks, _ = stitch_composite([p.copy() for p in parts], [None, None], cfg)
    assert _wrong_fraction(full_masks, scene, offsets) > 0.02, "full masks show the wedge"


def test_fixed_light_keeps_dense_slide_film_in_both_parts():
    """Dense film is dark in every part, so it is never unlit and both parts keep it."""
    _, parts, cfg = _fixed_light_case(slide=True, holder=0.003)
    warped, masks, canvas, decoded = _warped(parts, cfg)
    cover = stitch_logic.lit_coverage(warped, masks, canvas, decoded)
    assert not all(c is m for c, m in zip(cover, masks)), "the gate must open"
    shadow = (slice(100, 380), slice(640, 660))
    assert cover[0][shadow].all() and cover[1][shadow].all()


def test_fixed_light_three_parts():
    """The last part shares no lit film with the first, so it matches its gain to the middle one."""
    offsets = ((0, 0), (360, 6), (720, 12))
    scene, parts, cfg = _fixed_light_case(offsets)
    parts[2] = parts[2] * np.float32(1.25)
    rgb, _ = stitch_composite([p.copy() for p in parts], [None] * 3, cfg)
    assert _wrong_fraction(rgb, scene, offsets) < 0.001
    # The last part's own lit film, past the middle part's window.
    own = (slice(40, 760), slice(1300, 1420))
    ratio = float(np.median(rgb[own][..., 1] / scene[own][..., 1]))
    assert ratio == pytest.approx(1.0, abs=0.02)


@pytest.mark.parametrize(
    "offsets,slide",
    [(((0, 0), (360, 6)), False), (((0, 0), (360, 6)), True), (((0, 0), (360, 6), (720, 12)), False)],
    ids=["negative", "slide", "three-parts"],
)
def test_a_stitch_lit_across_the_strip_is_unchanged(offsets, slide):
    _, parts, cfg = _fixed_light_case(offsets, slide=slide, lit_window=False)
    warped, masks, canvas, decoded = _warped(parts, cfg)
    cover = stitch_logic.lit_coverage(warped, masks, canvas, decoded)
    assert all(c is m for c, m in zip(cover, masks))
    rgb, _ = stitch_composite([p.copy() for p in parts], [None] * len(parts), cfg)
    assert np.array_equal(rgb, _reference_composite(parts, cfg))


def test_light_drift_between_shots_is_not_unlit():
    _, parts, cfg = _fixed_light_case(lit_window=False)
    parts[1] = np.clip(parts[1] * np.float32(2**0.5), 0.0, 1.0)
    warped, masks, canvas, decoded = _warped(parts, cfg)
    cover = stitch_logic.lit_coverage(warped, masks, canvas, decoded)
    assert all(c is m for c, m in zip(cover, masks))


def test_a_misregistered_edge_does_not_cost_coverage():
    """A sharp edge a few px apart in one part reads unlit along a thin line only."""
    _, parts, cfg = _fixed_light_case()
    # A dark bar in the both-lit strip, shifted in the second part.
    parts[0][:, 676:680] = 0.01
    parts[1][:, 676 - 360 + 3 : 680 - 360 + 3] = 0.01
    warped, masks, canvas, decoded = _warped(parts, cfg)
    cover = stitch_logic.lit_coverage(warped, masks, canvas, decoded)
    assert not all(c is m for c, m in zip(cover, masks)), "the gate must open"
    near = (slice(40, 760), slice(660, 700))
    assert cover[0][near].all() and cover[1][near].all()


def test_windows_with_no_lit_strip_keep_the_masks():
    window = np.zeros(_FL_W, np.float32)
    window[200:500] = 1.0
    _, parts, cfg = _fixed_light_case(window=window)
    warped, masks, canvas, decoded = _warped(parts, cfg)
    cover = stitch_logic.lit_coverage(warped, masks, canvas, decoded)
    assert all(c is m for c, m in zip(cover, masks))


def test_lit_coverage_covers_every_covered_pixel():
    """A pixel in no coverage has no weight to normalize against and renders black."""
    for offsets in (((0, 0), (360, 6)), ((0, 0), (360, 6), (720, 12))):
        _, parts, cfg = _fixed_light_case(offsets)
        warped, masks, canvas, decoded = _warped(parts, cfg)
        cover = stitch_logic.lit_coverage(warped, masks, canvas, decoded)
        assert not all(c is m for c, m in zip(cover, masks)), "the gate must open"
        assert np.array_equal(np.any(cover, axis=0), np.any(masks, axis=0))
        for c, m in zip(cover, masks):
            assert not (c & ~m).any()


def _falloff_pair(depth, top=700, h=1200, w=900):
    """Two shots of one film strip overlapping on rows 500..``top``, each darker toward its own
    edge, the second also 10% brighter overall."""
    rng = np.random.default_rng(4)
    film = (0.3 + 0.02 * cv2.GaussianBlur(rng.random((h, w), dtype=np.float32), (0, 0), 2.0))[..., None].repeat(3, -1)
    rows = np.arange(h, dtype=np.float32)[:, None, None]
    ref_mask = np.broadcast_to(rows[..., 0] < top, (h, w))
    mov_mask = np.broadcast_to(rows[..., 0] >= 500, (h, w))
    ref = film * (1.0 - depth * np.clip((rows - 450) / 250, 0, 1))
    mov = film * (1.0 - depth * np.clip((750 - rows) / 250, 0, 1)) * np.float32(1.1)
    ref = np.where(ref_mask[..., None], ref, 0).astype(np.float32)
    mov = np.where(mov_mask[..., None], mov, 0).astype(np.float32)
    return ref, ref_mask.copy(), mov, mov_mask.copy()


def _band_ratios(ref, mov, top=700):
    return [float(np.median(mov[b, 20:-20, 1] / ref[b, 20:-20, 1])) for b in np.array_split(np.arange(500, top), 10)]


def test_gain_matches_an_overlap_where_each_shot_falls_off_at_its_own_edge():
    ref, ref_mask, mov, mov_mask = _falloff_pair(0.05)
    single = mov.copy()
    negpy_core.scale_channels(single, negpy_core.compensation_gains(ref, ref_mask, mov, mov_mask, 1000))
    assert max(abs(1.0 - r) for r in _band_ratios(ref, single)) > 0.03
    stitch_logic.gain_compensate(ref, ref_mask, mov, mov_mask)
    assert max(abs(1.0 - r) for r in _band_ratios(ref, mov)) < 0.015


def test_gain_map_ignores_a_misregistered_edge_pattern():
    """Shots equal in tone but 2 px apart over hard stripes: the map stays flat, rather than
    printing the stripes into the moving part."""
    h, w = 800, 800
    stripes = np.where((np.arange(w) // 24) % 2 == 0, 0.6, 0.15).astype(np.float32)
    ref = np.broadcast_to(stripes[None, :, None], (h, w, 3)).copy()
    mov = np.roll(ref, 2, axis=1) * np.float32(0.8)
    mask = np.ones((h, w), bool)
    gains = np.asarray(negpy_core.compensation_gains(ref, mask, mov, mask, 1000), np.float32)
    field = stitch_logic.gain_map(ref, mask, mov, mask, gains)
    assert np.abs(field[..., 1] / np.float32(1.25) - 1.0).max() < 0.005


def test_gain_map_settles_on_the_global_gain_inside_the_moving_part():
    """Only the overlap and the blocks beside it depart from the global gain: a later part
    matches to this one, so a darkened interior would carry down a strip."""
    ref, ref_mask, mov, mov_mask = _falloff_pair(0.1)
    gains = np.asarray(negpy_core.compensation_gains(ref, ref_mask, mov, mov_mask, 1000), np.float32)
    field = stitch_logic.gain_map(ref, ref_mask, mov, mov_mask, gains)
    scale = field.shape[0] / ref.shape[0]
    interior = field[int(1000 * scale) :]
    assert np.abs(interior / gains - 1.0).max() < 0.005


def test_gain_map_puts_each_block_where_it_was_measured():
    """On the short axis the blocks tile the working size exactly: a ratio that changes along
    it comes back at the rows it was measured at."""
    h, w = 482, 512
    rng = np.random.default_rng(3)
    ref = (0.3 + 0.05 * rng.random((h, w, 3))).astype(np.float32)
    ratio = np.exp(0.7 * np.arange(h, dtype=np.float32) / h)[:, None, None]
    mov = (ref / ratio).astype(np.float32)
    mask = np.ones((h, w), bool)
    gains = np.asarray(negpy_core.compensation_gains(ref, mask, mov, mask, 1000), np.float32)
    field = stitch_logic.gain_map(ref, mask, mov, mask, gains)
    assert np.abs(field[100:380, 50:-50, 1] / ratio[100:380, :, 0] - 1.0).max() < 0.003


def test_gain_of_a_reference_channel_at_zero_stays_finite():
    ref, ref_mask, mov, mov_mask = _falloff_pair(0.05)
    ref[..., 2] = 0.0
    stitch_logic.gain_compensate(ref, ref_mask, mov, mov_mask)
    assert np.isfinite(mov).all()


def test_gain_map_reaches_as_far_into_each_part_of_a_strip():
    """Blocks are a share of the part: on a 1x3 strip the overlap's falloff stays out of the
    middle of each part, as on a pair."""
    h, pw, step = 600, 900, 700
    scene = _scene(h=h, w=2 * step + pw)
    yy, xx = np.mgrid[0:h, 0:pw].astype(np.float32)
    r2 = ((xx - (pw - 1) / 2) ** 2 + (yy - (h - 1) / 2) ** 2) / ((pw / 2) ** 2 + (h / 2) ** 2)
    vignette = (1 - 0.1 * r2)[..., None].astype(np.float32)
    parts = [scene[:, x : x + pw] * vignette for x in (0, step, 2 * step)]
    cfg = StitchConfig(
        stitch_enabled=True,
        stitch_paths=("/b", "/c"),
        stitch_transforms=tuple((1.0, 0.0, float(x), 0.0, 1.0, 0.0) for x in (0, step, 2 * step)),
        stitch_canvas=(2 * step + pw, h),
        stitch_sizes=((pw, h),) * 3,
    )
    rgb, _ = stitch_composite([p.copy() for p in parts], [None] * 3, cfg)
    for x in (step, 2 * step):
        centre = (slice(h // 2 - 80, h // 2 + 80), slice(x + pw // 2 - 80, x + pw // 2 + 80))
        assert np.median(rgb[centre][..., 1] / scene[centre][..., 1]) == pytest.approx(1.0, abs=0.004)


def test_a_measured_stitch_drops_the_roll_distortion_correction():
    from negpy.domain.models import WorkspaceConfig
    from negpy.features.geometry.models import GeometryConfig

    def config(k1):
        stitch = StitchConfig(stitch_enabled=True, stitch_paths=("/b",), stitch_k1=k1)
        return replace(WorkspaceConfig(), stitch=stitch, geometry=GeometryConfig(distortion_k1=0.02))

    assert config(0.023).geometry.distortion_k1 == 0.0
    # A stitch made before the lens was measured keeps the slider.
    assert config(0.0).geometry.distortion_k1 == 0.02


def _lens(straight, k1):
    """The part a lens with radial ``k1`` would capture of ``straight``: captured pixel q shows
    the straight image at the straightened position of q."""
    h, w = straight.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    src = stitch_logic.straighten_points(np.c_[xs.ravel(), ys.ravel()].astype(np.float64), (w, h), k1)
    mx, my = (src[:, i].reshape(h, w).astype(np.float32) for i in (0, 1))
    return negpy_core.remap(np.ascontiguousarray(straight), mx, my, "cubic", "replicate")


def test_straighten_points_inverts_the_lens_model():
    w, h, k1 = 1600, 1067, 0.03
    pts = np.array([[0.0, 0.0], [1599.0, 1066.0], [800.0, 20.0], [799.5, 533.0]])
    straight = stitch_logic.straighten_points(pts, (w, h), k1)
    c = np.array([(w - 1) / 2, (h - 1) / 2])
    d = straight - c
    back = c + d * (1 + k1 * (d**2).sum(1) * 4 / (w * w + h * h))[:, None]
    np.testing.assert_allclose(back, pts, atol=1e-9)


def test_register_parts_measures_the_lens_and_lines_the_parts_up():
    """Each part bows the overlap its own way; the shared k1 straightens both so every match
    lands on its partner, which no similarity alone can do."""
    k1 = 0.03
    scene = _scene()
    parts = [_lens(scene[:, :_P0_W].copy(), k1), _lens(scene[:, 720 : 720 + _P1_W].copy(), k1)]
    transforms, canvas, found = register_parts(parts)
    assert found == pytest.approx(k1, abs=0.003)
    np.testing.assert_allclose(transforms[1][:, :2], np.eye(2), atol=1e-3)
    np.testing.assert_allclose(transforms[1][:, 2] - transforms[0][:, 2], [720.0, 0.0], atol=0.5)


def _lens_matches(k1, false_share, seed=5):
    """Matches of a 1600x1067 pair overlapping by 400 columns, as a lens with radial ``k1``
    places them, with ``false_share`` of them replaced by random points."""
    rng = np.random.default_rng(seed)
    size = (1600, 1067)
    c = np.array([(size[0] - 1) / 2, (size[1] - 1) / 2])
    inv_hd2 = 4.0 / (size[0] ** 2 + size[1] ** 2)

    def capture(p):
        d = p - c
        return c + d * (1 + k1 * (d**2).sum(1) * inv_hd2)[:, None]

    mov = np.c_[rng.uniform(5, 395, 3000), rng.uniform(5, 1060, 3000)]
    ref = mov + [1200.0, 0.0]
    mov, ref = capture(mov), capture(ref)
    false = rng.random(len(mov)) < false_share
    ref[false] = np.c_[rng.uniform(1200, 1600, false.sum()), rng.uniform(0, 1067, false.sum())]
    return mov, ref, size, size


def test_estimate_k1_sees_a_mild_lens_through_false_matches():
    """A false match costs the cap at every k1; the gate weighs only the true ones, so a mild
    bow is kept."""
    assert stitch_logic.estimate_k1(_lens_matches(0.01, 0.3)) == pytest.approx(0.01, abs=0.001)


def test_estimate_k1_cannot_tell_a_straight_lens():
    assert stitch_logic.estimate_k1(_lens_matches(0.0, 0.3)) is None


def test_a_pair_that_cannot_tell_leaves_the_lens_to_the_others(monkeypatch):
    scene = _scene(w=2600)
    parts = [scene[:, x : x + 1200].copy() for x in (0, 700, 1400)]
    found = iter([0.004, None])
    monkeypatch.setattr(stitch_logic, "estimate_k1", lambda m: next(found))
    assert register_parts(parts)[2] == 0.004


def test_register_parts_measures_a_barrel_lens():
    scene = _scene()
    parts = [_lens(scene[:, :_P0_W].copy(), -0.03), _lens(scene[:, 720 : 720 + _P1_W].copy(), -0.03)]
    assert register_parts(parts)[2] == pytest.approx(-0.03, abs=0.003)


def test_a_part_has_no_bright_rim():
    """Cubic lobes over the zero border brighten a flat part's edge pixels; the mask drops them."""
    flat = np.full((200, 300, 3), 0.5, np.float32)
    shift = np.array([[1.0, 0.0, 10.3], [0.0, 1.0, 7.6]])
    for k1 in (0.0, 0.03):
        warped, mask = stitch_logic.warp_into_canvas(flat, shift, (330, 230), k1=k1)
        assert mask.sum() > 50_000
        assert np.abs(warped[mask] - 0.5).max() < 1e-3


def test_a_pair_that_fails_straight_registers_with_the_other_pairs_lens(monkeypatch):
    """The inlier gate runs again at the measured k1 before a pair is refused."""
    k1 = 0.03
    scene = _scene(w=2600)
    parts = [_lens(scene[:, x : x + 1200].copy(), k1) for x in (0, 700, 1400)]
    fit = stitch_logic._fit_matches
    first = {}

    def straight_fails_once(matches, k):
        key = id(matches[0])
        if k == 0.0 and not first:
            first[key] = True
        return None if k == 0.0 and key in first else fit(matches, k)

    monkeypatch.setattr(stitch_logic, "_fit_matches", straight_fails_once)
    transforms, _, found = register_parts(parts)
    assert found == pytest.approx(k1, abs=0.003)
    assert len(transforms) == 3


def test_a_pair_that_fails_at_every_lens_is_refused(monkeypatch):
    _, part0, part1, _ = _parts()
    monkeypatch.setattr(stitch_logic, "_fit_matches", lambda matches, k: None)
    with pytest.raises(StitchError):
        register_parts([part0, part1])


def test_register_parts_keeps_a_straight_lens_straight():
    _, part0, part1, _ = _parts()
    assert register_parts([part0, part1])[2] == 0.0


def test_composite_of_straightened_parts_matches_the_scene():
    k1 = 0.03
    scene = _scene()
    parts = [_lens(scene[:, :_P0_W].copy(), k1), _lens(scene[:, 720 : 720 + _P1_W].copy(), k1)]
    transforms, canvas, found = register_parts(parts)
    cfg = StitchConfig(
        stitch_enabled=True,
        stitch_paths=("/p1",),
        stitch_transforms=tuple(tuple(float(v) for v in m.ravel()) for m in transforms),
        stitch_canvas=canvas,
        stitch_sizes=tuple((p.shape[1], p.shape[0]) for p in parts),
        stitch_k1=found,
    )
    warped = [stitch_logic.warp_into_canvas(p, t, canvas, k1=found) for p, t in zip(parts, transforms)]
    both = warped[0][1] & warped[1][1]
    assert both.sum() > 100_000
    assert np.median(np.abs(warped[0][0] - warped[1][0]).mean(-1)[both]) < 0.01
    rgb, _ = stitch_composite([p.copy() for p in parts], [None, None], cfg)
    assert rgb.shape[:2] == (canvas[1], canvas[0])


def test_seam_runs_through_the_middle_of_a_featureless_overlap():
    """In a clear sky every path costs about the same; the cut stays off both coverage edges,
    where the cross-fade has no room."""
    h, w = 1200, 900
    rng = np.random.default_rng(6)
    sky = 0.4 + 0.1 * np.linspace(0, 1, h, dtype=np.float32)[:, None] + 0.002 * rng.standard_normal((h, w)).astype(np.float32)
    img = np.repeat(sky[..., None], 3, -1)
    rows = np.arange(h)[:, None]
    masks = [np.broadcast_to(rows < 700, (h, w)).copy(), np.broadcast_to(rows >= 400, (h, w)).copy()]
    warped = [np.where(m[..., None], img, 0).astype(np.float32) for m in masks]
    seams = stitch_logic.find_seams(warped, masks, (w, h))
    edge = seams[0] & ~np.roll(seams[0], -1, 0)
    cut = edge & (rows < 699)
    assert cut.any(axis=0).all()
    # The search ends the cut at the overlap's corners, so the sides ramp in from its edge.
    cut_rows = np.where(cut[:, 100:-100])[0]
    assert 460 < cut_rows.min() and cut_rows.max() < 640


def test_gain_needs_enough_lit_overlap():
    ref = np.full((64, 64, 3), 0.4, np.float32)
    mov = np.full((64, 64, 3), 0.2, np.float32)
    small = np.zeros((64, 64), bool)
    small[:10, :10] = True
    stitch_logic.gain_compensate(ref, small, mov, small)
    assert float(mov[0, 0, 0]) == pytest.approx(0.2)


def test_registered_panorama_lit_coverage_is_the_masks():
    _, part0, part1, _ = _parts()
    cfg = _registered_config(part0, part1)
    warped, masks, canvas, decoded = _warped([part0, part1], cfg)
    cover = stitch_logic.lit_coverage(warped, masks, canvas, decoded)
    assert all(c is m for c, m in zip(cover, masks))
