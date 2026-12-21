# Optical Dust and Scratch ML Pipeline (`v0.2.0-alpha`)

`Optical Removal -> Method: ML` ([defect_model.py](../negpy/features/retouch/defect_model.py)) runs three ONNX models downloaded on demand into `<cache_dir>/defect_model/defect_model_v0.2.0-alpha/` (`DefectDownloadDialog`). Downloads verify pinned SHA-256 digests in `_ASSETS`, and missing weights fall back to `Standard`.

1. **`defect_dino_ctx_v0.2.0-alpha.onnx`** (`DINOv2-Small-Reg4`): runs once per frame on an upright positive `336x336` view and emits `[1, 768, 24, 24]` semantic patch tokens.
2. **`defect_mask_v0.2.0-alpha.onnx`** (`DualScalePhysicsUNet`): predicts `[z_spot, z_hair, z_core, dd_r, dd_g, dd_b]` up to `ML_DETECT_MAX = 4096` px on GPU or CoreML. `CPUExecutionProvider` (used on packaged Windows and Linux builds without GPU `onnxruntime`) caps detection at `ML_DETECT_MAX_CPU = 2240` px.
3. **`defect_flow_refiner_v0.2.0-alpha.onnx`** (`OpticalFlowRefinerUNet`): a 1-step MeanFlow `128x128` structure refiner (`t = 0.5`) across high-contrast PatchMatch boundaries.

---

## 1. Supervision Contract

Hardware infrared channels measure surface dust and scratches directly because C-41 and E-6 dyes transmit infrared light. Camera scans, flatbeds without IR, B&W silver film, and Kodachrome lack usable IR and use the optical ML route.

`v0.2.0-alpha` trains on roll-disjoint 4-channel `RGB+IR` scanner frames paired with a causal Beer-Lambert IR optical defect compositor:
- NegPy's IR pipeline produces `y_spot`, `y_hair`, `y_core`, signed Beer-Lambert residuals `dd_rgb`, IR-verified clean crops, and intermediate-veil ignore collars.
- E-6 crops also remap into C-41 orange-mask transmittance with coupled `stats[3]` and `stats[4]` scaling to calibrate both polarities.
- Real 3-channel IR defects, 2D dye-cloud grain tiles, and 1-px scratch and hair skeletons convolved with real RGB+IR transverse profiles composite onto clean hard-negative scenes on `y_hair` and `y_spot`.

---

## 2. Detector Inputs and Cache Identity

1. **Live-film ROI (`detect_live_film_rois`)**: trims opaque slide holders and bare backlight margins before computing statistics (`stats_roi`) or tiling (`active_roi`).
2. **Extremum-preserving plane (`prepare_inp5`)**: builds `[R_area, G_area, B_area, Y_min, Y_max]` on linear transmittance $T \in [10^{-5}, 64]$ with Adobe RGB luma weights. Eroded $Y_{\min}$ and dilated $Y_{\max}$ preserve sub-pixel peaks across downsampling.
3. **Film-mode conditioning (`compute_frame_stats_vec`)**: passes `[P05(D_R), P05(D_G), P05(D_B), inv_span_Y, grain_cap, scale_code, polarity_code, chroma_code]` where $D = -\log_{10}(T)$. `polarity_code` is `+1` for negatives and `-1` for positives; `chroma_code` is `+1` (`C-41`), `0` (`E-6`), or `-1` (`B&W`).
4. **Coarse-to-fine and Radon passes**: frames above `1800` px run a `1344` px coarse pass whose hair ridges require fine-scale `p_hair` confirmation. Frames at or above `1600` px run `trace_ml_anchored_radon_scratches` on the area-averaged `radon_src` plane cached in `probs`.
5. **Cache and thread contracts**: `luma_bake_token`, `hair_bake_token`, and `_render_memo_key` append `ml_runtime_token()` (`<backend><detect_max>_<version>`) only when `defect_model_ready()` is true. Background threads call `set_background_ml_thread(True)` so ONNX CPU sessions and PatchMatch workers follow the quarter-core background limit.

---

## 3. Sparse ROI Healing

1. **Semi-transparent spot unmixing (`apply_ml_translucent_spot_unmix`)**: subtracts `dd_rgb` in log density on translucent specks (`score < 0.85`, `p_core < 0.48`), clamped to local clean film.
2. **Halo-excluded PatchMatch (`apply_ml_hair_heal`)**: `extract_ml_halo_avoid` excludes unrepaired sub-threshold scatter skirts (`p >= 0.20`) and unhealed sibling filaments from PatchMatch donors.
3. **Macro structure and grain restoration**: `apply_flow_structure_refiner` applies `17x17`-smoothed MeanFlow corrections across steep edges (`min_grad = 0.016`). `transplant_clean_film_texture` quilts density-matched `48x48` clean residual patches over healed ROI tiles.
