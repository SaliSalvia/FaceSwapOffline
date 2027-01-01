# FaceSwapOffline — Tier-L Architecture (Redmi Note 14 Pro 4G)

**Target device**: Redmi Note 14 Pro 4G — MediaTek Helio G100-Ultra (6 nm),
2× Cortex-A76 @ 2.2 GHz + 6× Cortex-A55 @ 2.0 GHz, Mali-G57 MC2 (2 cores),
LPDDR4X, Android 14 (HyperOS), 8/12 GB RAM.

**Key hardware fact**: the Helio G100-Ultra has **no NPU accessible to third-party
apps** (the MediaTek APU is not programmable through QNN/ONNX Runtime for
regular apps). Therefore this architecture is **CPU-first** by design. Every
component below was validated end-to-end on real models before writing the
app code (see `reference/` and the QA numbers in this document).

---

## 1. What changed vs. the earlier (QNN-centric) design

| | Old design (generic tiers) | This design (validated for this phone) |
|---|---|---|
| Accelerator | QNN / HTP fp16-int8 paths | **None.** CPU (MLAS/XNNPACK) only |
| Swap engine | fp16 everywhere + NPU packs | **int8 fast (built-in) + fp16 quality (pack)** |
| Recognizer | w600k_mbf (mobile) | **w600k_r50 int8** — the mbf embedding space produces no-op swaps through inswapper's emap (measured: cos 0.02 vs 0.93), so r50 is *mandatory* |
| Landmarks | 2d106det Umeyama | det_10g 5-point kps (canonical insightface alignment; validated) |
| GFPGAN restore | planned as HD pack | **dropped** — 340 MB model, seconds of CPU per face; replaced by the composite chain below |
| APK | multi-pack NPU system | one APK (~215 MB, int8 engine inside) + optional fp16 pack |
| Quality control | theoretical | every stage numerically validated in `reference/` before porting |

## 2. Model roster (all public, no email waiting required)

| Model | Size in APK | Role | Notes |
|---|---|---|---|
| `det_10g_int8.onnx` | 4.5 MB | SCRFD face detection + 5 kps | int8, verified IoU 0.991 vs fp32, kps ≤0.75 px |
| `w600k_r50_int8.onnx` | 42 MB | ArcFace identity embeddings | **r50 space required by inswapper emap**; int8 cos 0.991 |
| `emap.raw` | 1.0 MB | 512×512 fp32 latent projection | extracted from inswapper; `latent = norm(embedding @ emap)` |
| `inswapper_128_int8.onnx` | 139 MB | swap generator (fast) | QDQ int8, real-data calibrated |
| `segformer_b0_int8.onnx` | 4.9 MB | 19-class face parsing (mask) | int8, IoU 0.994 vs fp32 |
| *(pack)* `inswapper_128_fp16.onnx` | 278 MB | swap generator (quality) | GitHub Release asset, SAF-imported |

APK ≈ 212 MB with the fast engine inside (within the 100–270 MB budget).
The quality pack is optional because it alone is larger than the whole APK.

## 3. The two engines

| | Fast (built-in) | Quality (pack) |
|---|---|---|
| Model | int8 QDQ | fp16 |
| Expected time per swap on Helio G100 | ~1.5–4 s | ~3–8 s |
| Identity self-consistency vs fp32 | measured 0.83 (visible fine-texture speckle) | measured ≈1.00 (0.9309 vs 0.9310 swap-cos) |
| Use when | previewing, batch queues | final "completely natural" output |

Both engines implement the same `Swapper` interface; the pipeline takes the
active engine at run time. An automatic **identity gate** (§5) verifies every
output and suggests the quality pack when the fast engine's result is weak.

## 4. Pipeline (12 stages, constants frozen from the reference)

```
decode (EXIF, ≤2560px)
  → det_10g (640 canvas, RGB (x−127.5)/128, thr 0.5, NMS 0.4)
  → alignment (umeyama similarity → arcface template; 128-space template is
      ARC_DST + 8 px x-shift — ported exactly from insightface face_align.py)
  → w600k_r50 embedding (112 crop, RGB (x−127.5)/127.5, L2)
  → latent = normalize(embedding @ emap)
  → inswapper (128 crop RGB [0,1] + latent) → fake 128
  → paste-back (bicubic inverse-warp into a 2.4×face region)
  → segformer_b0 parsing on a tight 1.7×face crop (512², ImageNet norm)
  → mask = (eroded aligned-crop core ∧ ¬non-face classes) ∪ (face classes ∧
      support), pulled back from hair/neck by faceH/28, dilated faceH/30
  → C++ composite (below)
  → identity gate: re-detect + re-embed the result, cos vs source
  → save JPEG 96 to MediaStore, report metrics
```

## 5. Tier-L composite (the "completely natural" part)

Since GFPGAN is impossible on this CPU, realism comes from a validated
post-processing chain (each constant was tuned with real metrics in
`reference/ref_pipeline.py`):

1. **Identity-safe low-frequency harmonization** — very-low-frequency
   correction (σ = faceH/2.5, gain 0.50, alpha-weighted) fixes the lighting
   gradient *without* restoring the target's bone structure (a plain
   low-frequency merge measurably masculinizes/de-identifies the swap —
   that failure was found and fixed during validation).
2. **Boundary ring correction** (σ = faceH/8, gain 0.95, ring width faceH/10)
   kills seams at the mask edge.
3. **LAB a/b mean shift** (α = 0.70) matches the target photo's color
   environment (dE2000 skin ≈ 5.8 vs ≈ 8+ without).
4. **Real micro-texture transfer** — the original photo's high-pass
   (σ = 1.6, clipped to ±2σ, gain 0.55) brings the *actual* film grain /
   sensor noise onto the swapped face; plus 0.35σ synthetic grain.
5. **Unsharp** 0.35@σ2 on the fake region.
6. **Feathered alpha** (σ = faceH/24) over the union mask.

Measured on PD test portraits (Python reference, fp32 engine):
ID-cos 0.82–0.85, dE2000 skin 5.8–5.9, PSNR outside mask 99 dB,
visual realism 8–8.5/10 (vision-model QA), no-op detector t ≈ 0.032.

## 6. Runtime engineering for Helio G100-Ultra

- **ONNX Runtime 1.18 AAR** (arm64-v8a only): MLAS NEON kernels for the QDQ
  int8 models; XNNPACK EP attempted for the fp16 pack, silent CPU fallback.
- **Threads**: default 6 (2×A76 + 4×A55); user-tunable 2–8.
- **Memory**: models mmapped from uncompressed APK assets; one swap session
  at a time; large-heap manifest flag; images capped at 2560 px.
- **UX**: WorkManager foreground service (dataSync type, Android 14),
  staged progress notifications, results saved via MediaStore — the app holds
  **no INTERNET permission at all**; the quality pack is imported from a
  file the user downloads.
- **C++ composite**: O(n) sliding morphology, pyramid blurs for large σ,
  LAB conversion only where visible. Region-limited so cost scales with the
  face, not the photo.

## 7. Engine health + quality gates (runtime)

- **no-op detection**: mean |fake − aligned target| < 0.02 → engine broken →
  error + engine switch advice.
- **identity gate**: cos(result, source) < 0.35 → warn: try the quality pack
  or a better source photo.
- **A/B on-device benchmark** guidance is in docs/GPU_EXPERIMENT.md if you
  ever want to test Mali-G57 (Vulkan) as a third path.

## 8. Verified facts this design is built on

- inswapper requires **w600k_r50** embeddings (mbf → no-op, measured).
- latent = normalize(embedding @ emap); emap = last initializer of the ONNX
  (named `buff2fs`, 512×512, byte-identical across all public copies).
- 128-space alignment template = 112 template + 8 px (no rescale).
- int8 swap engine: identity preserved (0.72/0.61 full-pipeline gate on the
  two test pairs) but with visible texture speckle → shipped as "fast",
  with the fp16 pack as the quality path.
- fp16 model = 0.999 self-consistency (0.9309 vs 0.9310 on the same swap).

All of these numbers regenerate with `reference/ref_pipeline.py` and
`reference/quantize_models.py`.
