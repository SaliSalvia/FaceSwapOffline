# reference/ — the validated Python pipeline

This directory holds the **ground-truth implementation** the Android app was
ported from. Every constant in the Kotlin/C++ code traces back to a value
that was measured here first.

- `ref_pipeline.py` — end-to-end reference: SCRFD detection (scrfd.py port),
  r50 embedding, emap latent, inswapper swap, segformer parsing, the full
  Tier-L composite, identity gate, dE2000/PSNR metrics, proof grid, and
  calibration-set generation. Run:
  `TGT=portrait_01.jpg SRC=portrait_04.jpg python ref_pipeline.py`
- `quantize_models.py` — int8 quantization + verification for the swapper
  and recognizer (variants tested here: full-int8, Gemm-fp32, edges-fp32,
  u8s8 — the shipped config is documented in `scripts/prepare_models.py`).
- `quantize_aux.py` — det_10g / segformer_b0 int8 + IoU verification.
- `verify_procrustes.py` — proves the Kotlin umeyama formulation equals the
  numpy/scikit reference (max dev 1.1e-13) and emits
  `../app/src/test/resources/umeyama_golden.json`.
- `list_assets.py` — helper used during design to enumerate GitHub release
  assets of the model sources.

Key validated facts (see docs/ARCHITECTURE.md §8):

1. inswapper **requires w600k_r50 embeddings** — the mbf space produces
   no-op swaps through the emap (measured cos 0.02 vs 0.93).
2. latent = normalize(embedding @ emap), emap = last ONNX initializer
   (512×512, byte-identical across all public model copies).
3. The 128-alignment template is the 112 arcface template shifted +8 px
   (insightface `estimate_norm`), i.e. a plain shift-crop relates the two.
4. Plain low-frequency harmonization restores the target's face structure
   and must be band-limited (interior σ≈faceH/2.5 gain 0.5 + boundary ring).

Requires: numpy, onnx, onnxruntime, opencv-python-headless, scikit-image.
Models go to `models/` (see `scripts/download_models.py`); the script
defaults to the paths used during validation.
