# Testing & QA harness

## What was already validated (before any Android code was written)

The Python reference (`reference/ref_pipeline.py`) runs the *exact* pipeline
on public-domain NASA portraits and measures:

| Metric | Fast (int8) | Quality (fp32/fp16) | Gate |
|---|---|---|---|
| Full-pipeline ID-cos (result vs source) | 0.72 / 0.61 | 0.85 / 0.82 | ≥ 0.30 |
| Raw engine swap-cos | 0.93 (self-check) | 0.931 / 0.9309 | ≥ 0.30 |
| dE2000 skin (harmonization) | 12.4 | 5.8–5.9 | informational |
| PSNR outside mask | 99 dB | 99 dB | ≥ 38 dB |
| no-op t | 0.032 | 0.032 | ≥ 0.02 |
| Vision-model realism (1–10) | 5 / 3.5 | 8.5 / 8 | report |

Quantization gates (CI fails the build if any are missed):

- `w600k_r50_int8`: mean cos vs fp32 ≥ 0.98 (measured 0.991)
- `det_10g_int8`: bbox IoU vs fp32 ≥ 0.95 (measured 0.991), kps ≤ 2.5 px (0.75)
- `segformer_b0_int8`: class-mask IoU ≥ 0.97 (measured 0.994)
- `inswapper_128_int8`: identity self-consistency ≥ 0.75 (measured 0.83)

## Golden vectors

- `app/src/test/resources/umeyama_golden.json` — geometry ground truth from
  the numpy/scikit reference; the JVM unit test asserts < 1e-4 deviation.
  CI runs this before assembling the APK.

## Regenerating everything

```bash
pip install numpy onnx onnxruntime opencv-python-headless scikit-image
python scripts/download_models.py --out models
python scripts/make_calib_assets.py --portraits <raw_portraits> --out calibration
python scripts/prepare_models.py --models models --calib calibration --out app/src/main/assets/models
python reference/ref_pipeline.py          # end-to-end proof + metrics JSON
```

## On-device acceptance test (your phone)

1. Install the APK, swap 5 photos of your own with a clear source face.
2. Fast engine: expect 1.5–4 s per swap, result face clearly the source person.
3. Install the quality pack, repeat: expect 3–8 s, visibly finer texture.
4. Send yourself the gate metrics from the result card (shown under each
   result) — ID-cos should be ≥ 0.4 for well-lit, frontal faces.
