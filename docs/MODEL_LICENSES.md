# Model licenses — read before distributing

The application code is Apache-2.0. The neural network weights are **not**
committed to this repository and are **not** owned by this project.

| Model | Source | License terms |
|---|---|---|
| det_10g (SCRFD), w600k_r50, inswapper_128 | deepinsight/insightface | InsightFace models are released **for non-commercial research purposes only**. Using them in a personal, private app for your own photos is consistent with research/personal use. Do not sell the app or offer it as a service. |
| inswapper_128_fp16 pack | facefusion/facefusion-assets mirror of the same model | Same as above (identical weights, re-exported). |
| segformer_b0 (face parsing) | yakhyo/face-parsing | Trained on CelebAMask-HQ (**non-commercial research**) with an NVIDIA MiT encoder (**NVIDIA Source Code License, non-commercial**). Same personal-use conclusion. |

Practical rules for this project:

1. **Never commit model weights** — `.gitignore` already excludes them; CI
   downloads them at build time from the official public releases.
2. **Never publish the APK or the quality pack commercially.**
3. Personal use (swapping your own photos, privately) is the intended use.
4. If you later want a commercial product, you must replace these models with
   properly licensed ones — the pipeline is model-agnostic behind its
   interfaces.

## Calibration data

`calibration/` contains aligned face crops derived from NASA image-library
portraits (public domain, U.S. government work). See
`calibration/ATTRIBUTION.md`.
