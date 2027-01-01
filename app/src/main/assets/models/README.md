# Models are prepared at build time
This directory is filled automatically:

- **CI**: `.github/workflows/build.yml` downloads the public models and runs
  `scripts/prepare_models.py`, which writes the quantized int8 models and
  `emap.raw` here before the APK is assembled.
- **Local build**: run
  `python scripts/download_models.py --out models && python scripts/prepare_models.py --models models --calib calibration --out app/src/main/assets/models`

Model files are never committed: the InsightFace models are
non-commercial-research licensed and large (see docs/MODEL_LICENSES.md).
