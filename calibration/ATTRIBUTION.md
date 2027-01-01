# Calibration data attribution

The files in this directory are aligned face crops and detection canvases
derived from **NASA image-library portraits** (images-assets.nasa.gov),
which are works of the U.S. federal government and therefore in the
**public domain**.

- Source queries: "astronaut portrait", "astronaut official portrait",
  "astronaut class" via the public NASA images API
  (`images-api.nasa.gov/search`).
- Original files: 14 portraits, NASA IDs listed in
  `reference/` run logs; re-download with
  `scripts/make_calib_assets.py --portraits <dir> --out calibration`.
- Processing performed: EXIF-safe decode, SCRFD detection, insightface
  alignment to 112/128, JPEG re-encode.

They are used exclusively as **calibration inputs for int8 quantization**
and as **regression test fixtures** — no person's likeness is used for
training or identification.

If you replace them with your own photos (recommended for privacy), rerun
`scripts/make_calib_assets.py` before `scripts/prepare_models.py`.
