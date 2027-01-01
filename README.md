# FaceSwapOffline

**Fully offline, photorealistic face swap for Android** — designed, measured
and tuned for the **Redmi Note 14 Pro 4G (Helio G100-Ultra)** CPU, and
validatable end-to-end on any machine via the bundled Python reference.

- No internet permission. No telemetry. Your photos never leave the device.
- One APK (~212 MB) with a fast int8 engine **built in**, plus an optional
  fp16 "Quality Pack" for maximum realism.
- Every pipeline constant was validated on real models *before* writing the
  app: ID-cos 0.82–0.85, dE2000 skin 5.8, realism 8–8.5/10 (see
  `docs/TESTING.md`).

## Quick start (recommended: one command in Termux)

The APK is ~212 MB *because it contains the swap neural network* — GitHub
does not host binaries in repos, so the build fetches public model releases
and assembles everything automatically.

1. Put `FaceSwapOffline-v1.0.2.zip` in your phone's Downloads folder.
2. In Termux (run `termux-setup-storage` once if storage is not linked):

```bash
cd ~ && rm -rf FaceSwapOffline && unzip -o ~/storage/downloads/FaceSwapOffline-v1.0.2.zip -d FaceSwapOffline && bash FaceSwapOffline/termux-setup.sh
```

The interactive script creates the private repo (deleting an existing one
after asking you), builds **your personal signing key** (name and password
of your choice, PKCS12), stores it only in repo **Secrets**
(`ANDROID_KEYSTORE_B64`, `ANDROID_KEYSTORE_PASSWORD`, `ANDROID_KEY_ALIAS`,
`ANDROID_KEY_PASSWORD` — never committed to git), and pushes the project.
A key backup is kept at `~/signing-backup-FaceSwapOffline/release.p12`.

3. When CI turns green (~40–70 min), the **v1.0.2** release is published
   automatically with:
   - `app-release.apk` — signed with your personal key, install immediately.
   - `app-debug.apk` — debug build.
   - `qualitypack.zip` — fp16 quality engine (278 MB side-load).

If a job fails, the workflow files a diagnostic issue containing the failing
log tail — no manual log digging. (The previous `ubuntu-latest` → Ubuntu 26
image breakage is fixed by pinning `ubuntu-24.04`.)

### Local build (optional)

```bash
# JDK 17 + Android SDK 34 + NDK 26 required
python scripts/download_models.py --out models
python scripts/prepare_models.py --models models --calib calibration \
    --out app/src/main/assets/models
./gradlew :app:assembleDebug
```

## Using the app

1. Pick the **target photo** (the photo to change) and the **source face**
   (the person to put in).
2. Tap **Swap**. Expect 1.5–4 s (fast engine) on a Helio G100-Ultra.
3. The result is saved to `Pictures/FaceSwapOffline` with two live quality
   numbers: identity similarity (should be ≥ 0.4 on decent photos) and
   processing time.

### Installing the Quality Pack (maximum realism)

The fp16 engine renders finer skin texture than int8 (measured self-consistency
≈ 1.00 vs 0.83). Because it is 278 MB it ships as a side-loadable pack:

1. Download `qualitypack.zip` from the GitHub Release (with your browser).
2. App → Settings (gear) → **Install quality pack** → choose the zip.
3. Select the **Quality pack** engine. Expect ~3–8 s per swap.

## Why these exact models? (validated facts)

- `inswapper_128` **requires the w600k_r50 embedding space** — the smaller
  "mbf" recognizer produces no-op swaps through inswapper's latent mapping
  (measured: cos 0.02 vs 0.93). The app therefore ships `w600k_r50_int8`
  (42 MB, int8, cos 0.991 vs fp32).
- Latent: `normalize(embedding @ emap)`, emap = the last initializer inside
  the public ONNX (512×512, byte-identical across all mirrors).
- The 128-px alignment template is the arcface 112 template **shifted by
  8 px** — ported exactly, verified to 1e-13 against scikit-image.
- GFPGAN restoration is impossible on this CPU (340 MB, tens of seconds);
  realism instead comes from a measured composite: band-limited
  low-frequency harmonization, LAB color matching, real grain transfer,
  parsing-based masking that keeps hair/neck intact.

See `docs/ARCHITECTURE.md` for the full design and the measurements behind
every constant, and `reference/` for the runnable ground-truth pipeline.

## Repository layout

```
app/                    Kotlin/Compose app + JNI composite (C++17)
calibration/            public-domain calibration faces (NASA) + attribution
docs/                   architecture, GPU experiment, licenses, testing
reference/              validated Python pipeline (ground truth for the port)
scripts/                model download / prepare / pack scripts (CI + local)
.github/workflows/      build: models → gates → APK → release
```

## Licenses & responsible use

- Code: Apache-2.0.
- Models: NOT in this repo; fetched at build time from official public
  releases. InsightFace/CelebAMask-HQ/NVIDIA weights are **non-commercial
  research** — personal use only, do not sell the APK. Details:
  `docs/MODEL_LICENSES.md`.
- Do not create misleading or harmful imagery of real people. Laws on
  synthetic media apply to you.
