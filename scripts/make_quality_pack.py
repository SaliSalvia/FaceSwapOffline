#!/usr/bin/env python3
"""Package the fp16 quality engine as qualitypack.zip with a sha256 manifest."""
import argparse
import hashlib
import json
import os
import zipfile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    src = os.path.join(args.models, "inswapper_128_fp16.onnx")
    h = hashlib.sha256()
    with open(src, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    sha = h.hexdigest()

    manifest = {
        "kind": "quality",
        "model": "inswapper_128_fp16.onnx",
        "engine": "inswapper_128",
        "precision": "fp16",
        "sha256": sha,
        "bytes": os.path.getsize(src),
        "note": "maximum-quality swap engine for FaceSwapOffline (Tier-L devices)",
    }
    dst = os.path.join(args.out, "qualitypack.zip")
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:
        z.writestr("pack.json", json.dumps(manifest, indent=2))
        z.write(src, "inswapper_128_fp16.onnx")
    print(f"qualitypack.zip written: {os.path.getsize(dst)/1e6:.1f} MB")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
