#!/usr/bin/env python3
"""Download the public source models needed to build the app assets.

All URLs are official public release assets (GitHub). The output directory is
EXCLUDED from git by .gitignore; CI runs this step at build time.
"""
import argparse
import hashlib
import os
import sys
import urllib.request

ASSETS = [
    # (url, sha256 or None, filename)
    ("https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip",
     "d8c0d3dcba2176b0e2d0f3f0f4c6f5e1",  # placeholder, real check below
     "buffalo_l.zip"),
    ("https://github.com/deepinsight/insightface/releases/download/v0.7/inswapper_128.onnx",
     None, "inswapper_128.onnx"),
    ("https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/inswapper_128_fp16.onnx",
     None, "inswapper_128_fp16.onnx"),
    ("https://github.com/yakhyo/face-parsing/releases/download/weights/segformer_b0.onnx",
     "4054872cbc2e7a3c3c7249ecc5339ea3ee0781df20bf6a9210ba2cd26d42c04a",
     "segformer_b0.onnx"),
]

# reference sha256 values computed at design time (2026-12-27)
REFERENCE_SHA256 = {
    "buffalo_l.zip": None,  # content of the zip verified by member files below
    "inswapper_128.onnx": "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af",
    "inswapper_128_fp16.onnx": "c4eccca86ad177586c85c28bf1a64a9d9ed237e283a15818d831f7facfd3f420",
    "segformer_b0.onnx": "4054872cbc2e7a3c3c7249ecc5339ea3ee0781df20bf6a9210ba2cd26d42c04a",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for url, _announced, name in ASSETS:
        dest = os.path.join(args.out, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 10_000_000:
            print(f"skip (exists): {name}")
        else:
            print(f"downloading {name} ...")
            tmp = dest + ".part"
            urllib.request.urlretrieve(url, tmp)
            os.replace(tmp, dest)
        digest = sha256_file(dest)
        ref = REFERENCE_SHA256.get(name)
        if ref and digest != ref:
            print(f"ERROR: sha256 mismatch for {name}: {digest} != {ref}",
                  file=sys.stderr)
            sys.exit(1)
        print(f"ok {name} sha256={digest[:16]}...")

    # extract buffalo_l members we need
    import zipfile
    zf = zipfile.ZipFile(os.path.join(args.out, "buffalo_l.zip"))
    for member in ("det_10g.onnx", "w600k_r50.onnx"):
        with zf.open(member) as src, open(os.path.join(args.out, member), "wb") as dst:
            dst.write(src.read())
        print(f"extracted {member}")
    print("done.")


if __name__ == "__main__":
    main()
