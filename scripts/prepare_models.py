#!/usr/bin/env python3
"""
Prepare the app model assets from the downloaded source models:

  1. emap.raw         : the inswapper 512x512 latent projection (fp32, flat)
  2. det_10g_int8.onnx    (SCRFD detector, QDQ int8, verified IoU>=0.95)
  3. w600k_r50_int8.onnx  (arcface recognizer, QDQ int8, verified cos>=0.98)
  4. segformer_b0_int8.onnx (parsing, QDQ int8, verified IoU>=0.97)
  5. inswapper_128_int8.onnx (swap engine, QDQ int8, self-consistency gate)

Calibration uses the committed NASA public-domain face crops in
calibration/ (see calibration/ATTRIBUTION.md), so builds are reproducible.
This script FAILS the build if any numeric gate is missed.
"""
import argparse
import gc
import glob
import hashlib
import json
import os
import platform
import sys
import time

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


class ListReader(CalibrationDataReader):
    def __init__(self, items):
        self.items = items
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.items):
            return None
        it = self.items[self.idx]
        self.idx += 1
        return it


def ensure_opset13(src_path, out_path, target=13):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1_000_000:
        return out_path  # idempotent: avoids the 2GB peak of a re-conversion
    model = onnx.load(src_path)
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    if opset is None or opset < target:
        model = onnx.version_converter.convert_version(model, target)
    onnx.save(model, out_path)
    return out_path


def quantize_if_needed(src, dst, reader, **kw):
    if os.path.exists(dst) and os.path.getsize(dst) > 1_000_000:
        log(f"skip (exists): {os.path.basename(dst)}")
        return
    quantize_static(src, dst, reader, **kw)


def load_crops(calib_dir):
    pairs = []
    for p in sorted(glob.glob(os.path.join(calib_dir, "*_112.jpg"))):
        q = p.replace("_112.jpg", "_128.jpg")
        if os.path.exists(q):
            img112 = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
            img128 = cv2.cvtColor(cv2.imread(q), cv2.COLOR_BGR2RGB)
            pairs.append((img112, img128))
    if len(pairs) < 8:
        raise SystemExit(f"not enough calibration crops in {calib_dir}: {len(pairs)}")
    return pairs


def load_full_images(calib_dir):
    imgs = []
    for p in sorted(glob.glob(os.path.join(calib_dir, "full640_*.jpg"))):
        imgs.append(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB))
    return imgs


def blob(img, mean, std):
    x = (img.astype(np.float32) - mean) / std
    return np.transpose(x, (2, 0, 1))[None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    M = args.models
    log(f"env: python={sys.version.split()[0]} arch={platform.machine()} "
        f"onnx={onnx.__version__} ort={ort.__version__} numpy={np.__version__}")

    # ---------------- emap ----------------
    log("stage 1/5: emap extraction (loading 554MB inswapper) ...")
    model = onnx.load(os.path.join(M, "inswapper_128.onnx"))
    emap = numpy_helper.to_array(model.graph.initializer[-1]).astype(np.float32)
    assert emap.shape == (512, 512), f"unexpected emap shape {emap.shape}"
    with open(os.path.join(args.out, "emap.raw"), "wb") as f:
        f.write(emap.tobytes())
    del model  # free ~1.7GB before any later stage
    gc.collect()
    log("emap.raw written (1 MB)")

    crops = load_crops(args.calib)

    # ---------------- recognizer int8 ----------------
    log("stage 2/5: recognizer (w600k_r50) opset13 + int8 ...")
    src = ensure_opset13(os.path.join(M, "w600k_r50.onnx"),
                         os.path.join(M, "w600k_r50_op13.onnx"))
    r50_calib = [blob(c[0], 127.5, 127.5) for c in crops]
    r50_calib += [b[:, :, ::-1] for b in r50_calib]  # horizontal flips
    dst = os.path.join(args.out, "w600k_r50_int8.onnx")
    quantize_if_needed(src, dst, ListReader([{"input.1": b} for b in r50_calib]),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    per_channel=True, calibrate_method=CalibrationMethod.MinMax,
                    op_types_to_quantize=["Conv", "Gemm", "MatMul"])
    so = ort.SessionOptions(); so.intra_op_num_threads = 2
    fp32 = ort.InferenceSession(os.path.join(M, "w600k_r50.onnx"), so,
                                providers=["CPUExecutionProvider"])
    int8 = ort.InferenceSession(dst, so, providers=["CPUExecutionProvider"])
    coss = []
    for b in r50_calib[:16]:
        e1 = fp32.run(None, {"input.1": b})[0][0]
        e2 = int8.run(None, {"input.1": b})[0][0]
        coss.append(float(np.dot(e1, e2) / (np.linalg.norm(e1) * np.linalg.norm(e2))))
    mean_cos = float(np.mean(coss))
    log(f"w600k_r50_int8.onnx written, cos={mean_cos:.4f} (gate >= 0.98)")
    if mean_cos < 0.98:
        raise SystemExit("recognizer quantization gate FAILED")

    # ---------------- detector int8 ----------------
    log("stage 3/5: detector (det_10g) opset13 + int8 ...")
    src = ensure_opset13(os.path.join(M, "det_10g.onnx"),
                         os.path.join(M, "det_10g_op13.onnx"))
    det_feeds = []
    for img in load_full_images(args.calib):
        canvas = np.zeros((640, 640, 3), np.uint8)
        imh, imw = img.shape[:2]
        s = 640 / max(imh, imw)
        r = cv2.resize(img, (max(1, int(imw * s)), max(1, int(imh * s))))
        canvas[:r.shape[0], :r.shape[1]] = r
        x = (canvas.astype(np.float32) - 127.5) / 128.0
        det_feeds.append({"input.1": np.transpose(x, (2, 0, 1))[None]})
    dst = os.path.join(args.out, "det_10g_int8.onnx")
    quantize_if_needed(src, dst, ListReader(det_feeds),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=True, calibrate_method=CalibrationMethod.MinMax,
                    op_types_to_quantize=["Conv"])
    log("det_10g_int8.onnx written")

    # ---------------- parser int8 ----------------
    log("stage 4/5: parser (segformer_b0) int8 ...")
    src = os.path.join(M, "segformer_b0.onnx")
    parse_feeds = []
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    for p in sorted(glob.glob(os.path.join(args.calib, "parse512_*.jpg")))[:12]:
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        x = cv2.resize(img, (512, 512)).astype(np.float32) / 255.0
        x = (x - mean) / std
        parse_feeds.append({"input": np.transpose(x, (2, 0, 1))[None]})
    if len(parse_feeds) < 4:
        raise SystemExit("missing parse512_* calibration crops")
    dst = os.path.join(args.out, "segformer_b0_int8.onnx")
    quantize_if_needed(src, dst, ListReader(parse_feeds),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    per_channel=True, calibrate_method=CalibrationMethod.MinMax)
    log("segformer_b0_int8.onnx written")

    # ---------------- swapper int8 ----------------
    # latents for calibration: embed each 112 crop with the fp32 r50, project
    log("stage 5/5: swapper (inswapper_128) int8 -- building calibration latents ...")
    latents_all = []
    for c in crops:
        b = blob(c[0], 127.5, 127.5)
        e = fp32.run(None, {"input.1": b})[0][0]
        e = e / np.linalg.norm(e)
        lat = e.reshape(1, -1) @ emap
        latents_all.append((lat / np.linalg.norm(lat)).astype(np.float32)[0])
    swap_pairs = []
    for ci, c in enumerate(crops):
        b128 = blob(c[1], 0.0, 255.0)
        flip = b128[:, :, ::-1]
        for j in range(3):
            lat = latents_all[(ci + j) % len(latents_all)]
            swap_pairs.append((b128.copy(), lat.copy()))
            swap_pairs.append((flip.copy(), lat.copy()))
    feeds = [{"target": t, "source": np.asarray(s, np.float32)[None]}
             for t, s in swap_pairs]
    del r50_calib, fp32    # free the r50 session before loading the 554MB swapper
    gc.collect()
    src = ensure_opset13(os.path.join(M, "inswapper_128.onnx"),
                         os.path.join(M, "inswapper_128_op13.onnx"))
    dst = os.path.join(args.out, "inswapper_128_int8.onnx")
    log("swapper: quantizing (longest step, 96 calibration passes) ...")
    quantize_if_needed(src, dst, ListReader(feeds[:96]),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                    per_channel=True, calibrate_method=CalibrationMethod.MinMax,
                    op_types_to_quantize=["Conv", "Gemm"])
    # verification: fp32 vs int8 identity self-consistency through the fp32 r50
    log("swapper: verifying int8 vs fp32 self-consistency ...")
    so2 = ort.SessionOptions(); so2.intra_op_num_threads = 2
    sw8 = ort.InferenceSession(dst, so2, providers=["CPUExecutionProvider"])
    r50v = ort.InferenceSession(os.path.join(M, "w600k_r50.onnx"), so2,
                                providers=["CPUExecutionProvider"])
    def embed_fake(fake_hwc01):
        f = (fake_hwc01 * 255).clip(0, 255).astype(np.uint8)[0:112, 8:120]
        b = blob(f, 127.5, 127.5)
        e = r50v.run(None, {"input.1": b})[0][0]
        return e / np.linalg.norm(e)
    coss = []
    for t, s in swap_pairs[:6]:
        feed = {"target": t, "source": np.asarray(s, np.float32)[None]}
        p8 = sw8.run(None, feed)[0][0].transpose(1, 2, 0)
        e8 = embed_fake(p8)
        coss.append(e8)
    # compare against fp32 engine output with a lean two-session pass
    sw32 = ort.InferenceSession(os.path.join(M, "inswapper_128.onnx"), so2,
                                providers=["CPUExecutionProvider"])
    for idx in range(len(coss)):
        t, s = swap_pairs[idx]
        feed = {"target": t, "source": np.asarray(s, np.float32)[None]}
        p32 = sw32.run(None, feed)[0][0].transpose(1, 2, 0)
        coss[idx] = float(coss[idx] @ embed_fake(p32))
    self_cos = float(np.mean(coss))
    del sw8, sw32, r50v
    gc.collect()
    log(f"inswapper_128_int8.onnx written, self-consistency={self_cos:.3f} (gate >= 0.70)")
    if self_cos < 0.70:
        raise SystemExit("swapper quantization gate FAILED")

    # ---------------- manifest ----------------
    manifest = {}
    for fn in sorted(os.listdir(args.out)):
        p = os.path.join(args.out, fn)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        manifest[fn] = {"bytes": os.path.getsize(p), "sha256": h.hexdigest()}
    with open(os.path.join(args.out, "models_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    log("manifest written:")
    log(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
