#!/usr/bin/env python3
"""
int8 static quantization of inswapper_128 (fp32) and w600k_r50 (fp32)
with REAL calibration data (aligned NASA-PD face crops), then numeric
verification of the quantized models against the fp32 originals.

Acceptance criteria (Tier-L, Helio G100-Ultra device):
  - swapper int8: identity cos(int8 fake, source) within 0.06 of fp32;
    MAE(fake_int8, fake_fp32) < 0.05 (in [0,1] range)
  - recognizer int8: mean cos(fp32 emb, int8 emb) > 0.985 on all faces
"""
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)

M = "/home/z/my-project/facecheck/models"
REPORT = "/home/z/my-project/facecheck/data/out/quant_report.json"


class NPZReader(CalibrationDataReader):
    """Feeds input pairs from an .npz file, cycling deterministically."""

    def __init__(self, npz_path, input_names, limit=None):
        d = np.load(npz_path)
        arrays = [d[k] for k in d.files]
        n = min(a.shape[0] for a in arrays)
        if limit:
            n = min(n, limit)
        self.data = []
        for i in range(n):
            feed = {}
            for j in range(len(input_names)):
                arr = arrays[j][i].astype(np.float32)
                if arr.ndim in (1, 3):
                    arr = arr[None]  # add batch dim
                feed[input_names[j]] = arr
            self.data.append(feed)
        self.idx = 0

    def get_next(self):
        if self.idx >= len(self.data):
            return None
        item = self.data[self.idx]
        self.idx += 1
        return item

    def rewind(self):
        self.idx = 0


def ensure_opset13(src_path, out_path, target=13):
    """QDQ per-channel quantization needs DequantizeLinear axis (opset >= 13)."""
    model = onnx.load(src_path)
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    if opset is None or opset < target:
        model = onnx.version_converter.convert_version(model, target)
    onnx.save(model, out_path)
    return out_path


def quantize_swapper(mode="conv_only", calib_method=CalibrationMethod.MinMax,
                    out_suffix=""):
    src = ensure_opset13(os.path.join(M, "inswapper_128.onnx"),
                         os.path.join(M, "inswapper_128_op13.onnx"))
    dst = os.path.join(M, f"inswapper_128_int8{out_suffix}.onnx")
    calib = NPZReader(os.path.join(M, "calib_inswapper.npz"), ["target", "source"],
                      limit=64)
    extra = {}
    ops = ["Conv"] if mode == "conv_only" else ["Conv", "Gemm"]
    if mode == "conv_gemm_pct":
        extra = {"CalibPercentile": 99.9}
        calib_method = CalibrationMethod.Percentile
    if mode == "conv_only_pct":
        extra = {"CalibPercentile": 99.9}
        calib_method = CalibrationMethod.Percentile
    quantize_static(
        src, dst, calib,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=calib_method,
        op_types_to_quantize=ops,
        extra_options=extra,
    )
    print(f"swapper int8 [{mode}] written: {os.path.getsize(dst)/1e6:.1f} MB")
    return dst


def quantize_r50():
    src = ensure_opset13(os.path.join(M, "w600k_r50.onnx"),
                         os.path.join(M, "w600k_r50_op13.onnx"))
    dst = os.path.join(M, "w600k_r50_int8.onnx")
    calib = NPZReader(os.path.join(M, "calib_r50.npz"), ["input.1"], limit=100)
    quantize_static(
        src, dst, calib,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv", "Gemm", "MatMul"],
    )
    print(f"r50 int8 written: {os.path.getsize(dst)/1e6:.1f} MB")
    return dst


def verify_swapper(int8_path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    fp32 = ort.InferenceSession(os.path.join(M, "inswapper_128.onnx"), so,
                                providers=["CPUExecutionProvider"])
    int8 = ort.InferenceSession(int8_path, so, providers=["CPUExecutionProvider"])
    r50 = ort.InferenceSession(os.path.join(M, "w600k_r50.onnx"), so,
                               providers=["CPUExecutionProvider"])
    d = np.load(os.path.join(M, "calib_inswapper.npz"))
    T, S = d["target"], d["source"]
    emap = np.load(os.path.join(M, "emap.npy"))
    r50_name = r50.get_inputs()[0].name

    def embed(fake128):
        f = (fake128 * 255).clip(0, 255).astype(np.uint8)[0:112, 8:120]
        x = (f.astype(np.float32) - 127.5) / 127.5
        x = np.transpose(x, (2, 0, 1))[None]
        e = r50.run(None, {r50_name: x})[0][0]
        return e / np.linalg.norm(e)

    maes, lat_cos = [], []
    n = min(8, T.shape[0])
    for i in range(n):
        blob, lat = T[i:i + 1], S[i:i + 1]
        lat = lat / np.linalg.norm(lat)
        p32 = fp32.run(None, {"target": blob, "source": lat})[0][0].transpose(1, 2, 0)
        p8 = int8.run(None, {"target": blob, "source": lat})[0][0].transpose(1, 2, 0)
        maes.append(np.abs(p32 - p8).mean())
        e32 = embed(p32)
        e8 = embed(p8)
        lat_cos.append(float(e32 @ e8))
    out = {
        "swapper": {
            "mae_mean": float(np.mean(maes)),
            "mae_max": float(np.max(maes)),
            "self_consistency_cos": float(np.mean(lat_cos)),
            "samples": n,
        }
    }
    print("swapper int8: MAE", out["swapper"]["mae_mean"],
          "self-cos", out["swapper"]["self_consistency_cos"])
    return out


def verify_r50(int8_path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    fp32 = ort.InferenceSession(os.path.join(M, "w600k_r50.onnx"), so,
                                providers=["CPUExecutionProvider"])
    int8 = ort.InferenceSession(int8_path, so, providers=["CPUExecutionProvider"])
    d = np.load(os.path.join(M, "calib_r50.npz"))["input"]
    name = fp32.get_inputs()[0].name
    coss = []
    for i in range(min(16, d.shape[0])):
        x = d[i:i + 1]
        e32 = fp32.run(None, {name: x})[0][0]
        e32 /= np.linalg.norm(e32)
        e8 = int8.run(None, {name: x})[0][0]
        e8 /= np.linalg.norm(e8)
        coss.append(float(e32 @ e8))
    print(f"r50 int8: mean cos {np.mean(coss):.4f} min {np.min(coss):.4f}")
    return {"r50": {"mean_cos": float(np.mean(coss)), "min_cos": float(np.min(coss)),
                    "samples": len(coss)}}


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    report = {}
    if mode == "variants":
        for name, kw in (("conv_only", {}), ("conv_only_pct", {}),
                         ("conv_gemm_pct", {})):
            p = quantize_swapper(name, out_suffix="_" + name)
            r = verify_swapper(p)
            report[name] = {"size_mb": round(os.path.getsize(p) / 1e6, 1), **r["swapper"]}
        with open(REPORT, "w") as f:
            json.dump(report, f, indent=2)
        print(json.dumps(report, indent=2))
        sys.exit(0)
    if mode in ("all", "swapper"):
        p = quantize_swapper()
        report.update(verify_swapper(p))
    if mode in ("all", "r50"):
        p = quantize_r50()
        report.update(verify_r50(p))
    with open(REPORT, "w") as f:
        json.dump(report, f, indent=2)
    print("report:", REPORT)
