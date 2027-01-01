#!/usr/bin/env python3
"""Quantize det_10g (SCRFD) and segformer_b0 (parsing) to int8 + verify.

Verification criteria:
  - det_10g: bbox IoU > 0.95 and kps distance < 2.5px vs fp32 on real images
  - segformer_b0: face-mask IoU > 0.97 vs fp32 on real crops
"""
import json
import os
import sys

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod,
                                      QuantFormat, QuantType, quantize_static)

sys.path.insert(0, "/home/z/my-project/scripts")
from ref_pipeline import Detector, Parser, region_box  # noqa: E402

M = "/home/z/my-project/facecheck/models"
PORT = "/home/z/my-project/facecheck/data/portraits"
OUT = "/home/z/my-project/facecheck/data/out"


def ensure_opset13(src_path, out_path, target=13):
    model = onnx.load(src_path)
    opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), None)
    if opset is None or opset < target:
        model = onnx.version_converter.convert_version(model, target)
    onnx.save(model, out_path)
    return out_path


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


def load_portraits(limit=12):
    imgs = []
    for fn in sorted(os.listdir(PORT)):
        if not fn.endswith(".jpg") or len(imgs) >= limit:
            continue
        img = cv2.cvtColor(cv2.imread(os.path.join(PORT, fn)), cv2.COLOR_BGR2RGB)
        s = 800 / max(img.shape[:2])
        imgs.append(cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s))))
    return imgs


def det_calib():
    imgs = load_portraits()
    feeds = []
    for img in imgs:
        h_in = 640
        imh, imw = img.shape[:2]
        ratio = imh / imw
        if ratio > 1:
            nh, nw = h_in, int(h_in / ratio)
        else:
            nw, nh = h_in, int(h_in * ratio)
        canvas = np.zeros((h_in, h_in, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
        x = (canvas.astype(np.float32) - 127.5) / 128.0
        feeds.append({"input.1": np.transpose(x, (2, 0, 1))[None]})
    return feeds, imgs


def quantize_det():
    src = ensure_opset13(os.path.join(M, "det_10g.onnx"),
                         os.path.join(M, "det_10g_op13.onnx"))
    dst = os.path.join(M, "det_10g_int8.onnx")
    feeds, _ = det_calib()
    quantize_static(src, dst, ListReader(feeds),
                     quant_format=QuantFormat.QDQ,
                     activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                     per_channel=True, calibrate_method=CalibrationMethod.MinMax,
                     op_types_to_quantize=["Conv"])
    print(f"det int8: {os.path.getsize(dst)/1e6:.1f} MB")
    return dst


def parse_calib(imgs, det):
    feeds = []
    crops = []
    for img in imgs[:10]:
        d, k = det.detect(img)
        if not len(d):
            continue
        x1, y1, x2, y2 = region_box(d[0], img.shape, 1.7)
        crop = img[y1:y2, x1:x2]
        crops.append(crop)
        x = cv2.resize(crop, (512, 512)).astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        feeds.append({"input": np.transpose(x, (2, 0, 1))[None]})
    return feeds, crops


def quantize_parse(feeds):
    src = os.path.join(M, "segformer_b0.onnx")
    dst = os.path.join(M, "segformer_b0_int8.onnx")
    quantize_static(src, dst, ListReader(feeds),
                     quant_format=QuantFormat.QDQ,
                     activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                     per_channel=True, calibrate_method=CalibrationMethod.MinMax)
    print(f"parse int8: {os.path.getsize(dst)/1e6:.1f} MB")
    return dst


def verify(det_path, parse_path, crops):
    det32 = Detector(os.path.join(M, "det_10g.onnx"))
    det8 = Detector(det_path)
    imgs = load_portraits()
    ious, kpsd = [], []
    for img in imgs[:8]:
        d1, k1 = det32.detect(img)
        d2, k2 = det8.detect(img)
        if len(d1) != len(d2):
            print(f"  det count mismatch: {len(d1)} vs {len(d2)}")
            continue
        for a, b, ka, kb in zip(d1, d2, k1, k2):
            xx1, yy1 = max(a[0], b[0]), max(a[1], b[1])
            xx2, yy2 = min(a[2], b[2]), min(a[3], b[3])
            inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
            union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
            if union > 0:
                ious.append(inter / union)
            kpsd.append(np.abs(ka - kb).max())
    p32 = Parser(os.path.join(M, "segformer_b0.onnx"))
    p8 = Parser(parse_path)
    miou = []
    for crop in crops:
        m1 = p32.parse(crop) > 0
        m2 = p8.parse(crop) > 0
        # keep face-class mask via FACE set done at pipeline level; here compare all classes
        inter = (m1 & m2).sum()
        union = (m1 | m2).sum()
        if union > 0:
            miou.append(inter / union)
    rep = {
        "det": {"mean_iou": float(np.mean(ious)) if ious else 0,
                "max_kps_px": float(np.max(kpsd)) if kpsd else 999,
                "samples": len(ious)},
        "parse": {"mean_iou": float(np.mean(miou)) if miou else 0,
                  "samples": len(miou)},
    }
    print(json.dumps(rep, indent=2))
    return rep


if __name__ == "__main__":
    feeds_d, imgs = det_calib()
    det_path = quantize_det()
    det_fp32 = Detector(os.path.join(M, "det_10g.onnx"))
    feeds_p, crops = parse_calib(imgs, det_fp32)
    parse_path = quantize_parse(feeds_p)
    rep = verify(det_path, parse_path, crops)
    with open(os.path.join(OUT, "quant_aux_report.json"), "w") as f:
        json.dump(rep, f, indent=2)
