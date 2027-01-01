#!/usr/bin/env python3
"""Regenerate the committed calibration assets from the NASA PD portraits:
  calibration/calib_XXX_112.jpg / _128.jpg  (aligned face crops)
  calibration/full640_XX.jpg                (640-padded detection canvases)
  calibration/parse512_XX.jpg                (512 parsing-region crops)
Run from the repo root with --portraits pointing at the raw portraits.
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                "reference"))
from ref_pipeline import Detector, Embedder, norm_crop, region_box  # noqa

M = "/home/z/my-project/facecheck/models"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--portraits", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    det = Detector(os.path.join(M, "det_10g.onnx"))
    files = sorted(glob.glob(os.path.join(args.portraits, "*.jpg")))
    n_faces = 0
    n_parse = 0
    for fi, p in enumerate(files):
        img = cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)
        s = 800 / max(img.shape[:2])
        img = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
        d, k = det.detect(img, max_num=6)
        # full640 detection canvas
        canvas = np.zeros((640, 640, 3), np.uint8)
        imh, imw = img.shape[:2]
        ratio = imh / imw
        if ratio > 1:
            nh, nw = 640, int(640 / ratio)
        else:
            nw, nh = 640, int(640 * ratio)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
        cv2.imwrite(os.path.join(args.out, f"full640_{fi:02d}.jpg"),
                    cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        for i in range(len(d)):
            a112, _ = norm_crop(img, k[i], 112)
            a128, _ = norm_crop(img, k[i], 128)
            cv2.imwrite(os.path.join(args.out, f"calib_{n_faces:03d}_112.jpg"),
                        cv2.cvtColor(a112, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(os.path.join(args.out, f"calib_{n_faces:03d}_128.jpg"),
                        cv2.cvtColor(a128, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            n_faces += 1
            if n_parse < 12:
                x1, y1, x2, y2 = region_box(d[i], img.shape, 1.7)
                crop = img[y1:y2, x1:x2]
                crop = cv2.resize(crop, (512, 512))
                cv2.imwrite(os.path.join(args.out, f"parse512_{n_parse:02d}.jpg"),
                            cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                n_parse += 1
        print(f"{os.path.basename(p)}: faces={len(d)}")
    print(f"total: {n_faces} face crops, {n_parse} parse crops, {len(files)} det canvases")


if __name__ == "__main__":
    main()
