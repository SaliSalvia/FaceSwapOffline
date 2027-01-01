#!/usr/bin/env python3
"""Validate the complex-Procrustes umeyama (Kotlin port formula) against the
numpy/skimage reference, and emit golden vectors for the JVM unit test."""
import json
import os

import numpy as np

sys_path = "/home/z/my-project/scripts"
import sys
sys.path.insert(0, sys_path)
from ref_pipeline import umeyama_similarity, ARC_DST, estimate_norm  # noqa: E402


def umeyama_complex(src, dst):
    """The exact formula ported to Kotlin Geom.umeyama."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    n = len(src) // 2
    smx, smy = src[0::2].mean(), src[1::2].mean()
    dmx, dmy = dst[0::2].mean(), dst[1::2].mean()
    num_re = num_im = den = 0.0
    for i in range(n):
        sx, sy = src[2 * i] - smx, src[2 * i + 1] - smy
        dx, dy = dst[2 * i] - dmx, dst[2 * i + 1] - dmy
        num_re += dx * sx + dy * sy
        num_im += dy * sx - dx * sy
        den += sx * sx + sy * sy
    a, b = num_re / den, num_im / den
    tx = dmx - (a * smx - b * smy)
    ty = dmy - (b * smx + a * smy)
    return np.array([a, -b, tx, b, a, ty])


rng = np.random.default_rng(7)
cases = []
max_diff = 0.0
for t in range(30):
    # random similarity applied to random 5 points
    angle = rng.uniform(-np.pi, np.pi)
    scale = rng.uniform(0.3, 3.0)
    tx0, ty0 = rng.uniform(-50, 50, 2)
    pts = rng.uniform(0, 100, (5, 2)).astype(np.float64)
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    dst = pts @ (scale * R).T + np.array([tx0, ty0])
    src = pts.reshape(-1)
    dst = dst.reshape(-1)
    m_ref = umeyama_similarity(src.reshape(-1, 2), dst.reshape(-1, 2)).reshape(-1)
    m_new = umeyama_complex(src, dst)
    d = np.abs(m_ref - m_new).max()
    max_diff = max(max_diff, d)
    if t < 5:
        cases.append({"src": src.tolist(), "dst": dst.tolist(), "m": m_new.tolist()})

# real-face case: aligned templates at 112 and 128
kps = np.array([[68.2, 88.1], [129.7, 89.4], [97.6, 122.2], [78.3, 152.6], [119.1, 151.9]])
for size in (112, 128):
    m_ref = estimate_norm(kps.astype(np.float32), size).reshape(-1)
    m_new = umeyama_complex(kps.reshape(-1).astype(np.float64),
                            np.tile(kps[0], 0) if False else None) if False else None
# golden template cases
template112 = ARC_DST.copy()
template128 = ARC_DST.copy(); template128[:, 0] += 8.0
for tpl, name in ((template112, "112"), (template128, "128")):
    srcf = kps.reshape(-1).astype(np.float64)
    dstf = tpl.reshape(-1).astype(np.float64)
    m_new = umeyama_complex(srcf, dstf)
    m_ref = umeyama_similarity(kps, tpl).reshape(-1)
    d = np.abs(m_ref - m_new).max()
    max_diff = max(max_diff, d)
    cases.append({"src": srcf.tolist(), "dst": dstf.tolist(), "m": m_new.tolist()})
    print(f"template {name}: diff={d:.2e}")

print(f"max diff over {30 + 2} cases: {max_diff:.3e}")
out = "/home/z/my-project/FaceSwapOffline/app/src/test/java/com/faceswap/offline/umeyama_golden.json"
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w") as f:
    json.dump(cases, f, indent=1)
print("golden saved:", out, len(cases), "cases")
