#!/usr/bin/env python3
"""
Reference pipeline for the offline face-swap app (Tier-L, Redmi Note 14 Pro 4G).

Validates every model I/O contract and preprocessing constant BEFORE the
Kotlin/C++ port. Mirrors insightface model_zoo exactly:
  - SCRFD det_10g decode (scrfd.py)
  - arcface w600k_mbf embedding (arcface_onnx.py)
  - inswapper_128 swap (inswapper.py) incl. emap + L2 latent normalization
  - segformer_b0 face parsing (yakhyo/face-parsing, CelebAMask-HQ 19 classes)
Then applies the Tier-L composite: parsing mask + LAB color harmonization +
low-frequency correction + grain + unsharp, and computes QA metrics
(ID-cos gate, dE2000 skin, band PSNR) plus a proof grid.
"""
import json
import os
import time

import cv2
import numpy as np
import onnxruntime as ort

M = "/home/z/my-project/facecheck/models"
D = "/home/z/my-project/facecheck/data"
PORT = os.path.join(D, "portraits")
OUT = os.path.join(D, "out")
os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- geometry ---
ARC_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
     [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def umeyama_similarity(src, dst):
    """Similarity transform (no reflection) mapping src -> dst. Returns 2x3."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    n = src.shape[0]
    sm, dm = src.mean(0), dst.mean(0)
    sd, dd = src - sm, dst - dm
    cov = dd.T @ sd / n
    u, s, vt = np.linalg.svd(cov)
    sf = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sf[1, 1] = -1.0
    r = u @ sf @ vt
    var = (sd ** 2).sum() / n
    c = np.trace(np.diag(s) @ sf) / var
    t = dm - c * r @ sm
    out = np.zeros((2, 3))
    out[:, :2] = c * r
    out[:, 2] = t
    return out


def estimate_norm(kps, size):
    """insightface face_align.estimate_norm: 112 -> ratio=size/112, dx=0;
    128 -> ratio=size/128, dx=8*ratio."""
    kps = np.asarray(kps, np.float32)
    if size % 112 == 0:
        ratio = size / 112.0
        dx = 0.0
    else:
        ratio = size / 128.0
        dx = 8.0 * ratio
    dst = ARC_DST * ratio
    dst[:, 0] += dx
    return umeyama_similarity(kps, dst)


def norm_crop(img, kps, size):
    m = estimate_norm(kps, size)
    warped = cv2.warpAffine(img, m, (size, size), borderValue=0.0)
    return warped, m


def blob_rgb(img, mean, std):
    """img RGB uint8 HWC -> (1,3,H,W) float32 (x-mean)/std."""
    x = img.astype(np.float32) - mean
    x /= std
    return np.transpose(x, (2, 0, 1))[None]


# ---------------------------------------------------------------- detector ---
class Detector:
    def __init__(self, path, input_long=640, det_thresh=0.5, nms_thresh=0.4):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name
        self.det_thresh = det_thresh
        self.nms_thresh = nms_thresh
        self.fmc = 3
        self.strides = [8, 16, 32]
        self.anchors = 2
        self.size = input_long
        self.centers = {}

    def _center_cache(self, h, w, stride):
        key = (h, w, stride)
        if key not in self.centers:
            xv, yv = np.mgrid[:h, :w][::-1]
            c = np.stack([xv, yv], -1).astype(np.float32).reshape(-1, 2) * stride
            if self.anchors > 1:
                c = np.stack([c] * self.anchors, 1).reshape(-1, 2)
            self.centers[key] = c
        return self.centers[key]

    def forward(self, img_rgb, thresh):
        h_in = self.size
        imh, imw = img_rgb.shape[:2]
        ratio = imh / imw
        if ratio > 1:
            nh = h_in
            nw = int(nh / ratio)
        else:
            nw = h_in
            nh = int(nw * ratio)
        scale = nh / imh
        resized = cv2.resize(img_rgb, (nw, nh))
        canvas = np.zeros((h_in, h_in, 3), np.uint8)
        canvas[:nh, :nw] = resized
        blob = blob_rgb(canvas, 127.5, 128.0)
        outs = self.sess.run(None, {self.name: blob})
        scores_l, bboxes_l, kpss_l = [], [], []
        for idx, stride in enumerate(self.strides):
            scores = outs[idx]
            bbox_preds = outs[idx + self.fmc] * stride
            kps_preds = outs[idx + self.fmc * 2] * stride
            fh, fw = h_in // stride, h_in // stride
            centers = self._center_cache(fh, fw, stride)
            # distance2bbox
            x1 = centers[:, 0] - bbox_preds[:, 0]
            y1 = centers[:, 1] - bbox_preds[:, 1]
            x2 = centers[:, 0] + bbox_preds[:, 2]
            y2 = centers[:, 1] + bbox_preds[:, 3]
            bboxes = np.stack([x1, y1, x2, y2], -1)
            pos = np.where(scores[:, 0] >= thresh)[0]
            if len(pos) == 0:
                continue
            # distance2kps
            kp = []
            for i in range(0, 10, 2):
                kp.append(centers[:, i % 2] + kps_preds[:, i])
                kp.append(centers[:, i % 2 + 1] + kps_preds[:, i + 1])
            kpss = np.stack(kp, -1).reshape(-1, 5, 2)
            scores_l.append(scores[pos, 0])
            bboxes_l.append(bboxes[pos])
            kpss_l.append(kpss[pos])
        if not scores_l:
            return np.empty((0, 5), np.float32), np.empty((0, 5, 2), np.float32)
        scores = np.hstack(scores_l)
        bboxes = np.vstack(bboxes_l) / scale
        kpss = np.vstack(kpss_l) / scale
        pre = np.hstack([bboxes, scores[:, None]])
        order = np.argsort(-scores, kind="stable")
        pre, kpss = pre[order], kpss[order]
        keep = self._nms(pre)
        return pre[keep], kpss[keep]

    def _nms(self, dets):
        x1, y1, x2, y2, s = dets.T
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = np.argsort(-s, kind="stable")
        keep = []
        while order.size:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[np.where(ovr <= self.nms_thresh)[0] + 1]
        return keep

    def detect(self, img_rgb, max_num=1):
        dets, kpss = self.forward(img_rgb, self.det_thresh)
        if len(dets) > max_num:
            areas = (dets[:, 2] - dets[:, 0]) * (dets[:, 3] - dets[:, 1])
            idx = np.argsort(-areas)[:max_num]
            dets, kpss = dets[idx], kpss[idx]
        return dets, kpss


# --------------------------------------------------------------- embedder ---
class Embedder:
    def __init__(self, path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name

    def embed(self, img_rgb, kps):
        aimg, _ = norm_crop(img_rgb, kps, 112)
        blob = blob_rgb(aimg, 127.5, 127.5)
        out = self.sess.run(None, {self.name: blob})[0][0]
        return out / np.linalg.norm(out)


# ---------------------------------------------------------------- swapper ---
class Swapper:
    def __init__(self, path, emap_path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.tname = self.sess.get_inputs()[0].name
        self.sname = self.sess.get_inputs()[1].name
        self.emap = np.load(emap_path)

    def latent(self, embedding):
        lat = embedding.reshape(1, -1) @ self.emap
        return lat / np.linalg.norm(lat)

    def swap_aligned(self, img_rgb, kps, embedding):
        aimg, mat = norm_crop(img_rgb, kps, 128)
        blob = blob_rgb(aimg, 0.0, 255.0)  # RGB [0,1]
        lat = self.latent(embedding)
        pred = self.sess.run(None, {self.tname: blob, self.sname: lat.astype(np.float32)})[0]
        fake = np.clip(pred[0].transpose(1, 2, 0), 0, 1) * 255.0
        return fake.astype(np.uint8), aimg, mat, lat


# ---------------------------------------------------------------- parser ---
class Parser:
    FACE = [1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13]
    NONFACE = [0, 6, 9, 14, 15, 16, 17, 18]  # bg, glasses, earring, neck, necklace, cloth, hair, hat
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def __init__(self, path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.name = self.sess.get_inputs()[0].name

    def parse(self, region_rgb):
        h, w = region_rgb.shape[:2]
        x = cv2.resize(region_rgb, (512, 512), interpolation=cv2.INTER_LINEAR)
        x = x.astype(np.float32) / 255.0
        x = (x - self.MEAN) / self.STD
        x = np.transpose(x, (2, 0, 1))[None]
        out = self.sess.run(None, {self.name: x})[0][0]
        cls = np.argmax(out, 0).astype(np.uint8)
        return cv2.resize(cls, (w, h), interpolation=cv2.INTER_NEAREST)


# --------------------------------------------------------------- color ops ---
def rgb2lab(img):
    img = np.clip(img.astype(np.float32), 0, 255) / 255.0
    r, g, b = cv2.split(img)
    rf = np.where(r > 0.04045, ((r + 0.055) / 1.055) ** 2.4, r / 12.92).astype(np.float32)
    gf = np.where(g > 0.04045, ((g + 0.055) / 1.055) ** 2.4, g / 12.92).astype(np.float32)
    bf = np.where(b > 0.04045, ((b + 0.055) / 1.055) ** 2.4, b / 12.92).astype(np.float32)
    x = rf * 0.4360 + gf * 0.3851 + bf * 0.1431
    y = rf * 0.2225 + gf * 0.7169 + bf * 0.0609
    z = rf * 0.0139 + gf * 0.0971 + bf * 0.7142
    fx = np.where(x / 0.95047 > 0.008856, (x / 0.95047) ** (1 / 3), 7.787 * x / 0.95047 + 16 / 116)
    fy = np.where(y > 0.008856, y ** (1 / 3), 7.787 * y + 16 / 116)
    fz = np.where(z / 1.08883 > 0.008856, (z / 1.08883) ** (1 / 3), 7.787 * z / 1.08883 + 16 / 116)
    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b_ = 200 * (fy - fz)
    return cv2.merge([L, a, b_])


def ciede2000(lab1, lab2):
    """Vectorized CIEDE2000 (Sharma et al.). lab arrays: (..., 3)."""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    kL, kC, kH = 1.0, 1.0, 1.0
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)))
    ap1 = (1 + G) * a1
    ap2 = (1 + G) * a2
    Cp1 = np.hypot(ap1, b1)
    Cp2 = np.hypot(ap2, b2)
    hp1 = np.degrees(np.arctan2(b1, ap1)) + (ap1 < 0) * 360
    hp2 = np.degrees(np.arctan2(b2, ap2)) + (ap2 < 0) * 360
    dL = L2 - L1
    dC = Cp2 - Cp1
    dhp = hp2 - hp1
    dhp = np.where(np.abs(dhp) > 180, dhp - np.sign(dhp) * 360, dhp)
    dH = 2 * np.sqrt(Cp1 * Cp2) * np.sin(np.radians(dhp / 2))
    Lbp = (L1 + L2) / 2
    Cpb = (Cp1 + Cp2) / 2
    hbp = (hp1 + hp2) / 2 + np.where(np.abs(hp1 - hp2) > 180, (hp1 + hp2) / 2 < 180, 0) * 180 \
        - np.where(np.abs(hp1 - hp2) > 180, (hp1 + hp2) / 2 >= 180, 0) * 180
    hbp = np.where(np.abs(hp1 - hp2) > 180, (hbp + 180) % 360, hbp)
    T = (1 - 0.17 * np.cos(np.radians(hbp - 30)) + 0.24 * np.cos(np.radians(2 * hbp))
         + 0.32 * np.cos(np.radians(3 * hbp + 6)) - 0.20 * np.cos(np.radians(4 * hbp - 63)))
    dtheta = 30 * np.exp(-(((hbp - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cpb ** 7 / (Cpb ** 7 + 25 ** 7))
    Sl = 1 + 0.015 * (Lbp - 50) ** 2 / np.sqrt(20 + (Lbp - 50) ** 2)
    Sc = 1 + 0.045 * Cpb
    Sh = 1 + 0.015 * Cpb * T
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return np.sqrt((dL / (kL * Sl)) ** 2
                   + (dC / (kC * Sc)) ** 2
                   + (dH / (kH * Sh)) ** 2
                   + Rt * (dC / (kC * Sc)) * (dH / (kH * Sh)))


def blur(img, ksize):
    ksize = int(ksize) | 1
    return cv2.GaussianBlur(img, (ksize, ksize), 0)


# ---------------------------------------------------------------- pipeline ---
P = {  # composite params (identical constants go into the C++/Kotlin port)
    "color_ab_alpha": 0.70,
    "lowfreq_strength": 0.85,
    "lowfreq_div": 8.0,
    "grain_factor": 0.35,
    "texture_gain": 0.55,
    "grain_highpass": 1.6,
    "unsharp_amount": 0.35,
    "unsharp_sigma_px": 2.0,
    "feather_div": 24.0,
    "dilate_div": 30.0,
    "region_scale": 2.4,
}


def region_box(bbox, imshape, scale=2.4):
    x1, y1, x2, y2 = bbox[:4]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    side = max(x2 - x1, y2 - y1) * scale
    rx1 = int(cx - side / 2)
    ry1 = int(cy - side / 2)
    rx2 = rx1 + int(side)
    ry2 = ry1 + int(side)
    rx1, ry1 = max(0, rx1), max(0, ry1)
    rx2 = min(imshape[1], rx2)
    ry2 = min(imshape[0], ry2)
    return rx1, ry1, rx2, ry2


def composite(orig_rgb, fake_full, mask_hard, face_h, params):
    """orig/fake: RGB uint8 full-size; mask_hard: uint8 {0,1} full-size.

    Identity-safe low-frequency handling:
      - very-low-frequency (sigma ~ face_h/2.5, strength 0.35) applied inside
        the mask: fixes illumination gradient WITHOUT restoring bone structure
      - boundary ring (sigma ~ face_h/8, strength 0.95): kills seams at edges
    """
    o = orig_rgb.astype(np.float32)
    f = fake_full.astype(np.float32)
    m = mask_hard.astype(np.float32)
    # feathered alpha FIRST (used for band weights)
    kf = max(3, int(face_h / params["feather_div"]) | 1)
    alpha = cv2.GaussianBlur(m, (kf, kf), kf / 3.0)
    alpha = np.clip(alpha, 0, 1)
    # unsharp on fake
    us = params["unsharp_amount"]
    if us > 0:
        k = max(3, int(params["unsharp_sigma_px"] * 2) | 1)
        fb = cv2.GaussianBlur(f, (k, k), params["unsharp_sigma_px"])
        f = np.clip(f + (f - fb) * us, 0, 255)
    # --- band-limited low-frequency correction (no identity restoration) ---
    kr = max(3, int(face_h / 10) | 1)
    inner = cv2.erode(m, np.ones((kr, kr), np.float32))
    ring = alpha * (1.0 - inner)
    # (1) interior: very low frequency only (lighting gradient), gentle
    kb1 = max(3, int(face_h / 2.5) | 1)
    d1 = cv2.GaussianBlur(o - f, (kb1, kb1), kb1 / 3.0)
    f = np.clip(f + d1 * 0.50 * alpha[..., None], 0, 255)
    # (2) boundary ring: stronger, medium frequency
    kb2 = max(3, int(face_h / 8.0) | 1)
    d2 = cv2.GaussianBlur(o - f, (kb2, kb2), kb2 / 3.0)
    f = np.clip(f + d2 * 0.95 * ring[..., None], 0, 255)
    # LAB color harmonization on a/b (mean shift toward original inside hard mask)
    lo, lf = rgb2lab(o), rgb2lab(f)
    sel = m > 0.5
    if sel.sum() > 32:
        ao, bo = lo[..., 1][sel], lo[..., 2][sel]
        af, bf = lf[..., 1][sel], lf[..., 2][sel]
        da = (ao.mean() - af.mean()) * params["color_ab_alpha"]
        db = (bo.mean() - bf.mean()) * params["color_ab_alpha"]
        lf[..., 1] = np.clip(lf[..., 1] + da, -128, 128)
        lf[..., 2] = np.clip(lf[..., 2] + db, -128, 128)
        f = lab2rgb(lf)
    # grain/micro-texture: transfer the ORIGINAL's real high-frequency texture
    # (film grain / sensor noise), CLIPPED to +/-2*sigma to avoid transferring
    # strong local features (stubble, edges), plus a little synthetic grain
    kh = max(3, int(params["grain_highpass"] * 2) | 1)
    hp = o - cv2.GaussianBlur(o, (kh, kh), params["grain_highpass"])
    sigma = float(hp[sel].std()) if sel.sum() > 32 else 0.0
    if sigma > 0.3:
        hp_clip = np.clip(hp, -2.0 * sigma, 2.0 * sigma)
        f = f + hp_clip * params["texture_gain"] * m[..., None]
        rng = np.random.default_rng(1234)
        f = f + rng.normal(0, sigma * params["grain_factor"], f.shape) * m[..., None]
    # blend
    out = f * alpha[..., None] + o * (1 - alpha[..., None])
    return np.clip(out, 0, 255).astype(np.uint8), alpha, sigma


def lab2rgb(lab):
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200
    def g_(t):
        t3 = t ** 3
        return np.where(t3 > 0.008856, t3, (t - 16 / 116) / 7.787)
    x = g_(fx) * 0.95047
    y = g_(fy)
    z = g_(fz) * 1.08883
    def f_(c):
        return np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, 12.92 * c)
    r = f_(x * 3.1339 + y * -1.6170 + z * -0.4906)
    g = f_(x * -0.9785 + y * 1.9160 + z * 0.0333)
    b = f_(x * 0.0721 + y * -0.2290 + z * 1.4057)
    return cv2.merge([np.clip(r, 0, 1), np.clip(g, 0, 1), np.clip(b, 0, 1)]) * 255.0


def naive_paste(orig_rgb, fake128, mat, aimg):
    """insightface inswapper paste-back (white mask + fake_diff) for comparison."""
    im = cv2.invertAffineTransform(mat)
    fake_full = cv2.warpAffine(fake128, im, (orig_rgb.shape[1], orig_rgb.shape[0]),
                              borderValue=0)
    white = np.full((128, 128), 255, np.float32)
    wf = cv2.warpAffine(white, im, (orig_rgb.shape[1], orig_rgb.shape[0]), borderValue=0)
    diff = np.abs(fake128.astype(np.float32) - aimg.astype(np.float32)).mean(2)
    diff[:2] = diff[-2:] = 0
    diff[:, :2] = diff[:, -2:] = 0
    difff = cv2.warpAffine(diff, im, (orig_rgb.shape[1], orig_rgb.shape[0]), borderValue=0)
    wf[wf > 20] = 255
    hh, ww = np.where(wf == 255)
    ms = int(np.sqrt((hh.max() - hh.min()) * (ww.max() - ww.min())))
    k = max(ms // 10, 10)
    wf = cv2.erode(wf, np.ones((k, k), np.uint8))
    difff[difff < 10] = 0
    difff[difff >= 10] = 255
    difff = cv2.dilate(difff, np.ones((2, 2), np.uint8))
    kf = max(ms // 20, 5)
    wf = cv2.GaussianBlur(wf, (2 * kf + 1, 2 * kf + 1), 0)
    difff = cv2.GaussianBlur(difff, (11, 11), 0)
    m = (wf / 255)[..., None]
    return (fake_full * m + orig_rgb * (1 - m)).astype(np.uint8)


def run():
    t0 = time.time()
    det = Detector(os.path.join(M, "det_10g.onnx"))
    emb = Embedder(os.path.join(M, "w600k_r50.onnx"))
    swapper_file = os.environ.get("SWAPPER", "inswapper_128.onnx")
    swp = Swapper(os.path.join(M, swapper_file), os.path.join(M, "emap.npy"))
    par = Parser(os.path.join(M, "segformer_b0.onnx"))
    print(f"sessions loaded in {time.time()-t0:.1f}s")

    # verify umeyama against skimage
    try:
        from skimage import transform as trans
        kps = np.array([[68, 88], [129, 89], [97, 122], [78, 152], [119, 152]], np.float32)
        t = trans.SimilarityTransform()
        t.estimate(kps, ARC_DST)
        mine = umeyama_similarity(kps, ARC_DST)
        print("umeyama check vs skimage: max diff", np.abs(t.params[:2] - mine).max())
    except Exception as e:
        print("skimage check skipped:", e)

    target_path = os.path.join(PORT, os.environ.get("TGT", "portrait_00.jpg"))
    source_path = os.path.join(PORT, os.environ.get("SRC", "portrait_05.jpg"))
    tgt = cv2.cvtColor(cv2.imread(target_path), cv2.COLOR_BGR2RGB)
    src = cv2.cvtColor(cv2.imread(source_path), cv2.COLOR_BGR2RGB)
    maxw = 1200
    if max(tgt.shape[:2]) > maxw:
        s = maxw / max(tgt.shape[:2])
        tgt = cv2.resize(tgt, (int(tgt.shape[1] * s), int(tgt.shape[0] * s)))
    if max(src.shape[:2]) > 900:
        s = 900 / max(src.shape[:2])
        src = cv2.resize(src, (int(src.shape[1] * s), int(src.shape[0] * s)))
    print("target size", tgt.shape, "source size", src.shape)

    tdets, tkpss = det.detect(tgt)
    sdets, skpss = det.detect(src)
    assert len(tdets) and len(sdets), "no faces found"
    tb, tk = tdets[0][:4], tkpss[0]
    sb, sk = sdets[0][:4], skpss[0]
    print("target bbox", tb.round(1), "score", round(float(tdets[0][4]), 3))
    print("source bbox", sb.round(1), "score", round(float(sdets[0][4]), 3))

    t1 = time.time()
    src_emb = emb.embed(src, sk)
    print(f"source embed: {time.time()-t1:.2f}s  |e|={np.linalg.norm(src_emb):.4f}")

    t1 = time.time()
    fake128, aimg, mat, lat = swp.swap_aligned(tgt, tk, src_emb)
    print(f"swap inference: {time.time()-t1:.2f}s")
    noop = np.abs(fake128.astype(np.float32) - aimg.astype(np.float32)).mean() / 255
    print(f"no-op stat t={noop:.4f}")

    naive = naive_paste(tgt, fake128, mat, aimg)
    cv2.imwrite(os.path.join(OUT, "dbg_aligned_target.jpg"), cv2.cvtColor(aimg, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(OUT, "dbg_fake128.jpg"), cv2.cvtColor(fake128, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(OUT, "dbg_naive.jpg"), cv2.cvtColor(naive, cv2.COLOR_RGB2BGR))

    # our composite
    t1 = time.time()
    im = cv2.invertAffineTransform(mat)
    fake_full = cv2.warpAffine(fake128, im, (tgt.shape[1], tgt.shape[0]),
                               flags=cv2.INTER_CUBIC, borderValue=0)
    # parsing runs on a TIGHT crop around the face (face fills most of 512 input)
    px1, py1, px2, py2 = region_box(tb, tgt.shape, 1.7)
    crop = tgt[py1:py2, px1:px2]
    cls_crop = par.parse(crop)
    classes = np.zeros(tgt.shape[:2], np.uint8)
    classes[py1:py2, px1:px2] = cls_crop
    face_cls = np.isin(classes, par.FACE)
    nonface_cls = np.isin(classes, par.NONFACE)
    rx1, ry1, rx2, ry2 = region_box(tb, tgt.shape, P["region_scale"])
    face_h = tb[3] - tb[1]
    # support: where the warped 128 aligned crop has data
    im_ = im
    support = cv2.warpAffine(np.full((128, 128), 255, np.uint8), im_,
                             (tgt.shape[1], tgt.shape[0]), borderValue=0)
    # core mask: insightface-style erode of the aligned-crop support
    hh, ww = np.where(support > 51)
    ms = int(np.sqrt((hh.max() - hh.min()) * (ww.max() - ww.min())))
    kc = max(ms // 10, 10)
    core = cv2.erode(support, np.ones((kc, kc), np.uint8))
    core = core > 127
    # combined: core minus non-face regions, plus parsed face classes within support
    mask_hard = ((core & ~nonface_cls) | (face_cls & (support > 127))).astype(np.uint8)
    # pull the mask edge AWAY from hair/neck/cloth boundaries (margin) so the
    # feather band falls on skin, not on hair
    margin = max(3, int(face_h / 28))
    nonface_d = cv2.dilate((nonface_cls.astype(np.uint8)),
                           np.ones((margin | 1, margin | 1), np.uint8)) > 0
    mask_hard = (mask_hard.astype(bool) & ~nonface_d).astype(np.uint8)
    # debug dumps
    cv2.imwrite(os.path.join(OUT, "dbg_classes.png"),
               cv2.applyColorMap((classes * 12).astype(np.uint8), cv2.COLORMAP_PARULA))
    cv2.imwrite(os.path.join(OUT, "dbg_core.png"), (core.astype(np.uint8)) * 255)
    kd = max(3, int(face_h / P["dilate_div"]) | 1)
    mask_hard = cv2.dilate(mask_hard, np.ones((kd, kd), np.uint8))
    # limit mask to warped-face support (avoid painting outside it)
    support_f = cv2.dilate(support, np.ones((kd, kd), np.uint8))
    mask_hard = (mask_hard * (support_f > 127)).astype(np.uint8)
    cv2.imwrite(os.path.join(OUT, "dbg_mask.png"), mask_hard * 255)
    cv2.imwrite(os.path.join(OUT, "dbg_fake_full.jpg"), cv2.cvtColor(fake_full, cv2.COLOR_RGB2BGR))
    result, alpha, grain_sigma = composite(tgt, fake_full, mask_hard, face_h, P)
    print(f"composite: {time.time()-t1:.2f}s grain_sigma={grain_sigma:.2f}", flush=True)
    cv2.imwrite(os.path.join(OUT, "dbg_result_raw.jpg"), cv2.cvtColor(result, cv2.COLOR_RGB2BGR))

    # identity gate
    t1 = time.time()
    rdets, rkpss = det.detect(result)
    if len(rdets):
        r_emb = emb.embed(result, rkpss[0])
        cos = float(r_emb @ src_emb)
        t_emb = emb.embed(tgt, tk)
        cos_before = float(t_emb @ src_emb)
    else:
        cos, cos_before = -1.0, 0.0
    print(f"gate: cos(result,source)={cos:.4f}  cos(before)={cos_before:.4f} "
          f"({time.time()-t1:.1f}s)")

    # dE2000 skin: original target skin vs result skin (harmonization check)
    lab_o, lab_r = rgb2lab(tgt.astype(np.float32)), rgb2lab(result.astype(np.float32))
    core = cv2.erode(mask_hard, np.ones((max(3, int(face_h / 40) | 1),) * 2, np.uint8))
    sel = core > 0
    de = ciede2000(lab_o[sel], lab_r[sel]).mean() if sel.sum() > 32 else -1
    print(f"dE2000 skin (target vs result): {de:.2f}")

    # band PSNR: pixels just outside the mask (env must be untouched)
    band = (alpha > 0.02) & (alpha < 0.98)
    outband = (mask_hard == 0) & (alpha < 0.001)
    if outband.sum() > 0:
        mse = ((result[outband].astype(np.float64) - tgt[outband].astype(np.float64)) ** 2).mean()
        psnr_out = 10 * np.log10(255 ** 2 / mse) if mse > 0 else 99
    else:
        psnr_out = 99
    print(f"band px={band.sum()}  PSNR outside mask={psnr_out:.1f} dB")

    # proof grid
    def resize_h(im, h):
        return cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
    hgrid = 640
    tgt_s = resize_h(tgt, hgrid)
    naive_s = resize_h(naive, hgrid)
    result_s = resize_h(result, hgrid)
    lab_panel = np.full((hgrid, 360, 3), 24, np.uint8)
    cv2.putText(lab_panel, "TARGET", (16, 40), 0, 1.1, (240, 240, 240), 2)
    cv2.putText(lab_panel, "NAIVE (insightface)", (16, 80), 0, 0.7, (200, 200, 200), 1)
    cv2.putText(lab_panel, "OURS (Tier-L composite)", (16, 105), 0, 0.7, (120, 255, 120), 1)
    cv2.putText(lab_panel, f"ID-cos: {cos:.3f} (was {cos_before:.3f})", (16, 150), 0, 0.6, (240, 240, 240), 1)
    cv2.putText(lab_panel, f"dE2000 skin: {de:.2f}", (16, 175), 0, 0.6, (240, 240, 240), 1)
    cv2.putText(lab_panel, f"PSNR out-mask: {psnr_out:.1f} dB", (16, 200), 0, 0.6, (240, 240, 240), 1)
    cv2.putText(lab_panel, f"grain sigma: {grain_sigma:.2f}", (16, 225), 0, 0.6, (240, 240, 240), 1)
    cv2.putText(lab_panel, f"no-op t: {noop:.4f}", (16, 250), 0, 0.6, (240, 240, 240), 1)
    mask_viz = (np.clip(alpha[:, :, None] * 255, 0, 255)).astype(np.uint8)
    mask_viz = cv2.applyColorMap(cv2.resize(mask_viz, (int(tgt.shape[1]*hgrid/tgt.shape[0]), hgrid) if tgt.shape[0]!=hgrid else mask_viz), cv2.COLORMAP_PARULA)
    grid = np.concatenate([tgt_s, naive_s, result_s, mask_viz, lab_panel], 1)
    src_thumb = resize_h(src, hgrid // 3)
    src_pad = np.zeros((hgrid, src_thumb.shape[1], 3), np.uint8)
    src_pad[: src_thumb.shape[0]] = src_thumb
    cv2.putText(src_pad, "SOURCE", (8, 36), 0, 0.9, (120, 255, 120), 2)
    grid = np.concatenate([grid, src_pad], 1)
    outp = os.path.join(OUT, "proof_reference.jpg")
    cv2.imwrite(outp, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print("proof saved:", outp)
    # close-up crop of the result face for visual QA
    cx1, cy1, cx2, cy2 = region_box(tb, result.shape, 1.6)
    crop_q = result[cy1:cy2, cx1:cx2]
    cv2.imwrite(os.path.join(OUT, "qa_result_face_crop.jpg"),
                cv2.cvtColor(crop_q, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    crop_t = tgt[cy1:cy2, cx1:cx2]
    cv2.imwrite(os.path.join(OUT, "qa_target_face_crop.jpg"),
                cv2.cvtColor(crop_t, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])

    with open(os.path.join(OUT, "metrics_reference.json"), "w") as f:
        json.dump({
            "id_cos": cos, "id_cos_before": cos_before, "de2000_skin": float(de),
            "psnr_outside_mask": float(psnr_out), "noop_t": float(noop),
            "grain_sigma": grain_sigma, "params": P,
        }, f, indent=2)

    # ---------------- calibration set for int8 quantization ----------------
    calib_targets, calib_latents = [], []
    latents_all = []
    files = sorted(os.listdir(PORT))
    imgs, kpss_all, embs_all = [], [], []
    for fn in files:
        if not fn.endswith(".jpg"):
            continue
        img = cv2.cvtColor(cv2.imread(os.path.join(PORT, fn)), cv2.COLOR_BGR2RGB)
        if max(img.shape[:2]) > 1000:
            s = 1000 / max(img.shape[:2])
            img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)))
        d, k = det.detect(img, max_num=6)
        if len(d) == 0:
            continue
        imgs.append((fn, img, d, k))
        for i in range(len(d)):
            latents_all.append(swp.latent(emb.embed(img, k[i]))[0])
    print(f"calib: {len(imgs)} imgs, {len(latents_all)} latents")
    # save committed calibration crops (NASA public domain) for reproducible CI
    calib_dir = "/home/z/my-project/facecheck/calib"
    os.makedirs(calib_dir, exist_ok=True)
    crops = []
    for fn, img, d, k in imgs:
        for i in range(len(d)):
            a112, _ = norm_crop(img, k[i], 112)
            a128, _ = norm_crop(img, k[i], 128)
            crops.append((a112, a128))
            blob = blob_rgb(a128, 0.0, 255.0)[0]
            calib_targets.append(blob)
            calib_targets.append(blob[:, :, ::-1])  # horizontal flip
            for j in range(min(3, len(latents_all))):
                calib_latents.append(latents_all[(i + j) % len(latents_all)])
                calib_latents.append(latents_all[(i + j) % len(latents_all)])
    for ci, (a112, a128) in enumerate(crops):
        cv2.imwrite(os.path.join(calib_dir, f"calib_{ci:03d}_112.jpg"),
                    cv2.cvtColor(a112, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(os.path.join(calib_dir, f"calib_{ci:03d}_128.jpg"),
                    cv2.cvtColor(a128, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"calibration crops written: {len(crops)} faces -> {calib_dir}")
    T = np.stack(calib_targets).astype(np.float32)
    S = np.stack(calib_latents).astype(np.float32)
    n = min(len(T), len(S))
    T, S = T[:n], S[:n]
    np.savez(os.path.join(M, "calib_inswapper.npz"), target=T, source=S)
    # r50 calib: aligned 112 crops (+ flips)
    R = [blob_rgb(c[0], 127.5, 127.5)[0] for c in crops]
    R += [r[:, :, ::-1] for r in R]
    np.savez(os.path.join(M, "calib_r50.npz"), input=np.stack(R).astype(np.float32))
    print(f"calibration sets: swapper {T.shape}, r50 {len(R)}")
    print(f"TOTAL TIME: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    run()
