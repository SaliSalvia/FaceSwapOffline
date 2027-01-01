package com.faceswap.offline.core

import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Geometry helpers ported 1:1 from the validated Python reference
 * (scripts/reference/ref_pipeline.py). The constants below MUST stay in sync.
 */
object Geom {

    /** insightface arcface 5-point template (112 space). */
    val ARC_DST = floatArrayOf(
        38.2946f, 51.6963f,
        73.5318f, 51.5014f,
        56.0252f, 71.7366f,
        41.5493f, 92.3655f,
        70.7299f, 92.2041f,
    )

    /**
     * Similarity transform (no reflection) mapping src -> dst.
     * Closed-form complex Procrustes solution:
     *   alpha = sum(d_i * conj(s_i)) / sum(|s_i|^2)  over centered points,
     *   M = [[Re(a), -Im(a)], [Im(a), Re(a)]] + translation.
     * Equals the numpy/scikit umeyama (reflection-free) solution to float precision.
     * Returns 6 floats as row-major 2x3.
     */
    fun umeyama(src: FloatArray, dst: FloatArray): FloatArray {
        val n = src.size / 2
        var smx = 0.0; var smy = 0.0; var dmx = 0.0; var dmy = 0.0
        for (i in 0 until n) {
            smx += src[2 * i]; smy += src[2 * i + 1]
            dmx += dst[2 * i]; dmy += dst[2 * i + 1]
        }
        smx /= n; smy /= n; dmx /= n; dmy /= n
        var numRe = 0.0; var numIm = 0.0; var den = 0.0
        for (i in 0 until n) {
            val sx = src[2 * i] - smx; val sy = src[2 * i + 1] - smy
            val dx = dst[2 * i] - dmx; val dy = dst[2 * i + 1] - dmy
            // (dx + i*dy) * conj(sx + i*sy)
            numRe += dx * sx + dy * sy
            numIm += dy * sx - dx * sy
            den += sx * sx + sy * sy
        }
        if (den < 1e-12) {
            return floatArrayOf(1f, 0f, (dmx - smx).toFloat(), 0f, 1f, (dmy - smy).toFloat())
        }
        val a = numRe / den
        val b = numIm / den
        val tx = dmx - (a * smx - b * smy)
        val ty = dmy - (b * smx + a * smy)
        return floatArrayOf(
            a.toFloat(), (-b).toFloat(), tx.toFloat(),
            b.toFloat(), a.toFloat(), ty.toFloat(),
        )
    }

    /**
     * insightface face_align.estimate_norm:
     *   size % 112 == 0 -> dst = ARC_DST * (size/112)
     *   else            -> dst = ARC_DST * (size/128) + [8*(size/128), 0]
     */
    fun estimateNorm(kps: FloatArray, size: Int): FloatArray {
        val dst = FloatArray(10)
        val ratio: Float
        val dx: Float
        if (size % 112 == 0) {
            ratio = size / 112.0f
            dx = 0f
        } else {
            ratio = size / 128.0f
            dx = 8.0f * ratio
        }
        for (i in 0 until 5) {
            dst[2 * i] = ARC_DST[2 * i] * ratio + dx
            dst[2 * i + 1] = ARC_DST[2 * i + 1] * ratio
        }
        return umeyama(kps, dst)
    }

    /** Invert a 2x3 affine. */
    fun invertAffine(m: FloatArray): FloatArray {
        val a = m[0]; val b = m[1]; val tx = m[2]
        val c = m[3]; val d = m[4]; val ty = m[5]
        val det = a * d - b * c
        if (kotlin.math.abs(det) < 1e-12f) return floatArrayOf(1f, 0f, 0f, 0f, 1f, 0f)
        val ia = d / det; val ib = -b / det
        val ic = -c / det; val id = a / det
        return floatArrayOf(
            ia, ib, -(ia * tx + ib * ty),
            ic, id, -(ic * tx + id * ty),
        )
    }

    /** Apply affine: [x', y'] = M * [x, y, 1]. */
    fun apply(m: FloatArray, x: Float, y: Float): FloatArray =
        floatArrayOf(m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5])

    /**
     * Bilinear warp: out(x,y) sampled from input at M^-1 * (x,y).
     * input: ARGB ints (w x h); returns ARGB ints (ow x oh), 0 (transparent) outside.
     */
    fun warpAffineArgb(input: IntArray, w: Int, h: Int, m: FloatArray, ow: Int, oh: Int): IntArray {
        val inv = invertAffine(m)
        val out = IntArray(ow * oh)
        for (y in 0 until oh) {
            for (x in 0 until ow) {
                val sx = inv[0] * x + inv[1] * y + inv[2]
                val sy = inv[3] * x + inv[4] * y + inv[5]
                if (sx < 0 || sy < 0 || sx > w - 1 || sy > h - 1) {
                    out[y * ow + x] = 0
                } else {
                    out[y * ow + x] = bilinearArgb(input, w, h, sx, sy)
                }
            }
        }
        return out
    }

    fun bilinearArgb(px: IntArray, w: Int, h: Int, x: Float, y: Float): Int {
        val x0 = x.toInt(); val y0 = y.toInt()
        val x1 = min(x0 + 1, w - 1); val y1 = min(y0 + 1, h - 1)
        val fx = x - x0; val fy = y - y0
        val p00 = px[y0 * w + x0]; val p01 = px[y0 * w + x1]
        val p10 = px[y1 * w + x0]; val p11 = px[y1 * w + x1]
        val r = lerp2((p00 shr 16) and 0xFF, (p01 shr 16) and 0xFF, (p10 shr 16) and 0xFF, (p11 shr 16) and 0xFF, fx, fy)
        val g = lerp2((p00 shr 8) and 0xFF, (p01 shr 8) and 0xFF, (p10 shr 8) and 0xFF, (p11 shr 8) and 0xFF, fx, fy)
        val b = lerp2(p00 and 0xFF, p01 and 0xFF, p10 and 0xFF, p11 and 0xFF, fx, fy)
        return (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }

    /** Catmull-Rom bicubic sample (for the paste-back of the 128 face). */
    fun bicubicArgb(px: IntArray, w: Int, h: Int, x: Float, y: Float): Int {
        val x0 = kotlin.math.floor(x).toInt(); val y0 = kotlin.math.floor(y).toInt()
        val fx = x - x0; val fy = y - y0
        var r = 0f; var g = 0f; var b = 0f
        for (j in -1..2) {
            val yy = min(max(y0 + j, 0), h - 1)
            for (i in -1..2) {
                val xx = min(max(x0 + i, 0), w - 1)
                val wgt = catmull(fx, i) * catmull(fy, j)
                val p = px[yy * w + xx]
                r += ((p shr 16) and 0xFF) * wgt
                g += ((p shr 8) and 0xFF) * wgt
                b += (p and 0xFF) * wgt
            }
        }
        fun c(v: Float) = min(max(v.toInt(), 0), 255)
        return (0xFF shl 24) or (c(r) shl 16) or (c(g) shl 8) or c(b)
    }

    private fun catmull(t: Float, i: Int): Float {
        val a = kotlin.math.abs(t - i)
        return when {
            a < 1f -> 1.5f * a * a * a - 2.5f * a * a + 1f
            a < 2f -> -0.5f * a * a * a + 2.5f * a * a - 4f * a + 2f
            else -> 0f
        }
    }

    private fun lerp2(v00: Int, v01: Int, v10: Int, v11: Int, fx: Float, fy: Float): Int {
        val v0 = v00 + (v01 - v00) * fx
        val v1 = v10 + (v11 - v10) * fx
        return min(max((v0 + (v1 - v0) * fy).toInt(), 0), 255)
    }

    /** Axis-aligned square region around a face bbox (x1,y1,x2,y2 first 4 of det). */
    fun regionBox(bbox: FloatArray, imW: Int, imH: Int, scale: Float): IntArray {
        val cx = (bbox[0] + bbox[2]) / 2f
        val cy = (bbox[1] + bbox[3]) / 2f
        val side = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) * scale
        val x1 = max(0, (cx - side / 2).toInt())
        val y1 = max(0, (cy - side / 2).toInt())
        val x2 = min(imW, x1 + side.toInt())
        val y2 = min(imH, y1 + side.toInt())
        return intArrayOf(x1, y1, x2, y2)
    }
}
