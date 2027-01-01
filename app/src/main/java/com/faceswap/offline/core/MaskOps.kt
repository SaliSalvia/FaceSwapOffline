package com.faceswap.offline.core

/**
 * O(n) binary morphology via integral images (masks are binary 0/1).
 * Mirrors cv2.erode/dilate semantics for square kernels on binary masks.
 */
object MaskOps {

    /** integral image (w+1)*(h+1), IntArray */
    private fun integral(mask: ByteArray, w: Int, h: Int): IntArray {
        val ii = IntArray((w + 1) * (h + 1))
        for (y in 0 until h) {
            var rowSum = 0
            val row = y * w
            val iiRow = (y + 1) * (w + 1)
            val iiPrev = y * (w + 1)
            for (x in 0 until w) {
                rowSum += if (mask[row + x].toInt() != 0) 1 else 0
                ii[iiRow + x + 1] = ii[iiPrev + x + 1] + rowSum
            }
        }
        return ii
    }

    private fun winSumUnused() = Unit

    fun erodeBin(mask: ByteArray, w: Int, h: Int, k: Int): ByteArray {
        val r = maxOf(1, k / 2)
        val ii = integral(mask, w, h)
        val dst = ByteArray(w * h)
        for (y in 0 until h) {
            val y0 = maxOf(0, y - r); val y1 = minOf(h - 1, y + r)
            val W = w + 1
            for (x in 0 until w) {
                val x0 = maxOf(0, x - r); val x1 = minOf(w - 1, x + r)
                val s = ii[(y1 + 1) * W + x1 + 1] - ii[y0 * W + x1 + 1] -
                        ii[(y1 + 1) * W + x0] + ii[y0 * W + x0]
                val area = (x1 - x0 + 1) * (y1 - y0 + 1)
                dst[y * w + x] = if (s == area) 1 else 0
            }
        }
        return dst
    }

    fun dilateBin(mask: ByteArray, w: Int, h: Int, k: Int): ByteArray {
        val r = maxOf(1, k / 2)
        val ii = integral(mask, w, h)
        val dst = ByteArray(w * h)
        for (y in 0 until h) {
            val y0 = maxOf(0, y - r); val y1 = minOf(h - 1, y + r)
            val W = w + 1
            for (x in 0 until w) {
                val x0 = maxOf(0, x - r); val x1 = minOf(w - 1, x + r)
                val s = ii[(y1 + 1) * W + x1 + 1] - ii[y0 * W + x1 + 1] -
                        ii[(y1 + 1) * W + x0] + ii[y0 * W + x0]
                dst[y * w + x] = if (s > 0) 1 else 0
            }
        }
        return dst
    }

    /** sqrt(mask_h * mask_w) of nonzero area (insightface-style mask size). */
    fun maskSize(mask: ByteArray, w: Int, h: Int): Int {
        var minX = Int.MAX_VALUE; var minY = Int.MAX_VALUE
        var maxX = -1; var maxY = -1
        for (y in 0 until h) {
            val row = y * w
            for (x in 0 until w) {
                if (mask[row + x].toInt() != 0) {
                    if (x < minX) minX = x
                    if (x > maxX) maxX = x
                    if (y < minY) minY = y
                    if (y > maxY) maxY = y
                }
            }
        }
        if (maxX < 0) return 0
        return kotlin.math.sqrt(((maxX - minX + 1) * (maxY - minY + 1)).toDouble()).toInt()
    }
}
