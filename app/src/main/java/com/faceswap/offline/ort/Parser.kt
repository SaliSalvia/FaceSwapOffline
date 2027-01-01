package com.faceswap.offline.ort

import ai.onnxruntime.OrtSession

/**
 * segformer_b0 face parsing (yakhyo/face-parsing, CelebAMask-HQ classes 0..18).
 * Input 512x512 RGB ImageNet-normalized; output 19x512x512 logits.
 */
class Parser(private val session: OrtSession) {
    companion object {
        const val SIZE = 512
        private const val INPUT = "input"
        val FACE_CLASSES = intArrayOf(1, 2, 3, 4, 5, 7, 8, 10, 11, 12, 13)
        val NONFACE_CLASSES = intArrayOf(0, 6, 9, 14, 15, 16, 17, 18)
        private val MEAN = floatArrayOf(0.485f, 0.456f, 0.406f)
        private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)
    }

    /**
     * Run on a tight crop (face fills most of the 512 input).
     * @return per-pixel class map (w*h), plus face-mask and non-face-mask
     */
    fun parseClasses(regionRgba: ByteArray, w: Int, h: Int): Triple<IntArray, ByteArray, ByteArray> {
        val blob = FloatArray(3 * SIZE * SIZE)
        val p = SIZE * SIZE
        // scale region to 512x512 (bilinear, nearest-equivalent center sampling)
        val sx = w.toFloat() / SIZE
        val sy = h.toFloat() / SIZE
        for (y in 0 until SIZE) {
            val srcY = minOf(h - 1, ((y + 0.5f) * sy - 0.5f).toInt().coerceAtLeast(0))
            for (x in 0 until SIZE) {
                val srcX = minOf(w - 1, ((x + 0.5f) * sx - 0.5f).toInt().coerceAtLeast(0))
                val idx = (srcY * w + srcX) * 4
                val i = y * SIZE + x
                blob[i] = ((regionRgba[idx].toInt() and 0xFF) / 255f - MEAN[0]) / STD[0]
                blob[p + i] = ((regionRgba[idx + 1].toInt() and 0xFF) / 255f - MEAN[1]) / STD[1]
                blob[2 * p + i] = ((regionRgba[idx + 2].toInt() and 0xFF) / 255f - MEAN[2]) / STD[2]
            }
        }
        val out = session.run(
            mapOf(INPUT to OrtCore.tensor(longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong()), blob)))
        try {
            val t = out[0].get() as ai.onnxruntime.OnnxTensor
            val logits = t.floatBuffer // (1,19,512,512)
            val classes = IntArray(w * h)
            val faceMask = ByteArray(w * h)
            val nonfaceMask = ByteArray(w * h)
            val n = SIZE * SIZE
            // argmax over 19 classes at 512x512, then sample back to (w,h) nearest
            val arg = IntArray(n)
            for (i in 0 until n) {
                var best = 0
                var bestV = -Float.MAX_VALUE
                for (c in 0 until 19) {
                    val v = logits.get(c * n + i)
                    if (v > bestV) { bestV = v; best = c }
                }
                arg[i] = best
            }
            val mx = SIZE.toFloat() / w
            val my = SIZE.toFloat() / h
            for (y in 0 until h) {
                val sy512 = minOf(SIZE - 1, (y * my).toInt())
                for (x in 0 until w) {
                    val sx512 = minOf(SIZE - 1, (x * mx).toInt())
                    val cls = arg[sy512 * SIZE + sx512]
                    val i = y * w + x
                    classes[i] = cls
                    var inFace = false
                    for (c in FACE_CLASSES) if (c == cls) { inFace = true; break }
                    if (inFace) faceMask[i] = 1
                    var inNon = false
                    for (c in NONFACE_CLASSES) if (c == cls) { inNon = true; break }
                    if (inNon) nonfaceMask[i] = 1
                }
            }
            return Triple(classes, faceMask, nonfaceMask)
        } finally {
            out.close()
        }
    }
}
