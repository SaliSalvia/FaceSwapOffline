package com.faceswap.offline.ort

import ai.onnxruntime.OrtSession
import kotlin.math.sqrt

/**
 * ArcFace w600k_r50 recognizer (int8) + inswapper latent projection.
 * CRITICAL: inswapper's emap expects the R50 embedding space — using the
 * mobile mbf recognizer here produces no-op swaps (validated experimentally).
 */
class Recognizer(private val session: OrtSession, private val emap: FloatArray) {
    companion object {
        private const val INPUT = "input.1"
        const val DIM = 512
    }

    /** aligned 112x112 NCHW (x-127.5)/127.5 RGB -> L2-normalized 512 embedding. */
    fun embed(aligned112Nchw: FloatArray): FloatArray {
        val out = session.run(
            mapOf(INPUT to OrtCore.tensor(longArrayOf(1, 3, 112, 112), aligned112Nchw)))
        try {
            val buf = (out[0].get() as ai.onnxruntime.OnnxTensor).floatBuffer
            val e = FloatArray(DIM)
            buf.get(e)
            var n = 0f
            for (v in e) n += v * v
            val inv = 1f / sqrt(n)
            for (i in e.indices) e[i] *= inv
            return e
        } finally {
            out.close()
        }
    }

    /**
     * inswapper latent: (1,512) = embed @ emap, L2-normalized.
     * (matches insightface inswapper.py: latent = normed_embedding @ emap; latent /= ||latent||)
     */
    fun latent(embedding: FloatArray): FloatArray {
        val out = FloatArray(DIM)
        for (r in 0 until DIM) {
            var acc = 0f
            val row = r * DIM
            for (c in 0 until DIM) acc += embedding[c] * emap[row + c]
            out[r] = acc
        }
        var n = 0f
        for (v in out) n += v * v
        val inv = 1f / sqrt(n)
        for (i in out.indices) out[i] *= inv
        return out
    }

    fun cosine(a: FloatArray, b: FloatArray): Float {
        var s = 0f
        for (i in a.indices) s += a[i] * b[i]
        return s
    }
}
