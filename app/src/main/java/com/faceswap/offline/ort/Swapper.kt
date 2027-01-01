package com.faceswap.offline.ort

import ai.onnxruntime.OrtSession

/**
 * inswapper_128 swap engine.
 * input 'target' (1,3,128,128) RGB [0,1]; input 'source' (1,512) normalized latent;
 * output (1,3,128,128) RGB [0,1].
 */
class Swapper(private val session: OrtSession) {
    companion object {
        const val TARGET = "target"
        const val SOURCE = "source"
        const val SIZE = 128
        const val DIM = 512
    }

    /**
     * @param aligned128Nchw aligned 128x128 target face, RGB, [0,1] scale
     * @param latent normalized 512 identity latent
     * @return fake 128x128 as NCHW float [0,1]
     */
    fun swap(aligned128Nchw: FloatArray, latent: FloatArray): FloatArray {
        val out = session.run(
            mapOf(
                TARGET to OrtCore.tensor(longArrayOf(1, 3, SIZE.toLong(), SIZE.toLong()), aligned128Nchw),
                SOURCE to OrtCore.tensor(longArrayOf(1, DIM.toLong()), latent),
            ))
        try {
            val buf = (out[0].get() as ai.onnxruntime.OnnxTensor).floatBuffer
            val res = FloatArray(3 * SIZE * SIZE)
            buf.get(res)
            return res
        } finally {
            out.close()
        }
    }
}
