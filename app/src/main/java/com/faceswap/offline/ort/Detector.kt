package com.faceswap.offline.ort

import ai.onnxruntime.OrtSession
import android.content.Context
import com.faceswap.offline.core.ImageOps
import kotlin.math.min
import kotlin.math.sqrt

data class Face(val bbox: FloatArray, val score: Float, val kps: FloatArray)

/**
 * SCRFD det_10g port (insightface model_zoo/scrfd.py), 640x640 dynamic input.
 * det_thresh 0.5, nms 0.4, fmc 3, strides [8,16,32], 2 anchors, 5 kps.
 */
class Detector(private val session: OrtSession) {
    companion object {
        const val DET_SIZE = 640
        const val DET_THRESH = 0.5f
        const val NMS_THRESH = 0.4f
        val STRIDES = intArrayOf(8, 16, 32)
        const val FMC = 3
        const val ANCHORS = 2
        private const val INPUT = "input.1"
    }

    private val centersCache = HashMap<String, FloatArray>()

    private fun anchorCenters(fh: Int, fw: Int, stride: Int): FloatArray {
        val key = "$fh.$fw.$stride"
        centersCache[key]?.let { return it }
        val n = fh * fw * ANCHORS
        val arr = FloatArray(n * 2)
        var i = 0
        for (y in 0 until fh) {
            for (x in 0 until fw) {
                for (a in 0 until ANCHORS) {
                    arr[2 * i] = x * stride.toFloat()
                    arr[2 * i + 1] = y * stride.toFloat()
                    i++
                }
            }
        }
        centersCache[key] = arr
        return arr
    }

    fun detect(px: IntArray, w: Int, h: Int, maxNum: Int = 1): List<Face> {
        val imh = h; val imw = w
        val ratio = imh.toFloat() / imw
        var nw: Int; var nh: Int
        if (ratio > 1f) { nh = DET_SIZE; nw = (nh / ratio).toInt() } else {
            nw = DET_SIZE; nh = (nw * ratio).toInt()
        }
        val scale = nh.toFloat() / imh
        // canvas 640x640 (zero padded), RGB (x-127.5)/128
        val blob = FloatArray(3 * DET_SIZE * DET_SIZE)
        ImageOps.scaledNchw(px, imw, imh, nw, nh, 127.5f, 128f, blob, DET_SIZE)

        val out = session.run(
            mapOf(INPUT to OrtCore.tensor(longArrayOf(1, 3, DET_SIZE.toLong(), DET_SIZE.toLong()), blob)),
        )
        try {
            val scores = ArrayList<Float>()
            val bboxes = ArrayList<FloatArray>()
            val kpss = ArrayList<FloatArray>()
            for (idx in STRIDES.indices) {
                val sT = out[idx].get() as ai.onnxruntime.OnnxTensor
                val bT = out[idx + FMC].get() as ai.onnxruntime.OnnxTensor
                val kT = out[idx + FMC * 2].get() as ai.onnxruntime.OnnxTensor
                val stride = STRIDES[idx]
                val fw = DET_SIZE / stride; val fh = DET_SIZE / stride
                val sArr = sT.floatBuffer
                val bArr = bT.floatBuffer
                val kArr = kT.floatBuffer
                val n = fh * fw * ANCHORS
                val centers = anchorCenters(fh, fw, stride)
                for (i in 0 until n) {
                    if (sArr.get(i) < DET_THRESH) continue
                    val cx = centers[2 * i]; val cy = centers[2 * i + 1]
                    val base = i * 4
                    val x1 = (cx - bArr.get(base)) / scale
                    val y1 = (cy - bArr.get(base + 1)) / scale
                    val x2 = (cx + bArr.get(base + 2)) / scale
                    val y2 = (cy + bArr.get(base + 3)) / scale
                    scores.add(sArr.get(i))
                    bboxes.add(floatArrayOf(x1, y1, x2, y2, sArr.get(i)))
                    val kp = FloatArray(10)
                    for (kk in 0 until 5) {
                        kp[2 * kk] = (centers[2 * i] + kArr.get(i * 10 + 2 * kk)) / scale
                        kp[2 * kk + 1] = (centers[2 * i + 1] + kArr.get(i * 10 + 2 * kk + 1)) / scale
                    }
                    kpss.add(kp)
                }
            }
            if (scores.isEmpty()) return emptyList()
            // sort desc by score
            val order = scores.indices.sortedByDescending { bboxes[it][4] }
            val keep = nms(bboxes, order)
            val faces = ArrayList<Face>(keep.size)
            for (k in keep) {
                faces.add(Face(bboxes[k].copyOf(4), bboxes[k][4], kpss[k]))
            }
            faces.sortByDescending { (it.bbox[2] - it.bbox[0]) * (it.bbox[3] - it.bbox[1]) }
            return if (maxNum in 1 until faces.size) faces.subList(0, maxNum) else faces
        } finally {
            out.close()
        }
    }

    private fun nms(dets: List<FloatArray>, order: List<Int>): List<Int> {
        val keep = ArrayList<Int>()
        val suppressed = BooleanArray(dets.size)
        for (ii in order.indices) {
            val i = order[ii]
            if (suppressed[i]) continue
            keep.add(i)
            for (jj in ii + 1 until order.size) {
                val j = order[jj]
                if (suppressed[j]) continue
                val a = dets[i]; val b = dets[j]
                val xx1 = maxOf(a[0], b[0]); val yy1 = maxOf(a[1], b[1])
                val xx2 = minOf(a[2], b[2]); val yy2 = minOf(a[3], b[3])
                val w = maxOf(0f, xx2 - xx1 + 1f); val hh = maxOf(0f, yy2 - yy1 + 1f)
                val inter = w * hh
                val areaA = (a[2] - a[0] + 1) * (a[3] - a[1] + 1)
                val areaB = (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
                val ovr = inter / (areaA + areaB - inter)
                if (ovr > NMS_THRESH) suppressed[j] = true
            }
        }
        return keep
    }
}
