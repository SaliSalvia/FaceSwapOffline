package com.faceswap.offline.pipeline

import android.content.Context
import android.graphics.Bitmap
import com.faceswap.offline.core.Geom
import com.faceswap.offline.core.ImageOps
import com.faceswap.offline.core.MaskOps
import com.faceswap.offline.jni.NativeComposite
import com.faceswap.offline.ort.Detector
import com.faceswap.offline.ort.Face
import com.faceswap.offline.ort.OrtCore
import com.faceswap.offline.ort.Parser
import com.faceswap.offline.ort.Recognizer
import com.faceswap.offline.ort.Swapper
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Tier-L swap pipeline (mirrors scripts/reference/ref_pipeline.py, constants
 * validated there on PD test portraits: ID-cos 0.82-0.85, dE2000 ~5.9,
 * realism 8-8.5/10, and int8 engine VQA).
 */
class SwapPipeline(
    private val context: Context,
    private val engine: String, // "fast" | "quality"
    private val onStage: (String) -> Unit = {},
) {
    data class Params(
        val colorAbAlpha: Float = 0.70f,
        val interiorLf: Float = 0.50f,
        val ringLf: Float = 0.95f,
        val textureGain: Float = 0.55f,
        val grainFactor: Float = 0.35f,
        val unsharpAmount: Float = 0.35f,
    )

    sealed class SwapError : Exception() {
        class NoFaceTarget : SwapError()
        class NoFaceSource : SwapError()
        class ModelsMissing : SwapError()
        class EngineNoop : SwapError()
    }

    data class Result(
        val bitmap: Bitmap,
        val idCos: Float,
        val noopT: Float,
        val elapsedMs: Long,
        val engine: String,
        val lowIdentity: Boolean,
    )

    private val params = Params()

    /** aligned crop (size x size) as NCHW (x-mean)/std RGB, from full-image pixels. */
    private fun alignedNchw(px: IntArray, w: Int, h: Int, kps: FloatArray,
                            size: Int, mean: Float, std: Float): FloatArray {
        val m = Geom.estimateNorm(kps, size)
        val inv = Geom.invertAffine(m)
        val out = FloatArray(3 * size * size)
        val plane = size * size
        for (y in 0 until size) {
            for (x in 0 until size) {
                val sx = inv[0] * x + inv[1] * y + inv[2]
                val sy = inv[3] * x + inv[4] * y + inv[5]
                out[y * size + x] = 0f
                if (sx < 0 || sy < 0 || sx > w - 1 || sy > h - 1) continue
                val c = Geom.bilinearArgb(px, w, h, sx, sy)
                val i = y * size + x
                out[i] = (((c shr 16) and 0xFF) - mean) / std
                out[plane + i] = (((c shr 8) and 0xFF) - mean) / std
                out[2 * plane + i] = ((c and 0xFF) - mean) / std
            }
        }
        return out
    }

    private fun nchwToBitmapFace(fake: FloatArray, size: Int): IntArray {
        val px = IntArray(size * size)
        val plane = size * size
        for (i in 0 until plane) {
            val r = (fake[i].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255)
            val g = (fake[plane + i].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255)
            val b = (fake[2 * plane + i].coerceIn(0f, 1f) * 255f + 0.5f).toInt().coerceIn(0, 255)
            px[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        return px
    }

    fun run(target: Bitmap, source: Bitmap): Result {
        val t0 = android.os.SystemClock.elapsedRealtime()
        val packDir = java.io.File(context.filesDir, "packs/quality/inswapper_128_fp16.onnx")
        val engineFile = if (engine == "quality" && packDir.exists()) packDir.absolutePath else null
        val activeEngine = if (engine == "quality" && engineFile != null) "quality" else "fast"

        val detector = Detector(OrtCore.detector(context))
        val recognizer = Recognizer(OrtCore.recognizer(context), OrtCore.loadEmap(context))
        val swapper = Swapper(OrtCore.swapper(context, activeEngine, engineFile))
        val parser = Parser(OrtCore.parser(context))

        // 1. detect
        onStage(STAGE_DETECT)
        val tw = target.width; val th = target.height
        val tPx = ImageOps.pixels(target)
        val tFaces = detector.detect(tPx, tw, th, maxNum = 1)
        if (tFaces.isEmpty()) throw SwapError.NoFaceTarget()
        val tFace = tFaces[0]

        val sw = source.width; val sh = source.height
        val sPx = ImageOps.pixels(source)
        val sFaces = detector.detect(sPx, sw, sh, maxNum = 1)
        if (sFaces.isEmpty()) throw SwapError.NoFaceSource()
        val sFace = sFaces[0]

        // 2. source identity
        onStage(STAGE_EMBED)
        val sAligned = alignedNchw(sPx, sw, sh, sFace.kps, 112, 127.5f, 127.5f)
        val sEmb = recognizer.embed(sAligned)
        val latent = recognizer.latent(sEmb)

        // 3. swap
        onStage(STAGE_SWAP)
        val tAligned128 = alignedNchw(tPx, tw, th, tFace.kps, 128, 0f, 255f)
        val fakeNchw = swapper.swap(tAligned128, latent)

        // no-op detection (engine health): mean |fake - aligned_target| / 255,
        // border-excluded, same as the Python reference
        val fakePx128 = nchwToBitmapFace(fakeNchw, 128)
        var sumDiff = 0.0
        val plane = 128 * 128
        for (i in 0 until plane) {
            val borderRow = i < 2 * 128 || i >= plane - 2 * 128
            val col = i % 128
            if (borderRow || col < 2 || col >= 126) continue
            val fr = fakeNchw[i] * 255f
            val fg = fakeNchw[plane + i] * 255f
            val fb = fakeNchw[2 * plane + i] * 255f
            val or = tAligned128[i] * 255f
            val og = tAligned128[plane + i] * 255f
            val ob = tAligned128[2 * plane + i] * 255f
            sumDiff += (abs(fr - or) + abs(fg - og) + abs(fb - ob)) / 3.0
        }
        val nopx = (128 - 4) * (128 - 4)
        val noopT = (sumDiff / nopx / 255.0).toFloat()
        if (noopT < 0.02f) throw SwapError.EngineNoop()

        // 4. regions
        onStage(STAGE_MASK)
        val faceH = tFace.bbox[3] - tFace.bbox[1]
        val mat = Geom.estimateNorm(tFace.kps, 128)     // orig -> aligned128
        val rx = Geom.regionBox(tFace.bbox, tw, th, 2.4f)
        val rw = rx[2] - rx[0]; val rh = rx[3] - rx[1]

        // parsing on tight crop (1.7)
        val px = Geom.regionBox(tFace.bbox, tw, th, 1.7f)
        val pw = px[2] - px[0]; val ph = px[3] - px[1]
        val parseRegion = ByteArray(pw * ph * 4)
        for (y in 0 until ph) {
            val srcRow = (px[1] + y) * tw + px[0]
            for (x in 0 until pw) {
                val c = tPx[srcRow + x]
                val p = (y * pw + x) * 4
                parseRegion[p] = ((c shr 16) and 0xFF).toByte()
                parseRegion[p + 1] = ((c shr 8) and 0xFF).toByte()
                parseRegion[p + 2] = (c and 0xFF).toByte()
                parseRegion[p + 3] = 0xFF.toByte()
            }
        }
        val (_, parseFace, parseNonface) = parser.parseClasses(parseRegion, pw, ph)

        // composite region buffers
        val regionRgba = ByteArray(rw * rh * 4)
        val fakeRgba = ByteArray(rw * rh * 4)
        val support = ByteArray(rw * rh)
        val faceCls = ByteArray(rw * rh)
        val nonfaceCls = ByteArray(rw * rh)
        val fake128Px = fakePx128

        for (y in 0 until rh) {
            val oy = rx[1] + y
            val srcRow = oy * tw + rx[0]
            for (x in 0 until rw) {
                val ox = rx[0] + x
                val c = tPx[srcRow + x]
                val i = y * rw + x
                val p = i * 4
                regionRgba[p] = ((c shr 16) and 0xFF).toByte()
                regionRgba[p + 1] = ((c shr 8) and 0xFF).toByte()
                regionRgba[p + 2] = (c and 0xFF).toByte()
                regionRgba[p + 3] = 0xFF.toByte()

                // aligned coords of this pixel
                val ax = mat[0] * ox + mat[1] * oy + mat[2]
                val ay = mat[3] * ox + mat[4] * oy + mat[5]
                if (ax >= 0.5f && ax <= 127.5f && ay >= 0.5f && ay <= 127.5f) {
                    support[i] = 1
                    val fc = Geom.bicubicArgb(fake128Px, 128, 128, ax, ay)
                    fakeRgba[p] = ((fc shr 16) and 0xFF).toByte()
                    fakeRgba[p + 1] = ((fc shr 8) and 0xFF).toByte()
                    fakeRgba[p + 2] = (fc and 0xFF).toByte()
                    fakeRgba[p + 3] = 0xFF.toByte()
                }
                // parsing masks offset into region
                val ppx = ox - px[0]; val ppy = oy - px[1]
                if (ppx in 0 until pw && ppy in 0 until ph) {
                    val pi = ppy * pw + ppx
                    faceCls[i] = parseFace[pi]
                    nonfaceCls[i] = parseNonface[pi]
                }
            }
        }

        // 5. mask construction (validated constants from the reference)
        val ms = MaskOps.maskSize(support, rw, rh)
        val kc = maxOf(ms / 10, 10)
        val core = MaskOps.erodeBin(support, rw, rh, kc)
        val kd = maxOf(3, ((faceH / 30f).toInt()) or 1)
        val marginK = maxOf(3, ((faceH / 28f).toInt()) or 1)
        val nonfaceDilated = MaskOps.dilateBin(nonfaceCls, rw, rh, marginK)

        val hard = ByteArray(rw * rh)
        for (i in 0 until rw * rh) {
            val c = core[i].toInt() == 1 && nonfaceCls[i].toInt() == 0
            val f = faceCls[i].toInt() == 1 && support[i].toInt() == 1
            hard[i] = if ((c || f) && nonfaceDilated[i].toInt() == 0) 1 else 0
        }
        val hardDilated = MaskOps.dilateBin(hard, rw, rh, kd)
        val supportDilated = MaskOps.dilateBin(support, rw, rh, kd)
        val maskFinal = ByteArray(rw * rh)
        for (i in 0 until rw * rh) {
            maskFinal[i] = if (hardDilated[i].toInt() == 1 && supportDilated[i].toInt() == 1) 1 else 0
        }

        // 6. C++ composite
        onStage(STAGE_COMPOSITE)
        val ok = NativeComposite.composite(
            regionRgba, fakeRgba, maskFinal, rw, rh, faceH.toInt(),
            params.colorAbAlpha, params.interiorLf, params.ringLf,
            params.textureGain, params.grainFactor, params.unsharpAmount,
        )
        if (!ok) throw SwapError.EngineNoop()

        // 7. paste region back
        val outPx = tPx.copyOf()
        for (y in 0 until rh) {
            val dstRow = (rx[1] + y) * tw + rx[0]
            for (x in 0 until rw) {
                val p = (y * rw + x) * 4
                val r = regionRgba[p].toInt() and 0xFF
                val g = regionRgba[p + 1].toInt() and 0xFF
                val b = regionRgba[p + 2].toInt() and 0xFF
                outPx[dstRow + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        val result = Bitmap.createBitmap(outPx, tw, th, Bitmap.Config.ARGB_8888)

        // 8. identity gate
        onStage(STAGE_GATE)
        val rFaces = detector.detect(outPx, tw, th, maxNum = 1)
        var idCos = -1f
        if (rFaces.isNotEmpty()) {
            val rAligned = alignedNchw(outPx, tw, th, rFaces[0].kps, 112, 127.5f, 127.5f)
            val rEmb = recognizer.embed(rAligned)
            idCos = recognizer.cosine(rEmb, sEmb)
        }

        return Result(
            bitmap = result,
            idCos = idCos,
            noopT = noopT,
            elapsedMs = android.os.SystemClock.elapsedRealtime() - t0,
            engine = activeEngine,
            lowIdentity = idCos in 0f..0.35f,
        )
    }

    companion object {
        const val STAGE_DETECT = "detect"
        const val STAGE_EMBED = "embed"
        const val STAGE_SWAP = "swap"
        const val STAGE_MASK = "mask"
        const val STAGE_COMPOSITE = "composite"
        const val STAGE_GATE = "gate"
    }
}
