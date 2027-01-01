package com.faceswap.offline.ort

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.nio.FloatBuffer
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicReference

/**
 * Central ONNX Runtime holder. Sessions live for the whole process; models are
 * read once from APK assets (mmap-able because packaged uncompressed) or from
 * the installed quality pack directory.
 */
object OrtCore {
    val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    var threads: Int = 6

    private val detRef = AtomicReference<OrtSession?>()
    private val recRef = AtomicReference<OrtSession?>()
    private val parseRef = AtomicReference<OrtSession?>()
    private var swapRef: SwapSessionHolder = SwapSessionHolder(null, "<none>")

    class SwapSessionHolder(val session: OrtSession?, val kind: String)

    private fun sessionFromBytes(bytes: ByteArray, opts: OrtSession.SessionOptions): OrtSession =
        env.createSession(bytes, opts)

    fun bytes(context: Context, name: String): ByteArray =
        context.assets.open("models/$name").use { it.readBytes() }

    private fun cpuOpts(threads: Int = this.threads): OrtSession.SessionOptions =
        OrtSession.SessionOptions().also { it.setIntraOpNumThreads(threads) }

    /** XNNPACK for fp16 quality models; falls back silently to CPU EP. */
    private fun xnnpackOpts(): OrtSession.SessionOptions {
        val so = OrtSession.SessionOptions()
        so.setIntraOpNumThreads(threads)
        try {
            so.addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
        } catch (_: Throwable) {
            // XNNPACK EP unavailable for this model; CPU EP remains.
        }
        return so
    }

    @Synchronized
    fun detector(context: Context): OrtSession =
        detRef.get() ?: sessionFromBytes(bytes(context, "det_10g_int8.onnx"), cpuOpts())
            .also { detRef.set(it) }

    @Synchronized
    fun recognizer(context: Context): OrtSession =
        recRef.get() ?: sessionFromBytes(bytes(context, "w600k_r50_int8.onnx"), cpuOpts())
            .also { recRef.set(it) }

    @Synchronized
    fun parser(context: Context): OrtSession =
        parseRef.get() ?: sessionFromBytes(bytes(context, "segformer_b0_int8.onnx"), cpuOpts())
            .also { parseRef.set(it) }

    /** emap (512x512 fp32, flat row-major) for latent = (emb @ emap), normalized. */
    @Volatile
    var emap: FloatArray? = null

    fun loadEmap(context: Context): FloatArray {
        emap?.let { return it }
        val bb = ByteBuffer.wrap(bytes(context, "emap.raw"))
        val f = FloatArray(bb.remaining() / 4)
        bb.asFloatBuffer().get(f)
        emap = f
        return f
    }

    /**
     * Swap engine session. kind: "fast" (bundled int8) or "quality"
     * (fp16 pack installed at filesDir/packs/quality/inswapper_128_fp16.onnx).
     */
    @Synchronized
    fun swapper(context: Context, kind: String, packModelFile: String?): OrtSession {
        if (swapRef.kind == kind && swapRef.session != null) return swapRef.session!!
        swapRef.session?.close()
        val session: OrtSession = if (kind == "quality" && packModelFile != null) {
            sessionFromBytes(java.io.File(packModelFile).readBytes(), xnnpackOpts())
        } else {
            sessionFromBytes(bytes(context, "inswapper_128_int8.onnx"), cpuOpts())
        }
        swapRef = SwapSessionHolder(session, kind)
        return session
    }

    @Synchronized
    fun closeAll() {
        detRef.getAndSet(null)?.close()
        recRef.getAndSet(null)?.close()
        parseRef.getAndSet(null)?.close()
        swapRef.session?.close()
        swapRef = SwapSessionHolder(null, "<none>")
    }

    fun tensor(shape: LongArray, data: FloatArray): OnnxTensor =
        OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape)

    fun floatVar(name: String, vararg dims: Long) = name
}
