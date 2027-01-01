package com.faceswap.offline.jni

/**
 * JNI bridge to the C++ Tier-L composite:
 * unsharp + band-limited low-frequency harmonization (identity-safe) +
 * LAB a/b color matching + real micro-texture transfer + grain + feather blend.
 *
 * All constants mirror the validated Python reference (scripts/reference/ref_pipeline.py).
 */
object NativeComposite {
    init {
        System.loadLibrary("composite")
    }

    /**
     * Composite the fake face over the original in-place.
     *
     * @param region RGBA bytes of the composite region (target pixels)
     * @param fake RGBA bytes of the warped fake (aligned support), 0 outside support
     * @param mask hard mask bytes (0 or 255), same size as region
     * @param faceH face bbox height in pixels of this region
     * @param w region width, @param h region height
     * @return true on success; region then contains the blended output
     */
    external fun composite(
        region: ByteArray, fake: ByteArray, mask: ByteArray,
        w: Int, h: Int, faceH: Int,
        colorAbAlpha: Float, interiorLf: Float, ringLf: Float,
        textureGain: Float, grainFactor: Float, unsharpAmount: Float,
    ): Boolean
}
