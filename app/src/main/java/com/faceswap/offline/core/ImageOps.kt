package com.faceswap.offline.core

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import android.provider.MediaStore
import androidx.exifinterface.media.ExifInterface
import java.io.File
import kotlin.math.max
import kotlin.math.min

object ImageOps {
    const val MAX_SIDE = 2560

    /** Decode with EXIF rotation applied, downscaled to [MAX_SIDE]. Returns ARGB pixels. */
    fun decode(context: Context, uri: Uri): Bitmap {
        val resolver = context.contentResolver
        var b = context.contentResolver.openInputStream(uri)?.let { BitmapFactory.decodeStream(it) }
            ?: throw IllegalArgumentException("cannot decode")
        val rotation = resolver.openInputStream(uri)?.use { ins ->
            when (ExifInterface(ins).getAttributeInt(
                ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
                ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                else -> 0f
            }
        } ?: 0f
        if (rotation != 0f) {
            val m = Matrix().apply { postRotate(rotation) }
            val r = Bitmap.createBitmap(b, 0, 0, b.width, b.height, m, true)
            if (r != b) b.recycle()
            b = r
        }
        val side = max(b.width, b.height)
        if (side > MAX_SIDE) {
            val s = MAX_SIDE.toFloat() / side
            val r = Bitmap.createScaledBitmap(
                b, (b.width * s).toInt().coerceAtLeast(1), (b.height * s).toInt().coerceAtLeast(1), true)
            if (r != b) b.recycle()
            b = r
        }
        return b
    }

    fun pixels(bmp: Bitmap): IntArray {
        val px = IntArray(bmp.width * bmp.height)
        bmp.getPixels(px, 0, bmp.width, 0, 0, bmp.width, bmp.height)
        return px
    }

    /** ARGB ints -> NCHW float RGB, (x - mean) / std. */
    fun toNchw(px: IntArray, w: Int, h: Int, mean: Float, std: Float): FloatArray {
        val out = FloatArray(3 * w * h)
        val p = w * h
        for (i in 0 until p) {
            val c = px[i]
            out[i] = (((c shr 16) and 0xFF) - mean) / std
            out[p + i] = (((c shr 8) and 0xFF) - mean) / std
            out[2 * p + i] = ((c and 0xFF) - mean) / std
        }
        return out
    }

    /** Scale src (sw x sh) into a region of an out buffer at (0,0), out stride outStride.
     *  out is a 3-plane NCHW buffer whose plane stride = outStride * outStrideH. */
    fun scaledNchw(src: IntArray, sw: Int, sh: Int, ow: Int, oh: Int,
                   mean: Float, std: Float, out: FloatArray, outStride: Int): FloatArray {
        val p = outStride * outStride
        val sx = sw.toFloat() / ow
        val sy = sh.toFloat() / oh
        for (y in 0 until oh) {
            for (x in 0 until ow) {
                val sxF = (x + 0.5f) * sx - 0.5f
                val syF = (y + 0.5f) * sy - 0.5f
                val x0 = min(max(sxF.toInt(), 0), sw - 1)
                val y0 = min(max(syF.toInt(), 0), sh - 1)
                val x1 = min(x0 + 1, sw - 1)
                val y1 = min(y0 + 1, sh - 1)
                val fx = min(max(sxF - x0, 0f), 1f)
                val fy = min(max(syF - y0, 0f), 1f)
                val i = y * outStride + x
                fun ch(shift: Int): Int {
                    val v00 = (src[y0 * sw + x0] shr shift) and 0xFF
                    val v01 = (src[y0 * sw + x1] shr shift) and 0xFF
                    val v10 = (src[y1 * sw + x0] shr shift) and 0xFF
                    val v11 = (src[y1 * sw + x1] shr shift) and 0xFF
                    val a = v00 + (v01 - v00) * fx
                    val b = v10 + (v11 - v10) * fx
                    return min(max((a + (b - a) * fy).toInt(), 0), 255)
                }
                out[i] = (ch(16) - mean) / std
                out[p + i] = (ch(8) - mean) / std
                out[2 * p + i] = (ch(0) - mean) / std
            }
        }
        return out
    }

    /** Save to MediaStore (Pictures/FaceSwapOffline). Returns the saved uri. */
    fun saveJpeg(context: Context, bmp: Bitmap, quality: Int = 96): Uri {
        val name = "faceswap_${System.currentTimeMillis()}.jpg"
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            if (android.os.Build.VERSION.SDK_INT >= 29) {
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/FaceSwapOffline")
            } else {
                val dir = File(android.os.Environment
                    .getExternalStoragePublicDirectory(android.os.Environment.DIRECTORY_PICTURES),
                    "FaceSwapOffline")
                if (!dir.exists()) dir.mkdirs()
                put(MediaStore.Images.Media.DATA, File(dir, name).absolutePath)
            }
        }
        val uri = context.contentResolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: throw IllegalStateException("cannot create media entry")
        context.contentResolver.openOutputStream(uri)?.use { os ->
            bmp.compress(Bitmap.CompressFormat.JPEG, quality, os)
        } ?: throw IllegalStateException("cannot open stream")
        return uri
    }
}
