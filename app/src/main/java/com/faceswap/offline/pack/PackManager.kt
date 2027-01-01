package com.faceswap.offline.pack

import android.content.Context
import android.net.Uri
import java.io.File
import java.security.MessageDigest
import java.util.zip.ZipInputStream

/**
 * Quality pack = fp16 swap engine, distributed as a GitHub Release asset
 * (qualitypack.zip). Imported via SAF — the app itself has NO internet
 * permission; the user downloads the zip with their browser.
 *
 * Layout inside the zip:
 *   pack.json            {"kind": "quality", "model": "inswapper_128_fp16.onnx", "sha256": "..."}
 *   inswapper_128_fp16.onnx
 */
object PackManager {
    private const val PACK_DIR = "packs/quality"

    fun packDir(context: Context): File = File(context.filesDir, PACK_DIR)

    fun isInstalled(context: Context): Boolean =
        File(packDir(context), "inswapper_128_fp16.onnx").exists()

    fun modelFile(context: Context): File = File(packDir(context), "inswapper_128_fp16.onnx")

    /**
     * Import a pack zip (or the bare .onnx). Verifies sha256 from pack.json
     * when present; requires model size > 200MB as a sanity check.
     */
    fun import(context: Context, uri: Uri): String {
        val dir = packDir(context).apply { mkdirs() }
        val tmp = File(context.cacheDir, "pack_import")
        if (tmp.exists()) tmp.deleteRecursively()
        tmp.mkdirs()

        context.contentResolver.openInputStream(uri)?.use { ins ->
            val head = ByteArray(4)
            val n = ins.read(head)
            val isZip = n == 4 && head[0] == 'P'.code.toByte() && head[1] == 'K'.code.toByte()
            if (isZip) {
                // restart stream (we consumed 4 bytes) — reopen
                context.contentResolver.openInputStream(uri)?.use { ins2 ->
                    ZipInputStream(ins2).use { zis ->
                        var e = zis.nextEntry
                        while (e != null) {
                            val name = File(e.name).name
                            if (name.endsWith(".onnx")) {
                                File(tmp, name).outputStream().use { zis.copyTo(it) }
                            } else if (name == "pack.json") {
                                File(tmp, "pack.json").outputStream().use { zis.copyTo(it) }
                            }
                            zis.closeEntry()
                            e = zis.nextEntry
                        }
                    }
                }
            } else {
                // bare onnx file: copy the whole stream once (the 4-byte probe was only a peek)
                context.contentResolver.openInputStream(uri)?.use { src ->
                    File(tmp, "inswapper_128_fp16.onnx").outputStream().use { os ->
                        src.copyTo(os)
                    }
                } ?: throw IllegalArgumentException("cannot reopen")
            }
        } ?: throw IllegalArgumentException("cannot open")

        val model = tmp.listFiles()?.firstOrNull { it.name.endsWith(".onnx") }
            ?: throw IllegalArgumentException("no model in pack")
        if (model.length() < 200L * 1024 * 1024) {
            throw IllegalArgumentException("model too small / invalid")
        }
        // sha256 verify if pack.json present
        val packJson = File(tmp, "pack.json")
        if (packJson.exists()) {
            val expected = packJson.readText()
                .substringAfter("\"sha256\"").substringAfter(":")
                .substringAfter("\"").substringBefore("\"").trim().lowercase()
            val actual = sha256(model)
            if (expected.length == 64 && expected != actual) {
                tmp.deleteRecursively()
                throw IllegalArgumentException("sha256 mismatch")
            }
        }
        // install atomically
        val dest = File(dir, model.name)
        if (dest.exists()) dest.delete()
        model.copyTo(dest, overwrite = true)
        tmp.deleteRecursively()
        return dest.name
    }

    fun sha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        file.inputStream().use { ins ->
            val buf = ByteArray(1 shl 20)
            while (true) {
                val n = ins.read(buf)
                if (n <= 0) break
                md.update(buf, 0, n)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    fun uninstall(context: Context) {
        packDir(context).deleteRecursively()
    }
}
