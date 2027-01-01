package com.faceswap.offline.work

import android.app.NotificationChannel
import android.app.NotificationManager
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import androidx.core.app.NotificationCompat
import androidx.work.CoroutineWorker
import androidx.work.ForegroundInfo
import androidx.work.WorkerParameters
import com.faceswap.offline.R
import com.faceswap.offline.core.ImageOps
import com.faceswap.offline.pipeline.SwapPipeline

/**
 * Foreground worker: swap runs off the UI thread with a progress notification
 * (dataSync type, Android 14 compliant). Result goes to MediaStore; the UI
 * reads the output uri + metrics from the worker result.
 */
class SwapWorker(
    context: Context,
    params: WorkerParameters,
) : CoroutineWorker(context, params) {

    override suspend fun doWork(): Result {
        val appContext = applicationContext
        val targetUri = inputData.getString(KEY_TARGET) ?: return Result.failure()
        val sourceUri = inputData.getString(KEY_SOURCE) ?: return Result.failure()
        val engine = inputData.getString(KEY_ENGINE) ?: "fast"

        setForeground(createForegroundInfo(appContext))

        return try {
            val stageMessages = mapOf(
                SwapPipeline.STAGE_DETECT to appContext.getString(R.string.stage_detect),
                SwapPipeline.STAGE_EMBED to appContext.getString(R.string.stage_embed),
                SwapPipeline.STAGE_SWAP to appContext.getString(R.string.stage_swap),
                SwapPipeline.STAGE_MASK to appContext.getString(R.string.stage_mask),
                SwapPipeline.STAGE_COMPOSITE to appContext.getString(R.string.stage_composite),
                SwapPipeline.STAGE_GATE to appContext.getString(R.string.stage_gate),
            )
            var lastStage = ""
            val pipeline = SwapPipeline(appContext, engine) { stage ->
                if (stage != lastStage) {
                    lastStage = stage
                    // Non-suspend on purpose: the pipeline callback is not a coroutine.
                    setProgressAsync(workDataOf(
                        KEY_PROGRESS_STAGE to (stageMessages[stage] ?: stage),
                        KEY_PROGRESS_PCT to stageIndex(stage),
                    ))
                }
            }
            val target = ImageOps.decode(appContext, Uri.parse(targetUri))
            val source = ImageOps.decode(appContext, Uri.parse(sourceUri))
            val res = pipeline.run(target, source)
            val outUri: Uri = ImageOps.saveJpeg(appContext, res.bitmap)

            Result.success(workDataOf(
                KEY_OUTPUT to outUri.toString(),
                KEY_IDCOS to res.idCos,
                KEY_NOOPT to res.noopT,
                KEY_ELAPSED to res.elapsedMs,
                KEY_ENGINE_USED to res.engine,
                KEY_LOW_ID to res.lowIdentity,
            ))
        } catch (e: SwapPipeline.SwapError) {
            Result.failure(workDataOf(KEY_ERROR to errorText(appContext, e)))
        } catch (e: Exception) {
            Result.failure(workDataOf(KEY_ERROR to (e.message ?: "error")))
        }
    }

    private fun stageIndex(stage: String): Int = when (stage) {
        SwapPipeline.STAGE_DETECT -> 15
        SwapPipeline.STAGE_EMBED -> 25
        SwapPipeline.STAGE_SWAP -> 45
        SwapPipeline.STAGE_MASK -> 65
        SwapPipeline.STAGE_COMPOSITE -> 80
        else -> 95
    }

    private fun errorText(ctx: Context, e: SwapPipeline.SwapError): String = when (e) {
        is SwapPipeline.SwapError.NoFaceTarget -> ctx.getString(R.string.no_face_target)
        is SwapPipeline.SwapError.NoFaceSource -> ctx.getString(R.string.no_face_source)
        is SwapPipeline.SwapError.EngineNoop -> ctx.getString(R.string.engine_noop)
        is SwapPipeline.SwapError.ModelsMissing -> ctx.getString(R.string.models_missing)
    }

    private fun createForegroundInfo(context: Context): ForegroundInfo {
        val channelId = "swap_channel"
        val nm = context.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.createNotificationChannel(
            NotificationChannel(channelId, context.getString(R.string.notif_channel),
                NotificationManager.IMPORTANCE_LOW))
        val notification = NotificationCompat.Builder(context, channelId)
            .setContentTitle(context.getString(R.string.app_name))
            .setContentText(context.getString(R.string.notif_running))
            .setSmallIcon(android.R.drawable.ic_menu_crop)
            .setOngoing(true)
            .build()
        return ForegroundInfo(NOTIF_ID, notification)
    }

    companion object {
        const val KEY_TARGET = "target"
        const val KEY_SOURCE = "source"
        const val KEY_ENGINE = "engine"
        const val KEY_OUTPUT = "output"
        const val KEY_IDCOS = "idcos"
        const val KEY_NOOPT = "noopt"
        const val KEY_ELAPSED = "elapsed"
        const val KEY_ENGINE_USED = "engine_used"
        const val KEY_LOW_ID = "low_identity"
        const val KEY_ERROR = "error"
        const val KEY_PROGRESS_STAGE = "progress_stage"
        const val KEY_PROGRESS_PCT = "progress_pct"
        const val NOTIF_ID = 1001
    }
}

private fun workDataOf(vararg pairs: Pair<String, Any?>): androidx.work.Data =
    androidx.work.Data.Builder().apply {
        for ((k, v) in pairs) {
            when (v) {
                null -> Unit
                is String -> putString(k, v)
                is Float -> putFloat(k, v)
                is Long -> putLong(k, v)
                is Boolean -> putBoolean(k, v)
                is Int -> putInt(k, v)
            }
        }
    }.build()
