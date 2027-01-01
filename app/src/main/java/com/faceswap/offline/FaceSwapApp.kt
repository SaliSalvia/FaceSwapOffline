package com.faceswap.offline

import android.app.Application
import com.faceswap.offline.data.SettingsRepository
import com.faceswap.offline.ort.OrtCore
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.launch

class FaceSwapApp : Application() {
    private val appScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)

    override fun onCreate() {
        super.onCreate()
        // read persisted settings once to configure ORT threads
        appScope.launch {
            val repo = SettingsRepository(this@FaceSwapApp)
            repo.settings.collect { s ->
                OrtCore.threads = s.threads
            }
        }
    }
}
