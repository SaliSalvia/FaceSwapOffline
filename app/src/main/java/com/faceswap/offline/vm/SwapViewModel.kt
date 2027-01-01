package com.faceswap.offline.vm

import android.app.Application
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import androidx.work.Data
import androidx.work.ExistingWorkPolicy
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.WorkInfo
import androidx.work.WorkManager
import com.faceswap.offline.data.AppSettings
import com.faceswap.offline.data.SettingsRepository
import com.faceswap.offline.pack.PackManager
import com.faceswap.offline.work.SwapWorker
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch

class SwapViewModel(app: Application) : AndroidViewModel(app) {
    private val repo = SettingsRepository(app)
    private val wm = WorkManager.getInstance(app)

    val settings: StateFlow<AppSettings?> = repo.settings
        .stateIn(viewModelScope, SharingStarted.Eagerly, null)

    val targetUri = MutableStateFlow<Uri?>(null)
    val sourceUri = MutableStateFlow<Uri?>(null)
    val progress = MutableStateFlow<WorkInfo?>(null)
    val packImportState = MutableStateFlow<String?>(null)

    fun setTarget(uri: Uri) { targetUri.value = uri; progress.value = null }
    fun setSource(uri: Uri) { sourceUri.value = uri; progress.value = null }

    fun start(engine: String) {
        val t = targetUri.value ?: return
        val s = sourceUri.value ?: return
        val req = OneTimeWorkRequestBuilder<SwapWorker>()
            .setInputData(
                Data.Builder()
                    .putString(SwapWorker.KEY_TARGET, t.toString())
                    .putString(SwapWorker.KEY_SOURCE, s.toString())
                    .putString(SwapWorker.KEY_ENGINE, engine)
                    .build())
            .build()
        wm.enqueueUniqueWork("swap", ExistingWorkPolicy.REPLACE, req)
        observe()
    }

    fun observe() {
        viewModelScope.launch {
            wm.getWorkInfosForUniqueWorkFlow("swap").collect { infos ->
                progress.value = infos.firstOrNull()
            }
        }
    }

    fun setEngine(engine: String) {
        viewModelScope.launch { repo.setEngine(engine) }
    }

    fun setThreads(n: Int) {
        viewModelScope.launch { repo.setThreads(n) }
    }

    fun importPack(uri: Uri) {
        viewModelScope.launch {
            packImportState.value = null
            try {
                PackManager.import(getApplication(), uri)
                // Write a setting so the settings flow re-emits with packInstalled = true.
                repo.setEngine("quality")
                packImportState.value = "ok"
            } catch (e: Exception) {
                packImportState.value = "bad"
            }
        }
    }
}
