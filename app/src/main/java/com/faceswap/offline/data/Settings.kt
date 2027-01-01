package com.faceswap.offline.data

import android.content.Context
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.intPreferencesKey
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

private val Context.dataStore by preferencesDataStore(name = "settings")

data class AppSettings(
    val engine: String,      // "fast" | "quality"
    val threads: Int,
    val packInstalled: Boolean,
)

class SettingsRepository(private val context: Context) {
    private val KEY_ENGINE = stringPreferencesKey("engine")
    private val KEY_THREADS = intPreferencesKey("threads")

    val settings: Flow<AppSettings> = context.dataStore.data.map { p ->
        AppSettings(
            engine = p[KEY_ENGINE] ?: "fast",
            threads = (p[KEY_THREADS] ?: 6).coerceIn(2, 8),
            packInstalled = com.faceswap.offline.pack.PackManager.isInstalled(context),
        )
    }

    suspend fun setEngine(engine: String) {
        context.dataStore.edit { it[KEY_ENGINE] = engine }
    }

    suspend fun setThreads(n: Int) {
        context.dataStore.edit { it[KEY_THREADS] = n.coerceIn(2, 8) }
    }
}
