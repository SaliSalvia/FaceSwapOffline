package com.faceswap.offline.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Face
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.core.content.FileProvider
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import coil.compose.rememberAsyncImagePainter
import com.faceswap.offline.R
import com.faceswap.offline.work.SwapWorker

/**
 * Note: images are loaded with a tiny in-memory cache through the pipeline's
 * saved MediaStore uri; the previews below simply use the picked uris.
 */
@Composable
fun MainScreen(
    vm: com.faceswap.offline.vm.SwapViewModel,
    onSettings: () -> Unit,
) {
    val settings = vm.settings.collectAsStateWithLifecycle().value
    val target = vm.targetUri.collectAsStateWithLifecycle().value
    val source = vm.sourceUri.collectAsStateWithLifecycle().value
    val work = vm.progress.collectAsStateWithLifecycle().value

    val pickTarget = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()) { uri -> uri?.let(vm::setTarget) }
    val pickSource = rememberLauncherForActivityResult(
        ActivityResultContracts.PickVisualMedia()) { uri -> uri?.let(vm::setSource) }
    val pickPack = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument()) { uri -> uri?.let { vm.importPack(it) } }

    var settingsOpen by remember { mutableStateOf(false) }
    val context = LocalContext.current

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(MaterialTheme.colorScheme.background)
            .padding(16.dp)
            .verticalScroll(rememberScrollState()),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(
                stringResource(R.string.app_name),
                style = MaterialTheme.typography.headlineSmall,
                modifier = Modifier.weight(1f),
                color = MaterialTheme.colorScheme.primary,
            )
            IconButton(onClick = { settingsOpen = true }) {
                Icon(Icons.Default.Settings, contentDescription = stringResource(R.string.settings))
            }
        }

        Card(
            colors = CardDefaults.cardColors(
                containerColor = MaterialTheme.colorScheme.surface),
            shape = RoundedCornerShape(14.dp),
        ) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                PhotoSlot(
                    label = stringResource(R.string.pick_target),
                    uri = target,
                    onClick = {
                        pickTarget.launch(PickVisualMediaRequest(
                            ActivityResultContracts.PickVisualMedia.ImageOnly))
                    },
                )
                PhotoSlot(
                    label = stringResource(R.string.pick_source),
                    uri = source,
                    onClick = {
                        pickSource.launch(PickVisualMediaRequest(
                            ActivityResultContracts.PickVisualMedia.ImageOnly))
                    },
                )
            }
        }

        val running = work?.state == androidx.work.WorkInfo.State.RUNNING
        Button(
            onClick = { vm.start(settings?.engine ?: "fast") },
            enabled = target != null && source != null && !running,
            modifier = Modifier.fillMaxWidth(),
        ) {
            if (running) {
                CircularProgressIndicator(
                    modifier = Modifier.size(18.dp), strokeWidth = 2.dp)
                Spacer(Modifier.width(8.dp))
            }
            Text(stringResource(R.string.swap))
        }

        work?.let { w ->
            when (w.state) {
                androidx.work.WorkInfo.State.RUNNING -> {
                    val stage = w.progress.getString(SwapWorker.KEY_PROGRESS_STAGE)
                        ?: stringResource(R.string.processing)
                    LinearProgressIndicator(
                        progress = {
                            (w.progress.getInt(SwapWorker.KEY_PROGRESS_PCT, 10)) / 100f
                        },
                        modifier = Modifier.fillMaxWidth())
                    Text(stage, style = MaterialTheme.typography.bodySmall)
                }
                androidx.work.WorkInfo.State.SUCCEEDED -> {
                    val out = w.outputData.getString(SwapWorker.KEY_OUTPUT)
                    val idcos = w.outputData.getFloat(SwapWorker.KEY_IDCOS, -1f)
                    val elapsed = w.outputData.getLong(SwapWorker.KEY_ELAPSED, -1L).toFloat() / 1000f
                    val lowId = w.outputData.getBoolean(SwapWorker.KEY_LOW_ID, false)
                    if (out != null) {
                        ResultCard(uri = out, idcos = idcos, elapsed = elapsed)
                    }
                    if (lowId) {
                        Text(stringResource(R.string.low_identity),
                            color = MaterialTheme.colorScheme.error,
                            style = MaterialTheme.typography.bodySmall)
                    }
                }
                androidx.work.WorkInfo.State.FAILED -> {
                    val err = w.outputData.getString(SwapWorker.KEY_ERROR)
                        ?: stringResource(R.string.processing)
                    Text(err, color = MaterialTheme.colorScheme.error)
                }
                else -> Unit
            }
        }

        if (settings != null && settings.packInstalled.not()) {
            Text(stringResource(R.string.quality_note),
                style = MaterialTheme.typography.bodySmall,
                color = MaterialTheme.colorScheme.secondary)
        }
    }

    if (settingsOpen && settings != null) {
        SettingsSheet(
            settings = settings,
            onEngine = { vm.setEngine(it) },
            onThreads = { vm.setThreads(it) },
            onInstallPack = {
                pickPack.launch(arrayOf("application/zip", "application/octet-stream"))
            },
            onDismiss = { settingsOpen = false },
            packState = vm.packImportState.collectAsStateWithLifecycle().value,
        )
    }
}

@Composable
private fun PhotoSlot(label: String, uri: android.net.Uri?, onClick: () -> Unit) {
    OutlinedButton(onClick = onClick, modifier = Modifier.fillMaxWidth().height(120.dp)) {
        if (uri != null) {
            val painter = rememberAsyncImagePainter(uri)
            Image(
                painter = painter,
                contentDescription = label,
                modifier = Modifier
                    .height(96.dp)
                    .clip(RoundedCornerShape(10.dp)),
                contentScale = ContentScale.Fit,
            )
            Spacer(Modifier.width(8.dp))
            Text(label)
        } else {
            Icon(Icons.Default.PhotoLibrary, contentDescription = null)
            Spacer(Modifier.width(8.dp))
            Text(label)
        }
    }
}

@Composable
private fun ResultCard(uri: String, idcos: Float, elapsed: Float) {
    Card(
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = RoundedCornerShape(14.dp),
    ) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            val painter = rememberAsyncImagePainter(android.net.Uri.parse(uri))
            Image(
                painter = painter,
                contentDescription = "result",
                modifier = Modifier.fillMaxWidth().clip(RoundedCornerShape(10.dp)),
                contentScale = ContentScale.FillWidth,
            )
            Text(stringResource(R.string.result_metrics, idcos, elapsed),
                style = MaterialTheme.typography.bodySmall)
        }
    }
}

@Composable
private fun SettingsSheet(
    settings: com.faceswap.offline.data.AppSettings,
    onEngine: (String) -> Unit,
    onThreads: (Int) -> Unit,
    onInstallPack: () -> Unit,
    onDismiss: () -> Unit,
    packState: String?,
) {
    val context = LocalContext.current
    AlertDialog(
        onDismissRequest = onDismiss,
        confirmButton = {
            TextButton(onClick = onDismiss) { Text(stringResource(R.string.done)) }
        },
        title = { Text(stringResource(R.string.settings)) },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    RadioButton(
                        selected = settings.engine == "fast",
                        onClick = { onEngine("fast") },
                    )
                    Text(stringResource(R.string.engine_fast))
                }
                Row(verticalAlignment = Alignment.CenterVertically) {
                    RadioButton(
                        selected = settings.engine == "quality",
                        onClick = {
                            if (settings.packInstalled) onEngine("quality")
                        },
                    )
                    Text(
                        stringResource(
                            if (settings.packInstalled) R.string.engine_quality
                            else R.string.pack_missing),
                        color = if (settings.packInstalled) Color.Unspecified
                        else MaterialTheme.colorScheme.secondary,
                    )
                }
                if (!settings.packInstalled) {
                    OutlinedButton(onClick = onInstallPack) {
                        Icon(Icons.Default.Face, contentDescription = null)
                        Spacer(Modifier.width(6.dp))
                        Text(stringResource(R.string.install_pack))
                    }
                    Text(stringResource(R.string.pack_import_hint),
                        style = MaterialTheme.typography.bodySmall)
                    when (packState) {
                        "ok" -> Text(stringResource(R.string.pack_imported_ok),
                            color = MaterialTheme.colorScheme.primary)
                        "bad" -> Text(stringResource(R.string.pack_bad_file),
                            color = MaterialTheme.colorScheme.error)
                    }
                }
                HorizontalDivider()
                Text(stringResource(R.string.threads) + ": " + settings.threads,
                    style = MaterialTheme.typography.bodyMedium)
                Slider(
                    value = settings.threads.toFloat(),
                    onValueChange = { onThreads(it.toInt()) },
                    valueRange = 2f..8f,
                    steps = 5,
                )
            }
        },
    )
}
