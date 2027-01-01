package com.faceswap.offline

import android.Manifest
import android.os.Build
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.runtime.LaunchedEffect
import com.faceswap.offline.ui.FaceSwapTheme
import com.faceswap.offline.ui.MainScreen
import com.faceswap.offline.vm.SwapViewModel

class MainActivity : ComponentActivity() {
    private val notifPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) {}

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        if (Build.VERSION.SDK_INT >= 33 &&
            checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS)
            != android.content.pm.PackageManager.PERMISSION_GRANTED) {
            notifPermission.launch(Manifest.permission.POST_NOTIFICATIONS)
        }
        setContent {
            FaceSwapTheme {
                val vm = androidx.lifecycle.viewmodel.compose.viewModel<SwapViewModel>()
                LaunchedEffect(Unit) { vm.observe() }
                MainScreen(vm = vm, onSettings = { })
            }
        }
    }
}
