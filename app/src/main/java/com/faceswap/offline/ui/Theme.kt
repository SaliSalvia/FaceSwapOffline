package com.faceswap.offline.ui

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

@Composable
fun FaceSwapTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    val scheme = if (dark) {
        darkColorScheme(
            primary = Color(0xFF7CF3C0),
            secondary = Color(0xFF5B9DFF),
            surface = Color(0xFF10141C),
            background = Color(0xFF0A0D12),
        )
    } else {
        lightColorScheme(
            primary = Color(0xFF007953),
            secondary = Color(0xFF2B62C4),
        )
    }
    MaterialTheme(colorScheme = scheme, content = content)
}
