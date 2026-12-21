/*
 * Copyright (C) 2025 AKS-Labs (original author)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package com.akslabs.circletosearch.lift

import android.graphics.Bitmap
import android.graphics.Rect
import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Close
import androidx.compose.material.icons.filled.ContentCopy
import androidx.compose.material.icons.filled.Download
import androidx.compose.material.icons.filled.Search
import androidx.compose.material.icons.filled.Share
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.AssistChip
import androidx.compose.material3.AssistChipDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import com.akslabs.circletosearch.R
import com.akslabs.circletosearch.utils.ImageActions
import com.akslabs.circletosearch.utils.ImageUtils
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlin.math.min
import kotlin.math.roundToInt

private enum class LiftPhase { AskDownload, Downloading, Preparing, Ready, Failed }

/**
 * Lift mode: tap an object on the capture to cut it out on-device (MobileSAM), then
 * copy, share, save or search the cutout. Double-tap copies straight away.
 *
 * The capture is drawn underneath by the screen (ContentScale.Fit, full size); this
 * overlay uses the same fit mapping to turn taps into capture pixels.
 */
@Composable
fun LiftOverlay(
    capture: Bitmap,
    onClose: () -> Unit,
    onSearch: (Bitmap, Rect) -> Unit,
) {
    val context = LocalContext.current
    val haptic = LocalHapticFeedback.current
    val scope = rememberCoroutineScope()
    val currentOnClose by rememberUpdatedState(onClose)

    var phase by remember { mutableStateOf(if (LiftEngine.isModelReady(context)) LiftPhase.Preparing else LiftPhase.AskDownload) }
    var downloaded by remember { mutableStateOf(0L) }
    var errorText by remember { mutableStateOf<String?>(null) }
    var lifted by remember { mutableStateOf<LiftResult?>(null) }
    var busy by remember { mutableStateOf(false) }
    var viewSize by remember { mutableStateOf(IntSize.Zero) }
    var liftJob by remember { mutableStateOf<Job?>(null) }

    BackHandler { currentOnClose() }

    LaunchedEffect(phase, capture) {
        when (phase) {
            LiftPhase.Downloading -> try {
                LiftEngine.downloadModels(context) { done, _ -> downloaded = done }
                phase = LiftPhase.Preparing
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                errorText = context.getString(R.string.lift_download_failed)
                phase = LiftPhase.Failed
            }
            LiftPhase.Preparing -> try {
                LiftEngine.prepare(context, capture)
                phase = LiftPhase.Ready
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                android.util.Log.e("LiftOverlay", "prepare failed", e)
                errorText = context.getString(R.string.lift_prepare_failed)
                phase = LiftPhase.Failed
            }
            else -> Unit
        }
    }

    fun toCapture(p: Offset): Offset? {
        if (viewSize.width == 0 || viewSize.height == 0) return null
        val scale = min(viewSize.width / capture.width.toFloat(), viewSize.height / capture.height.toFloat())
        val ox = (viewSize.width - capture.width * scale) / 2f
        val oy = (viewSize.height - capture.height * scale) / 2f
        val x = (p.x - ox) / scale
        val y = (p.y - oy) / scale
        return if (x in 0f..capture.width.toFloat() && y in 0f..capture.height.toFloat()) Offset(x, y) else null
    }

    fun liftAt(p: Offset, copyAfter: Boolean = false) {
        if (phase != LiftPhase.Ready) return
        val point = toCapture(p) ?: return
        liftJob?.cancel()
        liftJob = scope.launch {
            busy = true
            try {
                val result = LiftEngine.lift(capture, point.x, point.y)
                if (result == null) {
                    Toast.makeText(context, context.getString(R.string.lift_nothing_here), Toast.LENGTH_SHORT).show()
                } else {
                    lifted = result
                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    if (copyAfter) ImageActions.copyToClipboard(context, result.bitmap)
                }
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                android.util.Log.e("LiftOverlay", "lift failed", e)
                Toast.makeText(context, context.getString(R.string.lift_prepare_failed), Toast.LENGTH_SHORT).show()
            } finally {
                busy = false
            }
        }
    }

    Box(modifier = Modifier.fillMaxSize().onSizeChanged { viewSize = it }) {
    // Tap layer: a sibling below the controls, so taps on chips never reach it.
    Box(
        modifier = Modifier
            .fillMaxSize()
            .pointerInput(phase) {
                detectTapGestures(
                    onTap = { liftAt(it) },
                    onDoubleTap = { pos ->
                        val current = lifted
                        val point = toCapture(pos)
                        if (current != null && point != null && current.bounds.contains(point.x.toInt(), point.y.toInt())) {
                            ImageActions.copyToClipboard(context, current.bitmap)
                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                        } else {
                            liftAt(pos, copyAfter = true)
                        }
                    },
                )
            },
    ) {
        // Dim the capture; the lifted object is drawn on top at full brightness.
        val shown = lifted
        val image = remember(shown) { shown?.bitmap?.asImageBitmap() }
        Canvas(modifier = Modifier.fillMaxSize()) {
            drawRect(Color.Black.copy(alpha = if (shown != null) 0.55f else 0.2f))
            if (shown != null && image != null) {
                val scale = min(size.width / capture.width, size.height / capture.height)
                val ox = (size.width - capture.width * scale) / 2f
                val oy = (size.height - capture.height * scale) / 2f
                drawImage(
                    image = image,
                    dstOffset = IntOffset(
                        (ox + shown.bounds.left * scale).roundToInt(),
                        (oy + shown.bounds.top * scale).roundToInt(),
                    ),
                    dstSize = IntSize(
                        (shown.bounds.width() * scale).roundToInt().coerceAtLeast(1),
                        (shown.bounds.height() * scale).roundToInt().coerceAtLeast(1),
                    ),
                )
            }
        }
    }

        Column(
            modifier = Modifier
                .fillMaxWidth()
                .statusBarsPadding()
                .padding(horizontal = 12.dp, vertical = 8.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
        ) {
            Surface(
                shape = CircleShape,
                color = MaterialTheme.colorScheme.surfaceContainerHigh,
                tonalElevation = 4.dp,
                shadowElevation = 6.dp,
            ) {
                Row(
                    modifier = Modifier.padding(start = 16.dp, end = 4.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    if (busy || phase == LiftPhase.Preparing) {
                        CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
                        Spacer(Modifier.width(10.dp))
                    }
                    Text(
                        text = when {
                            phase == LiftPhase.Preparing -> stringResource(R.string.lift_hint_preparing)
                            phase == LiftPhase.Failed -> errorText ?: stringResource(R.string.lift_prepare_failed)
                            phase == LiftPhase.Downloading -> stringResource(R.string.lift_downloading)
                            phase == LiftPhase.AskDownload -> stringResource(R.string.label_lift)
                            lifted != null -> stringResource(R.string.lift_hint_lifted)
                            else -> stringResource(R.string.lift_hint_tap)
                        },
                        style = MaterialTheme.typography.labelLarge,
                    )
                    IconButton(onClick = { currentOnClose() }) {
                        Icon(Icons.Default.Close, contentDescription = stringResource(R.string.lift_close))
                    }
                }
            }

            val result = lifted
            if (result != null && phase == LiftPhase.Ready) {
                Spacer(Modifier.height(10.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    LiftChip(stringResource(R.string.copy), { Icon(Icons.Default.ContentCopy, null, Modifier.size(18.dp)) }) {
                        if (ImageActions.copyToClipboard(context, result.bitmap)) {
                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                        }
                    }
                    LiftChip(stringResource(R.string.label_share), { Icon(Icons.Default.Share, null, Modifier.size(18.dp)) }) {
                        ImageActions.share(context, result.bitmap, context.getString(R.string.share_chooser_title))
                    }
                    LiftChip(stringResource(R.string.save), { Icon(Icons.Default.Download, null, Modifier.size(18.dp)) }) {
                        val ok = ImageUtils.saveToGallery(context, result.bitmap)
                        Toast.makeText(
                            context,
                            context.getString(if (ok) R.string.toast_saved_to_gallery else R.string.toast_failed_to_save),
                            Toast.LENGTH_SHORT,
                        ).show()
                    }
                    LiftChip(stringResource(R.string.lift_search), { Icon(Icons.Default.Search, null, Modifier.size(18.dp)) }) {
                        // Search engines get a JPEG, so put the cutout on white first.
                        val flat = Bitmap.createBitmap(result.bitmap.width, result.bitmap.height, Bitmap.Config.ARGB_8888)
                        android.graphics.Canvas(flat).apply {
                            drawColor(android.graphics.Color.WHITE)
                            drawBitmap(result.bitmap, 0f, 0f, null)
                        }
                        onSearch(flat, result.bounds)
                    }
                }
            }
        }

        if (phase == LiftPhase.Downloading) {
            Surface(
                modifier = Modifier.align(Alignment.Center).padding(32.dp),
                shape = RoundedCornerShape(24.dp),
                color = MaterialTheme.colorScheme.surfaceContainerHigh,
                tonalElevation = 6.dp,
            ) {
                Column(modifier = Modifier.padding(24.dp)) {
                    Text(
                        stringResource(
                            R.string.lift_download_progress,
                            downloaded / 1_000_000,
                            LiftModels.TOTAL_BYTES / 1_000_000,
                        ),
                        style = MaterialTheme.typography.bodyLarge,
                    )
                    Spacer(Modifier.height(12.dp))
                    LinearProgressIndicator(
                        progress = { (downloaded.toFloat() / LiftModels.TOTAL_BYTES).coerceIn(0f, 1f) },
                        modifier = Modifier.width(240.dp),
                    )
                    Spacer(Modifier.height(8.dp))
                    TextButton(onClick = { currentOnClose() }, modifier = Modifier.align(Alignment.End)) {
                        Text(stringResource(R.string.cancel))
                    }
                }
            }
        }
    }

    if (phase == LiftPhase.AskDownload) {
        AlertDialog(
            onDismissRequest = { currentOnClose() },
            title = { Text(stringResource(R.string.lift_download_title)) },
            text = { Text(stringResource(R.string.lift_download_body, LiftModels.TOTAL_BYTES / 1_000_000)) },
            confirmButton = {
                TextButton(onClick = {
                    downloaded = 0L
                    phase = LiftPhase.Downloading
                }) { Text(stringResource(R.string.lift_download_confirm)) }
            },
            dismissButton = {
                TextButton(onClick = { currentOnClose() }) { Text(stringResource(R.string.cancel)) }
            },
        )
    }
}

@Composable
private fun LiftChip(label: String, icon: @Composable () -> Unit, onClick: () -> Unit) {
    AssistChip(
        onClick = onClick,
        label = { Text(label) },
        leadingIcon = icon,
        colors = AssistChipDefaults.assistChipColors(
            containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
        ),
        border = null,
    )
}
