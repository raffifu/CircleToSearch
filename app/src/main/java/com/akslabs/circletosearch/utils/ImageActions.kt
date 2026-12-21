/*
 * Copyright (C) 2025 AKS-Labs (original author)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package com.akslabs.circletosearch.utils

import android.content.ClipData
import android.content.ClipDescription
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.os.Build
import android.util.Log
import android.widget.Toast
import androidx.core.content.FileProvider
import com.akslabs.circletosearch.R
import java.io.File
import java.io.FileOutputStream

/**
 * Copy / share helpers for images (full capture, circled crop, Lift cutouts).
 *
 * Clipboard images live in `cache/clipboard/`. That folder is kept out of
 * [StorageUtils.clearAppCache] (which runs when the overlay closes) so the copied
 * image is still there when the user pastes it in another app. Old files are
 * removed when a new image is copied and by [pruneClipboard] on the next launch.
 */
object ImageActions {
    private const val TAG = "ImageActions"
    const val AUTHORITY = "com.akslabs.circletosearch.fileprovider"
    const val CLIPBOARD_DIR = "clipboard"
    private const val MIME_PNG = "image/png"
    private const val MAX_CLIP_AGE_MS = 24L * 60 * 60 * 1000

    private fun clipboardDir(context: Context) = File(context.cacheDir, CLIPBOARD_DIR)

    /**
     * Puts [bitmap] on the clipboard as a PNG (transparency kept). Shows a toast on
     * Android 12 and older; Android 13+ shows its own clipboard preview.
     */
    fun copyToClipboard(context: Context, bitmap: Bitmap, label: String = "Image"): Boolean {
        return try {
            val dir = clipboardDir(context)
            dir.mkdirs()
            // The previous clip from this app is replaced now, so its file can go.
            dir.listFiles()?.forEach { it.delete() }
            val file = File(dir, "clip_${System.currentTimeMillis()}.png")
            FileOutputStream(file).use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
            val uri = FileProvider.getUriForFile(context, AUTHORITY, file)
            val clip = ClipData(ClipDescription(label, arrayOf(MIME_PNG)), ClipData.Item(uri))
            val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            cm.setPrimaryClip(clip)
            if (Build.VERSION.SDK_INT < Build.VERSION_CODES.TIRAMISU) {
                Toast.makeText(context, context.getString(R.string.toast_image_copied), Toast.LENGTH_SHORT).show()
            }
            true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to copy image", e)
            Toast.makeText(context, context.getString(R.string.toast_image_copy_failed), Toast.LENGTH_SHORT).show()
            false
        }
    }

    /** Opens the system share sheet with [bitmap] as a PNG. */
    fun share(context: Context, bitmap: Bitmap, chooserTitle: String): Boolean {
        return try {
            val file = File(context.cacheDir, "selection_${java.util.UUID.randomUUID()}.png")
            FileOutputStream(file).use { bitmap.compress(Bitmap.CompressFormat.PNG, 100, it) }
            val uri = FileProvider.getUriForFile(context, AUTHORITY, file)
            val shareIntent = Intent(Intent.ACTION_SEND).apply {
                type = MIME_PNG
                putExtra(Intent.EXTRA_STREAM, uri)
                clipData = ClipData.newRawUri("Selection", uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            context.startActivity(
                Intent.createChooser(shareIntent, chooserTitle).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            )
            true
        } catch (e: Exception) {
            Log.e(TAG, "Failed to share image", e)
            false
        }
    }

    /**
     * Removes clipboard images older than a day. Called on launch; the newest copy is
     * usually still on the clipboard, so recent files are kept.
     */
    fun pruneClipboard(context: Context) {
        try {
            val cutoff = System.currentTimeMillis() - MAX_CLIP_AGE_MS
            clipboardDir(context).listFiles()?.forEach { if (it.lastModified() < cutoff) it.delete() }
        } catch (e: Exception) {
            Log.e(TAG, "Failed to prune clipboard images", e)
        }
    }
}
