/*
 * Copyright (C) 2025 AKS-Labs (original author)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package com.akslabs.circletosearch.lift

import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** A plain ARGB_8888 image: row-major, one Int per pixel (same layout as Bitmap.getPixels). */
class ArgbImage(val width: Int, val height: Int, val pixels: IntArray) {
    init {
        require(width > 0 && height > 0) { "empty image" }
        require(pixels.size == width * height) { "pixel count ${pixels.size} != $width x $height" }
    }

    operator fun get(x: Int, y: Int): Int = pixels[y * width + x]

    /** Bilinear resize. Used for the encoder input in tests; the app uses Bitmap scaling. */
    fun resized(newWidth: Int, newHeight: Int): ArgbImage {
        if (newWidth == width && newHeight == height) return this
        val out = IntArray(newWidth * newHeight)
        val sx = width.toFloat() / newWidth
        val sy = height.toFloat() / newHeight
        for (y in 0 until newHeight) {
            val fy = ((y + 0.5f) * sy - 0.5f).coerceIn(0f, (height - 1).toFloat())
            val y0 = floor(fy).toInt()
            val y1 = min(y0 + 1, height - 1)
            val wy = fy - y0
            for (x in 0 until newWidth) {
                val fx = ((x + 0.5f) * sx - 0.5f).coerceIn(0f, (width - 1).toFloat())
                val x0 = floor(fx).toInt()
                val x1 = min(x0 + 1, width - 1)
                val wx = fx - x0
                out[y * newWidth + x] = lerpArgb(
                    lerpArgb(this[x0, y0], this[x1, y0], wx),
                    lerpArgb(this[x0, y1], this[x1, y1], wx),
                    wy,
                )
            }
        }
        return ArgbImage(newWidth, newHeight, out)
    }

    /** Composites this image over an opaque [background] colour (for engines that need JPEG). */
    fun flattenedOnto(background: Int): ArgbImage {
        val br = (background shr 16) and 0xFF
        val bg = (background shr 8) and 0xFF
        val bb = background and 0xFF
        val out = IntArray(pixels.size) { i ->
            val p = pixels[i]
            val a = (p ushr 24) and 0xFF
            val r = (((p shr 16) and 0xFF) * a + br * (255 - a)) / 255
            val g = (((p shr 8) and 0xFF) * a + bg * (255 - a)) / 255
            val b = ((p and 0xFF) * a + bb * (255 - a)) / 255
            (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        return ArgbImage(width, height, out)
    }

    companion object {
        /** Size that fits the image's longest side to [target] (SAM's 1024 input). */
        fun fitLongestSide(width: Int, height: Int, target: Int): Pair<Int, Int> {
            val scale = target.toFloat() / max(width, height)
            return max(1, (width * scale).roundToInt()) to max(1, (height * scale).roundToInt())
        }

        private fun lerpArgb(a: Int, b: Int, t: Float): Int {
            fun ch(shift: Int): Int {
                val ca = (a ushr shift) and 0xFF
                val cb = (b ushr shift) and 0xFF
                return (ca + (cb - ca) * t).roundToInt().coerceIn(0, 255)
            }
            return (ch(24) shl 24) or (ch(16) shl 16) or (ch(8) shl 8) or ch(0)
        }
    }
}
