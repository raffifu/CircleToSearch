/*
 * Copyright (C) 2025 AKS-Labs (original author)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package com.akslabs.circletosearch.lift

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/** A lifted object: [image] has transparency outside the object; it sits at ([left], [top]) in the source. */
class Cutout(val image: ArgbImage, val left: Int, val top: Int) {
    val right get() = left + image.width
    val bottom get() = top + image.height
}

object MaskOps {
    /**
     * Cleans a low-res mask: keeps the region under the tap plus any other region at
     * least [minKeepFraction] of its size (objects can be split, like an arm in front
     * of a body), drops small specks, and fills small holes. Returns null if nothing
     * is selected.
     */
    fun clean(
        logits: FloatArray,
        width: Int,
        height: Int,
        tapX: Int,
        tapY: Int,
        minKeepFraction: Float = 0.05f,
        maxHoleFraction: Float = 0.02f,
    ): BooleanArray? {
        val on = BooleanArray(width * height) { logits[it] > 0f }
        val (labels, sizes) = components(on, width, height, target = true)
        if (sizes.isEmpty()) return null
        val tap = tapY.coerceIn(0, height - 1) * width + tapX.coerceIn(0, width - 1)
        val tapComp = labels[tap]
        val ref = if (tapComp >= 0) sizes[tapComp] else sizes.maxOrNull()!!
        val minSize = max(16, (ref * minKeepFraction).roundToInt())
        val keep = BooleanArray(sizes.size) { it == tapComp || sizes[it] >= minSize }
        val kept = BooleanArray(on.size) { labels[it] >= 0 && keep[labels[it]] }

        // Fill holes: background regions that don't touch the border and are small.
        val (bgLabels, bgSizes) = components(kept, width, height, target = false)
        val touchesBorder = BooleanArray(bgSizes.size)
        fun markBorder(i: Int) {
            val l = bgLabels[i]
            if (l >= 0) touchesBorder[l] = true
        }
        for (x in 0 until width) {
            markBorder(x)
            markBorder((height - 1) * width + x)
        }
        for (y in 0 until height) {
            markBorder(y * width)
            markBorder(y * width + width - 1)
        }
        val keptArea = kept.count { it }
        val maxHole = max(4, (keptArea * maxHoleFraction).roundToInt())
        for (i in kept.indices) {
            val l = bgLabels[i]
            if (l >= 0 && !touchesBorder[l] && bgSizes[l] <= maxHole) kept[i] = true
        }
        return if (kept.any { it }) kept else null
    }

    /**
     * Cuts the object out of [source] (full resolution). [mask] is the cleaned low-res
     * mask and [logits] its raw logits, both [maskWidth] x [maskHeight] covering the
     * whole source. Edges are upsampled from the logits and softened by [featherPx].
     */
    fun cutout(
        source: ArgbImage,
        mask: BooleanArray,
        logits: FloatArray,
        maskWidth: Int,
        maskHeight: Int,
        featherPx: Int = defaultFeather(source.width, maskWidth),
        paddingPx: Int = 8,
    ): Cutout? {
        var bx0 = maskWidth; var by0 = maskHeight; var bx1 = -1; var by1 = -1
        for (y in 0 until maskHeight) for (x in 0 until maskWidth) {
            if (mask[y * maskWidth + x]) {
                bx0 = min(bx0, x); bx1 = max(bx1, x)
                by0 = min(by0, y); by1 = max(by1, y)
            }
        }
        if (bx1 < 0) return null
        val sx = source.width.toFloat() / maskWidth
        val sy = source.height.toFloat() / maskHeight
        val pad = paddingPx + featherPx
        val left = (floor(bx0 * sx).toInt() - pad).coerceAtLeast(0)
        val top = (floor(by0 * sy).toInt() - pad).coerceAtLeast(0)
        val right = (ceil((bx1 + 1) * sx).toInt() + pad).coerceAtMost(source.width)
        val bottom = (ceil((by1 + 1) * sy).toInt() + pad).coerceAtMost(source.height)
        val rw = right - left
        val rh = bottom - top
        if (rw <= 0 || rh <= 0) return null

        // Signed field: the mask decides inside/outside, the logits place the edge
        // between low-res pixels so the upsampled outline is smooth, not blocky.
        val field = FloatArray(mask.size) { i ->
            val l = logits[i].coerceIn(-4f, 4f)
            if (mask[i]) max(l, 0.5f) else min(l, -0.5f)
        }
        val alpha = IntArray(rw * rh)
        for (y in 0 until rh) {
            val v = ((top + y + 0.5f) / sy - 0.5f).coerceIn(0f, (maskHeight - 1).toFloat())
            val y0 = floor(v).toInt(); val y1 = min(y0 + 1, maskHeight - 1); val wy = v - y0
            for (x in 0 until rw) {
                val u = ((left + x + 0.5f) / sx - 0.5f).coerceIn(0f, (maskWidth - 1).toFloat())
                val x0 = floor(u).toInt(); val x1 = min(x0 + 1, maskWidth - 1); val wx = u - x0
                val top0 = field[y0 * maskWidth + x0] * (1 - wx) + field[y0 * maskWidth + x1] * wx
                val bot0 = field[y1 * maskWidth + x0] * (1 - wx) + field[y1 * maskWidth + x1] * wx
                alpha[y * rw + x] = if (top0 * (1 - wy) + bot0 * wy > 0f) 255 else 0
            }
        }
        if (featherPx > 0) boxBlur(alpha, rw, rh, featherPx)

        val out = IntArray(rw * rh)
        for (y in 0 until rh) for (x in 0 until rw) {
            val a = alpha[y * rw + x]
            if (a == 0) continue
            val p = source.pixels[(top + y) * source.width + left + x]
            val srcA = (p ushr 24) and 0xFF
            out[y * rw + x] = ((srcA * a / 255) shl 24) or (p and 0x00FFFFFF)
        }
        return Cutout(ArgbImage(rw, rh, out), left, top)
    }

    /**
     * Keeps only mask pixels inside the box (x0, y0, x1, y1, mask frame), so a circle's
     * cutout never reaches outside what was circled.
     */
    fun clipToBox(mask: BooleanArray, width: Int, height: Int, x0: Int, y0: Int, x1: Int, y1: Int): BooleanArray {
        val l = x0.coerceIn(0, width); val r = x1.coerceIn(0, width)
        val t = y0.coerceIn(0, height); val b = y1.coerceIn(0, height)
        return BooleanArray(mask.size) { i ->
            val x = i % width; val y = i / width
            mask[i] && x >= l && x < r && y >= t && y < b
        }
    }

    /** Share of the box (x0, y0, x1, y1, mask frame) that [mask] covers, 0..1. */
    fun coverage(mask: BooleanArray, width: Int, x0: Int, y0: Int, x1: Int, y1: Int): Float {
        val area = (x1 - x0).toLong() * (y1 - y0)
        if (area <= 0) return 0f
        var on = 0L
        for (i in mask.indices) if (mask[i]) {
            val x = i % width; val y = i / width
            if (x in x0 until x1 && y in y0 until y1) on++
        }
        return on.toFloat() / area
    }

    /** About half a low-res pixel of softening at full resolution, at least 1 px. */
    fun defaultFeather(sourceWidth: Int, maskWidth: Int): Int =
        max(1, (sourceWidth.toFloat() / maskWidth * 0.6f).roundToInt())

    private fun components(on: BooleanArray, width: Int, height: Int, target: Boolean): Pair<IntArray, List<Int>> {
        val labels = IntArray(on.size) { -1 }
        val sizes = ArrayList<Int>()
        val queue = IntArray(on.size)
        for (start in on.indices) {
            if (on[start] != target || labels[start] >= 0) continue
            val id = sizes.size
            var head = 0; var tail = 0
            queue[tail++] = start
            labels[start] = id
            while (head < tail) {
                val i = queue[head++]
                val x = i % width; val y = i / width
                if (x > 0) { val j = i - 1; if (on[j] == target && labels[j] < 0) { labels[j] = id; queue[tail++] = j } }
                if (x < width - 1) { val j = i + 1; if (on[j] == target && labels[j] < 0) { labels[j] = id; queue[tail++] = j } }
                if (y > 0) { val j = i - width; if (on[j] == target && labels[j] < 0) { labels[j] = id; queue[tail++] = j } }
                if (y < height - 1) { val j = i + width; if (on[j] == target && labels[j] < 0) { labels[j] = id; queue[tail++] = j } }
            }
            sizes.add(tail)
        }
        return labels to sizes
    }

    /** Separable box blur of 0..255 values in place. */
    private fun boxBlur(a: IntArray, w: Int, h: Int, r: Int) {
        val tmp = IntArray(a.size)
        val d = 2 * r + 1
        for (y in 0 until h) {
            var sum = 0
            for (k in -r..r) sum += a[y * w + k.coerceIn(0, w - 1)]
            for (x in 0 until w) {
                tmp[y * w + x] = sum / d
                sum += a[y * w + (x + r + 1).coerceAtMost(w - 1)] - a[y * w + (x - r).coerceAtLeast(0)]
            }
        }
        for (x in 0 until w) {
            var sum = 0
            for (k in -r..r) sum += tmp[k.coerceIn(0, h - 1) * w + x]
            for (y in 0 until h) {
                a[y * w + x] = sum / d
                sum += tmp[(y + r + 1).coerceAtMost(h - 1) * w + x] - tmp[(y - r).coerceAtLeast(0) * w + x]
            }
        }
    }
}
