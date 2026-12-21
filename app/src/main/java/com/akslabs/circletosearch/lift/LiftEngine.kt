/*
 * Copyright (C) 2025 AKS-Labs (original author)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package com.akslabs.circletosearch.lift

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Rect
import android.util.Log
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.File
import java.lang.ref.WeakReference

/** A lifted object: [bitmap] is transparent outside the object; [bounds] is where it sits in the capture. */
class LiftResult(val bitmap: Bitmap, val bounds: Rect)

/**
 * App-side Lift: model files, the ONNX sessions and the per-capture embedding.
 *
 * Everything that touches the sessions runs under one lock, so [release] (called when
 * the overlay finishes) never closes a session mid-run.
 */
object LiftEngine {
    private const val TAG = "LiftEngine"
    private const val MODEL_DIR = "lift-models"

    private val lock = Mutex()
    private val releaseScope = CoroutineScope(SupervisorJob() + Dispatchers.Default)
    private var segmenter: SamSegmenter? = null
    private var cache: Prepared? = null

    private class Prepared(
        val source: WeakReference<Bitmap>,
        val embedding: SamEmbedding,
        val pixels: ArgbImage,
    )

    fun modelDir(context: Context) = File(context.filesDir, MODEL_DIR)

    fun isModelReady(context: Context) = LiftModels.areReady(modelDir(context))

    /** Downloads the models (≈45 MB, verified). Cancelling the coroutine stops it. */
    suspend fun downloadModels(context: Context, onProgress: (Long, Long) -> Unit) {
        val dir = modelDir(context)
        withContext(Dispatchers.IO) {
            val ctx = currentCoroutineContext()
            LiftModels.downloadAll(dir, onProgress, isCancelled = { !ctx.isActive })
        }
    }

    /** Runs the image encoder for [capture] once; later calls for the same bitmap reuse it. */
    suspend fun prepare(context: Context, capture: Bitmap) {
        val dir = modelDir(context)
        withContext(Dispatchers.Default) {
            lock.withLock {
                if (cache?.source?.get() === capture) return@withLock
                cache = null
                val sam = segmenter ?: SamSegmenter(
                    LiftModels.fileIn(dir, LiftModels.ENCODER).path,
                    LiftModels.fileIn(dir, LiftModels.DECODER).path,
                ).also { segmenter = it }
                val soft = if (capture.config == Bitmap.Config.ARGB_8888) capture
                else capture.copy(Bitmap.Config.ARGB_8888, false)
                val (ew, eh) = ArgbImage.fitLongestSide(soft.width, soft.height, SamSegmenter.INPUT_SIZE)
                val scaled = Bitmap.createScaledBitmap(soft, ew, eh, true)
                val small = IntArray(ew * eh).also { scaled.getPixels(it, 0, ew, 0, 0, ew, eh) }
                if (scaled !== soft) scaled.recycle()
                val started = System.currentTimeMillis()
                val embedding = sam.encode(ArgbImage(ew, eh, small))
                Log.d(TAG, "encoder ${System.currentTimeMillis() - started} ms for ${ew}x$eh")
                val full = IntArray(soft.width * soft.height).also {
                    soft.getPixels(it, 0, soft.width, 0, 0, soft.width, soft.height)
                }
                cache = Prepared(WeakReference(capture), embedding, ArgbImage(soft.width, soft.height, full))
            }
        }
    }

    /**
     * Lifts the object at ([x], [y]) in [capture]'s pixel coordinates. Returns null when
     * nothing is there or [prepare] hasn't run for this capture.
     */
    suspend fun lift(capture: Bitmap, x: Float, y: Float): LiftResult? = withContext(Dispatchers.Default) {
        lock.withLock {
            val prepared = cache?.takeIf { it.source.get() === capture } ?: return@withLock null
            val sam = segmenter ?: return@withLock null
            val emb = prepared.embedding
            val sx = emb.imageWidth.toFloat() / prepared.pixels.width
            val sy = emb.imageHeight.toFloat() / prepared.pixels.height
            val started = System.currentTimeMillis()
            val mask = sam.decode(emb, listOf(SamPoint(x * sx, y * sy)))
            val clean = MaskOps.clean(
                mask.logits, mask.width, mask.height,
                (x * mask.width / prepared.pixels.width).toInt(),
                (y * mask.height / prepared.pixels.height).toInt(),
            ) ?: return@withLock null
            val cut = MaskOps.cutout(prepared.pixels, clean, mask.logits, mask.width, mask.height)
                ?: return@withLock null
            Log.d(TAG, "decode + cutout ${System.currentTimeMillis() - started} ms, score ${mask.score}")
            val bitmap = Bitmap.createBitmap(cut.image.pixels, cut.image.width, cut.image.height, Bitmap.Config.ARGB_8888)
            LiftResult(bitmap, Rect(cut.left, cut.top, cut.right, cut.bottom))
        }
    }

    /**
     * Cuts out the object inside [box] (capture pixels), as drawn by a circle. SAM gets
     * the box as its prompt, and the mask is kept inside it. Returns null when nothing
     * clear is there (tiny mask or low score) or [prepare] hasn't run for this capture,
     * so the caller can keep the plain crop.
     */
    suspend fun liftInBox(capture: Bitmap, box: Rect): LiftResult? = withContext(Dispatchers.Default) {
        lock.withLock {
            val prepared = cache?.takeIf { it.source.get() === capture } ?: return@withLock null
            val sam = segmenter ?: return@withLock null
            val emb = prepared.embedding
            val sx = emb.imageWidth.toFloat() / prepared.pixels.width
            val sy = emb.imageHeight.toFloat() / prepared.pixels.height
            val started = System.currentTimeMillis()
            val mask = sam.decode(
                emb, emptyList(),
                floatArrayOf(box.left * sx, box.top * sy, box.right * sx, box.bottom * sy),
            )
            if (mask.score < MIN_BOX_SCORE) return@withLock null
            val mx = mask.width.toFloat() / prepared.pixels.width
            val my = mask.height.toFloat() / prepared.pixels.height
            val bx0 = (box.left * mx).toInt(); val by0 = (box.top * my).toInt()
            val bx1 = kotlin.math.ceil(box.right * mx).toInt(); val by1 = kotlin.math.ceil(box.bottom * my).toInt()
            val raw = BooleanArray(mask.logits.size) { mask.logits[it] > 0f }
            val inside = MaskOps.clipToBox(raw, mask.width, mask.height, bx0, by0, bx1, by1)
            val insideLogits = FloatArray(mask.logits.size) { if (inside[it]) mask.logits[it] else -1f }
            val clean = MaskOps.clean(
                insideLogits, mask.width, mask.height, (bx0 + bx1) / 2, (by0 + by1) / 2,
            ) ?: return@withLock null
            if (MaskOps.coverage(clean, mask.width, bx0, by0, bx1, by1) < MIN_BOX_COVERAGE) return@withLock null
            val cut = MaskOps.cutout(prepared.pixels, clean, insideLogits, mask.width, mask.height)
                ?: return@withLock null
            Log.d(TAG, "box decode + cutout ${System.currentTimeMillis() - started} ms, score ${mask.score}")
            val bitmap = Bitmap.createBitmap(cut.image.pixels, cut.image.width, cut.image.height, Bitmap.Config.ARGB_8888)
            LiftResult(bitmap, Rect(cut.left, cut.top, cut.right, cut.bottom))
        }
    }

    /** Below this predicted IoU the box cutout is not trusted; the crop is used instead. */
    private const val MIN_BOX_SCORE = 0.5f
    /** An object must fill at least this share of the circled box to count. */
    private const val MIN_BOX_COVERAGE = 0.04f

    /** Frees the sessions and the cached embedding (the overlay is closing). */
    fun release() {
        releaseScope.launch {
            lock.withLock {
                cache = null
                try {
                    segmenter?.close()
                } catch (e: Exception) {
                    Log.w(TAG, "close failed", e)
                }
                segmenter = null
            }
        }
    }
}
