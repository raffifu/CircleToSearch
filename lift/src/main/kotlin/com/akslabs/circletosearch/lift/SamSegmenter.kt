/*
 * Copyright (C) 2025 AKS-Labs (original author)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package com.akslabs.circletosearch.lift

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import java.nio.FloatBuffer
import kotlin.math.max

/** The image embedding the encoder produced for one capture (encoder input frame). */
class SamEmbedding internal constructor(
    internal val data: FloatArray,
    internal val shape: LongArray,
    /** Size of the image that was encoded (longest side == [SamSegmenter.INPUT_SIZE]). */
    val imageWidth: Int,
    val imageHeight: Int,
)

/** One mask from the decoder, as logits (> 0 is inside) in the encoded image's frame. */
class SamMask(val width: Int, val height: Int, val logits: FloatArray, val score: Float)

/** A point prompt in the encoded image's frame. [positive] false marks background. */
data class SamPoint(val x: Float, val y: Float, val positive: Boolean = true)

/**
 * MobileSAM through ONNX Runtime: [encode] once per capture (the slow part), then
 * [decode] once per tap.
 *
 * Works with the encoder exported either with preprocessing inside the graph (HWC
 * float input, 0..255, any size up to 1024) or without it (NCHW 1x3x1024x1024,
 * normalized and padded here). The decoder is the standard Segment Anything ONNX
 * export (image_embeddings, point_coords, point_labels, mask_input, has_mask_input,
 * orig_im_size → masks, iou_predictions).
 */
class SamSegmenter(
    encoderPath: String,
    decoderPath: String,
    threads: Int = Runtime.getRuntime().availableProcessors().coerceIn(1, 4),
) : AutoCloseable {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val options = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(threads)
        setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
    }
    private val encoder: OrtSession = env.createSession(encoderPath, options)
    private val decoder: OrtSession = try {
        env.createSession(decoderPath, options)
    } catch (e: Exception) {
        encoder.close()
        throw e
    }

    /** Encodes [image], whose longest side must be [INPUT_SIZE] or less. */
    fun encode(image: ArgbImage): SamEmbedding {
        require(max(image.width, image.height) <= INPUT_SIZE) { "resize the image to $INPUT_SIZE first" }
        val (inputName, inputInfo) = encoder.inputInfo.entries.first().let { it.key to it.value }
        val rank = (inputInfo.info as TensorInfo).shape.size
        val (buffer, shape) = if (rank == 3) {
            toHwc(image) to longArrayOf(image.height.toLong(), image.width.toLong(), 3)
        } else {
            toNchwNormalized(image) to longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong())
        }
        return OnnxTensor.createTensor(env, FloatBuffer.wrap(buffer), shape).use { input ->
            encoder.run(mapOf(inputName to input)).use { result ->
                val out = result.get(0) as OnnxTensor
                val fb = out.floatBuffer
                val data = FloatArray(fb.remaining()).also { fb.get(it) }
                SamEmbedding(data, out.info.shape, image.width, image.height)
            }
        }
    }

    /**
     * Runs the mask decoder for [points] and/or [box] (x0, y0, x1, y1, encoded image's
     * frame) and returns the best mask. With a box, SAM's single-mask output is used,
     * as Segment Anything recommends for box prompts.
     */
    fun decode(embedding: SamEmbedding, points: List<SamPoint>, box: FloatArray? = null): SamMask {
        require(points.isNotEmpty() || box != null) { "need a point or a box" }
        require(box == null || box.size == 4) { "box is x0, y0, x1, y1" }
        val names = decoder.inputInfo.keys
        check("image_embeddings" in names && "point_coords" in names) {
            "unsupported decoder inputs: $names"
        }
        val w = embedding.imageWidth
        val h = embedding.imageHeight
        // Points go in the 1024 frame. A box is two corner points (labels 2 and 3);
        // without one, a padding point (label -1) ends the prompt.
        val toInput = INPUT_SIZE.toFloat() / max(w, h)
        val n = points.size + if (box != null) 2 else 1
        val coords = FloatArray(n * 2)
        val labels = FloatArray(n)
        points.forEachIndexed { i, p ->
            coords[i * 2] = p.x * toInput
            coords[i * 2 + 1] = p.y * toInput
            labels[i] = if (p.positive) 1f else 0f
        }
        if (box != null) {
            val i = points.size
            coords[i * 2] = box[0] * toInput
            coords[i * 2 + 1] = box[1] * toInput
            coords[i * 2 + 2] = box[2] * toInput
            coords[i * 2 + 3] = box[3] * toInput
            labels[i] = 2f
            labels[i + 1] = 3f
        } else {
            labels[n - 1] = -1f
        }

        val tensors = LinkedHashMap<String, OnnxTensor>()
        try {
            tensors["image_embeddings"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(embedding.data), embedding.shape)
            tensors["point_coords"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(coords), longArrayOf(1, n.toLong(), 2))
            tensors["point_labels"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(labels), longArrayOf(1, n.toLong()))
            if ("mask_input" in names) {
                tensors["mask_input"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(FloatArray(256 * 256)), longArrayOf(1, 1, 256, 256))
            }
            if ("has_mask_input" in names) {
                tensors["has_mask_input"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(0f)), longArrayOf(1))
            }
            if ("orig_im_size" in names) {
                tensors["orig_im_size"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(h.toFloat(), w.toFloat())), longArrayOf(2))
            }
            return decoder.run(tensors).use { result ->
                val masksTensor = (result.get("masks").orElse(null) ?: result.get(0)) as OnnxTensor
                val iouTensor = (result.get("iou_predictions").orElse(null) ?: result.get(1)) as OnnxTensor
                val mShape = masksTensor.info.shape // [1, K, H, W]
                val k = mShape[1].toInt()
                val mh = mShape[2].toInt()
                val mw = mShape[3].toInt()
                val iouBuf = iouTensor.floatBuffer
                val ious = FloatArray(iouBuf.remaining()).also { iouBuf.get(it) }
                val best = pickMask(ious, k, preferSingle = box != null)
                val all = masksTensor.floatBuffer
                val plane = mw * mh
                val logits = FloatArray(plane)
                // Through Buffer: FloatBuffer.position(int) returning FloatBuffer is missing on older Android.
                (all as java.nio.Buffer).position(best * plane)
                all.get(logits)
                SamMask(mw, mh, logits, ious.getOrElse(best) { 0f })
            }
        } finally {
            tensors.values.forEach { it.close() }
        }
    }

    override fun close() {
        decoder.close()
        encoder.close()
        options.close()
    }

    companion object {
        const val INPUT_SIZE = 1024
        private val MEAN = floatArrayOf(123.675f, 116.28f, 103.53f)
        private val STD = floatArrayOf(58.395f, 57.12f, 57.375f)

        /**
         * With 4 masks (SAM's multimask export) index 0 is the single-mask output and
         * 1..3 are the multimask candidates; for a single click SAM picks the best of
         * 1..3 by predicted IoU; for a box it uses 0 ([preferSingle]). Otherwise take
         * the best overall.
         */
        internal fun pickMask(ious: FloatArray, k: Int, preferSingle: Boolean = false): Int {
            if (preferSingle && k == 4) return 0
            val range = if (k == 4) 1 until 4 else 0 until k
            return range.maxByOrNull { ious.getOrElse(it) { Float.NEGATIVE_INFINITY } } ?: 0
        }

        /** HWC float RGB, 0..255 (the graph normalizes and pads). */
        internal fun toHwc(image: ArgbImage): FloatArray {
            val out = FloatArray(image.width * image.height * 3)
            image.pixels.forEachIndexed { i, p ->
                out[i * 3] = ((p shr 16) and 0xFF).toFloat()
                out[i * 3 + 1] = ((p shr 8) and 0xFF).toFloat()
                out[i * 3 + 2] = (p and 0xFF).toFloat()
            }
            return out
        }

        /** NCHW 1x3x1024x1024, SAM-normalized, image top-left, zero padding after normalization. */
        internal fun toNchwNormalized(image: ArgbImage): FloatArray {
            val plane = INPUT_SIZE * INPUT_SIZE
            val out = FloatArray(3 * plane)
            for (y in 0 until image.height) {
                for (x in 0 until image.width) {
                    val p = image.pixels[y * image.width + x]
                    val o = y * INPUT_SIZE + x
                    out[o] = (((p shr 16) and 0xFF) - MEAN[0]) / STD[0]
                    out[plane + o] = (((p shr 8) and 0xFF) - MEAN[1]) / STD[1]
                    out[2 * plane + o] = ((p and 0xFF) - MEAN[2]) / STD[2]
                }
            }
            return out
        }
    }
}
