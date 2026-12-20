/*
 * Copyright (C) 2025 AKS-Labs (original author)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package com.akslabs.circletosearch.lift

import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest

/**
 * The MobileSAM ONNX models Lift downloads on first use.
 *
 * Source: huggingface.co/Acly/MobileSAM (ONNX exports of MobileSAM's ViT-Tiny image
 * encoder and the Segment Anything mask decoder; MobileSAM and Segment Anything are
 * Apache-2.0, the export repo is MIT). Size and SHA-256 are checked after download, so
 * a changed or broken file is never used.
 */
object LiftModels {
    data class ModelFile(val fileName: String, val url: String, val sizeBytes: Long, val sha256: String)

    private const val BASE = "https://huggingface.co/Acly/MobileSAM/resolve/main/"

    val ENCODER = ModelFile(
        fileName = "mobile_sam_image_encoder.onnx",
        url = BASE + "mobile_sam_image_encoder.onnx",
        sizeBytes = 28_157_093L,
        sha256 = "580f5fb648ea1062c0aabc26217aed56921985f03f0cbbd852bba81d760cc749",
    )

    /** Multi-mask decoder: returns 4 masks + IoU scores; Lift picks the best one. */
    val DECODER = ModelFile(
        fileName = "sam_mask_decoder_multi.onnx",
        url = BASE + "sam_mask_decoder_multi.onnx",
        sizeBytes = 16_496_559L,
        sha256 = "8976b90a87ba50a6a72217a5ff994f7d25ce16f2229fcc1ed259e1294c622ffe",
    )

    val ALL = listOf(ENCODER, DECODER)
    val TOTAL_BYTES = ALL.sumOf { it.sizeBytes }

    fun fileIn(dir: File, model: ModelFile) = File(dir, model.fileName)

    /** True when every model is in [dir] with the expected size (hash was checked at download). */
    fun areReady(dir: File): Boolean = ALL.all { fileIn(dir, it).length() == it.sizeBytes }

    /**
     * Downloads every missing model into [dir], verifying size and SHA-256.
     * [onProgress] gets (bytes done, total bytes). [isCancelled] is polled while reading.
     * Partial files are written as `.part` and only renamed once verified.
     */
    fun downloadAll(
        dir: File,
        onProgress: (Long, Long) -> Unit = { _, _ -> },
        isCancelled: () -> Boolean = { false },
    ) {
        dir.mkdirs()
        var done = 0L
        for (model in ALL) {
            val target = fileIn(dir, model)
            if (target.length() == model.sizeBytes) {
                done += model.sizeBytes
                onProgress(done, TOTAL_BYTES)
                continue
            }
            val base = done
            download(model, target, { onProgress(base + it, TOTAL_BYTES) }, isCancelled)
            done += model.sizeBytes
        }
    }

    private fun download(model: ModelFile, target: File, onBytes: (Long) -> Unit, isCancelled: () -> Boolean) {
        val part = File(target.parentFile, target.name + ".part")
        part.delete()
        val conn = URL(model.url).openConnection() as HttpURLConnection
        try {
            conn.connectTimeout = 20_000
            conn.readTimeout = 30_000
            conn.instanceFollowRedirects = true
            conn.setRequestProperty("User-Agent", "CircleToSearch-Lift")
            val code = conn.responseCode
            if (code !in 200..299) throw IOException("HTTP $code for ${model.fileName}")
            val digest = MessageDigest.getInstance("SHA-256")
            var total = 0L
            conn.inputStream.use { input ->
                FileOutputStream(part).use { out ->
                    val buf = ByteArray(64 * 1024)
                    var lastReport = 0L
                    while (true) {
                        if (isCancelled()) throw InterruptedException("download cancelled")
                        val n = input.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        digest.update(buf, 0, n)
                        total += n
                        if (total > model.sizeBytes) throw IOException("${model.fileName} is larger than expected")
                        if (total - lastReport >= 256 * 1024) {
                            lastReport = total
                            onBytes(total)
                        }
                    }
                }
            }
            onBytes(total)
            val hash = digest.digest().joinToString("") { "%02x".format(it) }
            if (total != model.sizeBytes || hash != model.sha256) {
                throw IOException("${model.fileName} failed verification (size $total, sha256 $hash)")
            }
            if (!part.renameTo(target)) throw IOException("could not move ${model.fileName} into place")
        } finally {
            conn.disconnect()
            if (part.exists()) part.delete()
        }
    }
}
