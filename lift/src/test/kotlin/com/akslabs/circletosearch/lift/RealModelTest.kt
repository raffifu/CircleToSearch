package com.akslabs.circletosearch.lift

import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File
import kotlin.math.hypot

/**
 * Downloads the real MobileSAM models (checking size and SHA-256), then lifts a
 * synthetic object. Runs only when LIFT_MODEL_DIR is set, as in CI.
 */
class RealModelTest {
    @Test
    fun liftsCircleFromSyntheticScreen() {
        val dirPath = System.getProperty("lift.modelDir").orEmpty()
        assumeTrue("LIFT_MODEL_DIR not set", dirPath.isNotEmpty())
        val dir = File(dirPath)
        LiftModels.downloadAll(dir, onProgress = { done, total ->
            if (done == total) println("models ready: $total bytes")
        })
        assertTrue(LiftModels.areReady(dir))

        // A "screenshot": light grey with stripes, and an orange disc in the middle.
        val w = 1080; val h = 1920
        val cx = 540f; val cy = 900f; val r = 260f
        val src = ArgbImage(w, h, IntArray(w * h) { i ->
            val x = i % w; val y = i / w
            when {
                hypot(x - cx, y - cy) <= r -> 0xFFF08020.toInt()
                (y / 40) % 2 == 0 -> 0xFFE8E8E8.toInt()
                else -> 0xFFD0D4D8.toInt()
            }
        })

        SamSegmenter(
            LiftModels.fileIn(dir, LiftModels.ENCODER).path,
            LiftModels.fileIn(dir, LiftModels.DECODER).path,
        ).use { sam ->
            val (ew, eh) = ArgbImage.fitLongestSide(w, h, SamSegmenter.INPUT_SIZE)
            var t = System.nanoTime()
            val emb = sam.encode(src.resized(ew, eh))
            println("encode: ${(System.nanoTime() - t) / 1_000_000} ms, embedding ${emb.shape.joinToString("x")}")
            val scale = ew.toFloat() / w
            t = System.nanoTime()
            val mask = sam.decode(emb, listOf(SamPoint(cx * scale, cy * scale)))
            println("decode: ${(System.nanoTime() - t) / 1_000_000} ms, mask ${mask.width}x${mask.height}, score ${mask.score}")

            val clean = MaskOps.clean(mask.logits, mask.width, mask.height, (cx * scale).toInt(), (cy * scale).toInt())!!
            val cut = MaskOps.cutout(src, clean, mask.logits, mask.width, mask.height)!!
            println("cutout at ${cut.left},${cut.top} size ${cut.image.width}x${cut.image.height}")

            // IoU against the true disc, at full resolution.
            var inter = 0; var union = 0
            for (y in 0 until h) for (x in 0 until w) {
                val truth = hypot(x - cx, y - cy) <= r
                val inCut = x >= cut.left && x < cut.right && y >= cut.top && y < cut.bottom &&
                    (cut.image[x - cut.left, y - cut.top] ushr 24) >= 128
                if (truth && inCut) inter++
                if (truth || inCut) union++
            }
            val iou = inter.toFloat() / union
            println("IoU with the disc: $iou")
            assertTrue("IoU $iou too low", iou > 0.85f)

            // Box prompt, as a circle gives: a loose box around the disc.
            val pad = 60f
            val box = floatArrayOf((cx - r - pad) * scale, (cy - r - pad) * scale, (cx + r + pad) * scale, (cy + r + pad) * scale)
            t = System.nanoTime()
            val boxMask = sam.decode(emb, emptyList(), box)
            println("box decode: ${(System.nanoTime() - t) / 1_000_000} ms, score ${boxMask.score}")
            var bi = 0; var bu = 0
            for (y in 0 until boxMask.height) for (x in 0 until boxMask.width) {
                val truth = hypot(x / scale - cx, y / scale - cy) <= r
                val on = boxMask.logits[y * boxMask.width + x] > 0f
                if (truth && on) bi++
                if (truth || on) bu++
            }
            val boxIou = bi.toFloat() / bu
            println("box IoU with the disc: $boxIou")
            assertTrue("box IoU $boxIou too low", boxIou > 0.85f)
        }
    }
}
