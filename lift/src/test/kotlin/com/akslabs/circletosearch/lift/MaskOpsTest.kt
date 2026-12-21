package com.akslabs.circletosearch.lift

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class MaskOpsTest {
    private fun logitsOf(w: Int, h: Int, inside: (Int, Int) -> Boolean) =
        FloatArray(w * h) { if (inside(it % w, it / w)) 3f else -3f }

    @Test
    fun clean_dropsSpecksAndFillsHoles() {
        val w = 40; val h = 40
        val logits = logitsOf(w, h) { x, y ->
            val inSquare = x in 5..24 && y in 5..24
            val hole = x in 14..15 && y in 14..15
            val speck = x == 35 && y == 35
            (inSquare && !hole) || speck
        }
        val mask = MaskOps.clean(logits, w, h, tapX = 10, tapY = 10)!!
        assertTrue("hole filled", mask[14 * w + 14])
        assertFalse("speck removed", mask[35 * w + 35])
        assertEquals(400, mask.count { it })
    }

    @Test
    fun clean_keepsLargeSecondPart() {
        val w = 40; val h = 20
        val logits = logitsOf(w, h) { x, y -> y in 5..14 && (x in 2..11 || x in 25..34) }
        val mask = MaskOps.clean(logits, w, h, tapX = 5, tapY = 8)!!
        assertTrue(mask[8 * w + 30])
    }

    @Test
    fun clean_emptyIsNull() {
        assertNull(MaskOps.clean(FloatArray(100) { -1f }, 10, 10, 5, 5))
    }

    @Test
    fun cutout_cropsAndKeepsTransparency() {
        // 100x100 source, mask at 1/4 scale covering x 40..59, y 20..39 in full res.
        val source = ArgbImage(100, 100, IntArray(100 * 100) { 0xFF336699.toInt() })
        val mw = 25; val mh = 25
        val logits = logitsOf(mw, mh) { x, y -> x in 10..14 && y in 5..9 }
        val mask = MaskOps.clean(logits, mw, mh, 12, 7)!!
        val cut = MaskOps.cutout(source, mask, logits, mw, mh, featherPx = 0, paddingPx = 4)!!
        assertEquals(36, cut.left)
        assertEquals(16, cut.top)
        assertEquals(28, cut.image.width)
        assertEquals(28, cut.image.height)
        // Centre of the object is opaque and keeps its colour; padding is transparent.
        assertEquals(0xFF336699.toInt(), cut.image[14, 14])
        assertEquals(0, cut.image[0, 0] ushr 24)
    }

    @Test
    fun cutout_featherSoftensEdge() {
        val source = ArgbImage(80, 80, IntArray(80 * 80) { 0xFFFFFFFF.toInt() })
        val logits = logitsOf(20, 20) { x, y -> x in 5..14 && y in 5..14 }
        val mask = MaskOps.clean(logits, 20, 20, 10, 10)!!
        val cut = MaskOps.cutout(source, mask, logits, 20, 20, featherPx = 2, paddingPx = 2)!!
        val alphas = cut.image.pixels.map { it ushr 24 }.toSet()
        assertTrue("has partial alpha", alphas.any { it in 1..254 })
        assertNotNull(cut)
    }

    @Test
    fun clipToBox_dropsPixelsOutside() {
        val w = 10; val h = 10
        val mask = BooleanArray(w * h) { true }
        val clipped = MaskOps.clipToBox(mask, w, h, 2, 3, 6, 8)
        assertEquals(4 * 5, clipped.count { it })
        assertFalse(clipped[0])
        assertTrue(clipped[3 * w + 2])
        assertEquals(0.5f, MaskOps.coverage(BooleanArray(w * h) { it % w < 5 }, w, 0, 0, 10, 10), 1e-6f)
    }

    @Test
    fun pickMask_boxUsesSingleOutput() {
        assertEquals(0, SamSegmenter.pickMask(floatArrayOf(0.2f, 0.9f, 0.8f, 0.7f), 4, preferSingle = true))
    }

    @Test
    fun pickMask_multimaskSkipsSingleOutput() {
        assertEquals(2, SamSegmenter.pickMask(floatArrayOf(0.99f, 0.5f, 0.9f, 0.7f), 4))
        assertEquals(0, SamSegmenter.pickMask(floatArrayOf(0.4f), 1))
    }

    @Test
    fun nchw_normalizesAndPads() {
        val img = ArgbImage(2, 1, intArrayOf(0xFF7B7468.toInt(), 0xFF000000.toInt()))
        val t = SamSegmenter.toNchwNormalized(img)
        val plane = 1024 * 1024
        // 0x7B=123 ≈ mean R → ~0
        assertEquals(0f, t[0], 0.02f)
        assertEquals((0 - 123.675f) / 58.395f, t[1], 1e-4f)
        assertEquals(0f, t[2], 0f) // padding
        assertEquals((0x74 - 116.28f) / 57.12f, t[plane], 1e-4f)
    }

    @Test
    fun fitLongestSide_scalesToTarget() {
        assertEquals(461 to 1024, ArgbImage.fitLongestSide(1080, 2400, 1024))
        assertEquals(1024 to 768, ArgbImage.fitLongestSide(800, 600, 1024))
    }

    @Test
    fun flattenedOnto_compositesOverBackground() {
        val img = ArgbImage(1, 1, intArrayOf(0x00000000))
        assertEquals(0xFFFFFFFF.toInt(), img.flattenedOnto(0xFFFFFFFF.toInt()).pixels[0])
    }
}
