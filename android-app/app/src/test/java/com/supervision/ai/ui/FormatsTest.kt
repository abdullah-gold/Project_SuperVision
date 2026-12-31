package com.supervision.ai.ui

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class FormatsTest {
    @Test
    fun formatPercent_roundsAndClamps() {
        assertEquals("60%", formatPercent(0.6))
        assertEquals("0%", formatPercent(-0.5))
        assertEquals("100%", formatPercent(2.0))
        assertEquals("34%", formatPercent(0.336))
    }

    @Test
    fun formatLatency_handlesMillisSecondsAndMissingValues() {
        assertEquals("-", formatLatency(null))
        assertEquals("-", formatLatency(0.0))
        assertEquals("-", formatLatency(Double.NaN))
        assertEquals("359 ms", formatLatency(359.2))
        assertEquals("1.25 s", formatLatency(1250.0))
    }

    @Test
    fun formatTimestamp_formatsIsoAndFallsBackToRaw() {
        assertEquals("-", formatTimestamp(null))
        assertEquals("-", formatTimestamp(""))
        assertEquals("not-a-date", formatTimestamp("not-a-date"))
        val formatted = formatTimestamp("2026-12-31T12:34:56Z")
        assertTrue(Regex("""\d{4}-\d{2}-\d{2} \d{2}:\d{2}""").matches(formatted))
    }
}
