package com.supervision.ai.ui

import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import kotlin.math.roundToInt

private val DISPLAY_FORMAT: DateTimeFormatter =
    DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm").withZone(ZoneId.systemDefault())

/** Format an ISO-8601 UTC timestamp for display; fall back to the raw string. */
fun formatTimestamp(raw: String?): String {
    if (raw.isNullOrBlank()) return "-"
    return try {
        DISPLAY_FORMAT.format(Instant.parse(raw))
    } catch (_: Exception) {
        raw
    }
}

fun formatPercent(value: Double): String = "${(value.coerceIn(0.0, 1.0) * 100).roundToInt()}%"

fun formatLatency(ms: Double?): String = when {
    ms == null || ms.isNaN() || ms <= 0.0 -> "-"
    ms >= 1000.0 -> String.format(java.util.Locale.US, "%.2f s", ms / 1000.0)
    else -> String.format(java.util.Locale.US, "%.0f ms", ms)
}
