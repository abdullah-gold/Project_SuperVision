package com.supervision.ai.data

import java.net.URI

/** Connection settings entered by the user (stored privately on device, never logged). */
data class ConnectionConfig(
    val baseUrl: String,
    val token: String,
) {
    fun normalizedBaseUrl(): String = normalizeBaseUrl(baseUrl)
}

/**
 * Normalize a server origin: trim, default to https (Phase 14 TLS), and require an
 * http/https origin with no path, query, fragment or embedded credentials. Paths such as
 * `/api` are rejected because every client route is appended to the origin; failing
 * closed keeps an accidental proxy path or pasted token out of request URLs.
 *
 * The Android network security config forbids cleartext traffic at runtime; the UI
 * additionally requires HTTPS via [isSecureBaseUrl].
 */
fun normalizeBaseUrl(raw: String): String {
    var value = raw.trim()
    if (value.isEmpty()) return ""
    if (!value.startsWith("http://", ignoreCase = true) &&
        !value.startsWith("https://", ignoreCase = true)
    ) {
        value = "https://$value"
    }
    return try {
        val uri = URI(value)
        val scheme = uri.scheme?.lowercase()
        val host = uri.host
        val port = uri.port
        val path = uri.rawPath.orEmpty()
        val hasUnsupportedParts = uri.rawUserInfo != null ||
            uri.rawQuery != null ||
            uri.rawFragment != null ||
            (path.isNotEmpty() && path != "/") ||
            port > 65_535
        if ((scheme != "http" && scheme != "https") || host.isNullOrBlank() || hasUnsupportedParts) {
            ""
        } else if (port >= 0) {
            "$scheme://$host:$port"
        } else {
            "$scheme://$host"
        }
    } catch (_: Exception) {
        ""
    }
}

/** True only for an HTTPS origin; Phase 14 requires TLS for every server connection. */
fun isSecureBaseUrl(raw: String): Boolean =
    normalizeBaseUrl(raw).startsWith("https://")

/**
 * True only for loopback/LAN origins (private IPv4 ranges, IPv6 loopback/ULA/link-local,
 * `.local`/`.lan`/`.home`/`.internal` names or single-label LAN hostnames). Public internet
 * endpoints are rejected so private camera/mic/chat data stays on the local network.
 */
fun isLocalBaseUrl(raw: String): Boolean {
    val base = normalizeBaseUrl(raw)
    if (base.isEmpty()) return false
    val host = try {
        URI(base).host?.lowercase()?.removePrefix("[")?.removeSuffix("]")
    } catch (_: Exception) {
        null
    } ?: return false
    if (host == "localhost" || host.endsWith(".localhost") ||
        host.endsWith(".local") || host.endsWith(".lan") ||
        host.endsWith(".home") || host.endsWith(".internal")
    ) {
        return true
    }
    val octets = host.split(".")
    if (octets.size == 4 && octets.all { part ->
            part.isNotEmpty() && part.length <= 3 && part.all(Char::isDigit) &&
                part.toInt() in 0..255
        }
    ) {
        val first = octets[0].toInt()
        val second = octets[1].toInt()
        return first == 127 || first == 10 ||
            (first == 192 && second == 168) ||
            (first == 172 && second in 16..31) ||
            (first == 169 && second == 254) ||
            (first == 100 && second in 64..127)
    }
    if (host.contains(":")) {
        return host == "::1" || host.startsWith("fc") ||
            host.startsWith("fd") || host.startsWith("fe80:")
    }
    // Single-label LAN hostnames such as "rvx-ar"; dotted public domains are rejected.
    return !host.contains(".")
}

/** Build the authenticated WebSocket URL for the local chat socket. */
fun buildWsUrl(rawBaseUrl: String): String {
    val base = normalizeBaseUrl(rawBaseUrl)
    if (base.isEmpty()) return ""
    val wsBase = when {
        base.startsWith("https://", ignoreCase = true) -> "wss://" + base.substring(8)
        base.startsWith("http://", ignoreCase = true) -> "ws://" + base.substring(7)
        else -> return ""
    }
    return "$wsBase/ws/chat"
}

data class HealthInfo(
    val status: String,
    val app: String,
    val version: String,
    val environment: String,
)

data class ServerStatus(
    val app: String,
    val version: String,
    val environment: String,
    val uptimeS: Double,
    val databaseOk: Boolean,
    val databaseBackend: String,
    val databaseRevision: String?,
    val databaseSchemaCurrent: Boolean,
    val queueQueued: Int,
    val queueRunning: Int,
    val queueSubmitted: Int,
    val queueSucceeded: Int,
    val queueFailed: Int,
    val servicesInstantiated: List<String>,
)

data class VisualContextItem(
    val observationId: String,
    val description: String,
    val confidence: Double,
    val source: String? = null,
    val tags: List<String> = emptyList(),
)

data class ChatReply(
    val text: String,
    val sessionId: String,
    val route: String,
    val intent: String,
    val language: String,
    val llmUsed: Boolean,
    val toolsUsed: List<String>,
    val uncertaintyNote: String?,
    val latencyMs: Double,
) {
    companion object {
        fun fromJson(obj: org.json.JSONObject): ChatReply {
            val tools = mutableListOf<String>()
            obj.optJSONArray("tools_used")?.let { array ->
                for (i in 0 until array.length()) {
                    val item = array.optString(i)
                    if (item.isNotBlank()) tools.add(item)
                }
            }
            val uncertainty = obj.optJSONObject("uncertainty")
            val note = uncertainty?.let {
                firstNonBlank(
                    it.optString("note"),
                    it.optString("reason"),
                    it.optString("message"),
                )
            }
            return ChatReply(
                text = obj.optString("text"),
                sessionId = obj.optString("session_id"),
                route = obj.optString("route"),
                intent = obj.optString("intent"),
                language = obj.optString("language"),
                llmUsed = obj.optBoolean("llm_used", false),
                toolsUsed = tools,
                uncertaintyNote = note,
                latencyMs = obj.optDouble("latency_ms", 0.0).takeUnless { it.isNaN() } ?: 0.0,
            )
        }
    }
}

data class ChatHistoryMessage(
    val id: Long,
    val role: String,
    val content: String,
    val createdAt: String?,
    val route: String?,
    val latencyMs: Double?,
    val llmUsed: Boolean,
)

data class OcrResult(
    val text: String,
    val engine: String,
    val language: String,
    val latencyMs: Double,
    val confidence: Double?,
)

data class AsrResult(
    val text: String,
    val engine: String,
    val language: String,
    val latencyMs: Double,
    val durationS: Double,
    val confidence: Double?,
)

data class Observation(
    val id: String,
    val timestamp: String,
    val confidence: Double,
    val description: String?,
    val source: String?,
    val tags: List<String>,
    val width: Int,
    val height: Int,
    val createdAt: String?,
    val score: Double? = null,
    val lowSimilarity: Boolean? = null,
)

data class ObservationPage(
    val observations: List<Observation>,
    val total: Int,
)

data class MemorySearchResult(
    val matches: List<Observation>,
    val matchThreshold: Double,
    val uncertain: Boolean,
    val note: String,
    val bestScore: Double?,
)

class ApiException(
    val statusCode: Int,
    val code: String,
    override val message: String,
) : Exception(message)

private fun firstNonBlank(vararg values: String?): String? =
    values.firstOrNull { !it.isNullOrBlank() }?.trim()
