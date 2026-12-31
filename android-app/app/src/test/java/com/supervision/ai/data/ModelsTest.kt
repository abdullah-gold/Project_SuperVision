package com.supervision.ai.data

import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelsTest {
    @Test
    fun normalizeBaseUrl_acceptsLocalOriginsAndDefaultsToHttp() {
        assertEquals("http://10.0.2.2:8000", normalizeBaseUrl("http://10.0.2.2:8000/"))
        assertEquals("http://192.168.0.10:8000", normalizeBaseUrl(" 192.168.0.10:8000 "))
        assertEquals("https://pc.local:8443", normalizeBaseUrl("HTTPS://pc.local:8443/"))
        assertEquals("http://localhost", normalizeBaseUrl("http://localhost/"))
        assertEquals("http://[::1]:8000", normalizeBaseUrl("http://[::1]:8000"))
    }

    @Test
    fun normalizeBaseUrl_rejectsPathsQueriesCredentialsAndBadSchemes() {
        assertEquals("", normalizeBaseUrl(""))
        assertEquals("", normalizeBaseUrl("   "))
        assertEquals("", normalizeBaseUrl("ftp://192.168.0.10:8000"))
        assertEquals("", normalizeBaseUrl("http://192.168.0.10:8000/api"))
        assertEquals("", normalizeBaseUrl("http://192.168.0.10:8000?token=abc"))
        assertEquals("", normalizeBaseUrl("http://user:pass@192.168.0.10:8000"))
        assertEquals("", normalizeBaseUrl("http://192.168.0.10:8000#frag"))
        assertEquals("", normalizeBaseUrl("http://"))
        assertEquals("", normalizeBaseUrl("not a url"))
        assertEquals("", normalizeBaseUrl("http://192.168.0.10:70000"))
    }

    @Test
    fun buildWsUrl_mapsHttpToWsAndHttpsToWss() {
        assertEquals("ws://10.0.2.2:8000/ws/chat", buildWsUrl("http://10.0.2.2:8000/"))
        assertEquals("wss://pc.local:8443/ws/chat", buildWsUrl("https://pc.local:8443"))
        assertEquals("ws://192.168.0.10:8000/ws/chat", buildWsUrl("192.168.0.10:8000"))
        assertEquals("", buildWsUrl("http://192.168.0.10:8000/api"))
        assertEquals("", buildWsUrl(""))
    }

    @Test
    fun connectionConfig_exposesNormalizedBaseUrl() {
        val config = ConnectionConfig(baseUrl = " 192.168.0.10:8000/ ", token = "secret")
        assertEquals("http://192.168.0.10:8000", config.normalizedBaseUrl())
    }

    @Test
    fun chatReply_parsesUncertaintyToolsAndLatency() {
        val json = JSONObject(
            """
            {
              "text": "আমি নিশ্চিত নই।",
              "session_id": "android-1",
              "intent": "memory_search",
              "route": "memory",
              "language": "bn",
              "llm_used": false,
              "tools_used": ["memory_search", "", "translator"],
              "uncertainty": {"level": "high", "note": "কম মিল পাওয়া গেছে"},
              "latency_ms": 42.5
            }
            """.trimIndent()
        )
        val reply = ChatReply.fromJson(json)
        assertEquals("আমি নিশ্চিত নই।", reply.text)
        assertEquals("android-1", reply.sessionId)
        assertEquals("memory_search", reply.intent)
        assertEquals("memory", reply.route)
        assertEquals("bn", reply.language)
        assertFalse(reply.llmUsed)
        assertEquals(listOf("memory_search", "translator"), reply.toolsUsed)
        assertEquals("কম মিল পাওয়া গেছে", reply.uncertaintyNote)
        assertEquals(42.5, reply.latencyMs, 0.0001)
    }

    @Test
    fun chatReply_toleratesMissingOptionalFields() {
        val reply = ChatReply.fromJson(JSONObject("""{"text":"ok","session_id":"s"}"""))
        assertEquals("ok", reply.text)
        assertFalse(reply.llmUsed)
        assertTrue(reply.toolsUsed.isEmpty())
        assertNull(reply.uncertaintyNote)
        assertEquals(0.0, reply.latencyMs, 0.0)
    }

    @Test
    fun chatReply_prefersNoteThenReasonThenMessage() {
        val reason = ChatReply.fromJson(
            JSONObject("""{"text":"t","uncertainty":{"reason":"  low score  "}}""")
        )
        assertEquals("low score", reason.uncertaintyNote)
        val message = ChatReply.fromJson(
            JSONObject("""{"text":"t","uncertainty":{"message":"no context"}}""")
        )
        assertEquals("no context", message.uncertaintyNote)
    }
}
