package com.supervision.ai.data

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Before
import org.junit.Test
import java.util.UUID
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

/**
 * Opt-in smoke test for the real local backend. It is skipped unless both
 * SUPERVISION_LIVE_URL and SUPERVISION_LIVE_TOKEN are set, so the normal unit test
 * suite never touches a server, the user's visual-memory store or the network.
 */
class LiveBackendContractTest {
    private val liveUrl: String? = System.getenv("SUPERVISION_LIVE_URL")
    private val liveToken: String? = System.getenv("SUPERVISION_LIVE_TOKEN")

    @Before
    fun requireLiveServer() {
        assumeTrue(
            "Set SUPERVISION_LIVE_URL and SUPERVISION_LIVE_TOKEN to run live backend contract checks",
            !liveUrl.isNullOrBlank() && !liveToken.isNullOrBlank(),
        )
    }

    @Test
    fun restAndWebSocketMatchRealLocalBackend() = runBlocking {
        val config = ConnectionConfig(baseUrl = liveUrl.orEmpty(), token = liveToken.orEmpty())
        val api = ApiClient(pollIntervalMs = 200L, jobTimeoutMs = 60_000L)

        val health = api.health(config)
        assertEquals("ok", health.status)
        assertTrue(health.app.isNotBlank())
        assertTrue(health.version.isNotBlank())

        val status = api.status(config)
        assertEquals(health.app, status.app)
        assertTrue("backend database must be healthy", status.databaseOk)
        assertEquals("sqlite", status.databaseBackend)
        assertTrue(status.databaseSchemaCurrent)

        assertTrue(api.memoryCount(config) >= 0)
        val page = api.listObservations(config, limit = 5)
        assertTrue(page.total >= page.observations.size)

        // Wrong token must be rejected by the real auth layer without echoing the token.
        val wrong = ConnectionConfig(baseUrl = liveUrl.orEmpty(), token = "definitely-wrong-token")
        val rejected = try {
            api.chat(wrong, "hello", "android-live-rejected")
            throw AssertionError("wrong token was accepted")
        } catch (exc: ApiException) {
            exc
        }
        assertEquals(401, rejected.statusCode)
        assertFalse(rejected.message.contains("definitely-wrong-token"))

        // A greeting takes the deterministic quick-reply route (no LLM, no model load).
        val sessionId = "android-live-" + UUID.randomUUID().toString().take(8)
        val reply = api.chat(config, "hello", sessionId)
        assertEquals(sessionId, reply.sessionId)
        assertTrue(reply.text.isNotBlank())
        assertFalse("greeting must not call the LLM", reply.llmUsed)
        assertEquals("quick_reply", reply.route)

        val history = api.getChatSession(config, sessionId, limit = 20)
        assertEquals(2, history.size)
        assertEquals("user", history[0].role)
        assertEquals("hello", history[0].content)
        assertEquals("assistant", history[1].role)
        assertEquals(reply.text, history[1].content)

        val wsSessionId = "android-live-ws-" + UUID.randomUUID().toString().take(8)
        val scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        val connected = CountDownLatch(1)
        val hello = CountDownLatch(1)
        val replyLatch = CountDownLatch(1)
        val state = AtomicReference<SocketState?>(null)
        val wsReply = AtomicReference<ChatReply?>()
        val wsError = AtomicReference<String?>()
        val socket = ChatSocket(
            client = ApiClient.defaultClient(),
            scope = scope,
            listener = object : ChatSocket.Listener {
                override fun onState(newState: SocketState) {
                    state.set(newState)
                    if (newState == SocketState.CONNECTED) connected.countDown()
                }

                override fun onHello(heartbeatS: Double) {
                    hello.countDown()
                }

                override fun onReply(newReply: ChatReply) {
                    wsReply.set(newReply)
                    replyLatch.countDown()
                }

                override fun onError(code: String, message: String) {
                    wsError.set("$code: $message")
                }
            },
        )
        try {
            socket.connect(config)
            assertTrue("live WebSocket did not connect", connected.await(10, TimeUnit.SECONDS))
            assertTrue("live WebSocket hello not received", hello.await(10, TimeUnit.SECONDS))
            assertEquals(SocketState.CONNECTED, state.get())
            assertTrue(socket.sendChat("hello", wsSessionId))
            assertTrue("live WebSocket reply not received", replyLatch.await(20, TimeUnit.SECONDS))
            val parsed = wsReply.get()
            assertNotNull(parsed)
            assertEquals(wsSessionId, parsed?.sessionId)
            assertTrue(parsed?.text.orEmpty().isNotBlank())
            assertTrue("unexpected WS error: ${wsError.get()}", wsError.get() == null)

            val wsHistory = api.getChatSession(config, wsSessionId, limit = 20)
            assertEquals(2, wsHistory.size)
            assertEquals("hello", wsHistory[0].content)
        } finally {
            socket.disconnect()
            scope.cancel()
        }
    }
}
