package com.supervision.ai.data

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import okhttp3.OkHttpClient
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.json.JSONObject
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

class ChatSocketTest {
    private lateinit var server: MockWebServer
    private lateinit var scope: CoroutineScope
    private lateinit var client: OkHttpClient

    @Before
    fun setUp() {
        server = MockWebServer()
        server.start()
        scope = CoroutineScope(Dispatchers.Default + SupervisorJob())
        client = OkHttpClient.Builder()
            .connectTimeout(3, TimeUnit.SECONDS)
            .readTimeout(5, TimeUnit.SECONDS)
            .build()
    }

    @After
    fun tearDown() {
        scope.cancel()
        server.shutdown()
    }

    private fun config(): ConnectionConfig = ConnectionConfig(
        baseUrl = server.url("/").toString().trimEnd('/'),
        token = "ws-test-token",
    )

    @Test
    fun connectAuthenticatesReceivesHelloAndExchangesChatAndErrors() {
        val receivedChat = AtomicReference<JSONObject?>()
        val serverListener = object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                webSocket.send(
                    JSONObject()
                        .put("type", "hello")
                        .put("app", "Super Vision AI")
                        .put("version", "0.1.0")
                        .put("heartbeat_s", 20.0)
                        .put("protocol", 1)
                        .toString()
                )
            }

            override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                webSocket.close(1000, null)
            }

            override fun onMessage(webSocket: WebSocket, text: String) {
                val message = JSONObject(text)
                when (message.optString("type")) {
                    "chat" -> {
                        receivedChat.set(message)
                        webSocket.send(
                            JSONObject()
                                .put("type", "reply")
                                .put(
                                    "reply",
                                    JSONObject()
                                        .put("text", "উত্তর")
                                        .put("session_id", message.optString("session_id"))
                                        .put("intent", "general")
                                        .put("route", "llm")
                                        .put("language", "bn")
                                        .put("llm_used", true)
                                        .put("tools_used", org.json.JSONArray())
                                        .put("latency_ms", 50.0),
                                )
                                .toString()
                        )
                    }
                    "ping" -> {
                        webSocket.send(
                            JSONObject()
                                .put("type", "error")
                                .put("code", "queue_full")
                                .put("message", "Server queue is full; retry later.")
                                .toString()
                        )
                    }
                }
            }
        }
        server.enqueue(MockResponse().withWebSocketUpgrade(serverListener))

        val connected = CountDownLatch(1)
        val hello = CountDownLatch(1)
        val replyLatch = CountDownLatch(1)
        val errorLatch = CountDownLatch(1)
        val state = AtomicReference<SocketState?>(null)
        val heartbeat = AtomicReference<Double?>()
        val reply = AtomicReference<ChatReply?>()
        val errorCode = AtomicReference<String?>()
        val errorMessage = AtomicReference<String?>()

        val socket = ChatSocket(
            client = client,
            scope = scope,
            listener = object : ChatSocket.Listener {
                override fun onState(newState: SocketState) {
                    state.set(newState)
                    if (newState == SocketState.CONNECTED) connected.countDown()
                }

                override fun onHello(heartbeatS: Double) {
                    heartbeat.set(heartbeatS)
                    hello.countDown()
                }

                override fun onReply(newReply: ChatReply) {
                    reply.set(newReply)
                    replyLatch.countDown()
                }

                override fun onError(code: String, message: String) {
                    errorCode.set(code)
                    errorMessage.set(message)
                    errorLatch.countDown()
                }
            },
        )

        assertFalse(socket.isConnected())
        assertFalse(socket.sendChat("নট কানেক্টেড", "android-test"))

        socket.connect(config())
        assertTrue("socket did not connect", connected.await(5, TimeUnit.SECONDS))
        assertTrue("hello not received", hello.await(5, TimeUnit.SECONDS))
        assertEquals(20.0, heartbeat.get() ?: 0.0, 0.001)
        assertEquals(SocketState.CONNECTED, state.get())

        assertTrue(socket.sendChat("হ্যালো", "android-test"))
        assertTrue("reply not received", replyLatch.await(5, TimeUnit.SECONDS))
        val parsedReply = reply.get()
        assertNotNull(parsedReply)
        assertEquals("উত্তর", parsedReply?.text)
        assertEquals("android-test", parsedReply?.sessionId)
        assertTrue(parsedReply?.llmUsed == true)

        val chatMessage = receivedChat.get()
        assertNotNull(chatMessage)
        assertEquals("chat", chatMessage?.optString("type"))
        assertEquals("হ্যালো", chatMessage?.optString("text"))
        assertEquals("android-test", chatMessage?.optString("session_id"))

        assertTrue(socket.sendPing())
        assertTrue("error message not received", errorLatch.await(5, TimeUnit.SECONDS))
        assertEquals("queue_full", errorCode.get())
        assertEquals("Server queue is full; retry later.", errorMessage.get())

        val handshake = server.takeRequest(5, TimeUnit.SECONDS)
        assertNotNull(handshake)
        assertEquals("/ws/chat", handshake?.path)
        assertEquals("Bearer ws-test-token", handshake?.getHeader("Authorization"))
        assertFalse(handshake?.path.orEmpty().contains("ws-test-token"))

        socket.disconnect()
        assertEquals(SocketState.DISCONNECTED, state.get())
        assertFalse(socket.isConnected())
    }

    @Test
    fun connectAndSendAreNoOpsForInvalidOrigin() {
        val connected = CountDownLatch(1)
        val errorLatch = CountDownLatch(1)
        val errorCode = AtomicReference<String?>()
        val socket = ChatSocket(
            client = client,
            scope = scope,
            listener = object : ChatSocket.Listener {
                override fun onState(state: SocketState) {
                    if (state == SocketState.CONNECTED) connected.countDown()
                }

                override fun onHello(heartbeatS: Double) = Unit

                override fun onReply(reply: ChatReply) = Unit

                override fun onError(code: String, message: String) {
                    errorCode.set(code)
                    errorLatch.countDown()
                }
            },
        )
        socket.connect(ConnectionConfig("http://192.168.0.10:8000/api", "token"))
        assertTrue(errorLatch.await(2, TimeUnit.SECONDS))
        assertEquals("invalid_url", errorCode.get())
        assertFalse(connected.await(100, TimeUnit.MILLISECONDS))
        assertFalse(socket.isConnected())
        assertEquals(0, server.requestCount)
    }

    @Test
    fun disconnectLeavesSocketClosedWithoutRetrying() {
        val serverListener = object : WebSocketListener() {
            override fun onOpen(webSocket: WebSocket, response: Response) {
                webSocket.send(JSONObject().put("type", "hello").put("heartbeat_s", 20.0).toString())
            }

            override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                webSocket.close(1000, null)
            }
        }
        server.enqueue(MockResponse().withWebSocketUpgrade(serverListener))
        val closed = CountDownLatch(1)
        val connected = CountDownLatch(1)
        val errorSeen = AtomicReference<String?>()
        val socket = ChatSocket(
            client = client,
            scope = scope,
            listener = object : ChatSocket.Listener {
                override fun onState(state: SocketState) {
                    if (state == SocketState.CONNECTED) connected.countDown()
                    if (state == SocketState.DISCONNECTED) closed.countDown()
                }

                override fun onHello(heartbeatS: Double) = Unit

                override fun onReply(reply: ChatReply) = Unit

                override fun onError(code: String, message: String) {
                    errorSeen.set(code)
                }
            },
        )
        socket.connect(config())
        assertTrue(connected.await(5, TimeUnit.SECONDS))
        socket.disconnect()
        assertTrue(closed.await(2, TimeUnit.SECONDS))
        assertFalse(socket.isConnected())
        assertNull(errorSeen.get())
        assertEquals(1, server.requestCount)
    }
}
