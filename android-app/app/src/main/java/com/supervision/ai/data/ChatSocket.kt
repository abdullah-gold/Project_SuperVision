package com.supervision.ai.data

import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import org.json.JSONObject

enum class SocketState { DISCONNECTED, CONNECTING, CONNECTED }

/**
 * Reconnecting WebSocket client for `/ws/chat` (protocol version 1).
 *
 * Authentication is sent as an `Authorization: Bearer` header so the token never
 * appears in the URL or server access logs. Failed connections retry with bounded
 * exponential backoff (1 s .. 30 s). Message parsing matches the server's
 * hello/reply/error/heartbeat JSON protocol.
 */
class ChatSocket(
    private val client: OkHttpClient,
    private val scope: CoroutineScope,
    private val listener: Listener,
) {
    interface Listener {
        fun onState(state: SocketState)
        fun onHello(heartbeatS: Double)
        fun onReply(reply: ChatReply)
        fun onError(code: String, message: String)
    }

    private val lock = Any()
    private var desired = false
    private var config: ConnectionConfig? = null
    private var generation = 0
    private var webSocket: WebSocket? = null
    private var retryJob: Job? = null
    private var backoffMs = INITIAL_BACKOFF_MS

    fun connect(newConfig: ConnectionConfig) {
        val old: WebSocket?
        val gen: Int
        synchronized(lock) {
            desired = true
            config = newConfig
            generation += 1
            gen = generation
            retryJob?.cancel()
            retryJob = null
            old = webSocket
            webSocket = null
            backoffMs = INITIAL_BACKOFF_MS
        }
        old?.cancel()
        val url = buildWsUrl(newConfig.normalizedBaseUrl())
        if (url.isEmpty()) {
            listener.onState(SocketState.DISCONNECTED)
            listener.onError("invalid_url", "Server URL is invalid.")
            return
        }
        listener.onState(SocketState.CONNECTING)
        open(newConfig, url, gen)
    }

    fun disconnect() {
        val old: WebSocket?
        synchronized(lock) {
            desired = false
            generation += 1
            retryJob?.cancel()
            retryJob = null
            old = webSocket
            webSocket = null
        }
        old?.close(1000, "client closing")
        listener.onState(SocketState.DISCONNECTED)
    }

    fun isConnected(): Boolean = synchronized(lock) { desired && webSocket != null }

    fun sendChat(text: String, sessionId: String): Boolean {
        val payload = JSONObject()
            .put("type", "chat")
            .put("text", text)
            .put("session_id", sessionId)
            .toString()
        val socket = synchronized(lock) { webSocket } ?: return false
        return socket.send(payload)
    }

    fun sendPing(): Boolean {
        val socket = synchronized(lock) { webSocket } ?: return false
        return socket.send(JSONObject().put("type", "ping").toString())
    }

    private fun isCurrent(gen: Int): Boolean = synchronized(lock) {
        desired && generation == gen
    }

    private fun open(connection: ConnectionConfig, url: String, gen: Int) {
        val builder = Request.Builder().url(url)
        if (connection.token.isNotBlank()) {
            builder.header("Authorization", "Bearer ${connection.token.trim()}")
        }
        val socket = client.newWebSocket(
            builder.build(),
            object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    val current = synchronized(lock) {
                        if (!desired || generation != gen) {
                            false
                        } else {
                            backoffMs = INITIAL_BACKOFF_MS
                            true
                        }
                    }
                    if (!current) {
                        webSocket.close(1000, "stale")
                        return
                    }
                    listener.onState(SocketState.CONNECTED)
                }

                override fun onMessage(webSocket: WebSocket, text: String) {
                    if (!isCurrent(gen)) return
                    try {
                        val obj = JSONObject(text)
                        when (obj.optString("type")) {
                            "hello" -> {
                                val heartbeat = obj.optDouble("heartbeat_s", 20.0)
                                listener.onHello(if (heartbeat.isNaN()) 20.0 else heartbeat)
                            }
                            "reply" -> obj.optJSONObject("reply")?.let { listener.onReply(ChatReply.fromJson(it)) }
                            "error" -> listener.onError(
                                obj.optString("code", "error"),
                                obj.optString("message", "Server error."),
                            )
                        }
                    } catch (_: Exception) {
                        listener.onError("invalid_message", "Server sent an invalid message.")
                    }
                }

                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(1000, null)
                }

                override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                    handleDisconnect(gen)
                }

                override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                    handleDisconnect(gen)
                }
            },
        )
        val shouldKeep = synchronized(lock) {
            if (desired && generation == gen) {
                webSocket = socket
                true
            } else {
                false
            }
        }
        if (!shouldKeep) socket.cancel()
    }

    private fun handleDisconnect(gen: Int) {
        var scheduleDelay = -1L
        synchronized(lock) {
            if (!desired || generation != gen) return
            webSocket = null
            if (config != null) {
                scheduleDelay = backoffMs
                backoffMs = (backoffMs * 2).coerceAtMost(MAX_BACKOFF_MS)
                retryJob?.cancel()
                retryJob = scope.launch {
                    delay(scheduleDelay.coerceAtLeast(INITIAL_BACKOFF_MS))
                    val connection = synchronized(lock) {
                        if (!desired || generation != gen) null else config
                    }
                    if (connection == null) return@launch
                    val url = buildWsUrl(connection.normalizedBaseUrl())
                    if (url.isEmpty()) return@launch
                    listener.onState(SocketState.CONNECTING)
                    open(connection, url, gen)
                }
            }
        }
        listener.onState(SocketState.DISCONNECTED)
        // Transient drops are retried with backoff above; no token/URL details are logged.
    }

    companion object {
        private const val INITIAL_BACKOFF_MS = 1_000L
        private const val MAX_BACKOFF_MS = 30_000L
    }
}
