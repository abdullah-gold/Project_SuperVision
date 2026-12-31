package com.supervision.ai.ui

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.supervision.ai.audio.WavPlayer
import com.supervision.ai.audio.WavRecorder
import com.supervision.ai.data.ApiClient
import com.supervision.ai.data.ApiException
import com.supervision.ai.data.ChatReply
import com.supervision.ai.data.ChatSocket
import com.supervision.ai.data.ConnectionConfig
import com.supervision.ai.data.HealthInfo
import com.supervision.ai.data.Observation
import com.supervision.ai.data.ServerStatus
import com.supervision.ai.data.SettingsStore
import com.supervision.ai.data.SocketState
import com.supervision.ai.data.isLocalBaseUrl
import com.supervision.ai.data.isSecureBaseUrl
import com.supervision.ai.data.normalizeBaseUrl
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.IOException
import java.util.concurrent.atomic.AtomicLong

data class ChatItem(
    val id: Long,
    val role: String,
    val text: String,
    val route: String? = null,
    val latencyMs: Double? = null,
    val llmUsed: Boolean = false,
    val uncertaintyNote: String? = null,
)

data class CameraUiState(
    val hasFrame: Boolean = false,
    val busy: Boolean = false,
    val ocrText: String? = null,
    val ocrEngine: String? = null,
    val ocrConfidence: Double? = null,
    val ocrLatencyMs: Double? = null,
    val saving: Boolean = false,
    val savedId: String? = null,
    val error: String? = null,
)

data class ChatUiState(
    val messages: List<ChatItem> = emptyList(),
    val socketState: SocketState = SocketState.DISCONNECTED,
    val input: String = "",
    val sending: Boolean = false,
    val recording: Boolean = false,
    val transcribing: Boolean = false,
    val ttsLoading: Boolean = false,
    val ttsPlaying: Boolean = false,
    val error: String? = null,
    val historyLoaded: Boolean = false,
)

data class MemoryUiState(
    val loading: Boolean = false,
    val total: Int = 0,
    val observations: List<Observation> = emptyList(),
    val searchResults: List<Observation>? = null,
    val searchNote: String? = null,
    val searchUncertain: Boolean = false,
    val deletingId: String? = null,
    val error: String? = null,
    val message: String? = null,
)

data class SettingsUiState(
    val testing: Boolean = false,
    val health: HealthInfo? = null,
    val status: ServerStatus? = null,
    val error: String? = null,
)

/**
 * App-wide state and actions for the Android client.
 *
 * The phone only captures frames/audio and renders UI; OCR, ASR, TTS, chat and visual
 * memory all run on the configured local PC server over authenticated REST/WebSocket.
 */
class AppViewModel(application: Application) : AndroidViewModel(application) {
    private val settingsStore = SettingsStore(application)
    private val okHttp = ApiClient.defaultClient()
    private val api = ApiClient(okHttp)
    private val recorder = WavRecorder()
    private val player = WavPlayer(application.cacheDir)
    private val sessionId = settingsStore.sessionId()
    private val nextId = AtomicLong(0L)
    private var lastFrame: ByteArray? = null
    private var recordTimeoutJob: Job? = null
    private var wsReplyTimeoutJob: Job? = null

    private val _config = MutableStateFlow(settingsStore.load())
    val config: StateFlow<ConnectionConfig> = _config.asStateFlow()

    private val _camera = MutableStateFlow(CameraUiState())
    val camera: StateFlow<CameraUiState> = _camera.asStateFlow()

    private val _chat = MutableStateFlow(ChatUiState())
    val chat: StateFlow<ChatUiState> = _chat.asStateFlow()

    private val _memory = MutableStateFlow(MemoryUiState())
    val memory: StateFlow<MemoryUiState> = _memory.asStateFlow()

    private val _settings = MutableStateFlow(SettingsUiState())
    val settings: StateFlow<SettingsUiState> = _settings.asStateFlow()

    private val chatSocket = ChatSocket(
        client = okHttp,
        scope = viewModelScope,
        listener = object : ChatSocket.Listener {
            override fun onState(state: SocketState) {
                if (state == SocketState.DISCONNECTED) {
                    wsReplyTimeoutJob?.cancel()
                    wsReplyTimeoutJob = null
                }
                _chat.update { current ->
                    if (state == SocketState.DISCONNECTED && current.sending) {
                        current.copy(
                            socketState = state,
                            sending = false,
                            error = "WebSocket disconnected.",
                        )
                    } else {
                        current.copy(socketState = state)
                    }
                }
            }

            override fun onHello(heartbeatS: Double) {
                // Heartbeat interval is informational; server heartbeats are displayed by status.
            }

            override fun onReply(reply: ChatReply) {
                appendAssistantReply(reply)
            }

            override fun onError(code: String, message: String) {
                wsReplyTimeoutJob?.cancel()
                wsReplyTimeoutJob = null
                _chat.update {
                    it.copy(
                        sending = false,
                        error = if (code.isBlank()) message else "$code: $message",
                    )
                }
            }
        },
    )

    init {
        chatSocket.connect(_config.value)
        loadChatHistory(silent = true)
        refreshStatusSilently()
    }

    fun sessionId(): String = sessionId

    // ------------------------------------------------------------------ helpers
    private fun messageOf(exc: Throwable): String = when (exc) {
        is ApiException -> exc.message.ifBlank { "Request failed (HTTP ${exc.statusCode})." }
        is IOException -> "Cannot reach the local server (${exc.javaClass.simpleName})."
        else -> exc.message?.take(240)?.ifBlank { null } ?: "Unexpected error (${exc.javaClass.simpleName})."
    }

    private fun appendAssistantReply(reply: ChatReply) {
        wsReplyTimeoutJob?.cancel()
        wsReplyTimeoutJob = null
        val item = ChatItem(
            id = nextId.incrementAndGet(),
            role = "assistant",
            text = reply.text,
            route = reply.route.ifBlank { null },
            latencyMs = reply.latencyMs,
            llmUsed = reply.llmUsed,
            uncertaintyNote = reply.uncertaintyNote,
        )
        _chat.update { it.copy(messages = it.messages + item, sending = false, error = null) }
    }

    // ------------------------------------------------------------------ settings / connection
    /** Drop data tied to the previous server/auth before talking to a different endpoint. */
    private fun resetRemoteState() {
        wsReplyTimeoutJob?.cancel()
        wsReplyTimeoutJob = null
        recordTimeoutJob?.cancel()
        recordTimeoutJob = null
        recorder.cancel()
        player.stop()
        lastFrame = null
        _camera.value = CameraUiState()
        _chat.value = ChatUiState()
        _memory.value = MemoryUiState()
        _settings.update { it.copy(health = null, status = null, error = null) }
    }

    fun saveAndTest(url: String, token: String) {
        val candidate = ConnectionConfig(baseUrl = url.trim(), token = token.trim())
        if (normalizeBaseUrl(candidate.baseUrl).isEmpty()) {
            _settings.update { it.copy(testing = false, error = "Server URL is invalid.") }
            return
        }
        if (!isSecureBaseUrl(candidate.baseUrl)) {
            _settings.update {
                it.copy(testing = false, error = "HTTPS (TLS) is required for the server URL.")
            }
            return
        }
        if (!isLocalBaseUrl(candidate.baseUrl)) {
            _settings.update {
                it.copy(testing = false, error = "Only local/LAN server addresses are allowed.")
            }
            return
        }
        val previous = _config.value
        val endpointChanged = previous.normalizedBaseUrl() != candidate.normalizedBaseUrl() ||
            previous.token.trim() != candidate.token.trim()
        if (endpointChanged) resetRemoteState()
        settingsStore.save(candidate)
        _config.value = candidate
        _settings.update { it.copy(error = null, health = null, status = null) }
        chatSocket.connect(candidate)
        loadChatHistory(silent = true)
        checkConnection()
    }

    fun clearToken() {
        val candidate = _config.value.copy(token = "")
        resetRemoteState()
        settingsStore.clearToken()
        _config.value = candidate
        chatSocket.connect(candidate)
    }

    fun checkConnection() {
        viewModelScope.launch {
            _settings.update { it.copy(testing = true, error = null) }
            val current = _config.value
            try {
                val health = api.health(current)
                val status = api.status(current)
                _settings.update { it.copy(testing = false, health = health, status = status, error = null) }
            } catch (exc: Exception) {
                _settings.update {
                    it.copy(testing = false, health = null, status = null, error = messageOf(exc))
                }
            }
        }
    }

    private fun refreshStatusSilently() {
        viewModelScope.launch {
            val current = _config.value
            try {
                val health = api.health(current)
                val status = api.status(current)
                _settings.update {
                    if (_config.value == current) it.copy(health = health, status = status) else it
                }
            } catch (_: Exception) {
                // Silent: the connection badge and Settings screen surface reachability.
            }
        }
    }

    fun reconnectRealtime() {
        wsReplyTimeoutJob?.cancel()
        wsReplyTimeoutJob = null
        _chat.update { it.copy(error = null, sending = false) }
        chatSocket.connect(_config.value)
    }

    // ------------------------------------------------------------------ camera / OCR / memory save
    fun captureAndRead(jpeg: ByteArray) {
        if (jpeg.isEmpty()) {
            _camera.update { it.copy(error = "Captured image was empty.") }
            return
        }
        lastFrame = jpeg
        _camera.value = CameraUiState(hasFrame = true, busy = true)
        viewModelScope.launch {
            try {
                val result = api.recognizeText(_config.value, jpeg)
                _camera.update {
                    it.copy(
                        busy = false,
                        ocrText = result.text,
                        ocrEngine = result.engine,
                        ocrConfidence = result.confidence,
                        ocrLatencyMs = result.latencyMs,
                        error = null,
                    )
                }
            } catch (exc: Exception) {
                _camera.update { it.copy(busy = false, error = messageOf(exc)) }
            }
        }
    }

    fun saveLastFrame(confidence: Double, description: String) {
        val frame = lastFrame
        if (frame == null) {
            _camera.update { it.copy(error = "Capture a frame before saving.") }
            return
        }
        if (_camera.value.saving) return
        _camera.update { it.copy(saving = true, error = null, savedId = null) }
        viewModelScope.launch {
            try {
                val observation = api.saveObservation(
                    config = _config.value,
                    jpeg = frame,
                    confidence = confidence,
                    description = description,
                )
                _camera.update { it.copy(saving = false, savedId = observation.id) }
                refreshMemory()
            } catch (exc: Exception) {
                _camera.update { it.copy(saving = false, error = messageOf(exc)) }
            }
        }
    }

    // ------------------------------------------------------------------ chat / voice / TTS
    fun setChatInput(value: String) {
        _chat.update { it.copy(input = value.take(4000)) }
    }

    fun sendChat() {
        val state = _chat.value
        val text = state.input.trim()
        if (text.isEmpty() || state.sending) return
        val item = ChatItem(id = nextId.incrementAndGet(), role = "user", text = text)
        _chat.update {
            it.copy(messages = it.messages + item, input = "", sending = true, error = null)
        }
        if (chatSocket.isConnected() && chatSocket.sendChat(text, sessionId)) {
            wsReplyTimeoutJob?.cancel()
            wsReplyTimeoutJob = viewModelScope.launch {
                delay(WS_REPLY_TIMEOUT_MS)
                if (_chat.value.sending) {
                    _chat.update {
                        it.copy(
                            sending = false,
                            error = "Timed out waiting for the server reply.",
                        )
                    }
                }
            }
            return
        }
        val current = _config.value
        viewModelScope.launch {
            try {
                val reply = api.chat(current, text, sessionId)
                appendAssistantReply(reply)
            } catch (exc: Exception) {
                _chat.update { it.copy(sending = false, error = messageOf(exc)) }
            }
        }
    }

    fun loadChatHistory(silent: Boolean = false) {
        viewModelScope.launch {
            try {
                val history = api.getChatSession(_config.value, sessionId)
                if (_chat.value.messages.none { it.role == "user" || it.role == "assistant" }) {
                    val items = history.map { message ->
                        ChatItem(
                            id = nextId.incrementAndGet(),
                            role = message.role,
                            text = message.content,
                            route = message.route,
                            latencyMs = message.latencyMs,
                            llmUsed = message.llmUsed,
                        )
                    }
                    _chat.update { it.copy(messages = items, historyLoaded = true) }
                }
            } catch (exc: Exception) {
                if (!silent) _chat.update { it.copy(error = messageOf(exc)) }
            }
        }
    }

    fun startRecording() {
        if (_chat.value.recording || _chat.value.transcribing) return
        _chat.update { it.copy(recording = true, error = null) }
        viewModelScope.launch {
            try {
                withContext(Dispatchers.IO) { recorder.start() }
                recordTimeoutJob?.cancel()
                recordTimeoutJob = launch {
                    delay(30_000L)
                    if (_chat.value.recording) stopRecordingAndTranscribe()
                }
            } catch (exc: Exception) {
                _chat.update { it.copy(recording = false, error = messageOf(exc)) }
            }
        }
    }

    fun stopRecordingAndTranscribe() {
        if (!_chat.value.recording && !recorder.isRecording()) return
        recordTimeoutJob?.cancel()
        recordTimeoutJob = null
        _chat.update { it.copy(recording = false, transcribing = true, error = null) }
        viewModelScope.launch {
            val wav = withContext(Dispatchers.IO) { recorder.stop() }
            if (wav == null) {
                _chat.update { it.copy(transcribing = false, error = "No audio was recorded.") }
                return@launch
            }
            try {
                val result = api.transcribeAudio(_config.value, wav)
                _chat.update { current ->
                    if (result.text.isBlank()) {
                        current.copy(transcribing = false, error = "No speech was recognized.")
                    } else {
                        current.copy(transcribing = false, input = result.text, error = null)
                    }
                }
            } catch (exc: Exception) {
                _chat.update { it.copy(transcribing = false, error = messageOf(exc)) }
            }
        }
    }

    fun speak(text: String) {
        if (_chat.value.ttsLoading) return
        if (player.isPlaying()) {
            player.stop()
            _chat.update { it.copy(ttsPlaying = false, ttsLoading = false) }
            return
        }
        _chat.update { it.copy(ttsLoading = true, ttsPlaying = false, error = null) }
        viewModelScope.launch {
            try {
                val wav = api.synthesizeSpeech(_config.value, text)
                val started = player.play(wav) {
                    _chat.update { it.copy(ttsPlaying = false) }
                }
                if (started) {
                    _chat.update { it.copy(ttsLoading = false, ttsPlaying = true) }
                } else {
                    _chat.update {
                        it.copy(ttsLoading = false, ttsPlaying = false, error = "Could not play audio.")
                    }
                }
            } catch (exc: Exception) {
                _chat.update {
                    it.copy(ttsLoading = false, ttsPlaying = false, error = messageOf(exc))
                }
            }
        }
    }

    fun stopSpeech() {
        player.stop()
        _chat.update { it.copy(ttsPlaying = false, ttsLoading = false) }
    }

    // ------------------------------------------------------------------ visual memory
    fun refreshMemory() {
        if (_memory.value.loading) return
        _memory.update { it.copy(loading = true, error = null, message = null) }
        viewModelScope.launch {
            val current = _config.value
            try {
                val page = api.listObservations(current, limit = 50)
                val count = try {
                    api.memoryCount(current)
                } catch (_: Exception) {
                    page.total
                }
                _memory.update {
                    it.copy(loading = false, total = count, observations = page.observations)
                }
            } catch (exc: Exception) {
                _memory.update { it.copy(loading = false, error = messageOf(exc)) }
            }
        }
    }

    fun searchMemory(queryText: String) {
        val query = queryText.trim()
        if (query.isEmpty() || _memory.value.loading) return
        _memory.update {
            it.copy(
                loading = true,
                error = null,
                message = null,
                searchResults = null,
                searchNote = null,
                searchUncertain = false,
            )
        }
        viewModelScope.launch {
            try {
                val result = api.searchMemory(_config.value, query)
                _memory.update {
                    it.copy(
                        loading = false,
                        searchResults = result.matches,
                        searchNote = result.note,
                        searchUncertain = result.uncertain,
                    )
                }
            } catch (exc: Exception) {
                _memory.update { it.copy(loading = false, error = messageOf(exc)) }
            }
        }
    }

    fun clearSearch() {
        _memory.update {
            it.copy(searchResults = null, searchNote = null, searchUncertain = false)
        }
    }

    fun deleteObservation(observationId: String) {
        if (_memory.value.deletingId != null) return
        _memory.update { it.copy(deletingId = observationId, error = null, message = null) }
        viewModelScope.launch {
            try {
                val deleted = api.deleteObservation(_config.value, observationId)
                if (!deleted) throw ApiException(404, "not_found", "Observation not found.")
                _memory.update { current ->
                    val filtered = current.observations.filterNot { it.id == observationId }
                    val searchFiltered = current.searchResults?.filterNot { it.id == observationId }
                    current.copy(
                        deletingId = null,
                        observations = filtered,
                        searchResults = searchFiltered,
                        total = (current.total - 1).coerceAtLeast(0),
                        message = "deleted:$observationId",
                    )
                }
            } catch (exc: Exception) {
                _memory.update { it.copy(deletingId = null, error = messageOf(exc)) }
            }
        }
    }

    override fun onCleared() {
        recordTimeoutJob?.cancel()
        wsReplyTimeoutJob?.cancel()
        chatSocket.disconnect()
        recorder.cancel()
        player.stop()
        super.onCleared()
    }

    companion object {
        private const val WS_REPLY_TIMEOUT_MS = 60_000L
    }
}
