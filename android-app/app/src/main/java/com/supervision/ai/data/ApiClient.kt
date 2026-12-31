package com.supervision.ai.data

import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.MultipartBody
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.util.Base64
import java.util.concurrent.TimeUnit

/**
 * REST client for the local Super Vision AI server.
 *
 * All calls are plain HTTP(S) to the configured local PC server; no cloud endpoint is
 * ever contacted. The bearer token is added only as an HTTP header and is never logged
 * or placed in URLs. Blocking OkHttp calls run on [Dispatchers.IO].
 */
class ApiClient(
    private val client: OkHttpClient = defaultClient(),
    private val pollIntervalMs: Long = 350L,
    private val jobTimeoutMs: Long = 180_000L,
) {
    private suspend fun <T> io(block: suspend () -> T): T = withContext(Dispatchers.IO) { block() }

    private fun requireBase(config: ConnectionConfig): String {
        val base = config.normalizedBaseUrl()
        if (base.isEmpty()) {
            throw ApiException(0, "invalid_url", "Server URL is invalid.")
        }
        return base
    }

    private fun requestBuilder(
        config: ConnectionConfig,
        path: String,
        authenticated: Boolean = true,
    ): Request.Builder {
        val builder = Request.Builder()
            .url(requireBase(config) + path)
            .header("Accept", "application/json")
        if (authenticated && config.token.isNotBlank()) {
            builder.header("Authorization", "Bearer ${config.token.trim()}")
        }
        return builder
    }

    private fun execute(request: Request): JSONObject {
        client.newCall(request).execute().use { response ->
            val raw = response.body?.string().orEmpty()
            if (!response.isSuccessful) {
                throw errorFrom(response.code, raw)
            }
            if (raw.isBlank()) return JSONObject()
            return try {
                JSONObject(raw)
            } catch (_: Exception) {
                throw ApiException(response.code, "invalid_response", "Server returned invalid JSON.")
            }
        }
    }

    private suspend fun submitAndAwait(config: ConnectionConfig, request: Request): JSONObject {
        val submitted = execute(request)
        val jobId = submitted.optString("job_id", "")
        if (jobId.isBlank()) {
            throw ApiException(500, "invalid_response", "Server did not return a job id.")
        }
        return awaitJob(config, jobId)
    }

    private suspend fun awaitJob(config: ConnectionConfig, jobId: String): JSONObject {
        val deadlineNanos = System.nanoTime() + jobTimeoutMs * 1_000_000L
        var waitMs = pollIntervalMs
        while (true) {
            val request = requestBuilder(config, "/api/v1/jobs/$jobId").get().build()
            val job = execute(request)
            when (val status = job.optString("status")) {
                "succeeded" -> {
                    val result = job.opt("result")
                    if (result is JSONObject) return result
                    throw ApiException(500, "invalid_response", "Job succeeded without a result.")
                }
                "failed", "cancelled", "expired" -> {
                    val error = job.optJSONObject("error")
                    val code = if (error != null && !error.isNull("code")) {
                        error.optString("code", "job_$status")
                    } else {
                        "job_$status"
                    }
                    val message = if (error != null && !error.isNull("message")) {
                        error.optString("message", "Job $status.")
                    } else {
                        "Job $status."
                    }
                    val statusCode = error?.optInt("status_code", 500) ?: 500
                    throw ApiException(statusCode, code, message)
                }
            }
            if (System.nanoTime() > deadlineNanos) {
                throw ApiException(504, "timeout", "Job did not finish in time.")
            }
            delay(waitMs)
            waitMs = (waitMs + 150L).coerceAtMost(1000L)
        }
    }

    // ------------------------------------------------------------------ system
    suspend fun health(config: ConnectionConfig): HealthInfo = io {
        val obj = execute(requestBuilder(config, "/health", authenticated = false).get().build())
        HealthInfo(
            status = obj.optString("status", ""),
            app = obj.optString("app", ""),
            version = obj.optString("version", ""),
            environment = obj.optString("environment", ""),
        )
    }

    suspend fun status(config: ConnectionConfig): ServerStatus = io {
        val obj = execute(requestBuilder(config, "/api/v1/status").get().build())
        val database = obj.optJSONObject("database") ?: JSONObject()
        val queue = obj.optJSONObject("queue") ?: JSONObject()
        val services = obj.optJSONObject("services") ?: JSONObject()
        val loaded = mutableListOf<String>()
        val keys = services.keys()
        while (keys.hasNext()) {
            val key = keys.next()
            val child = services.optJSONObject(key)
            if (child?.optBoolean("instantiated", false) == true) loaded.add(key)
        }
        ServerStatus(
            app = obj.optString("app", ""),
            version = obj.optString("version", ""),
            environment = obj.optString("environment", ""),
            uptimeS = obj.optDouble("uptime_s", 0.0),
            databaseOk = database.optBoolean("ok", false),
            databaseBackend = database.optString("backend", "unknown"),
            databaseRevision = if (database.isNull("revision")) null else database.optString("revision"),
            databaseSchemaCurrent = database.optBoolean("schema_current", false),
            queueQueued = queue.optInt("queued", 0),
            queueRunning = queue.optInt("running", 0),
            queueSubmitted = queue.optInt("submitted_total", 0),
            queueSucceeded = queue.optInt("succeeded_total", 0),
            queueFailed = queue.optInt("failed_total", 0),
            servicesInstantiated = loaded,
        )
    }

    // ------------------------------------------------------------------ chat
    suspend fun chat(
        config: ConnectionConfig,
        text: String,
        sessionId: String,
        visualContext: List<VisualContextItem> = emptyList(),
    ): ChatReply = io {
        val payload = JSONObject()
            .put("text", text)
            .put("session_id", sessionId)
        if (visualContext.isNotEmpty()) {
            val items = JSONArray()
            visualContext.forEach { item ->
                val entry = JSONObject()
                    .put("observation_id", item.observationId)
                    .put("description", item.description)
                    .put("confidence", item.confidence)
                if (!item.source.isNullOrBlank()) entry.put("source", item.source)
                if (item.tags.isNotEmpty()) entry.put("tags", JSONArray(item.tags))
                items.put(entry)
            }
            payload.put("visual_context", items)
        }
        val request = requestBuilder(config, "/api/v1/chat")
            .post(payload.toString().toRequestBody(JSON_MEDIA))
            .build()
        ChatReply.fromJson(execute(request))
    }

    suspend fun getChatSession(
        config: ConnectionConfig,
        sessionId: String,
        limit: Int = 100,
    ): List<ChatHistoryMessage> = io {
        val request = requestBuilder(config, "/api/v1/chat/sessions/$sessionId?limit=$limit")
            .get()
            .build()
        val obj = try {
            execute(request)
        } catch (exc: ApiException) {
            if (exc.statusCode == 404) return@io emptyList()
            throw exc
        }
        val messages = obj.optJSONArray("messages") ?: return@io emptyList()
        val parsed = mutableListOf<ChatHistoryMessage>()
        for (index in 0 until messages.length()) {
            val item = messages.optJSONObject(index) ?: continue
            parsed.add(
                ChatHistoryMessage(
                    id = item.optLong("id", 0L),
                    role = item.optString("role", "assistant"),
                    content = item.optString("content", ""),
                    createdAt = if (item.isNull("created_at")) null else item.optString("created_at"),
                    route = if (item.isNull("route")) null else item.optString("route"),
                    latencyMs = if (item.has("latency_ms") && !item.isNull("latency_ms")) {
                        item.optDouble("latency_ms")
                    } else {
                        null
                    },
                    llmUsed = item.optBoolean("llm_used", false),
                )
            )
        }
        parsed
    }

    // ------------------------------------------------------------------ OCR / ASR / TTS
    suspend fun recognizeText(
        config: ConnectionConfig,
        jpeg: ByteArray,
        language: String? = null,
    ): OcrResult = io {
        val bodyBuilder = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("file", "capture.jpg", jpeg.toRequestBody(JPEG_MEDIA))
        if (!language.isNullOrBlank()) bodyBuilder.addFormDataPart("language", language)
        val request = requestBuilder(config, "/api/v1/ocr").post(bodyBuilder.build()).build()
        val result = submitAndAwait(config, request)
        OcrResult(
            text = result.optString("text", ""),
            engine = result.optString("engine", ""),
            language = result.optString("language", ""),
            latencyMs = result.optDouble("latency_ms", 0.0).takeUnless { it.isNaN() } ?: 0.0,
            confidence = result.optDoubleOrNull("confidence"),
        )
    }

    suspend fun transcribeAudio(
        config: ConnectionConfig,
        wav: ByteArray,
        language: String? = null,
    ): AsrResult = io {
        val bodyBuilder = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("file", "voice.wav", wav.toRequestBody(WAV_MEDIA))
        if (!language.isNullOrBlank()) bodyBuilder.addFormDataPart("language", language)
        val request = requestBuilder(config, "/api/v1/asr").post(bodyBuilder.build()).build()
        val result = submitAndAwait(config, request)
        AsrResult(
            text = result.optString("text", ""),
            engine = result.optString("engine", ""),
            language = result.optString("language", ""),
            latencyMs = result.optDouble("latency_ms", 0.0).takeUnless { it.isNaN() } ?: 0.0,
            durationS = result.optDouble("audio_duration_s", 0.0).takeUnless { it.isNaN() } ?: 0.0,
            confidence = result.optDoubleOrNull("confidence"),
        )
    }

    suspend fun synthesizeSpeech(
        config: ConnectionConfig,
        text: String,
        language: String? = null,
    ): ByteArray = io {
        val payload = JSONObject().put("text", text)
        if (!language.isNullOrBlank()) payload.put("language", language)
        val request = requestBuilder(config, "/api/v1/tts")
            .post(payload.toString().toRequestBody(JSON_MEDIA))
            .build()
        val result = submitAndAwait(config, request)
        val encoded = result.optString("audio_wav_base64", "")
        if (encoded.isBlank()) {
            throw ApiException(500, "invalid_response", "Server returned no audio.")
        }
        try {
            Base64.getDecoder().decode(encoded)
        } catch (_: IllegalArgumentException) {
            throw ApiException(500, "invalid_response", "Server returned invalid audio data.")
        }
    }

    // ------------------------------------------------------------------ visual memory
    suspend fun saveObservation(
        config: ConnectionConfig,
        jpeg: ByteArray,
        confidence: Double,
        description: String? = null,
        tags: List<String> = listOf("camera"),
    ): Observation = io {
        val bodyBuilder = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart("file", "observation.jpg", jpeg.toRequestBody(JPEG_MEDIA))
            .addFormDataPart("confidence", confidence.coerceIn(0.0, 1.0).toString())
            .addFormDataPart("confirm", "true")
            .addFormDataPart("source", "android_camera")
        if (!description.isNullOrBlank()) {
            bodyBuilder.addFormDataPart("description", description.trim().take(1000))
        }
        if (tags.isNotEmpty()) {
            bodyBuilder.addFormDataPart("tags", tags.joinToString(","))
        }
        val request = requestBuilder(config, "/api/v1/memory/observations")
            .post(bodyBuilder.build())
            .build()
        parseObservation(execute(request))
    }

    suspend fun listObservations(
        config: ConnectionConfig,
        limit: Int = 50,
    ): ObservationPage = io {
        val url = (requireBase(config) + "/api/v1/memory/observations")
            .toHttpUrlOrNull()
            ?.newBuilder()
            ?.addQueryParameter("limit", limit.coerceIn(1, 100).toString())
            ?.build()
            ?: throw ApiException(0, "invalid_url", "Server URL is invalid.")
        val request = Request.Builder()
            .url(url)
            .header("Accept", "application/json")
            .apply {
                if (config.token.isNotBlank()) header("Authorization", "Bearer ${config.token.trim()}")
            }
            .get()
            .build()
        val obj = execute(request)
        val array = obj.optJSONArray("observations") ?: JSONArray()
        val observations = mutableListOf<Observation>()
        for (index in 0 until array.length()) {
            array.optJSONObject(index)?.let { observations.add(parseObservation(it)) }
        }
        ObservationPage(observations = observations, total = obj.optInt("total", observations.size))
    }

    suspend fun memoryCount(config: ConnectionConfig): Int = io {
        val obj = execute(requestBuilder(config, "/api/v1/memory/stats").get().build())
        obj.optInt("count", 0)
    }

    suspend fun deleteObservation(config: ConnectionConfig, observationId: String): Boolean = io {
        val request = requestBuilder(
            config,
            "/api/v1/memory/observations/$observationId?confirm=true",
        ).delete().build()
        execute(request).optBoolean("deleted", false)
    }

    suspend fun searchMemory(
        config: ConnectionConfig,
        queryText: String,
        topK: Int = 10,
    ): MemorySearchResult = io {
        val payload = JSONObject()
            .put("query_text", queryText)
            .put("top_k", topK.coerceIn(1, 100))
        val request = requestBuilder(config, "/api/v1/memory/search")
            .post(payload.toString().toRequestBody(JSON_MEDIA))
            .build()
        val obj = execute(request)
        val array = obj.optJSONArray("matches") ?: JSONArray()
        val matches = mutableListOf<Observation>()
        for (index in 0 until array.length()) {
            array.optJSONObject(index)?.let { matches.add(parseObservation(it)) }
        }
        MemorySearchResult(
            matches = matches,
            matchThreshold = obj.optDouble("match_threshold", 0.0).takeUnless { it.isNaN() } ?: 0.0,
            uncertain = obj.optBoolean("uncertain", false),
            note = obj.optString("note", ""),
            bestScore = obj.optDoubleOrNull("best_score"),
        )
    }

    private fun parseObservation(obj: JSONObject): Observation {
        val tags = mutableListOf<String>()
        obj.optJSONArray("tags")?.let { array ->
            for (index in 0 until array.length()) {
                val tag = array.optString(index)
                if (tag.isNotBlank()) tags.add(tag)
            }
        }
        val description = if (obj.isNull("description")) {
            null
        } else {
            obj.optString("description", "").ifBlank { null }
        }
        return Observation(
            id = obj.optString("id", ""),
            timestamp = obj.optString("timestamp", ""),
            confidence = obj.optDouble("confidence", 0.0).takeUnless { it.isNaN() } ?: 0.0,
            description = description,
            source = if (obj.isNull("source")) null else obj.optString("source", "").ifBlank { null },
            tags = tags,
            width = obj.optInt("width", 0),
            height = obj.optInt("height", 0),
            createdAt = if (obj.isNull("created_at")) null else obj.optString("created_at"),
            score = obj.optDoubleOrNull("score"),
            lowSimilarity = if (obj.has("low_similarity") && !obj.isNull("low_similarity")) {
                obj.optBoolean("low_similarity")
            } else {
                null
            },
        )
    }

    companion object {
        private val JSON_MEDIA = "application/json; charset=utf-8".toMediaType()
        private val JPEG_MEDIA = "image/jpeg".toMediaType()
        private val WAV_MEDIA = "audio/wav".toMediaType()

        fun defaultClient(): OkHttpClient = OkHttpClient.Builder()
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(200, TimeUnit.SECONDS)
            .writeTimeout(60, TimeUnit.SECONDS)
            .pingInterval(15, TimeUnit.SECONDS)
            .retryOnConnectionFailure(true)
            .build()

        /** Extract a concise error message from FastAPI's error envelope without echoing secrets. */
        fun errorFrom(statusCode: Int, rawBody: String): ApiException {
            val parsed = try {
                JSONObject(rawBody)
            } catch (_: Exception) {
                null
            }
            val detail = parsed?.opt("detail")
            when (detail) {
                is JSONObject -> {
                    val code = detail.optString("code", "http_$statusCode")
                    val message = detail.optString("message", "Request failed with HTTP $statusCode.")
                    return ApiException(statusCode, code.ifBlank { "http_$statusCode" }, message)
                }
                is JSONArray -> {
                    val first = detail.optJSONObject(0)
                    val message = first?.optString("msg", "Invalid request.") ?: "Invalid request."
                    return ApiException(statusCode, "validation_error", message)
                }
                is String -> {
                    if (detail.isNotBlank()) return ApiException(statusCode, "http_$statusCode", detail)
                }
            }
            return ApiException(
                statusCode,
                "http_$statusCode",
                "Request failed with HTTP $statusCode.",
            )
        }
    }
}

private fun JSONObject.optDoubleOrNull(name: String): Double? {
    if (!has(name) || isNull(name)) return null
    val value = optDouble(name, Double.NaN)
    return if (value.isNaN()) null else value
}
