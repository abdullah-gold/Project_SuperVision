package com.supervision.ai.data

import kotlinx.coroutines.runBlocking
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
import java.util.Base64

class ApiClientTest {
    private lateinit var server: MockWebServer
    private lateinit var client: ApiClient
    private lateinit var config: ConnectionConfig

    @Before
    fun setUp() {
        server = MockWebServer()
        server.start()
        client = ApiClient(pollIntervalMs = 10L, jobTimeoutMs = 5_000L)
        config = ConnectionConfig(
            baseUrl = server.url("/").toString().trimEnd('/'),
            token = "unit-test-token",
        )
    }

    @After
    fun tearDown() {
        server.shutdown()
    }

    private fun json(body: String, code: Int = 200): MockResponse =
        MockResponse().setResponseCode(code)
            .setHeader("Content-Type", "application/json")
            .setBody(body)

    private suspend fun expectApiError(block: suspend () -> Unit): ApiException {
        try {
            block()
        } catch (exc: ApiException) {
            return exc
        }
        throw AssertionError("Expected ApiException")
    }

    @Test
    fun health_isPublicAndDoesNotSendToken() = runBlocking {
        server.enqueue(
            json("""{"status":"ok","app":"Super Vision AI","version":"0.1.0","environment":"development"}""")
        )
        val health = client.health(config)
        assertEquals("ok", health.status)
        assertEquals("Super Vision AI", health.app)
        assertEquals("0.1.0", health.version)
        assertEquals("development", health.environment)

        val request = server.takeRequest()
        assertEquals("GET", request.method)
        assertEquals("/health", request.path)
        assertNull(request.getHeader("Authorization"))
    }

    @Test
    fun status_parsesDatabaseQueueAndServicesWithBearerAuth() = runBlocking {
        server.enqueue(
            json(
                """
                {
                  "app": "Super Vision AI",
                  "version": "0.1.0",
                  "environment": "development",
                  "uptime_s": 12.5,
                  "database": {
                    "ok": true,
                    "backend": "sqlite",
                    "revision": "0002_audit",
                    "schema_current": true
                  },
                  "queue": {
                    "queued": 1,
                    "running": 0,
                    "submitted_total": 4,
                    "succeeded_total": 3,
                    "failed_total": 1
                  },
                  "services": {
                    "memory": {"instantiated": true},
                    "brain": {"instantiated": false}
                  }
                }
                """.trimIndent()
            )
        )
        val status = client.status(config)
        assertEquals("Super Vision AI", status.app)
        assertEquals(12.5, status.uptimeS, 0.001)
        assertTrue(status.databaseOk)
        assertEquals("sqlite", status.databaseBackend)
        assertEquals("0002_audit", status.databaseRevision)
        assertTrue(status.databaseSchemaCurrent)
        assertEquals(1, status.queueQueued)
        assertEquals(4, status.queueSubmitted)
        assertEquals(3, status.queueSucceeded)
        assertEquals(1, status.queueFailed)
        assertEquals(listOf("memory"), status.servicesInstantiated)

        val request = server.takeRequest()
        assertEquals("/api/v1/status", request.path)
        assertEquals("Bearer unit-test-token", request.getHeader("Authorization"))
    }

    @Test
    fun status_toleratesNullRevisionAndMissingSections() = runBlocking {
        server.enqueue(json("""{"app":"a","version":"v","database":{"ok":false,"revision":null}}"""))
        val status = client.status(config)
        assertFalse(status.databaseOk)
        assertNull(status.databaseRevision)
        assertTrue(status.servicesInstantiated.isEmpty())
    }

    @Test
    fun chat_postsJsonBodyAndParsesReply() = runBlocking {
        server.enqueue(
            json(
                """
                {
                  "text": "উত্তর",
                  "session_id": "android-test",
                  "intent": "general",
                  "route": "llm",
                  "language": "bn",
                  "llm_used": true,
                  "tools_used": [],
                  "uncertainty": {"note": "সীমিত তথ্য"},
                  "latency_ms": 123.0
                }
                """.trimIndent()
            )
        )
        val reply = client.chat(
            config = config,
            text = "হ্যালো",
            sessionId = "android-test",
            visualContext = listOf(
                VisualContextItem(
                    observationId = "obs-1",
                    description = "a chair",
                    confidence = 0.8,
                    source = "android_camera",
                    tags = listOf("camera"),
                )
            ),
        )
        assertEquals("উত্তর", reply.text)
        assertEquals("general", reply.intent)
        assertEquals("llm", reply.route)
        assertTrue(reply.llmUsed)
        assertEquals("সীমিত তথ্য", reply.uncertaintyNote)
        assertEquals(123.0, reply.latencyMs, 0.001)

        val request = server.takeRequest()
        assertEquals("POST", request.method)
        assertEquals("/api/v1/chat", request.path)
        assertEquals("Bearer unit-test-token", request.getHeader("Authorization"))
        val body = JSONObject(request.body.readUtf8())
        assertEquals("হ্যালো", body.getString("text"))
        assertEquals("android-test", body.getString("session_id"))
        val context = body.getJSONArray("visual_context").getJSONObject(0)
        assertEquals("obs-1", context.getString("observation_id"))
        assertEquals("a chair", context.getString("description"))
        assertEquals(0.8, context.getDouble("confidence"), 0.0001)
        assertEquals("android_camera", context.getString("source"))
        assertEquals("camera", context.getJSONArray("tags").getString(0))
    }

    @Test
    fun errorFrom_mapsEnvelopeValidationAndPlainTextResponses() = runBlocking {
        server.enqueue(
            json(
                """{"detail":{"code":"unauthorized","message":"A valid API token is required."}}""",
                code = 401,
            )
        )
        val unauthorized = expectApiError { client.status(config) }
        assertEquals(401, unauthorized.statusCode)
        assertEquals("unauthorized", unauthorized.code)
        assertEquals("A valid API token is required.", unauthorized.message)
        assertFalse(unauthorized.message.contains("unit-test-token"))

        server.enqueue(
            json(
                """{"detail":[{"loc":["body","text"],"msg":"Field required","type":"missing"}]}""",
                code = 422,
            )
        )
        val validation = expectApiError { client.chat(config, "x", "s") }
        assertEquals(422, validation.statusCode)
        assertEquals("validation_error", validation.code)
        assertEquals("Field required", validation.message)

        server.enqueue(MockResponse().setResponseCode(500).setBody("internal error"))
        val plain = expectApiError { client.status(config) }
        assertEquals(500, plain.statusCode)
        assertEquals("http_500", plain.code)
        assertEquals("Request failed with HTTP 500.", plain.message)

        server.enqueue(MockResponse().setResponseCode(200).setBody("not-json"))
        val invalid = expectApiError { client.health(config) }
        assertEquals("invalid_response", invalid.code)
    }

    @Test
    fun recognizeText_submitsMultipartThenPollsJob() = runBlocking {
        server.enqueue(
            json(
                """{"job_id":"job-ocr-1","kind":"ocr","status":"queued","poll_url":"/api/v1/jobs/job-ocr-1"}""",
                code = 202,
            )
        )
        server.enqueue(
            json(
                """
                {
                  "job_id": "job-ocr-1",
                  "kind": "ocr",
                  "status": "succeeded",
                  "result": {
                    "text": "বাংলা লেখা",
                    "engine": "easyocr",
                    "language": "bn+en",
                    "latency_ms": 850.0,
                    "confidence": 0.91
                  }
                }
                """.trimIndent()
            )
        )
        val result = client.recognizeText(config, byteArrayOf(1, 2, 3, 4), language = "bn+en")
        assertEquals("বাংলা লেখা", result.text)
        assertEquals("easyocr", result.engine)
        assertEquals("bn+en", result.language)
        assertEquals(850.0, result.latencyMs, 0.001)
        assertEquals(0.91, result.confidence ?: 0.0, 0.0001)

        val submit = server.takeRequest()
        assertEquals("POST", submit.method)
        assertEquals("/api/v1/ocr", submit.path)
        assertEquals("Bearer unit-test-token", submit.getHeader("Authorization"))
        assertTrue(submit.getHeader("Content-Type").orEmpty().startsWith("multipart/form-data"))
        val multipart = submit.body.readUtf8()
        assertTrue(multipart.contains("name=\"file\"; filename=\"capture.jpg\""))
        assertTrue(multipart.contains("Content-Type: image/jpeg"))
        assertTrue(multipart.contains("name=\"language\""))
        assertTrue(multipart.contains("bn+en"))

        val poll = server.takeRequest()
        assertEquals("GET", poll.method)
        assertEquals("/api/v1/jobs/job-ocr-1", poll.path)
        assertEquals("Bearer unit-test-token", poll.getHeader("Authorization"))
    }

    @Test
    fun awaitJob_mapsFailedJobError() = runBlocking {
        server.enqueue(
            json(
                """{"job_id":"job-fail","kind":"ocr","status":"queued","poll_url":"/api/v1/jobs/job-fail"}""",
                code = 202,
            )
        )
        server.enqueue(
            json(
                """
                {
                  "job_id": "job-fail",
                  "status": "failed",
                  "error": {
                    "code": "engine_unavailable",
                    "message": "OCR engine or model files are not available locally.",
                    "status_code": 503
                  }
                }
                """.trimIndent()
            )
        )
        val error = expectApiError { client.recognizeText(config, byteArrayOf(9)) }
        assertEquals(503, error.statusCode)
        assertEquals("engine_unavailable", error.code)
        assertEquals("OCR engine or model files are not available locally.", error.message)
    }

    @Test
    fun awaitJob_handlesRunningThenSucceeded() = runBlocking {
        server.enqueue(
            json(
                """{"job_id":"job-slow","kind":"ocr","status":"queued","poll_url":"/api/v1/jobs/job-slow"}""",
                code = 202,
            )
        )
        server.enqueue(json("""{"job_id":"job-slow","status":"running"}"""))
        server.enqueue(
            json(
                """
                {"job_id":"job-slow","status":"succeeded",
                 "result":{"text":"ok","engine":"easyocr","language":"en","latency_ms":10.0}}
                """.trimIndent()
            )
        )
        val result = client.recognizeText(config, byteArrayOf(1))
        assertEquals("ok", result.text)
        assertNull(result.confidence)
        assertEquals("/api/v1/ocr", server.takeRequest().path)
        assertEquals("/api/v1/jobs/job-slow", server.takeRequest().path)
        assertEquals("/api/v1/jobs/job-slow", server.takeRequest().path)
    }

    @Test
    fun transcribeAudio_andSynthesizeSpeech_useExpectedContracts() = runBlocking {
        server.enqueue(
            json(
                """{"job_id":"job-asr","kind":"asr","status":"queued","poll_url":"/api/v1/jobs/job-asr"}""",
                code = 202,
            )
        )
        server.enqueue(
            json(
                """
                {"job_id":"job-asr","status":"succeeded",
                 "result":{"text":"আমি কী দেখছি?","engine":"bangla_zipformer",
                           "language":"bn","latency_ms":420.0,"audio_duration_s":2.5,
                           "confidence":0.77}}
                """.trimIndent()
            )
        )
        val asr = client.transcribeAudio(config, byteArrayOf(10, 20, 30), language = "bn")
        assertEquals("আমি কী দেখছি?", asr.text)
        assertEquals("bangla_zipformer", asr.engine)
        assertEquals(2.5, asr.durationS, 0.001)
        assertEquals(0.77, asr.confidence ?: 0.0, 0.0001)
        val asrSubmit = server.takeRequest()
        assertEquals("/api/v1/asr", asrSubmit.path)
        val asrBody = asrSubmit.body.readUtf8()
        assertTrue(asrBody.contains("name=\"file\"; filename=\"voice.wav\""))
        assertTrue(asrBody.contains("Content-Type: audio/wav"))
        assertEquals("/api/v1/jobs/job-asr", server.takeRequest().path)

        val wav = byteArrayOf(82, 73, 70, 70, 1, 2, 3)
        val encoded = Base64.getEncoder().encodeToString(wav)
        server.enqueue(
            json(
                """{"job_id":"job-tts","kind":"tts","status":"queued","poll_url":"/api/v1/jobs/job-tts"}""",
                code = 202,
            )
        )
        server.enqueue(
            json(
                """
                {"job_id":"job-tts","status":"succeeded",
                 "result":{"audio_wav_base64":"$encoded","audio_wav_bytes":${wav.size}}}
                """.trimIndent()
            )
        )
        val audio = client.synthesizeSpeech(config, "উত্তর", language = "bn")
        assertTrue(wav.contentEquals(audio))
        val ttsSubmit = server.takeRequest()
        assertEquals("POST", ttsSubmit.method)
        assertEquals("/api/v1/tts", ttsSubmit.path)
        val ttsBody = JSONObject(ttsSubmit.body.readUtf8())
        assertEquals("উত্তর", ttsBody.getString("text"))
        assertEquals("bn", ttsBody.getString("language"))
        assertEquals("/api/v1/jobs/job-tts", server.takeRequest().path)
    }

    @Test
    fun synthesizeSpeech_rejectsMissingOrInvalidBase64() = runBlocking {
        server.enqueue(
            json("""{"job_id":"job-tts","kind":"tts","status":"queued"}""", code = 202)
        )
        server.enqueue(
            json("""{"job_id":"job-tts","status":"succeeded","result":{"audio_wav_bytes":0}}""")
        )
        val missing = expectApiError { client.synthesizeSpeech(config, "hi") }
        assertEquals("invalid_response", missing.code)

        server.enqueue(
            json("""{"job_id":"job-tts2","kind":"tts","status":"queued"}""", code = 202)
        )
        server.enqueue(
            json("""{"job_id":"job-tts2","status":"succeeded","result":{"audio_wav_base64":"!!!not-base64!!!"}}""")
        )
        val invalid = expectApiError { client.synthesizeSpeech(config, "hi") }
        assertEquals("invalid_response", invalid.code)
    }

    @Test
    fun memoryEndpoints_coverSaveListCountSearchAndDelete() = runBlocking {
        val observationJson = """
            {
              "id": "obs-1",
              "timestamp": "2026-12-31T10:00:00Z",
              "confidence": 0.7,
              "description": "a chair near a table",
              "source": "android_camera",
              "tags": ["camera", "indoor"],
              "width": 640,
              "height": 480,
              "created_at": "2026-12-31T10:00:01Z"
            }
        """.trimIndent()

        server.enqueue(json(observationJson))
        val saved = client.saveObservation(
            config = config,
            jpeg = byteArrayOf(1, 2, 3),
            confidence = 0.7,
            description = "a chair near a table",
        )
        assertEquals("obs-1", saved.id)
        assertEquals(0.7, saved.confidence, 0.0001)
        assertEquals("a chair near a table", saved.description)
        assertEquals(listOf("camera", "indoor"), saved.tags)
        assertEquals(640, saved.width)
        val saveRequest = server.takeRequest()
        assertEquals("POST", saveRequest.method)
        assertEquals("/api/v1/memory/observations", saveRequest.path)
        val saveBody = saveRequest.body.readUtf8()
        assertTrue(saveBody.contains("name=\"file\"; filename=\"observation.jpg\""))
        assertTrue(saveBody.contains("name=\"confirm\""))
        assertTrue(saveBody.contains("true"))
        assertTrue(saveBody.contains("name=\"source\""))
        assertTrue(saveBody.contains("android_camera"))
        assertTrue(saveBody.contains("name=\"tags\""))
        assertTrue(saveBody.contains("camera"))

        server.enqueue(json("""{"observations":[$observationJson],"count":1,"total":2}"""))
        val page = client.listObservations(config, limit = 50)
        assertEquals(2, page.total)
        assertEquals(1, page.observations.size)
        assertEquals("obs-1", page.observations[0].id)
        val listRequest = server.takeRequest()
        assertEquals("/api/v1/memory/observations?limit=50", listRequest.path)
        assertEquals("Bearer unit-test-token", listRequest.getHeader("Authorization"))

        server.enqueue(json("""{"count":2}"""))
        assertEquals(2, client.memoryCount(config))
        assertEquals("/api/v1/memory/stats", server.takeRequest().path)

        server.enqueue(
            json(
                """
                {
                  "query_type": "text",
                  "matches": [
                    {
                      "id": "obs-1",
                      "timestamp": "2026-12-31T10:00:00Z",
                      "confidence": 0.7,
                      "description": "a chair near a table",
                      "source": "android_camera",
                      "tags": ["camera"],
                      "width": 640,
                      "height": 480,
                      "score": 0.42,
                      "low_similarity": false
                    }
                  ],
                  "best_score": 0.42,
                  "match_threshold": 0.2,
                  "uncertain": false,
                  "note": "similarity is a heuristic"
                }
                """.trimIndent()
            )
        )
        val search = client.searchMemory(config, "chair", topK = 5)
        assertFalse(search.uncertain)
        assertEquals(0.2, search.matchThreshold, 0.0001)
        assertEquals(0.42, search.bestScore ?: 0.0, 0.0001)
        assertEquals(1, search.matches.size)
        assertEquals(0.42, search.matches[0].score ?: 0.0, 0.0001)
        assertEquals(false, search.matches[0].lowSimilarity)
        val searchRequest = server.takeRequest()
        assertEquals("POST", searchRequest.method)
        assertEquals("/api/v1/memory/search", searchRequest.path)
        val searchBody = JSONObject(searchRequest.body.readUtf8())
        assertEquals("chair", searchBody.getString("query_text"))
        assertEquals(5, searchBody.getInt("top_k"))

        server.enqueue(json("""{"deleted":true,"observation_id":"obs-1"}"""))
        assertTrue(client.deleteObservation(config, "obs-1"))
        val deleteRequest = server.takeRequest()
        assertEquals("DELETE", deleteRequest.method)
        assertEquals("/api/v1/memory/observations/obs-1?confirm=true", deleteRequest.path)
    }

    @Test
    fun getChatSession_returnsEmptyOn404AndParsesMessages() = runBlocking {
        server.enqueue(
            json("""{"detail":{"code":"session_not_found","message":"Session not found."}}""", code = 404)
        )
        assertTrue(client.getChatSession(config, "android-test").isEmpty())
        assertEquals("/api/v1/chat/sessions/android-test?limit=100", server.takeRequest().path)

        server.enqueue(
            json(
                """
                {
                  "id": "android-test",
                  "messages": [
                    {"id": 1, "role": "user", "content": "হ্যালো", "created_at": "2026-12-31T10:00:00Z",
                     "route": null, "llm_used": false, "latency_ms": null},
                    {"id": 2, "role": "assistant", "content": "উত্তর", "created_at": "2026-12-31T10:00:01Z",
                     "route": "llm", "llm_used": true, "latency_ms": 123.4}
                  ]
                }
                """.trimIndent()
            )
        )
        val history = client.getChatSession(config, "android-test", limit = 100)
        assertEquals(2, history.size)
        assertEquals("user", history[0].role)
        assertEquals("হ্যালো", history[0].content)
        assertNull(history[0].route)
        assertNull(history[0].latencyMs)
        assertEquals("assistant", history[1].role)
        assertEquals("llm", history[1].route)
        assertTrue(history[1].llmUsed)
        assertEquals(123.4, history[1].latencyMs ?: 0.0, 0.001)
    }

    @Test
    fun invalidServerUrlFailsBeforeAnyNetworkCall() = runBlocking {
        val bad = ConnectionConfig("http://192.168.0.10:8000/api", "token")
        val error = expectApiError { client.health(bad) }
        assertEquals("invalid_url", error.code)
        assertEquals(0, server.requestCount)
    }
}
