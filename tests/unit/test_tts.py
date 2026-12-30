from __future__ import annotations

import base64
import io
import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
import soundfile as sf

from backend.core.config import Settings
from backend.tts import (
    CLOUD_PROVIDERS,
    ENGINES,
    TARGET_SR,
    CloudTTSDisabled,
    CloudTTSNotConfigured,
    CloudTTSRequestError,
    InterruptToken,
    TTSInputError,
    TTSResult,
    TTSService,
    audio_stats,
    cloud_language_code,
    concatenate_chunks,
    create_cloud_engine,
    create_engine,
    finalize_audio,
    normalize_tts_text,
    resample_audio,
    split_text_for_tts,
)
from backend.tts.cloud import _decode_cloud_audio

MODELS_TTS = Path("/mnt/supervision-ai/models/tts")


# ---------------------------------------------------------------- text helpers


def test_normalize_and_split_tts_text() -> None:
    assert normalize_tts_text(None) == ""
    assert normalize_tts_text("  আমার\tসামনে\nকী আছে  ") == "আমার সামনে কী আছে"
    sentence = "আপনার সামনে একটি সিঁড়ি আছে। সাবধানে ধীরে চলুন।"
    assert split_text_for_tts(sentence) == [
        "আপনার সামনে একটি সিঁড়ি আছে।",
        "সাবধানে ধীরে চলুন।",
    ]
    assert split_text_for_tts("Door open. Press to close! Ready? Wait; go") == [
        "Door open.",
        "Press to close!",
        "Ready?",
        "Wait;",
        "go",
    ]
    assert split_text_for_tts("   ") == []
    # Second-level clause split, then whitespace, keeping punctuation attached.
    long = "প্রথম অংশ, দ্বিতীয় অংশ, তৃতীয় অংশ এবং কিছু অতিরিক্ত শব্দ এখানে আছে।"
    chunks = split_text_for_tts(long, max_chars=16)
    assert all(len(chunk) <= 16 for chunk in chunks)
    assert " ".join(chunks) == long
    # Over-long single token is hard split to respect the max length.
    hard = split_text_for_tts("abcdefghij", max_chars=8)
    assert hard == ["abcdefgh", "ij"]
    with pytest.raises(ValueError, match="max_chars"):
        split_text_for_tts("x", max_chars=4)


def test_finalize_audio_resample_and_stats() -> None:
    loud = np.array([0.0, 2.0, -2.0, 1.0], dtype=np.float32)
    out = finalize_audio(loud, peak_limit=0.95)
    assert out.dtype == np.float32
    assert float(np.max(np.abs(out))) == pytest.approx(0.95, rel=1e-6)
    quiet = np.array([0.0, 0.1, -0.1], dtype=np.float32)
    assert np.array_equal(finalize_audio(quiet), quiet)
    cleaned = finalize_audio(np.array([np.nan, np.inf, -np.inf, 0.5], dtype=np.float32))
    assert np.all(np.isfinite(cleaned))
    assert float(np.max(np.abs(cleaned))) == pytest.approx(0.5)
    assert finalize_audio(np.zeros((0,), dtype=np.float32)).size == 0

    t = np.arange(22050, dtype=np.float32) / 22050.0
    tone = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    resampled = resample_audio(tone, 22050, TARGET_SR)
    assert resampled.dtype == np.float32
    assert abs(len(resampled) - TARGET_SR) <= 2
    assert np.array_equal(resample_audio(tone, 22050, 22050), tone)

    stats = audio_stats(tone, 22050)
    assert stats["samples"] == 22050
    assert stats["duration_s"] == 1.0
    assert 0.49 < stats["peak"] < 0.51
    assert 0.35 < stats["rms"] < 0.36
    assert stats["clipping_fraction"] == 0.0
    assert 0.0 <= stats["silence_fraction"] < 1.0
    silent = audio_stats(np.zeros(1600, dtype=np.float32), TARGET_SR)
    assert silent["silence_fraction"] == 1.0
    assert silent["rms_dbfs"] == -120.0
    empty = audio_stats(np.zeros(0, dtype=np.float32), 0)
    assert empty["duration_s"] == 0.0 and empty["silence_fraction"] == 1.0


# ---------------------------------------------------------------- registry / service


def test_tts_engine_registry_and_settings(tmp_path: Path) -> None:
    assert set(ENGINES) == {
        "shobdo_voice",
        "piper_bn",
        "piper_en",
        "mms_tts_bn",
        "mms_tts_eng",
    }
    for name in ENGINES:
        engine = create_engine(name)
        assert engine.name == name
        info = engine.info()
        assert info["engine"] == name
        assert "license" in info
    with pytest.raises(ValueError, match="Unknown TTS engine"):
        create_engine("does-not-exist")

    settings = Settings(data_dir=tmp_path, _env_file=None)
    assert settings.tts_models_dir == tmp_path / "models" / "tts"
    assert settings.tts_engine == "shobdo_voice"
    assert settings.tts_language == "bn"
    assert settings.tts_cloud_enabled is False
    assert settings.google_cloud_tts_api_key == ""
    assert settings.azure_tts_region == "" and settings.azure_tts_key == ""


class _FakeEngine:
    name = "fake"

    def __init__(self, *, duration_s: float = 0.2, sample_rate: int = 16000, delay_s: float = 0.0):
        self.duration_s = duration_s
        self.sample_rate = sample_rate
        self.delay_s = delay_s
        self.calls: list[dict[str, Any]] = []
        self.started = threading.Event()

    def synthesize(
        self,
        text: str,
        *,
        voice: str | None = None,
        language: str | None = None,
        speed: float = 1.0,
    ) -> TTSResult:
        self.calls.append({"text": text, "voice": voice, "language": language, "speed": speed})
        self.started.set()
        if self.delay_s:
            time.sleep(self.delay_s)
        n = int(self.duration_s * self.sample_rate)
        n = max(n, 1)
        audio = (0.2 * np.sin(np.linspace(0.0, 6.28, n))).astype(np.float32)
        return TTSResult(
            text=text,
            engine=self.name,
            voice=voice or "fake-voice",
            language=language or "bn",
            sample_rate=self.sample_rate,
            audio=audio,
            latency_ms=1.0,
            meta={"speed": speed},
        )


def test_service_synthesize_and_streaming_chunks() -> None:
    engine = _FakeEngine(duration_s=0.25)
    service = TTSService(engine, max_chunk_chars=20, default_language="bn")
    assert service.max_chunk_chars == 20
    with pytest.raises(ValueError, match="max_chunk_chars"):
        TTSService(engine, max_chunk_chars=4)
    with pytest.raises(ValueError, match="empty"):
        service.synthesize("   ")

    single = service.synthesize("  হ্যালো  ", voice="v1", speed=1.2)
    assert single.text == "হ্যালো" and single.voice == "v1"
    assert single.engine == "fake" and single.meta["speed"] == 1.2
    assert single.audio_duration_s == pytest.approx(0.25)
    assert single.to_dict()["samples"] == len(single.audio)
    assert single.rtf > 0

    engine.calls.clear()
    text = "প্রথম বাক্য এখানে আছে। দ্বিতীয় বাক্যটি একটু লম্বা হয়েছে এখানে। তৃতীয় বাক্য।"
    stream = service.stream(text, voice="v2", language="bn", speed=0.9)
    chunks = list(stream)
    assert len(chunks) >= 3
    assert " ".join(chunk.text for chunk in chunks) == normalize_tts_text(text)
    assert [chunk.index for chunk in chunks] == list(range(len(chunks)))
    assert all(len(call["text"]) <= 20 for call in engine.calls)
    assert all(call["voice"] == "v2" and call["language"] == "bn" and call["speed"] == 0.9 for call in engine.calls)
    assert stream.stats.chunks == len(chunks)
    assert stream.stats.cancelled is False
    assert stream.stats.first_chunk_ms is not None and stream.stats.first_chunk_ms >= 0
    assert stream.stats.audio_duration_s == pytest.approx(0.25 * len(chunks), abs=1e-3)
    assert stream.stats.discarded_after_cancel == 0
    assert chunks[0].to_dict()["index"] == 0
    assert chunks[0].synthesis_ms >= 0 and chunks[0].elapsed_ms >= 0

    audio, sr = concatenate_chunks(chunks)
    assert sr == 16000
    assert len(audio) == sum(len(c.audio) for c in chunks)
    empty_audio, empty_sr = concatenate_chunks([])
    assert empty_audio.size == 0 and empty_sr == 0

    collected = service.synthesize_chunks("এক। দুই।")
    assert len(collected) == 2


def test_streaming_interruption_precancel_and_after_first_chunk() -> None:
    engine = _FakeEngine()
    service = TTSService(engine, max_chunk_chars=20)
    text = "One sentence. Two sentence. Three sentence."

    precancelled = service.stream(text)
    precancelled.cancel()
    assert list(precancelled) == []
    assert precancelled.stats.cancelled is True
    assert precancelled.stats.chunks == 0
    assert precancelled.stats.cancel_latency_ms is not None
    assert engine.calls == []

    token = InterruptToken()
    assert token.is_cancelled() is False and token.cancelled is False
    stream = service.stream(text, token=token)
    received = []
    for chunk in stream:
        received.append(chunk)
        stream.cancel()
        stream.cancel()  # idempotent
        assert token.cancelled is True
    assert len(received) == 1
    assert len(engine.calls) == 1
    assert stream.stats.chunks == 1
    assert stream.stats.cancelled is True
    assert stream.stats.discarded_after_cancel == 0
    assert stream.stats.cancel_latency_ms is not None and stream.stats.cancel_latency_ms >= 0


def test_streaming_interruption_discards_in_flight_chunk() -> None:
    engine = _FakeEngine(duration_s=0.2, delay_s=0.15)
    service = TTSService(engine, max_chunk_chars=200)
    stream = service.stream("একটিমাত্র লম্বা বাক্য যেটি synthesize হতে সময় নেবে।")
    chunks: list[Any] = []
    error: list[BaseException] = []

    def consume() -> None:
        try:
            chunks.extend(stream)
        except Exception as exc:  # noqa: BLE001 - pragma: no cover - surfaced in assertion
            error.append(exc)

    worker = threading.Thread(target=consume, daemon=True)
    worker.start()
    assert engine.started.wait(timeout=2.0)
    cancel_t0 = time.perf_counter()
    stream.cancel()
    worker.join(timeout=3.0)
    wall_ms = (time.perf_counter() - cancel_t0) * 1000.0
    assert not worker.is_alive()
    assert not error
    assert chunks == []
    assert stream.stats.chunks == 0
    assert stream.stats.cancelled is True
    assert stream.stats.discarded_after_cancel == 1
    assert stream.stats.cancel_latency_ms is not None
    assert stream.stats.cancel_latency_ms >= 20.0
    assert wall_ms >= 20.0
    assert len(engine.calls) == 1


# ---------------------------------------------------------------- cloud guard rails


def _forbidden_client() -> tuple[httpx.Client, dict[str, int]]:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        calls["count"] += 1
        raise AssertionError("network call attempted")

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def _wav_bytes(seconds: float = 0.5, sample_rate: int = TARGET_SR) -> bytes:
    t = np.arange(int(seconds * sample_rate), dtype=np.float32) / sample_rate
    tone = 0.4 * np.sin(2 * np.pi * 440.0 * t)
    buffer = io.BytesIO()
    sf.write(buffer, tone, sample_rate, format="WAV", subtype="PCM_16")
    return buffer.getvalue()


def test_tts_cloud_disabled_by_default_and_never_calls_network() -> None:
    assert set(CLOUD_PROVIDERS) == {"google_cloud_tts", "azure_tts"}
    assert cloud_language_code("bn") == "bn-IN"
    assert cloud_language_code("bn-BD") == "bn-BD"
    assert cloud_language_code("en") == "en-US"
    assert cloud_language_code("bn+en") == "bn-IN"
    assert cloud_language_code("unknown") == "bn-IN"
    client, calls = _forbidden_client()

    settings = Settings(google_cloud_tts_api_key="test-key", tts_cloud_enabled=False, _env_file=None)
    assert settings.tts_cloud_enabled is False
    engine = create_cloud_engine("google_cloud_tts", settings=settings, client=client)
    info = engine.info()
    assert info["cloud"] is True and info["enabled"] is False and info["configured"] is True
    with pytest.raises(CloudTTSDisabled):
        engine.synthesize("হ্যালো")

    settings = Settings(tts_cloud_enabled=True, google_cloud_tts_api_key="", _env_file=None)
    engine = create_cloud_engine("google_cloud_tts", settings=settings, client=client)
    with pytest.raises(CloudTTSNotConfigured, match="GOOGLE_CLOUD_TTS"):
        engine.synthesize("হ্যালো")

    settings = Settings(
        tts_cloud_enabled=True,
        azure_tts_region="invalid region!",
        azure_tts_key="k",
        _env_file=None,
    )
    engine = create_cloud_engine("azure_tts", settings=settings, client=client)
    with pytest.raises(CloudTTSNotConfigured, match="AZURE_TTS_REGION"):
        engine.synthesize("হ্যালো")
    assert calls["count"] == 0
    with pytest.raises(ValueError, match="Unknown cloud TTS provider"):
        create_cloud_engine("other", settings=settings, client=client)


def test_decode_cloud_audio_accepts_wav_and_raw_pcm16() -> None:
    wav = _wav_bytes(seconds=0.25, sample_rate=22050)
    audio, sr = _decode_cloud_audio(wav, TARGET_SR)
    assert sr == TARGET_SR
    assert len(audio) == pytest.approx(int(0.25 * TARGET_SR), abs=30)
    assert float(np.max(np.abs(audio))) <= 0.951

    pcm = (np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float32) * 32767.0).astype("<i2").tobytes()
    raw, raw_sr = _decode_cloud_audio(pcm, 16000)
    assert raw_sr == 16000
    assert raw.tolist() == pytest.approx([0.0, 0.5, -0.5, 0.25], abs=1e-4)
    with pytest.raises(CloudTTSRequestError):
        _decode_cloud_audio(b"", TARGET_SR)
    with pytest.raises(CloudTTSRequestError):
        _decode_cloud_audio(b"abc", TARGET_SR)
    with pytest.raises(CloudTTSRequestError):
        _decode_cloud_audio(b"RIFFnotawav", TARGET_SR)


def test_google_cloud_tts_adapter_parses_mocked_response() -> None:
    captured: dict[str, object] = {}
    wav = _wav_bytes(seconds=0.5, sample_rate=TARGET_SR)

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured["key"] = request.url.params.get("key")
        captured["payload"] = payload
        return httpx.Response(
            200,
            json={"audioContent": base64.b64encode(wav).decode("ascii")},
        )

    settings = Settings(
        tts_cloud_enabled=True,
        google_cloud_tts_api_key="test-key",
        _env_file=None,
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    engine = create_cloud_engine("google", settings=settings, client=client, language="bn")
    result = engine.synthesize("হ্যালো বিশ্ব", voice="bn-IN-Wavenet-A", speed=1.25)
    assert result.engine == "google_cloud_tts"
    assert result.sample_rate == TARGET_SR
    assert result.audio_duration_s == pytest.approx(0.5, abs=0.01)
    assert result.meta["cloud"] is True and result.meta["billed_call"] is True
    assert result.meta["encoding"] == "LINEAR16"
    assert result.voice == "bn-IN-Wavenet-A"
    payload = captured["payload"]
    assert isinstance(payload, dict)
    assert captured["key"] == "test-key"
    assert payload["input"]["text"] == "হ্যালো বিশ্ব"
    assert payload["voice"]["languageCode"] == "bn-IN"
    assert payload["voice"]["name"] == "bn-IN-Wavenet-A"
    assert payload["audioConfig"]["audioEncoding"] == "LINEAR16"
    assert payload["audioConfig"]["sampleRateHertz"] == TARGET_SR
    assert payload["audioConfig"]["speakingRate"] == 1.25


def test_cloud_tts_errors_do_not_leak_api_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    settings = Settings(
        tts_cloud_enabled=True,
        google_cloud_tts_api_key="secret-key-123",
        _env_file=None,
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    engine = create_cloud_engine("google_cloud_tts", settings=settings, client=client)
    with pytest.raises(CloudTTSRequestError) as excinfo:
        engine.synthesize("hello")
    assert "secret-key-123" not in str(excinfo.value)
    assert "googleapis" not in str(excinfo.value)

    def empty_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={})

    engine = create_cloud_engine(
        "google_cloud_tts",
        settings=settings,
        client=httpx.Client(transport=httpx.MockTransport(empty_handler)),
    )
    with pytest.raises(CloudTTSRequestError, match="audioContent"):
        engine.synthesize("hello")


def test_azure_tts_adapter_parses_mocked_response() -> None:
    captured: dict[str, object] = {}
    wav = _wav_bytes(seconds=0.5, sample_rate=TARGET_SR)

    def handler(request: httpx.Request) -> httpx.Response:
        captured["host"] = request.url.host
        captured["path"] = request.url.path
        captured["key"] = request.headers.get("Ocp-Apim-Subscription-Key")
        captured["content_type"] = request.headers.get("Content-Type")
        captured["format"] = request.headers.get("X-Microsoft-OutputFormat")
        captured["body"] = request.content.decode("utf-8")
        return httpx.Response(200, content=wav)

    settings = Settings(
        tts_cloud_enabled=True,
        azure_tts_region="southeastasia",
        azure_tts_key="azure-key",
        _env_file=None,
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    engine = create_cloud_engine("azure", settings=settings, client=client, language="bn")
    result = engine.synthesize("হ্যালো <world>", speed=0.75)
    assert result.engine == "azure_tts"
    assert result.voice == "bn-IN-TanishaaNeural"
    assert result.sample_rate == TARGET_SR
    assert result.audio_duration_s == pytest.approx(0.5, abs=0.01)
    assert result.meta["format"] == "riff-16khz-16bit-mono-pcm"
    assert captured["host"] == "southeastasia.tts.speech.microsoft.com"
    assert captured["path"] == "/cognitiveservices/v1"
    assert captured["key"] == "azure-key"
    assert "application/ssml+xml" in str(captured["content_type"])
    assert captured["format"] == "riff-16khz-16bit-mono-pcm"
    body = str(captured["body"])
    assert "xml:lang='bn-IN'" in body
    assert "name='bn-IN-TanishaaNeural'" in body
    assert "rate='-25%'" in body
    assert "হ্যালো &lt;world&gt;" in body


# ---------------------------------------------------------------- local engine smokes


def test_shobdo_voice_engine_smoke() -> None:
    model = MODELS_TTS / "shobdo/upstream/web/models/shobdo-voice-v2-pro-int8.onnx"
    if not model.is_file():
        pytest.skip("Shobdo Voice v2 Pro model not present")
    engine = create_engine("shobdo_voice", threads=2)
    info = engine.info()
    assert "bd_female" in info["voices"] and info["native_sample_rate"] == 24000
    result = engine.synthesize("আমার সামনে কী আছে", voice="bd_female")
    assert result.engine == "shobdo_voice"
    assert result.voice == "bd_female"
    assert result.sample_rate == 24000
    assert result.audio.size > 8000
    assert float(np.max(np.abs(result.audio))) <= 0.951
    assert result.audio_duration_s > 0.5
    assert result.latency_ms >= 0
    assert "bd_female" in engine.voices()
    with pytest.raises(ValueError, match="Unknown Shobdo Voice voice"):
        engine.synthesize("হ্যালো", voice="nope")


def test_piper_bn_and_en_engine_smoke() -> None:
    bn_dir = MODELS_TTS / "piper/bn_BD-google-medium"
    if not (bn_dir / "bn_BD-google-medium.onnx").is_file():
        pytest.skip("Piper Bengali voice not present")
    engine = create_engine("piper_bn")
    info = engine.info()
    assert info["engine"] == "piper_bn" and info["model_file_mb"] > 1
    result = engine.synthesize("আমার সামনে কী আছে", voice="bn_BD-google-medium:speaker6")
    assert result.engine == "piper_bn"
    assert result.voice == "bn_BD-google-medium:speaker6"
    assert result.sample_rate == 22050
    assert result.meta["speaker_id"] == 6
    assert result.audio.size > 8000
    assert float(np.max(np.abs(result.audio))) <= 0.951
    assert result.latency_ms >= 0
    assert len(engine.voices()) == 16
    with pytest.raises(ValueError, match="Invalid Piper voice id"):
        engine.synthesize("হ্যালো", voice="bn_BD-google-medium:speakerx")
    with pytest.raises(ValueError, match="Unknown voice"):
        engine.synthesize("হ্যালো", voice="nope")
    with pytest.raises(ValueError, match="speed"):
        engine.synthesize("হ্যালো", speed=3.0)

    if (MODELS_TTS / "piper/en_US-lessac-medium.onnx").is_file():
        en_engine = create_engine("piper_en")
        en_result = en_engine.synthesize("Push to Open")
        assert en_result.engine == "piper_en"
        assert en_result.sample_rate == 22050
        assert en_result.audio.size > 4000


def test_mms_tts_engine_smoke_and_script_error() -> None:
    bn_dir = MODELS_TTS / "mms_tts_ben"
    if not (bn_dir / "model.safetensors").is_file():
        pytest.skip("MMS-TTS Bengali model not present")
    engine = create_engine("mms_tts_bn", seed=0)
    info = engine.info()
    assert info["engine"] == "mms_tts_bn" and info["native_sample_rate"] == 16000
    result = engine.synthesize("আমার সামনে কী আছে")
    assert result.engine == "mms_tts_bn"
    assert result.voice == "default"
    assert result.sample_rate == 16000
    assert result.audio.size > 8000
    assert float(np.max(np.abs(result.audio))) <= 0.951
    assert result.audio_duration_s > 0.5
    repeat = engine.synthesize("আমার সামনে কী আছে")
    assert np.allclose(result.audio, repeat.audio, atol=1e-5)
    with pytest.raises(TTSInputError, match="cannot synthesize"):
        engine.synthesize("Push to Open")

    en_dir = MODELS_TTS / "mms_tts_eng"
    if (en_dir / "model.safetensors").is_file():
        en_engine = create_engine("mms_tts_eng", seed=0)
        en_result = en_engine.synthesize("Push to Open")
        assert en_result.engine == "mms_tts_eng"
        assert en_result.sample_rate == 16000
        assert en_result.audio.size > 4000
        with pytest.raises(TTSInputError, match="cannot synthesize"):
            en_engine.synthesize("আমার সামনে কী আছে")
