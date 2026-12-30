from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
import soundfile as sf

from backend.asr import (
    CLOUD_PROVIDERS,
    CORRUPTIONS,
    TARGET_SR,
    ASRResult,
    CloudASRDisabled,
    CloudASRNotConfigured,
    CloudASRRequestError,
    add_white_noise,
    audio_summary,
    char_error_rate,
    corrupt_audio,
    create_cloud_engine,
    duration_s,
    evaluate_asr_pairs,
    levenshtein,
    load_audio,
    normalize_asr_text,
    resample_audio,
    rms_dbfs,
    split_long_audio,
    telephony_filter,
    word_edit_counts,
    word_error_rate,
)
from backend.asr.engines import ENGINES, create_engine
from backend.asr.engines.shobdo_ear import ctc_greedy_decode, ctc_prefix_beam_decode
from backend.core.config import Settings

DATASETS_ROOT = Path("/mnt/supervision-ai/datasets")
MIXED_MANIFEST = DATASETS_ROOT / "speech/synthetic_mixed_tts/manifests/manifest.jsonl"
MODELS_ASR = Path("/mnt/supervision-ai/models/asr")


def _mixed_clip(index: int = 0):
    if not MIXED_MANIFEST.is_file():
        pytest.skip("synthetic_mixed_tts dataset not generated")
    rows = [
        json.loads(line)
        for line in MIXED_MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    audio, sr = load_audio(DATASETS_ROOT / rows[index]["path"])
    return audio, sr, rows[index]["text"]


# ---------------------------------------------------------------- text / metrics


def test_normalize_asr_text_bengali_and_english() -> None:
    assert normalize_asr_text("  Hello\t WORLD\n") == "hello world"
    # Decomposed ড/ঢ/য + nukta canonicalise to the precomposed code points U+09DC/DD/DF.
    assert normalize_asr_text("\u09a1\u09bc\u09a2\u09bc\u09af\u09bc") == "\u09dc\u09dd\u09df"
    # Zero-width joiner/non-joiner/BOM/soft hyphen are removed.
    assert normalize_asr_text("কোথাও\u200d\u200c\u200b\u00ad যাই") == "কোথাও যাই"
    # Unicode punctuation and symbols are deleted, not replaced with spaces.
    assert normalize_asr_text("রাজধানী।") == "রাজধানী"
    assert normalize_asr_text("don't stop!") == "dont stop"
    assert normalize_asr_text("৳৫০০ টাকা") == "৫০০ টাকা"
    assert normalize_asr_text("Wi-Fi, 100%") == "wifi 100"
    assert normalize_asr_text(None) == ""
    assert normalize_asr_text("") == ""
    # Optional switches.
    assert normalize_asr_text("Hello।  World", casefold=False, strip_punctuation=False) == "Hello। World"


def test_levenshtein_word_ops_and_error_rates() -> None:
    assert levenshtein(list("বাংলা"), list("বাংলা")) == 0
    assert levenshtein(list("kitten"), list("sitting")) == 3
    assert levenshtein([], ["a", "b"]) == 2
    assert word_edit_counts(["a", "b", "c"], ["a", "x", "c"]) == {
        "substitutions": 1,
        "insertions": 0,
        "deletions": 0,
    }
    assert word_edit_counts([], ["x", "y"]) == {"substitutions": 0, "insertions": 2, "deletions": 0}
    assert word_edit_counts(["x", "y"], []) == {"substitutions": 0, "insertions": 0, "deletions": 2}
    assert char_error_rate("বাংলা", "বাংলা") == 0.0
    assert char_error_rate("abcd", "abxd") == pytest.approx(0.25)
    assert word_error_rate("one two three", "one too three") == pytest.approx(1 / 3)
    assert word_error_rate("don't stop", "dont stop") == 0.0
    assert word_error_rate("", "") == 0.0
    assert char_error_rate("", "x") == 1.0
    assert word_error_rate("", "x") == 1.0
    assert word_error_rate("one", "") == 1.0


def test_evaluate_asr_pairs_micro_macro_exact_and_empty() -> None:
    metrics = evaluate_asr_pairs(
        [
            ("এক দুই তিন", "এক দুই তিন"),  # 0/3 words, 0/10 chars
            ("abcd", "abxd"),  # 1/1 word, 1/4 chars
            ("hello world", "hello"),  # 1/2 words, 6/11 chars
            ("", ""),  # empty reference + empty hypothesis
        ]
    )
    assert metrics["num_samples"] == 4
    assert metrics["total_reference_words"] == 3 + 1 + 2 + 0
    assert metrics["total_word_edits"] == 0 + 1 + 1 + 0
    assert metrics["micro_wer"] == pytest.approx(2 / 6, abs=1e-4)
    # "এক দুই তিন" is 10 Bengali code points (2+1+3+1+3); "hello world" is 11 chars.
    assert metrics["total_reference_chars"] == 10 + 4 + 11 + 0
    assert metrics["total_char_edits"] == 0 + 1 + 6 + 0
    assert metrics["micro_cer"] == pytest.approx(7 / 25, abs=1e-4)
    # macro averages per-utterance rates (empty/empty counts as 0.0)
    assert metrics["macro_wer"] == pytest.approx((0.0 + 1.0 + 0.5 + 0.0) / 4, abs=1e-4)
    assert metrics["macro_cer"] == pytest.approx((0.0 + 0.25 + 6 / 11 + 0.0) / 4, abs=1e-4)
    assert metrics["exact_match_rate"] == pytest.approx(2 / 4, abs=1e-4)
    assert metrics["empty_prediction_rate"] == pytest.approx(1 / 4, abs=1e-4)
    # abcd->abxd is one substitution; "hello world"->"hello" is one deletion.
    assert (metrics["substitutions"], metrics["insertions"], metrics["deletions"]) == (1, 0, 1)
    empty = evaluate_asr_pairs([])
    assert empty["num_samples"] == 0
    assert empty["micro_wer"] is None
    assert empty["micro_cer"] is None


# ---------------------------------------------------------------- audio utils


def test_audio_loading_resampling_and_summary(tmp_path: Path) -> None:
    t = np.arange(int(22050 * 1.5), dtype=np.float32) / 22050.0
    tone = 0.4 * np.sin(2 * np.pi * 440.0 * t)
    stereo = np.stack([tone, tone * 0.5], axis=1)
    path = tmp_path / "clip.wav"
    sf.write(path, stereo, 22050, subtype="PCM_16")
    audio, sr = load_audio(path)
    assert sr == TARGET_SR
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert len(audio) == pytest.approx(int(1.5 * TARGET_SR), abs=64)
    assert duration_s(audio, sr) == pytest.approx(1.5, abs=0.01)
    # 440 Hz sine at 0.4 amplitude: RMS ≈ 0.283 → about -11 dBFS (stereo averaged then resampled).
    assert -18.0 < rms_dbfs(audio) < -8.0
    summary = audio_summary(audio, sr)
    assert summary["sample_rate"] == 16000 and summary["samples"] == len(audio)
    # 48 kHz -> 16 kHz reduces length by 3x.
    hi = resample_audio(np.zeros(48000, dtype=np.float32), 48000, 16000)
    assert len(hi) == pytest.approx(16000, abs=32)
    assert resample_audio(np.zeros(10, dtype=np.float32), 16000, 16000).shape == (10,)


def test_noise_telephony_and_registry_conditions() -> None:
    rng = np.random.default_rng(0)
    speech = (0.2 * rng.standard_normal(TARGET_SR * 2)).astype(np.float32)
    noisy_a = add_white_noise(speech, 10.0, seed=42, key="utt-1")
    noisy_b = add_white_noise(speech, 10.0, seed=42, key="utt-1")
    noisy_c = add_white_noise(speech, 10.0, seed=42, key="utt-2")
    assert np.array_equal(noisy_a, noisy_b)
    assert not np.array_equal(noisy_a, noisy_c)
    # Measured SNR of the added noise is close to the target (arithmetic mean power).
    noise = (noisy_a - speech).astype(np.float64)
    signal_power = float(np.mean(speech.astype(np.float64) ** 2))
    noise_power = float(np.mean(noise**2))
    measured_snr = 10.0 * np.log10(signal_power / noise_power)
    assert 9.0 < measured_snr < 11.0
    band = telephony_filter(speech)
    assert band.shape == speech.shape and band.dtype == np.float32
    # Telephony band-pass strongly attenuates a 6 kHz tone.
    t = np.arange(TARGET_SR, dtype=np.float32) / TARGET_SR
    high_tone = np.sin(2 * np.pi * 6000.0 * t).astype(np.float32)
    filtered = telephony_filter(high_tone)
    assert np.sqrt(np.mean(filtered[4000:] ** 2)) < 0.05
    assert corrupt_audio(speech, "clean").shape == speech.shape
    assert np.allclose(corrupt_audio(speech, "low_volume"), speech * 0.15)
    for cond in CORRUPTIONS:
        assert corrupt_audio(speech, cond).shape == speech.shape
    with pytest.raises(ValueError, match="Unknown corruption"):
        corrupt_audio(speech, "reverb")


def test_split_long_audio_at_low_energy_boundaries() -> None:
    short = np.ones(TARGET_SR * 5, dtype=np.float32) * 0.1
    chunks = split_long_audio(short, max_s=18.0, min_s=4.0)
    assert len(chunks) == 1 and np.array_equal(chunks[0], short)
    # 40 s clip with quiet gaps around 13 s and 27 s: must split into <=18 s chunks
    # whose total length is preserved and avoid the bounded search window's loud part.
    audio = np.full(int(40 * TARGET_SR), 0.3, dtype=np.float32)
    for center_s in (13.0, 27.0):
        lo = int((center_s - 0.3) * TARGET_SR)
        hi = int((center_s + 0.3) * TARGET_SR)
        audio[lo:hi] = 0.0
    parts = split_long_audio(audio, max_s=18.0, min_s=4.0)
    assert len(parts) == 3
    assert sum(len(p) for p in parts) == len(audio)
    assert all(duration_s(p) <= 18.0 + 1e-6 for p in parts)
    assert all(duration_s(p) >= 4.0 for p in parts)
    assert split_long_audio(np.zeros(0, dtype=np.float32)) == []


# ---------------------------------------------------------------- types / registry / decoders


def test_asr_result_and_registry() -> None:
    result = ASRResult(
        text="হ্যালো",
        engine="dummy",
        language="bn",
        latency_ms=500.0,
        audio_duration_s=2.0,
    )
    payload = result.to_dict()
    assert payload["rtf"] == 0.25
    assert payload["text"] == "হ্যালো"
    zero = ASRResult(text="", engine="dummy", language="bn", latency_ms=1.0, audio_duration_s=0.0)
    assert zero.rtf == 0.0
    assert set(ENGINES) == {"bangla_zipformer", "shobdo_v3_mobile", "whisper_small", "shobdo_ear"}
    for name in ENGINES:
        engine = create_engine(name)
        assert engine.name == name
        assert engine.info()["engine"] == name
    with pytest.raises(ValueError, match="Unknown ASR engine"):
        create_engine("does-not-exist")


def test_shobdo_ear_ctc_decoders() -> None:
    pieces = ["<blank>", "▁", "আ", "ম", "ি", "ग"]
    # Repeated token collapses, blanks separate repetitions, ▁ becomes a space.
    assert ctc_greedy_decode([0, 2, 2, 0, 2, 0, 3, 1, 2], pieces, blank_id=0) == "আআম আ"
    assert ctc_greedy_decode([0, 0, 0], pieces, blank_id=0) == ""
    # Strictly peaked log-probs: beam search and greedy agree.
    log_probs = np.full((5, len(pieces)), -20.0, dtype=np.float64)
    for t, token in enumerate([0, 2, 0, 1, 3]):
        log_probs[t, token] = 0.0
    assert ctc_prefix_beam_decode(log_probs, pieces, beam_size=4, blank_id=0) == "আ ম"
    assert ctc_greedy_decode(np.argmax(log_probs, axis=-1).tolist(), pieces, blank_id=0) == "আ ম"
    assert ctc_prefix_beam_decode(np.zeros((0, len(pieces))), pieces, beam_size=4) == ""


# ---------------------------------------------------------------- engine smoke tests


@pytest.mark.parametrize("name", list(ENGINES))
def test_local_engine_smoke(name: str) -> None:
    audio, sr, _reference = _mixed_clip(0)
    kwargs = {"device": "cpu", "compute_type": "int8", "cpu_threads": 2} if name in (
        "shobdo_v3_mobile",
        "whisper_small",
    ) else {}
    engine = create_engine(name, **kwargs)
    try:
        engine.load()
    except FileNotFoundError as exc:
        pytest.skip(f"model files not present: {exc}")
    result = engine.transcribe(audio, sr, language="bn")
    assert result.engine == name
    assert result.language == "bn"
    assert result.latency_ms >= 0
    assert result.audio_duration_s == pytest.approx(len(audio) / sr, abs=0.01)
    assert isinstance(result.text, str)
    info = engine.info()
    assert info["engine"] == name
    assert info.get("license")


# ---------------------------------------------------------------- cloud guard rails


def _forbidden_client() -> tuple[httpx.Client, dict[str, int]]:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        calls["count"] += 1
        raise AssertionError("network call attempted")

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_cloud_asr_disabled_by_default_and_never_calls_network() -> None:
    assert set(CLOUD_PROVIDERS) == {"google_cloud_speech", "azure_speech"}
    client, calls = _forbidden_client()
    settings = Settings(google_cloud_speech_api_key="test-key", asr_cloud_enabled=False, _env_file=None)
    assert settings.asr_cloud_enabled is False
    engine = create_cloud_engine("google_cloud_speech", settings=settings, client=client)
    assert engine.info()["cloud"] is True and engine.info()["enabled"] is False
    with pytest.raises(CloudASRDisabled):
        engine.transcribe(np.zeros(1600, dtype=np.float32), TARGET_SR)
    settings = Settings(asr_cloud_enabled=True, google_cloud_speech_api_key="", _env_file=None)
    engine = create_cloud_engine("google_cloud_speech", settings=settings, client=client)
    with pytest.raises(CloudASRNotConfigured, match="GOOGLE_CLOUD_SPEECH"):
        engine.transcribe(np.zeros(1600, dtype=np.float32), TARGET_SR)
    settings = Settings(
        asr_cloud_enabled=True,
        azure_speech_region="invalid region!",
        azure_speech_key="k",
        _env_file=None,
    )
    engine = create_cloud_engine("azure_speech", settings=settings, client=client)
    with pytest.raises(CloudASRNotConfigured, match="AZURE_SPEECH_REGION"):
        engine.transcribe(np.zeros(1600, dtype=np.float32), TARGET_SR)
    assert calls["count"] == 0
    with pytest.raises(ValueError, match="Unknown cloud ASR provider"):
        create_cloud_engine("other", settings=settings, client=client)


def test_google_cloud_speech_adapter_parses_mocked_response() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        captured["key"] = request.url.params.get("key")
        captured["config"] = payload["config"]
        captured["audio_b64"] = payload["audio"]["content"]
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "alternatives": [
                            {"transcript": "আমি বাংলায় গান গাই", "confidence": 0.91}
                        ]
                    }
                ]
            },
        )

    settings = Settings(
        asr_cloud_enabled=True,
        google_cloud_speech_api_key="test-key",
        _env_file=None,
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    engine = create_cloud_engine("google", settings=settings, client=client, language="bn")
    audio = np.zeros(TARGET_SR, dtype=np.float32)
    result = engine.transcribe(audio, TARGET_SR)
    assert result.engine == "google_cloud_speech"
    assert result.text == "আমি বাংলায় গান গাই"
    assert result.confidence == 0.91
    assert result.meta["cloud"] is True and result.meta["billed_call"] is True
    assert captured["key"] == "test-key"
    assert captured["config"]["languageCode"] == "bn-IN"
    assert base64.b64decode(str(captured["audio_b64"]))[:4] == b"RIFF"


def test_cloud_asr_error_does_not_leak_api_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    settings = Settings(
        asr_cloud_enabled=True,
        google_cloud_speech_api_key="secret-key-123",
        _env_file=None,
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    engine = create_cloud_engine("google_cloud_speech", settings=settings, client=client)
    with pytest.raises(CloudASRRequestError) as excinfo:
        engine.transcribe(np.zeros(1600, dtype=np.float32), TARGET_SR)
    assert "secret-key-123" not in str(excinfo.value)


def test_azure_speech_adapter_parses_mocked_response() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["host"] = request.url.host
        captured["language"] = request.url.params.get("language")
        captured["header"] = request.headers.get("Ocp-Apim-Subscription-Key")
        captured["content_type"] = request.headers.get("Content-Type")
        return httpx.Response(
            200,
            json={
                "RecognitionStatus": "Success",
                "DisplayText": "আমি বাংলায় গান গাই",
                "NBest": [{"Confidence": 0.88, "Display": "আমি বাংলায় গান গাই"}],
            },
        )

    settings = Settings(
        asr_cloud_enabled=True,
        azure_speech_region="southeastasia",
        azure_speech_key="azure-key",
        _env_file=None,
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    engine = create_cloud_engine("azure_speech", settings=settings, client=client, language="bn")
    result = engine.transcribe(np.zeros(TARGET_SR, dtype=np.float32), TARGET_SR)
    assert result.text == "আমি বাংলায় গান গাই"
    assert result.confidence == 0.88
    assert captured["host"] == "southeastasia.stt.speech.microsoft.com"
    assert captured["language"] == "bn-IN"
    assert captured["header"] == "azure-key"
    assert "audio/wav" in str(captured["content_type"])


def test_settings_expose_asr_defaults(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, _env_file=None)
    assert settings.asr_models_dir == tmp_path / "models" / "asr"
    assert settings.asr_cloud_enabled is False
    assert settings.asr_engine == "bangla_zipformer"
    assert settings.asr_language == "bn"
    assert settings.google_cloud_speech_api_key == ""
    assert settings.azure_speech_region == "" and settings.azure_speech_key == ""
