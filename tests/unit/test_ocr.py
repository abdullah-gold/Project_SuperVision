from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw, ImageFont

from backend.core.config import Settings
from backend.ocr import (
    CloudOCRDisabled,
    CloudOCRNotConfigured,
    CloudOCRRequestError,
    create_cloud_engine,
)
from backend.ocr.engines import ENGINES, create_engine
from backend.ocr.preprocess import join_lines_text, prepare_image, sort_reading_order
from backend.ocr.text import (
    char_error_rate,
    evaluate_ocr_pairs,
    levenshtein,
    normalize_text,
    word_error_rate,
)

SHOBDO_DIR = Path("/mnt/supervision-ai/models/ocr/shobdo_read")
BN_FONT = "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf"
EN_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def _render_line(text: str, font_path: str, *, width: int = 620, height: int = 120) -> Image.Image:
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(font_path, 40, layout_engine=ImageFont.Layout.RAQM)
    draw.text((30, 30), text, font=font, fill=(0, 0, 0))
    return image


def test_normalize_text_nfc_casefold_whitespace_and_punctuation() -> None:
    assert normalize_text("  Hello\t WORLD\n") == "hello world"
    assert normalize_text("কোথাও\u00a0যাই\u200cনি।") == "কোথাও যাই\u200cনি।"
    # Nukta-decomposed য + ় canonicalises to precomposed য়.
    assert normalize_text("\u09af\u09bc") == "\u09df"
    assert normalize_text(None) == ""
    assert normalize_text("") == ""


def test_levenshtein_and_error_rates() -> None:
    assert levenshtein(list("বাংলা"), list("বাংলা")) == 0
    assert levenshtein(list("kitten"), list("sitting")) == 3
    assert levenshtein([], ["a", "b"]) == 2
    assert char_error_rate("বাংলা", "বাংলা") == 0.0
    assert char_error_rate("abcd", "abxd") == pytest.approx(0.25)
    assert word_error_rate("one two three", "one too three") == pytest.approx(1 / 3)
    assert word_error_rate("", "") == 0.0
    assert char_error_rate("", "x") == 1.0
    assert word_error_rate("", "x") == 1.0


def test_evaluate_ocr_pairs_micro_and_macro() -> None:
    metrics = evaluate_ocr_pairs(
        [("বাংলা", "বাংলা"), ("abcd", "abxd"), ("hello world", "hello")]
    )
    assert metrics["num_samples"] == 3
    assert metrics["total_reference_chars"] == 5 + 4 + 11
    assert metrics["total_char_edits"] == 0 + 1 + 6
    assert metrics["micro_cer"] == pytest.approx(7 / 20, abs=1e-4)
    assert metrics["total_reference_words"] == 1 + 1 + 2
    assert metrics["total_word_edits"] == 0 + 1 + 1
    assert metrics["micro_wer"] == pytest.approx(2 / 4, abs=1e-4)
    assert metrics["exact_match_rate"] == pytest.approx(1 / 3, abs=1e-4)
    empty = evaluate_ocr_pairs([])
    assert empty["num_samples"] == 0
    assert empty["micro_cer"] is None


def test_prepare_image_resizes_and_accepts_bytes() -> None:
    image = Image.new("RGB", (3000, 1500), (255, 255, 255))
    prepared = prepare_image(image, max_side=1000)
    assert prepared.mode == "RGB"
    assert prepared.size == (1000, 500)
    small = Image.new("RGB", (200, 100), (10, 20, 30))
    assert prepare_image(small, max_side=1000).size == (200, 100)
    import io

    buffer = io.BytesIO()
    image.resize((400, 200)).save(buffer, format="PNG")
    from_bytes = prepare_image(buffer.getvalue(), max_side=1000)
    assert from_bytes.size == (400, 200)


def test_sort_reading_order_groups_mixed_height_rows() -> None:
    lines = [
        {"text": "উঠুন", "box": [224, 38, 306, 94]},
        {"text": "Floor 3 এ", "box": [57, 49, 225, 91]},
        {"text": "শেষ লাইন", "box": [20, 150, 300, 190]},
    ]
    ordered = sort_reading_order(lines)
    assert [line["text"] for line in ordered] == ["Floor 3 এ", "উঠুন", "শেষ লাইন"]
    assert join_lines_text(ordered) == "Floor 3 এ উঠুন শেষ লাইন"
    unboxed = sort_reading_order([{"text": "x"}, {"text": "y", "box": [1, 1, 5, 5]}])
    assert [line["text"] for line in unboxed] == ["y", "x"]


def test_engine_registry_and_lazy_construction() -> None:
    assert set(ENGINES) == {"tesseract", "easyocr", "shobdo"}
    for name in ENGINES:
        engine = create_engine(name)
        assert engine.name == name
        assert engine.info()["engine"] == name
    with pytest.raises(ValueError, match="Unknown OCR engine"):
        create_engine("does-not-exist")


def test_tesseract_engine_smoke() -> None:
    if not shutil.which("tesseract"):
        pytest.skip("tesseract binary not installed")
    engine = create_engine("tesseract", language="eng", psm=7)
    engine.load()
    assert "eng" in engine.info()["available_languages"]
    result = engine.recognize(_render_line("Emergency Exit", EN_FONT))
    assert result.engine == "tesseract"
    assert result.latency_ms >= 0
    assert "emergency" in normalize_text(result.text)
    assert result.lines and result.confidence is not None


def test_shobdo_engine_smoke() -> None:
    if not (SHOBDO_DIR / "shobdo-read-meta.json").is_file():
        pytest.skip("Shobdo Read model files not present")
    if not Path(BN_FONT).is_file():
        pytest.skip("Noto Bengali font not installed")
    engine = create_engine("shobdo", min_line_confidence=0.6)
    result = engine.recognize(_render_line("ভালো আছি", BN_FONT))
    assert result.engine == "shobdo"
    assert "ভালো" in normalize_text(result.text)
    assert result.latency_ms >= 0


def test_cloud_ocr_is_disabled_by_default_and_never_calls_network() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover - must not run
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={})

    settings = Settings(google_cloud_vision_api_key="test-key", ocr_cloud_enabled=False)
    assert settings.ocr_cloud_enabled is False
    client = httpx.Client(transport=httpx.MockTransport(handler))
    engine = create_cloud_engine("google_cloud_vision", settings=settings, client=client)
    assert engine.is_configured() is True
    with pytest.raises(CloudOCRDisabled):
        engine.recognize(Image.new("RGB", (32, 32), (255, 255, 255)))
    assert calls == 0

    settings = Settings(ocr_cloud_enabled=True, google_cloud_vision_api_key="")
    engine = create_cloud_engine("google_cloud_vision", settings=settings, client=client)
    with pytest.raises(CloudOCRNotConfigured, match="GOOGLE_CLOUD_VISION"):
        engine.load()
    assert calls == 0


def test_google_cloud_vision_adapter_parses_mocked_response() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url.copy_with(query=None))
        captured["key"] = request.url.params.get("key")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "responses": [
                    {
                        "fullTextAnnotation": {
                            "text": "স্বাগতম Welcome\n",
                            "pages": [
                                {
                                    "blocks": [
                                        {
                                            "paragraphs": [
                                                {
                                                    "lines": [
                                                        {
                                                            "boundingBox": {
                                                                "vertices": [
                                                                    {"x": 5, "y": 6},
                                                                    {"x": 95, "y": 6},
                                                                    {"x": 95, "y": 30},
                                                                    {"x": 5, "y": 30},
                                                                ]
                                                            },
                                                            "symbols": [
                                                                {"text": ch}
                                                                for ch in "স্বাগতম Welcome"
                                                            ],
                                                        }
                                                    ]
                                                }
                                            ]
                                        }
                                    ]
                                }
                            ],
                        }
                    }
                ]
            },
        )

    settings = Settings(ocr_cloud_enabled=True, google_cloud_vision_api_key="test-key")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    engine = create_cloud_engine("google_cloud_vision", settings=settings, client=client)
    result = engine.recognize(_render_line("স্বাগতম Welcome", EN_FONT))
    assert result.engine == "google_cloud_vision"
    assert result.text == "স্বাগতম Welcome"
    assert result.meta["cloud"] is True and result.meta["billed_call"] is True
    assert result.lines[0].text == "স্বাগতম Welcome"
    assert result.lines[0].box == [5.0, 6.0, 95.0, 30.0]
    assert captured["key"] == "test-key"
    assert str(captured["url"]) == "https://vision.googleapis.com/v1/images:annotate"
    body = captured["body"]
    assert isinstance(body, dict)
    hints = body["requests"][0]["imageContext"]["languageHints"]
    assert hints == ["bn", "en"]
    assert body["requests"][0]["features"][0]["type"] == "DOCUMENT_TEXT_DETECTION"


def test_cloud_adapter_error_does_not_leak_api_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": {"message": "forbidden"}})

    settings = Settings(ocr_cloud_enabled=True, google_cloud_vision_api_key="secret-key-123")
    client = httpx.Client(transport=httpx.MockTransport(handler))
    engine = create_cloud_engine("google", settings=settings, client=client)
    with pytest.raises(CloudOCRRequestError) as excinfo:
        engine.recognize(Image.new("RGB", (32, 32), (255, 255, 255)))
    assert "secret-key-123" not in str(excinfo.value)


def test_azure_cloud_adapter_parses_mocked_response() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["api_version"] = request.url.params.get("api-version")
        captured["features"] = request.url.params.get("features")
        captured["header"] = request.headers.get("Ocp-Apim-Subscription-Key")
        return httpx.Response(
            200,
            json={
                "readResult": {
                    "content": "স্বাগতম Welcome",
                    "lines": [
                        {
                            "content": "স্বাগতম Welcome",
                            "boundingPolygon": [
                                {"x": 1, "y": 2},
                                {"x": 10, "y": 2},
                                {"x": 10, "y": 8},
                                {"x": 1, "y": 8},
                            ],
                        }
                    ],
                }
            },
        )

    settings = Settings(
        ocr_cloud_enabled=True,
        azure_vision_endpoint="https://example.cognitiveservices.azure.com",
        azure_vision_key="azure-key",
    )
    client = httpx.Client(transport=httpx.MockTransport(handler))
    engine = create_cloud_engine("azure_ai_vision", settings=settings, client=client)
    result = engine.recognize(Image.new("RGB", (32, 32), (255, 255, 255)))
    assert result.text == "স্বাগতম Welcome"
    assert result.lines[0].box == [1.0, 2.0, 10.0, 8.0]
    assert captured["header"] == "azure-key"
    assert str(captured["path"]).endswith("/computervision/imageanalysis:analyze")
    assert captured["features"] == "read"


def test_settings_expose_ocr_defaults(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path, _env_file=None)
    assert settings.ocr_models_dir == tmp_path / "models" / "ocr"
    assert settings.ocr_cloud_enabled is False
    assert settings.ocr_engine == "easyocr"
    assert settings.google_cloud_vision_api_key == ""
