"""Phase 13 performance optimization regression tests (draft JPEG decode, GPU fallback)."""

from __future__ import annotations

import io
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from backend.ocr.engines.easyocr import EasyOCREngine, _is_cuda_oom
from backend.ocr.types import OCRResult
from backend.services.errors import TaskError
from backend.services.media import decode_image_bytes
from backend.services.tasks import ocr_task


def _jpeg(width: int, height: int) -> bytes:
    image = Image.new("RGB", (width, height), (200, 210, 220))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    return buffer.getvalue()


def test_phase13_config_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from backend.core.config import Settings

    for key in ("SUPERVISION_OCR_GPU", "SUPERVISION_OCR_JPEG_DRAFT"):
        monkeypatch.delenv(key, raising=False)
    settings = Settings(data_dir=tmp_path, _env_file=None)
    assert settings.ocr_gpu is True
    assert settings.ocr_jpeg_draft is True


def test_draft_decode_shrinks_large_jpeg_but_keeps_target_scale() -> None:
    raw = _jpeg(4000, 3000)
    full = decode_image_bytes(raw)
    drafted = decode_image_bytes(raw, draft_side=1280)
    assert full.size == (4000, 3000)
    assert drafted.size == (2000, 1500)  # DCT scale 1/2, both sides still >= 1280
    assert min(drafted.size) >= 1280


def test_draft_decode_never_upscales_small_or_non_jpeg_inputs() -> None:
    small = _jpeg(640, 480)
    assert decode_image_bytes(small, draft_side=1280).size == (640, 480)

    png_image = Image.new("RGB", (2000, 1500), (10, 20, 30))
    buffer = io.BytesIO()
    png_image.save(buffer, format="PNG")
    assert decode_image_bytes(buffer.getvalue(), draft_side=500).size == (2000, 1500)


def test_draft_decode_still_enforces_full_resolution_pixel_limit() -> None:
    raw = _jpeg(4000, 3000)
    with pytest.raises(TaskError) as excinfo:
        decode_image_bytes(raw, max_pixels=1_000_000, draft_side=1280)
    assert excinfo.value.status_code == 413


class _FakeEngine:
    def __init__(self) -> None:
        self.seen_sizes: list[tuple[int, int]] = []

    def recognize(self, image: Image.Image, *, language: str | None = None) -> OCRResult:
        self.seen_sizes.append(image.size)
        return OCRResult(
            text="ok",
            engine="fake",
            language=language or "bn+en",
            latency_ms=0.0,
            confidence=0.9,
        )


class _FakeServices:
    def __init__(self, settings: Any, engine: Any) -> None:
        self.settings = settings
        self._engine = engine

    def ocr_engine(self) -> Any:
        return self._engine


def test_ocr_task_uses_draft_decode_when_enabled(tmp_path: Path) -> None:
    from backend.core.config import Settings

    raw = _jpeg(4000, 3000)
    engine = _FakeEngine()
    services = _FakeServices(
        Settings(data_dir=tmp_path, ocr_max_side=1280, ocr_jpeg_draft=True, _env_file=None),
        engine,
    )
    payload = ocr_task(services, raw)()  # type: ignore[arg-type]
    assert payload["text"] == "ok"
    assert engine.seen_sizes == [(2000, 1500)]

    engine_off = _FakeEngine()
    services_off = _FakeServices(
        Settings(data_dir=tmp_path, ocr_max_side=1280, ocr_jpeg_draft=False, _env_file=None),
        engine_off,
    )
    ocr_task(services_off, raw)()  # type: ignore[arg-type]
    assert engine_off.seen_sizes == [(4000, 3000)]


def test_is_cuda_oom_matches_pytorch_errors_only() -> None:
    assert _is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert _is_cuda_oom(type("OutOfMemoryError", (RuntimeError,), {})("boom"))
    assert not _is_cuda_oom(RuntimeError("model file missing"))
    assert not _is_cuda_oom(ValueError("bad image"))


class _FakeTorch:
    class cuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def empty_cache() -> None:
            return None

        @staticmethod
        def synchronize() -> None:
            return None


def _install_fake_easyocr(
    monkeypatch: pytest.MonkeyPatch, *, fail_init_gpu: bool
) -> tuple[list[bool], dict[str, bool]]:
    calls: list[bool] = []
    state = {"fail_inference_gpu": False}

    class FakeReader:
        def __init__(self, languages: Any, *, gpu: bool, **kwargs: Any) -> None:
            calls.append(bool(gpu))
            self.gpu = bool(gpu)
            if fail_init_gpu and gpu:
                raise RuntimeError("CUDA out of memory. Tried to allocate 512.00 MiB")

        def readtext(self, image: Any, **kwargs: Any) -> list[Any]:
            if state["fail_inference_gpu"] and self.gpu:
                raise RuntimeError("CUDA out of memory. Tried to allocate 128.00 MiB")
            return [([[0.0, 0.0], [10.0, 0.0], [10.0, 5.0], [0.0, 5.0]], "hello", 0.9)]

    fake_easyocr = types.SimpleNamespace(Reader=FakeReader)
    monkeypatch.setitem(sys.modules, "easyocr", fake_easyocr)
    monkeypatch.setitem(sys.modules, "torch", _FakeTorch)
    return calls, state


@pytest.mark.parametrize("fail_init_gpu", [True, False])
def test_easyocr_falls_back_to_cpu_on_cuda_oom(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fail_init_gpu: bool
) -> None:
    calls, state = _install_fake_easyocr(monkeypatch, fail_init_gpu=fail_init_gpu)
    state["fail_inference_gpu"] = not fail_init_gpu
    engine = EasyOCREngine(
        gpu=True,
        model_storage_directory=tmp_path,
        download_enabled=False,
    )
    result = engine.recognize(Image.new("RGB", (64, 32), (255, 255, 255)))
    assert result.text == "hello"
    assert calls == [True, False]
    assert engine.gpu is False
    assert engine.info()["device"] == "cpu"
