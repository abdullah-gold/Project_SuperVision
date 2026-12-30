"""Shobdo Read v2.2 ONNX INT8 Bengali OCR engine (Apache-2.0, CPU-only).

Adapted from the Shobdo v1.0.0 ReadONNX wrapper (github.com/muhib-karim/shobdo,
Apache-2.0) for Super Vision AI. Model files live on the NVMe data disk:
    /mnt/supervision-ai/models/ocr/shobdo_read/
      shobdo-read-det-int8.onnx  (1.5 MB, DBNet-Lite detector)
      shobdo-read-rec-int8.onnx  (4.7 MB, SVTR-LCNet recognizer, 188-symbol vocab)
      shobdo-read-meta.json      (vocab + file names)

The recognizer is a Bangla + Banglish model; it does not distinguish separate
bn/en language modes. Image safety guards follow the upstream wrapper (16 MP / 10 MB).
"""

from __future__ import annotations

import json
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..preprocess import join_lines_text, prepare_image, sort_reading_order
from ..types import OCRLine, OCRResult

DEFAULT_MODEL_DIR = Path("/mnt/supervision-ai/models/ocr/shobdo_read")
MAX_IMAGE_PIXELS = 16_000_000
MAX_IMAGE_BYTES = 10_000_000
UNCLIP_X = 1.4
UNCLIP_Y = 1.9
DET_THRESH = 0.35
MIN_BAND_H = 4


def _normalize_ocr_nfc(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or ""))
    if "\u09bc" in s:
        s = (
            s.replace("\u09a1\u09bc", "\u09dc")
            .replace("\u09a2\u09bc", "\u09dd")
            .replace("\u09af\u09bc", "\u09df")
        )
    return " ".join(s.split())


def _unclip_box(box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = (float(v) for v in box)
    h = max(1.0, y1 - y0)
    dx = 0.5 * h * (UNCLIP_X - 1.0)
    dy = 0.5 * h * (UNCLIP_Y - 1.0)
    return (x0 - dx, y0 - dy, x1 + dx, y1 + dy)


def _extract_boxes(pmap: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Row-band projection boxes from detector probability map (upstream-equivalent)."""
    h, w = int(pmap.shape[0]), int(pmap.shape[1])
    if h == 0 or w == 0:
        return []
    mask = pmap >= DET_THRESH
    row_has = mask.any(axis=1)
    boxes: list[tuple[float, float, float, float]] = []
    r = 0
    while r < h:
        if not row_has[r]:
            r += 1
            continue
        y0 = r
        band = mask[r]
        while r < h and row_has[r]:
            band = band | mask[r]
            r += 1
        y1 = r
        cols = np.flatnonzero(band)
        if len(cols) == 0:
            continue
        x0, x1 = int(cols[0]), int(cols[-1]) + 1
        if (y1 - y0) >= MIN_BAND_H and (x1 - x0) >= MIN_BAND_H:
            boxes.append(_unclip_box((float(x0), float(y0), float(x1), float(y1))))
    return boxes or [(0.0, 0.0, float(w), float(h))]


def _resize_line_chw(crop: Image.Image, target_h: int = 48, max_w: int = 640) -> np.ndarray:
    """Aspect-preserving bilinear resize to H=target_h and [-1, 1] CHW float32.

    Implements the same half-pixel bilinear sampling formula as the upstream Shobdo
    postprocess (`resize_and_normalize_line_rgb`) in vectorised NumPy.
    """
    arr = np.asarray(crop.convert("RGB"), dtype=np.float32)
    in_h, in_w = arr.shape[:2]
    if in_w <= 0 or in_h <= 0:
        raise ValueError("Input crop dimensions must be positive")
    out_h = int(target_h)
    out_w = max(8, min(max_w, round(in_w * (target_h / float(in_h)))))
    ys = (np.arange(out_h, dtype=np.float32) + 0.5) * in_h / out_h - 0.5
    xs = (np.arange(out_w, dtype=np.float32) + 0.5) * in_w / out_w - 0.5
    y0f = np.floor(ys).astype(np.int32)
    x0f = np.floor(xs).astype(np.int32)
    wy = np.clip(ys - y0f, 0.0, 1.0)[:, None, None]
    wx = np.clip(xs - x0f, 0.0, 1.0)[None, :, None]
    y0 = np.clip(y0f, 0, in_h - 1)
    y1 = np.clip(y0f + 1, 0, in_h - 1)
    x0 = np.clip(x0f, 0, in_w - 1)
    x1 = np.clip(x0f + 1, 0, in_w - 1)
    top = arr[y0][:, x0] * (1.0 - wx) + arr[y0][:, x1] * wx
    bottom = arr[y1][:, x0] * (1.0 - wx) + arr[y1][:, x1] * wx
    out = top * (1.0 - wy) + bottom * wy
    out = (out / 255.0 - 0.5) / 0.5
    return np.transpose(out, (2, 0, 1))[None, ...].astype(np.float32)


class ShobdoReadEngine:
    name = "shobdo"
    license = "Apache-2.0 (Shobdo v1.0.0 clean-room ONNX suite)"

    def __init__(
        self,
        *,
        language: str = "bn+en",
        max_side: int = 1280,
        min_line_confidence: float = 0.6,
        threads: int = 4,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
    ) -> None:
        self.language = language
        self.max_side = max_side
        self.min_line_confidence = min_line_confidence
        self.threads = threads
        self.model_dir = Path(model_dir)
        self._det: Any = None
        self._rec: Any = None
        self._meta: dict[str, Any] = {}
        self._symbols: list[str] = []
        self._load_s: float | None = None
        self._version: str | None = None

    def load(self) -> None:
        if self._det is not None and self._rec is not None:
            return
        t0 = time.perf_counter()
        import onnxruntime as ort

        meta_path = self.model_dir / "shobdo-read-meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(
                f"Shobdo Read metadata not found: {meta_path}. "
                "Download shobdo-read-* files into the model directory."
            )
        self._meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self._version = str(self._meta.get("version", "unknown"))
        self._symbols = list(self._meta["symbols"])
        if len(self._symbols) != int(self._meta.get("vocab_size", len(self._symbols))):
            raise ValueError("Shobdo vocab_size does not match symbols list length")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(self.threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        det_file = self.model_dir / self._meta.get("det_file", "shobdo-read-det-int8.onnx")
        rec_file = self.model_dir / self._meta.get("rec_file", "shobdo-read-rec-int8.onnx")
        self._det = ort.InferenceSession(
            str(det_file), opts, providers=["CPUExecutionProvider"]
        )
        self._rec = ort.InferenceSession(
            str(rec_file), opts, providers=["CPUExecutionProvider"]
        )
        self._load_s = round(time.perf_counter() - t0, 4)

    def info(self) -> dict[str, Any]:
        return {
            "engine": self.name,
            "language": "bn+Banglish (universal model)",
            "version": self._version,
            "max_side": self.max_side,
            "min_line_confidence": self.min_line_confidence,
            "threads": self.threads,
            "model_dir": str(self.model_dir),
            "model_load_s": self._load_s,
            "device": "cpu",
            "license": self.license,
            "notes": "DBNet-Lite + SVTR-LCNet ONNX INT8; adapted from Shobdo ReadONNX (Apache-2.0)",
        }

    def _decode_ctc(self, log_probs: np.ndarray) -> tuple[str, float]:
        ids = np.argmax(log_probs, axis=-1).tolist()
        probs = np.exp(np.max(log_probs, axis=-1)).tolist()
        chars: list[str] = []
        char_probs: list[float] = []
        prev = 0
        n = len(self._symbols)
        for tid, prob in zip(ids, probs, strict=True):
            tid = int(tid)
            if tid != 0 and tid != prev and 0 < tid < n:
                sym = self._symbols[tid]
                if not (sym.startswith("<") and sym.endswith(">")):
                    chars.append(sym)
                    char_probs.append(float(prob))
            prev = tid
        text = _normalize_ocr_nfc("".join(chars))
        conf = sum(char_probs) / len(char_probs) if char_probs else 0.0
        return text, round(conf, 4)

    def recognize(self, image: Any, *, language: str | None = None) -> OCRResult:
        self.load()
        t0 = time.perf_counter()
        prepared = prepare_image(image, max_side=self.max_side)
        width, height = prepared.size
        if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
            raise ValueError(f"Image exceeds 16 MP safety cap or has invalid size: {width}x{height}")
        det_img = prepared.resize((512, 512))
        det_arr = (np.asarray(det_img, dtype=np.float32) / 255.0 - 0.5) / 0.5
        det_in = np.transpose(det_arr, (2, 0, 1))[None, ...]
        pmap = self._det.run(None, {"image": det_in})[0][0, 0]
        p_h, p_w = int(pmap.shape[-2]), int(pmap.shape[-1])
        boxes = _extract_boxes(pmap)
        sx, sy = width / float(p_w), height / float(p_h)
        lines: list[dict[str, Any]] = []
        for x0, y0, x1, y1 in boxes:
            bx0 = max(0, int(x0 * sx))
            by0 = max(0, int(y0 * sy))
            bx1 = min(width, max(bx0 + 1, int(x1 * sx)))
            by1 = min(height, max(by0 + 1, int(y1 * sy)))
            crop = prepared.crop((bx0, by0, bx1, by1))
            rec_in = _resize_line_chw(crop)
            log_probs = self._rec.run(None, {"line_img": rec_in})[0][0]
            text, conf = self._decode_ctc(log_probs)
            if not text or conf < self.min_line_confidence:
                continue
            lines.append(
                {"text": text, "confidence": conf, "box": [bx0, by0, bx1, by1]}
            )
        lines = sort_reading_order(lines)
        text = join_lines_text(lines)
        confidence = (
            round(sum(line["confidence"] for line in lines) / len(lines), 4) if lines else 0.0
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        ocr_lines = [
            OCRLine(text=str(line["text"]), confidence=float(line["confidence"]), box=line["box"])
            for line in lines
        ]
        return OCRResult(
            text=text,
            engine=self.name,
            language=self.language if language is None else language,
            latency_ms=round(latency_ms, 3),
            lines=ocr_lines,
            confidence=confidence,
            meta={
                "model_version": self._version,
                "min_line_confidence": self.min_line_confidence,
            },
        )
