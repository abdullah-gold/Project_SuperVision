"""Shobdo Ear v1.3 ONNX INT8 streaming Bangla+Banglish ASR engine (CPU, Apache-2.0).

Adapted for Super Vision AI from the upstream Shobdo EarONNX wrapper and causal
log-mel frontend (github.com/muhib-karim/shobdo @ db650b3f, Apache-2.0) for
Super Vision AI. Model files live on the NVMe data disk under
``/mnt/supervision-ai/models/asr/shobdo_ear/``:
    shobdo-ear-fc22-int8.onnx  (23.3 MB, 1025-symbol CTC, cache-aware streaming)
    shobdo-ear-meta.json       (vocab, mel normalisation, cache shapes, config)

This wrapper runs the model without the optional n-gram LM rescoring (the base
acoustic model + CTC prefix beam search), reports full-utterance latency, and uses
the same 16 kHz mono float32 audio interface as the other ASR engines.
"""

from __future__ import annotations

import json
import math
import time
import unicodedata
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..audio import TARGET_SR, duration_s, resample_audio
from ..types import ASRResult

DEFAULT_MODEL_DIR = Path("/mnt/supervision-ai/models/asr/shobdo_ear")
DEFAULT_BEAM_SIZE = 8
_NEG_INF = -math.inf


def _log_add(a: float, b: float) -> float:
    if a == _NEG_INF:
        return b
    if b == _NEG_INF:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def _pieces_to_text(token_ids: Sequence[int], pieces: Sequence[str]) -> str:
    raw = (
        "".join(pieces[i] for i in token_ids if 0 <= i < len(pieces))
        .replace("\u2581", " ")
        .strip()
    )
    norm = unicodedata.normalize("NFC", raw)
    if "\u09bc" in norm:
        norm = (
            norm.replace("\u09a1\u09bc", "\u09dc")
            .replace("\u09a2\u09bc", "\u09dd")
            .replace("\u09af\u09bc", "\u09df")
        )
    return " ".join(norm.split())


def ctc_greedy_decode(token_ids: Sequence[int], pieces: Sequence[str], blank_id: int = 0) -> str:
    out_ids: list[int] = []
    prev = blank_id
    for tid in token_ids:
        t = int(tid)
        if t != blank_id and t != prev and 0 <= t < len(pieces):
            out_ids.append(t)
        prev = t
    return _pieces_to_text(out_ids, pieces)


def ctc_prefix_beam_decode(
    log_probs_2d: Sequence[Sequence[float]],
    pieces: Sequence[str],
    beam_size: int = 8,
    blank_id: int = 0,
) -> str:
    """CTC prefix beam search with log-sum-exp prefix merging (upstream Shobdo logic)."""
    rows = log_probs_2d.tolist() if hasattr(log_probs_2d, "tolist") else log_probs_2d
    if not rows or beam_size <= 0:
        return ""
    beams: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, _NEG_INF)}
    cand_k = max(beam_size, 8)
    _exp = math.exp
    for row in rows:
        v_len = len(row)
        if v_len == 0 or not (0 <= blank_id < v_len):
            continue
        p_blank = float(row[blank_id])
        if _exp(p_blank) > 0.995:
            beams = {p: (_log_add(pb, pnb) + p_blank, _NEG_INF) for p, (pb, pnb) in beams.items()}
            continue
        if v_len <= cand_k + 1:
            cands = [(float(row[v]), v) for v in range(v_len) if v != blank_id]
        else:
            cutoff = float(max(row)) - 10.0
            cands = [
                (float(lv), v) for v, lv in enumerate(row) if lv >= cutoff and v != blank_id
            ]
            if not cands:
                mx = max(float(row[v]) for v in range(v_len) if v != blank_id)
                if mx > _NEG_INF:
                    cands = [
                        (float(lv), v)
                        for v, lv in enumerate(row)
                        if lv >= mx - 10.0 and v != blank_id
                    ]
            if len(cands) > cand_k:
                cands.sort(key=lambda x: (-x[0], x[1]))
                cands = cands[:cand_k]
        nxt: dict[tuple[int, ...], list[float]] = {}
        for prefix, (pb, pnb) in beams.items():
            ptot = _log_add(pb, pnb)
            val_b = ptot + p_blank
            entry = nxt.get(prefix)
            if entry is None:
                nxt[prefix] = [val_b, _NEG_INF]
            else:
                entry[0] = _log_add(entry[0], val_b)
            end_t = prefix[-1] if prefix else -1
            for lp_c, c in cands:
                if c == end_t:
                    if pnb != _NEG_INF:
                        nxt[prefix][1] = _log_add(nxt[prefix][1], pnb + lp_c)
                    if pb != _NEG_INF:
                        new_prefix = prefix + (c,)
                        en = nxt.get(new_prefix)
                        if en is None:
                            nxt[new_prefix] = [_NEG_INF, pb + lp_c]
                        else:
                            en[1] = _log_add(en[1], pb + lp_c)
                else:
                    new_prefix = prefix + (c,)
                    val = ptot + lp_c
                    en = nxt.get(new_prefix)
                    if en is None:
                        nxt[new_prefix] = [_NEG_INF, val]
                    else:
                        en[1] = _log_add(en[1], val)
        scored = sorted(
            nxt.items(), key=lambda kv: (-_log_add(kv[1][0], kv[1][1]), kv[0])
        )[:beam_size]
        beams = {p: (v[0], v[1]) for p, v in scored}
    best_prefix = min(
        beams.items(), key=lambda kv: (-_log_add(kv[1][0], kv[1][1]), kv[0])
    )[0]
    return _pieces_to_text(best_prefix, pieces)


def _build_mel_tables(sr: int = 16000, n_fft: int = 512, n_mels: int = 80, win_len: int = 400):
    n_bins = n_fft // 2 + 1
    win = np.asarray(
        [0.5 - 0.5 * math.cos(2.0 * math.pi * i / win_len) for i in range(win_len)],
        dtype=np.float64,
    )
    m_lo = 2595.0 * math.log10(1.0 + 0.0 / 700.0)
    m_hi = 2595.0 * math.log10(1.0 + 8000.0 / 700.0)
    m_pts = [m_lo + (m_hi - m_lo) * i / (n_mels + 1) for i in range(n_mels + 2)]
    hz_pts = [700.0 * (10.0 ** (m / 2595.0) - 1.0) for m in m_pts]
    freqs = [sr * k / n_fft for k in range(n_bins)]
    mat = np.zeros((n_bins, n_mels), dtype=np.float64)
    for k, f in enumerate(freqs):
        for m in range(n_mels):
            left, center, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
            if left < f < center:
                w = (f - left) / max(center - left, 1e-12)
            elif center <= f < right:
                w = (right - f) / max(right - center, 1e-12)
            else:
                w = 0.0
            mat[k, m] = w
    return win, mat


class ShobdoEarEngine:
    name = "shobdo_ear"
    license = "Apache-2.0 (Shobdo upstream db650b3f; 23.3 MB INT8 ear model)"

    def __init__(
        self,
        *,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        threads: int = 4,
        beam_size: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.threads = max(1, int(threads))
        self.beam_size = beam_size
        self._session: Any = None
        self._meta: dict[str, Any] = {}
        self._pieces: list[str] = []
        self._blank_id = 0
        self._cache_names: list[str] = []
        self._cache_shapes: dict[str, tuple[int, ...]] = {}
        self._win: np.ndarray | None = None
        self._mel_mat: np.ndarray | None = None
        self._mel_mean: np.ndarray | None = None
        self._mel_inv_std: np.ndarray | None = None
        self._load_s: float | None = None

    def load(self) -> None:
        if self._session is not None:
            return
        meta_path = self.model_dir / "shobdo-ear-meta.json"
        model_path = self.model_dir / "shobdo-ear-fc22-int8.onnx"
        for path in (meta_path, model_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"Shobdo Ear file missing: {path}. Download the Shobdo v1.0.0 ear "
                    "artifacts (shobdo-ear-fc22-int8.onnx + shobdo-ear-meta.json)."
                )
        import onnxruntime as ort

        t0 = time.perf_counter()
        self._meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self._pieces = list(self._meta.get("pieces", ["<blank>"]))
        self._blank_id = int(self._meta.get("blank_id", 0))
        if self.beam_size is None:
            self.beam_size = int(self._meta.get("beam_size_default", DEFAULT_BEAM_SIZE))
        self._cache_shapes = {
            str(k): tuple(int(v) for v in shape)
            for k, shape in (self._meta.get("cache_shapes") or {}).items()
        }
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_path), opts, providers=["CPUExecutionProvider"]
        )
        self._cache_names = [
            inp.name for inp in self._session.get_inputs() if inp.name != "mel"
        ]
        missing = [name for name in self._cache_names if name not in self._cache_shapes]
        if missing:
            raise ValueError(f"Shobdo Ear metadata missing cache shapes for: {missing}")
        self._win, self._mel_mat = _build_mel_tables()
        mean = self._meta.get("mel_mean")
        inv_std = self._meta.get("mel_inv_std")
        if mean is not None and inv_std is not None:
            self._mel_mean = np.asarray(mean, dtype=np.float64).reshape(1, -1)
            self._mel_inv_std = np.asarray(inv_std, dtype=np.float64).reshape(1, -1)
        self._load_s = round(time.perf_counter() - t0, 4)

    def _extract_log_mel(self, audio: np.ndarray) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float64).reshape(-1)
        n = arr.size
        if n == 0:
            return np.empty((0, 80), dtype=np.float32)
        preemph = float(self._meta.get("preemph", 0.97))
        win_len = int(self._meta.get("win_length", 400))
        hop = int(self._meta.get("hop_length", 160))
        n_fft = int(self._meta.get("n_fft", 512))
        n_frames = max(0, (n - win_len) // hop + 1)
        if n_frames == 0:
            return np.empty((0, 80), dtype=np.float32)
        pre = arr.copy()
        pre[1:] -= preemph * arr[:-1]
        frames = np.lib.stride_tricks.sliding_window_view(pre, win_len)[::hop][:n_frames]
        spec = np.fft.rfft(frames * self._win, n=n_fft, axis=1)
        pwr = spec.real * spec.real + spec.imag * spec.imag
        energies = pwr @ self._mel_mat
        log_mel = np.log(np.maximum(energies, 1e-6))
        if self._mel_mean is not None and self._mel_inv_std is not None:
            log_mel = (log_mel - self._mel_mean) * self._mel_inv_std
        return log_mel.astype(np.float32)

    def _decode_rows(self, lp_rows: np.ndarray) -> str:
        beam = int(self.beam_size or DEFAULT_BEAM_SIZE)
        if beam <= 1:
            ids = np.argmax(lp_rows, axis=-1).tolist()
            return ctc_greedy_decode(ids, self._pieces, blank_id=self._blank_id)
        return ctc_prefix_beam_decode(
            lp_rows.tolist(), self._pieces, beam_size=beam, blank_id=self._blank_id
        )

    def transcribe(
        self,
        audio: np.ndarray,
        sample_rate: int = TARGET_SR,
        *,
        language: str | None = None,
    ) -> ASRResult:
        self.load()
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if int(sample_rate) != TARGET_SR:
            arr = resample_audio(arr, int(sample_rate), TARGET_SR)
        duration = duration_s(arr, TARGET_SR)
        t0 = time.perf_counter()
        mel = self._extract_log_mel(arr)
        raw_len = int(mel.shape[0])
        text = ""
        if raw_len > 0:
            chunk_frames = int(self._meta.get("chunk_mel_frames", 32))
            pad_vec = np.full(
                (mel.shape[1],),
                math.log(1e-6),
                dtype=np.float32,
            )
            if self._mel_mean is not None and self._mel_inv_std is not None:
                pad_vec = (
                    (math.log(1e-6) - self._mel_mean.reshape(-1))
                    * self._mel_inv_std.reshape(-1)
                ).astype(np.float32)
            caches = {
                k: np.zeros(self._cache_shapes[k], dtype=np.float32)
                for k in self._cache_names
            }
            out_idx = {o.name: i for i, o in enumerate(self._session.get_outputs())}
            lp_chunks: list[np.ndarray] = []
            for start in range(0, raw_len, chunk_frames):
                chunk = mel[start : start + chunk_frames]
                if chunk.shape[0] < chunk_frames:
                    pad = np.broadcast_to(
                        pad_vec[None, :], (chunk_frames - chunk.shape[0], mel.shape[1])
                    )
                    chunk = np.concatenate((chunk, pad), axis=0)
                outs = self._session.run(None, {"mel": chunk[None, :, :], **caches})
                lp = outs[out_idx.get("log_probs", 0)][0]
                caches = {
                    k: outs[out_idx.get(f"next_{k}", i + 1)]
                    for i, k in enumerate(self._cache_names)
                }
                lp_chunks.append(lp)
            keep = max(raw_len // 8, 1)
            lp_rows = np.concatenate(lp_chunks, axis=0)[:keep]
            text = self._decode_rows(lp_rows)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ASRResult(
            text=" ".join(text.split()),
            engine=self.name,
            language=language or "bn",
            latency_ms=round(latency_ms, 3),
            audio_duration_s=round(duration, 3),
            confidence=None,
            meta={
                "beam_size": int(self.beam_size or DEFAULT_BEAM_SIZE),
                "lm_rescored": False,
                "threads": self.threads,
                "streaming_model": True,
                "chunk_mel_frames": int(self._meta.get("chunk_mel_frames", 32)),
                "universal_bangla_banglish": True,
            },
        )

    def info(self) -> dict[str, Any]:
        size_mb = 0.0
        model_path = self.model_dir / "shobdo-ear-fc22-int8.onnx"
        if model_path.is_file():
            size_mb = round(model_path.stat().st_size / (1024 * 1024), 1)
        return {
            "engine": self.name,
            "model": "shobdo-ear-fc22-int8 (Shobdo v1.0.0 suite)",
            "model_dir": str(self.model_dir),
            "model_file_mb": size_mb,
            "model_version": self._meta.get("version"),
            "model_name": self._meta.get("model"),
            "architecture": "cache-aware streaming CTC, 1025-symbol BPE, 14 layers",
            "device": "cpu",
            "threads": self.threads,
            "beam_size": self.beam_size,
            "lm_rescored": False,
            "load_s": self._load_s,
            "license": self.license,
        }
