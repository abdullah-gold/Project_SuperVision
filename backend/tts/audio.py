"""Audio helpers for TTS engines and evaluation (normalisation, resampling, stats)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

TARGET_SR = 16000
DEFAULT_PEAK = 0.95


def finalize_audio(audio: Any, *, peak_limit: float = DEFAULT_PEAK) -> np.ndarray:
    """Convert to mono float32, remove non-finite samples and peak-normalise if needed.

    Some engines (notably Piper with ``normalize_audio=True``) return a waveform whose
    peak is exactly 1.0, which would clip after 16-bit PCM conversion. Scaling peaks
    above ``peak_limit`` to ``peak_limit`` keeps output in [-1, 1] without changing
    relative dynamics; quiet clips are left untouched.
    """
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    peak = float(np.max(np.abs(arr)))
    if peak > peak_limit > 0:
        arr = (arr * (peak_limit / peak)).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Resample mono float audio with SciPy's polyphase FIR resampler."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if int(orig_sr) == int(target_sr) or arr.size == 0:
        return arr.copy()
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(orig_sr), int(target_sr))
    return resample_poly(arr, int(target_sr) // g, int(orig_sr) // g).astype(np.float32)


def audio_stats(audio: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Basic objective signal stats (not a perceptual quality score)."""
    arr = np.asarray(audio, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n == 0 or not sample_rate:
        return {
            "samples": n,
            "sample_rate": int(sample_rate),
            "duration_s": 0.0,
            "peak": 0.0,
            "peak_dbfs": -120.0,
            "rms": 0.0,
            "rms_dbfs": -120.0,
            "clipping_fraction": 0.0,
            "silence_fraction": 1.0,
            "dc_offset": 0.0,
        }
    peak = float(np.max(np.abs(arr)))
    rms = float(np.sqrt(np.mean(arr * arr)))

    def dbfs(value: float) -> float:
        return round(20.0 * math.log10(max(value, 1e-6)), 2)

    return {
        "samples": n,
        "sample_rate": int(sample_rate),
        "duration_s": round(n / float(sample_rate), 4),
        "peak": round(peak, 5),
        "peak_dbfs": dbfs(peak),
        "rms": round(rms, 5),
        "rms_dbfs": dbfs(rms),
        "clipping_fraction": round(float(np.mean(np.abs(arr) >= 0.999)), 6),
        "silence_fraction": round(float(np.mean(np.abs(arr) < 1e-3)), 4),
        "dc_offset": round(float(np.mean(arr)), 6),
    }
