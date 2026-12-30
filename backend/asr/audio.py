"""Audio loading, resampling, deterministic corruptions and chunking for ASR evaluation.

All engines consume 16 kHz mono float32 PCM in [-1, 1]. Files are read with
``soundfile`` (libsndfile) and resampled with SciPy's polyphase FIR resampler.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

TARGET_SR = 16000
CORRUPTIONS = (
    "clean",
    "noise_20db",
    "noise_10db",
    "noise_5db",
    "noise_0db",
    "telephony",
    "low_volume",
)


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Resample mono float audio to ``target_sr`` with a polyphase FIR filter."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if int(orig_sr) == int(target_sr) or arr.size == 0:
        return arr.copy()
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    return resample_poly(arr, up, down).astype(np.float32)


def load_audio(
    path: str | Path,
    *,
    target_sr: int = TARGET_SR,
    mono: bool = True,
) -> tuple[np.ndarray, int]:
    """Read an audio file into float32 [-1, 1] mono PCM at ``target_sr``."""
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if data.size == 0:
        return np.zeros((0,), dtype=np.float32), int(sr)
    if mono and data.shape[1] > 1:
        data = data.mean(axis=1, dtype=np.float32)
    elif data.shape[1] == 1:
        data = data[:, 0]
    else:
        data = data.reshape(-1)
    audio = resample_audio(data.astype(np.float32, copy=False), int(sr), target_sr)
    return np.ascontiguousarray(audio, dtype=np.float32), int(target_sr)


def duration_s(audio: np.ndarray, sample_rate: int = TARGET_SR) -> float:
    return float(len(audio)) / float(sample_rate) if sample_rate else 0.0


def rms_dbfs(audio: np.ndarray) -> float:
    arr = np.asarray(audio, dtype=np.float64)
    if arr.size == 0:
        return -120.0
    rms = math.sqrt(float(np.mean(arr * arr)))
    return round(20.0 * math.log10(max(rms, 1e-6)), 2)


def _seed_for(seed: int | None, key: str | None) -> int:
    base = 0 if seed is None else int(seed)
    if key is None:
        return base
    digest = hashlib.sha256(f"{base}:{key}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def add_white_noise(
    audio: np.ndarray,
    snr_db: float,
    *,
    seed: int = 42,
    key: str | None = None,
) -> np.ndarray:
    """Additive white Gaussian noise at a target SNR relative to the speech power.

    Deterministic for a given (seed, key). Output is clipped to [-1, 1].
    """
    arr = np.asarray(audio, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return arr.astype(np.float32)
    signal_power = float(np.mean(arr * arr))
    if signal_power <= 0.0:
        return arr.astype(np.float32)
    noise_power = signal_power / (10.0 ** (float(snr_db) / 10.0))
    rng = np.random.default_rng(_seed_for(seed, key))
    noise = rng.normal(0.0, math.sqrt(noise_power), size=arr.shape)
    return np.clip(arr + noise, -1.0, 1.0).astype(np.float32)


def telephony_filter(audio: np.ndarray, sample_rate: int = TARGET_SR) -> np.ndarray:
    """Band-limit to 300–3400 Hz (telephone channel proxy) with a 4th-order Butterworth."""
    arr = np.asarray(audio, dtype=np.float64).reshape(-1)
    if arr.size < 32:
        return arr.astype(np.float32)
    from scipy.signal import butter, sosfilt

    sos = butter(4, [300.0, 3400.0], btype="bandpass", fs=float(sample_rate), output="sos")
    return sosfilt(sos, arr).astype(np.float32)


def corrupt_audio(
    audio: np.ndarray,
    condition: str,
    *,
    sample_rate: int = TARGET_SR,
    seed: int = 42,
    key: str | None = None,
) -> np.ndarray:
    """Apply a deterministic robustness condition. Unknown names raise ValueError."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if condition == "clean":
        return arr.copy()
    if condition.startswith("noise_") and condition.endswith("db"):
        snr = float(condition[len("noise_") : -2])
        return add_white_noise(arr, snr, seed=seed, key=key)
    if condition == "telephony":
        return telephony_filter(arr, sample_rate)
    if condition == "low_volume":
        return (arr * 0.15).astype(np.float32)
    raise ValueError(f"Unknown corruption condition: {condition!r}; expected one of {CORRUPTIONS}")


def split_long_audio(
    audio: np.ndarray,
    *,
    sample_rate: int = TARGET_SR,
    max_s: float = 18.0,
    min_s: float = 4.0,
) -> list[np.ndarray]:
    """Split audio longer than ``max_s`` at low-energy points (for non-streaming models).

    Short audio is returned as a single chunk. Splits are placed near equal intervals
    inside a ±1 s search window by choosing the 50 ms frame with the lowest RMS energy.
    """
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    total_s = duration_s(arr, sample_rate)
    if total_s <= max_s:
        return [arr] if arr.size else []
    n_chunks = math.ceil(total_s / max_s)
    target_len = total_s / n_chunks
    frame = max(1, int(0.05 * sample_rate))
    boundaries = [0]
    for i in range(1, n_chunks):
        nominal = i * target_len
        lo = max(boundaries[-1] + min_s, nominal - 1.0)
        hi = min(total_s - min_s, nominal + 1.0)
        if hi <= lo:
            pos = round(nominal * sample_rate)
        else:
            lo_idx = int(lo * sample_rate)
            hi_idx = int(hi * sample_rate)
            segment = arr[lo_idx:hi_idx]
            n_frames = len(segment) // frame
            if n_frames < 1:
                pos = round(nominal * sample_rate)
            else:
                energies = [
                    float(np.mean(segment[k * frame : (k + 1) * frame] ** 2))
                    for k in range(n_frames)
                ]
                best = int(np.argmin(energies))
                pos = round(lo_idx + (best + 0.5) * frame)
        boundaries.append(pos)
    boundaries.append(len(arr))
    return [arr[boundaries[i] : boundaries[i + 1]] for i in range(len(boundaries) - 1) if boundaries[i + 1] > boundaries[i]]


def audio_summary(audio: np.ndarray, sample_rate: int = TARGET_SR) -> dict[str, Any]:
    return {
        "duration_s": round(duration_s(audio, sample_rate), 3),
        "rms_dbfs": rms_dbfs(audio),
        "samples": len(audio),
        "sample_rate": int(sample_rate),
    }
