"""Local image/audio decode and WAV encoding helpers for API jobs (Phase 9).

These helpers run inside queue worker threads, never in request handlers. They validate
input with explicit size/pixel/duration limits and convert failures into safe
``TaskError`` messages (no server paths or third-party exception text leak to clients).
"""

from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image, ImageOps

from backend.asr.audio import TARGET_SR, resample_audio

from .errors import TaskError

MAX_IMAGE_PIXELS = 25_000_000


def decode_image_bytes(
    raw: bytes,
    *,
    max_pixels: int = MAX_IMAGE_PIXELS,
    draft_side: int | None = None,
) -> Image.Image:
    """Decode untrusted image bytes to an upright RGB PIL image with pixel limits.

    ``draft_side`` enables the JPEG-only DCT draft decode (Phase 13): the image is decoded at
    the smallest scale that keeps both sides >= ``draft_side`` (no-op for smaller images,
    PNG/WebP, or non-JPEG data). The full-resolution pixel limit is always checked first.
    """
    if not raw:
        raise TaskError("empty_file", "Uploaded file is empty.", status_code=400)
    try:
        with Image.open(io.BytesIO(raw)) as opened:
            width, height = opened.size
            if width <= 0 or height <= 0:
                raise TaskError("invalid_image", "Uploaded image has no pixels.", status_code=400)
            if int(width) * int(height) > int(max_pixels):
                raise TaskError(
                    "image_too_large",
                    f"Image exceeds the {max_pixels} pixel limit.",
                    status_code=413,
                )
            if draft_side is not None and int(draft_side) > 0:
                # draft() must be called before load(); PIL ignores it for non-JPEG images.
                opened.draft("RGB", (int(draft_side), int(draft_side)))
            opened.load()
            upright = ImageOps.exif_transpose(opened)
            rgb = upright.convert("RGB")
            return rgb.copy()
    except TaskError:
        raise
    except Image.DecompressionBombError as exc:
        raise TaskError(
            "image_too_large", "Image exceeds the pixel limit.", status_code=413
        ) from exc
    except Exception as exc:
        raise TaskError(
            "invalid_image",
            "Uploaded file is not a supported image.",
            status_code=400,
        ) from exc


def decode_audio_bytes(
    raw: bytes,
    *,
    max_audio_s: float,
    target_sr: int = TARGET_SR,
) -> tuple[np.ndarray, float]:
    """Decode untrusted audio bytes to 16 kHz mono float32 PCM with a duration cap."""
    if not raw:
        raise TaskError("empty_file", "Uploaded file is empty.", status_code=400)
    try:
        import soundfile as sf

        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    except Exception as exc:
        raise TaskError(
            "invalid_audio",
            "Uploaded file is not a supported audio file.",
            status_code=400,
        ) from exc
    if data.size == 0 or int(sr) <= 0:
        raise TaskError("empty_audio", "Uploaded audio contains no samples.", status_code=400)
    if data.shape[1] > 1:
        mono = data.mean(axis=1, dtype=np.float32)
    else:
        mono = data[:, 0]
    audio = resample_audio(np.asarray(mono, dtype=np.float32), int(sr), int(target_sr))
    audio = np.ascontiguousarray(audio, dtype=np.float32)
    duration = float(audio.size) / float(target_sr)
    if duration > float(max_audio_s):
        raise TaskError(
            "audio_too_long",
            f"Audio duration exceeds the {float(max_audio_s):.0f} second limit.",
            status_code=413,
        )
    return audio, duration


def encode_wav_base64(audio: np.ndarray, sample_rate: int) -> str:
    """Encode mono float32 audio as base64 PCM16 WAV (for JSON job results)."""
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(
        buffer,
        np.asarray(audio, dtype=np.float32).reshape(-1),
        int(sample_rate),
        format="WAV",
        subtype="PCM_16",
    )
    return base64.b64encode(buffer.getvalue()).decode("ascii")


__all__ = ["MAX_IMAGE_PIXELS", "decode_audio_bytes", "decode_image_bytes", "encode_wav_base64"]
