#!/usr/bin/env python3
"""Generate tiny synthetic ASR evaluation sets with local TTS (pipeline checks only).

Two synthetic test sets (20-60 utterances, all split=test, evaluation-only):

  synthetic_en_tts
      English phrases from ``data/en_seed_phrases.txt`` spoken by Piper TTS
      ``en_US-lessac-medium`` (rhasspy/piper-voices, MIT). Requires ``piper-tts``:
          uv run --with piper-tts python ai-research/preprocessing/make_synthetic_speech.py --mode en

  synthetic_mixed_tts
      Bengali-English mixed phrases from ``data/mix_seed_phrases.txt`` spoken by
      Shobdo Voice v2 Pro (Apache-2.0, Bangla-native code-mixed G2P) from the upstream
      repository (github.com/muhib-karim/shobdo); voices bd_female / bd_male alternate.
          uv run python ai-research/preprocessing/make_synthetic_speech.py --mode mixed --shobdo-repo /path/to/shobdo

These are NOT natural speech and must never be used for real-world accuracy claims.
TTS text normalisation (numbers, currency symbols) may differ from the written phrase.
Audio is resampled to 16 kHz mono 16-bit PCM WAV and written under the data root.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from preprocessing.hashing import sha256_file
    from preprocessing.manifest import write_jsonl
except ImportError:  # running from inside ai-research/preprocessing
    from hashing import sha256_file  # type: ignore[no-redef]
    from manifest import write_jsonl  # type: ignore[no-redef]

DEFAULT_DATA_ROOT = Path("/mnt/supervision-ai/datasets")
DEFAULT_PIPER_DIR = Path("/mnt/supervision-ai/models/tts/piper")
SEED_DIR = Path(__file__).resolve().parent / "data"
TARGET_SR = 16000


def read_phrases(path: Path) -> list[str]:
    phrases: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#"):
            phrases.append(stripped)
    return phrases


def _resample(audio: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if int(orig_sr) == int(target_sr):
        return arr
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(orig_sr), int(target_sr))
    return resample_poly(arr, target_sr // g, orig_sr // g).astype(np.float32)


def _prepare(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    arr = _resample(audio, orig_sr)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.98:
        arr = arr * (0.95 / peak)
    return arr.astype(np.float32)


def _build_dataset(
    *,
    name: str,
    phrases: list[str],
    voices: list[str],
    audio: list[np.ndarray],
    data_root: Path,
    license_text: str,
    generator: str,
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    dataset_dir = data_root / "speech" / name
    wav_dir = dataset_dir / "audio"
    manifest_dir = dataset_dir / "manifests"
    wav_dir.mkdir(parents=True, exist_ok=True)
    manifest_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for idx, (text, voice, clip) in enumerate(zip(phrases, voices, audio, strict=True), start=1):
        wav_path = wav_dir / f"{idx:03d}.wav"
        sf.write(str(wav_path), clip, TARGET_SR, subtype="PCM_16")
        rel = wav_path.relative_to(data_root).as_posix()
        duration = round(len(clip) / float(TARGET_SR), 3)
        sample_id = f"{name}:test:{idx:03d}"
        records.append(
            {
                "dataset": name,
                "sample_id": sample_id,
                "task": "asr",
                "split": "test",
                "source_group": f"{name}:{voice}",
                "path": rel,
                "text": text,
                "duration_s": duration,
                "sha256": sha256_file(wav_path),
                "language": "en" if name == "synthetic_en_tts" else "bn+en",
                "license": license_text,
                "meta": {
                    "synthetic": True,
                    "tts_engine": generator,
                    "voice": voice,
                    "phrase_index": idx,
                    "sample_rate": TARGET_SR,
                    "channels": 1,
                    "subtype": "PCM_16",
                    "purpose": "pipeline_check_only",
                    **extra_meta,
                },
            }
        )
    manifest_path = manifest_dir / "manifest.jsonl"
    write_jsonl(manifest_path, records)
    total_s = round(sum(float(r["duration_s"]) for r in records), 2)
    readme = dataset_dir / "README.md"
    readme.write_text(
        f"# {name} (synthetic ASR pipeline check)\n\n"
        f"- Utterances: {len(records)} (split=test, evaluation only)\n"
        f"- Total audio: {total_s} s, 16 kHz mono 16-bit PCM WAV\n"
        f"- Generator: {generator}\n"
        f"- Voices: {', '.join(sorted(set(voices)))}\n"
        f"- Phrases: `ai-research/preprocessing/data/` seed list\n"
        f"- License: {license_text}\n\n"
        "Synthetic TTS audio generated locally for ASR pipeline validation only; it is\n"
        "not natural speech and must not be reported as real-world accuracy.\n",
        encoding="utf-8",
    )
    return {
        "dataset": name,
        "manifest": str(manifest_path),
        "num_utterances": len(records),
        "total_duration_s": total_s,
        "mean_duration_s": round(total_s / max(1, len(records)), 2),
        "voices": sorted(set(voices)),
        "license": license_text,
        "generator": generator,
    }


def generate_en(*, data_root: Path, piper_dir: Path) -> dict[str, Any]:
    from piper import PiperVoice, SynthesisConfig

    onnx_path = piper_dir / "en_US-lessac-medium.onnx"
    config_path = piper_dir / "en_US-lessac-medium.onnx.json"
    if not onnx_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(f"Piper voice files not found in {piper_dir}")
    phrases = read_phrases(SEED_DIR / "en_seed_phrases.txt")
    voice = PiperVoice.load(str(onnx_path), config_path=str(config_path))
    syn = SynthesisConfig()
    audio: list[np.ndarray] = []
    for text in phrases:
        chunks = list(voice.synthesize(text, syn_config=syn))
        sr = int(chunks[0].sample_rate)
        clip = np.concatenate([np.asarray(c.audio_float_array, dtype=np.float32) for c in chunks])
        audio.append(_prepare(clip, sr))
    voices = ["en_US-lessac-medium"] * len(phrases)
    return _build_dataset(
        name="synthetic_en_tts",
        phrases=phrases,
        voices=voices,
        audio=audio,
        data_root=data_root,
        license_text="synthetic (Piper TTS voice en_US-lessac-medium; audio locally generated)",
        generator="piper-tts + rhasspy/piper-voices en_US-lessac-medium",
        extra_meta={"seed_phrases_file": "en_seed_phrases.txt", "piper_voice": "en_US-lessac-medium"},
    )


def generate_mixed(*, data_root: Path, shobdo_repo: Path) -> dict[str, Any]:
    if not (shobdo_repo / "shobdo" / "__init__.py").is_file():
        raise FileNotFoundError(
            f"Shobdo upstream repo not found at {shobdo_repo} (pass --shobdo-repo). "
            "Expected github.com/muhib-karim/shobdo (Apache-2.0)."
        )
    sys.path.insert(0, str(shobdo_repo))
    from shobdo import VoiceONNX  # type: ignore[import-not-found]

    model_path = shobdo_repo / "web" / "models" / "shobdo-voice-v2-pro-int8.onnx"
    if not model_path.is_file():
        raise FileNotFoundError(f"Shobdo Voice v2 model not found: {model_path}")
    engine = VoiceONNX(model_path, threads=4)
    phrases = read_phrases(SEED_DIR / "mix_seed_phrases.txt")
    voice_cycle = ["bd_female", "bd_male"]
    audio: list[np.ndarray] = []
    voices: list[str] = []
    for idx, text in enumerate(phrases):
        voice_name = voice_cycle[idx % len(voice_cycle)]
        clip, sr = engine.speak(text, voice=voice_name)
        audio.append(_prepare(np.asarray(clip, dtype=np.float32), int(sr)))
        voices.append(f"shobdo_v2_pro_{voice_name}")
    return _build_dataset(
        name="synthetic_mixed_tts",
        phrases=phrases,
        voices=voices,
        audio=audio,
        data_root=data_root,
        license_text="synthetic (Shobdo Voice v2 Pro TTS, Apache-2.0; audio locally generated)",
        generator="shobdo upstream db650b3f shobdo-voice-v2-pro-int8 (24 kHz -> 16 kHz)",
        extra_meta={"seed_phrases_file": "mix_seed_phrases.txt", "shobdo_voice": "v2-pro-int8"},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("en", "mixed"), required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--piper-dir", type=Path, default=DEFAULT_PIPER_DIR)
    parser.add_argument("--shobdo-repo", type=Path, default=Path("/tmp/opencode/shobdo_repo"))
    args = parser.parse_args(argv)
    if args.mode == "en":
        summary = generate_en(data_root=args.data_root, piper_dir=args.piper_dir)
    else:
        summary = generate_mixed(data_root=args.data_root, shobdo_repo=args.shobdo_repo)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
