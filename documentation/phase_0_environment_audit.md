# Phase 0 — Environment Audit Report

Date: 2026-12-29 (Asia/Dhaka) · Scope: read-only inspection, no installs.

## Hardware (verified)

| Item | Result |
|---|---|
| OS | Ubuntu 26.04.1 LTS, kernel 7.0.0-56-generic, x86_64 |
| CPU | AMD Ryzen 5 3500X, 6 cores / 6 threads, up to 4.12 GHz, AVX2 |
| RAM | 15 GiB usable, ~9.5 GiB available at audit time; 4 GiB swap |
| GPU | NVIDIA GeForce GTX 1050 Ti, 4096 MiB, compute capability 6.1 (Pascal) |
| GPU memory free | ~3.4 GiB at idle (desktop uses ~0.6 GiB) |
| Driver | 580.196.07 (CUDA driver API 13.0); CUDA Toolkit / nvcc not installed |
| Root disk | 119 GiB, 50 GiB free |
| LAN | enp34s0 192.168.0.104/24; ufw active |
| Existing services | Ollama 0.40.19 on 11434 (`deepseek-r1:1.5b` local, plus a cloud model); PostgreSQL on 5432 |

## Python / tooling (verified at audit)

- System Python 3.14.4, no pip / venv / jupyter.
- `uv` 0.13.9 installed at `~/.local/bin/uv`; Git 2.53.0; ffmpeg 8.0.1.
- No ML packages installed. No JDK/Android SDK/adb. No Tesseract/espeak-ng yet.

## GPU / CUDA compatibility (critical)

- GTX 1050 Ti is Pascal `sm_61`. CUDA 13 removed Pascal support and PyTorch 2.15+
  wheels are CUDA 13-only; PyTorch 2.16 ships cu132/cu134/cu135 only.
- Latest PyTorch wheel with Pascal support: **`torch==2.14.1+cu126`** from
  `https://download.pytorch.org/whl/cu126`.
- Driver branch 580 is the final NVIDIA branch supporting pre-Turing GPUs
  (supported into 2028). Do not upgrade past 580.
- Runtime verification is performed in Phase 1 with `scripts/health_check.py`.

## Python / PyTorch recommendation

- Project-local `.venv` with Python 3.12 managed by `uv` (broader package support
  than system 3.14).
- Pin torch/torchvision/torchaudio to the `pytorch-cu126` index in `pyproject.toml`.
- System packages (later, with approval): `tesseract-ocr`, `tesseract-ocr-ben`,
  `espeak-ng`; Android tooling when Phase 11 starts.

## Storage plan (implemented after audit)

NVMe partitions p3 (`Software`, 105.6 GB), p4 (`Server`, 113 GB), p5 (`Noxious`,
124.4 GB) were unmounted ext4. After approval, **`/dev/nvme0n1p4`** was inspected
read-only (empty except `lost+found`), then:

- formatted ext4: label `SuperVisionAI`, UUID `0d796281-d42b-44db-aea4-65fd98e7e73b`,
  reserved blocks 1%;
- mounted at `/mnt/supervision-ai`, fstab entry:
  `UUID=0d796281-d42b-44db-aea4-65fd98e7e73b /mnt/supervision-ai ext4 defaults,nofail,noatime 0 2`;
- owned by `noxious:noxious`, with `models/`, `datasets/`, `storage/`, `logs/`, `backups/`;
- project directories `models`, `storage`, `logs`, `ai-research/datasets` are symlinks
  into `/mnt/supervision-ai`.

Partitions p3, p5 and all SATA partitions were left untouched.

## Preliminary model candidates (to be benchmarked in their phases)

- **Detection:** YOLO26n/YOLO11n (Ultralytics, AGPL-3.0) vs permissive RF-DETR / D-FINE
  (Apache-2.0); ByteTrack for tracking. Stairs/doors/keys need custom data.
- **OCR:** EasyOCR (Apache-2.0, Bengali) + Tesseract 5.5 + ben data; lightweight ONNX
  Bengali OCR (e.g. Shobdo Read) to evaluate; optional PaddleOCR-VL Bangla fine-tune
  (CC BY-SA 4.0) as heavy fallback. No local accuracy claims yet.
- **ASR:** Shobdo-ASR-v3-Mobile (Whisper-small fine-tune, Apache-2.0) and
  Bangla Zipformer ONNX (65.5M, weights CC BY-SA 4.0, CPU-friendly); Whisper for English.
- **TTS:** Indic Tiny TTS Bengali (22.5M, weights CC-BY-4.0, code MIT), Indic-TTS
  (MIT), Piper Bengali voice as fallback. Avoid MMS-TTS-ben (CC-BY-NC).
- **LLM:** Qwen3.5 0.8B/2B/4B (Apache-2.0) via Ollama/llama.cpp; Gemma small (Gemma
  terms) as alternative. Existing deepseek-r1:1.5b is a weak baseline.
- **VLM:** Qwen3-VL-2B (Apache-2.0) primary candidate; 4B borderline on 4 GiB VRAM.
- **Embeddings:** SigLIP / CLIP ViT-B/32 or lightweight ONNX embedder.

## Local training feasibility

- Feasible: nano detector fine-tuning on small curated datasets (slow, small batches).
- Not practical locally: Whisper/VLM/LLM fine-tuning, TTS training; use pretrained
  Bengali models. Cloud GPU only with explicit approval.

## Known bottlenecks

4 GiB VRAM (~3.4 GiB free), Pascal limitations (no Tensor Cores/BF16), PyTorch cu126
pin, 15 GiB RAM, 6 threads without SMT, multi-second CPU pipeline latency, root disk
space, active firewall, unverified Android device.
