"""Local CLIP image/text embedder for visual memory (CPU by default, lazy-loaded).

The model weights must already be present under the configured cache directory
(``/mnt/supervision-ai/models/embeddings/clip`` on this machine). This class never
downloads weights at runtime; the evaluation/documentation setup step fetches them
once with an integrity-checked download outside git.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

DEFAULT_CLIP_MODEL = "ViT-B/32"
DEFAULT_EMBEDDING_DIR = Path("/mnt/supervision-ai/models/embeddings")
DEFAULT_DEVICE = "cpu"

# OpenAI CLIP checkpoint metadata (https://github.com/openai/CLIP, MIT license).
CLIP_MODELS: dict[str, dict[str, Any]] = {
    "ViT-B/32": {
        "filename": "ViT-B-32.pt",
        "embedding_dim": 512,
        "sha256": "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af",
        "url": (
            "https://openaipublic.azureedge.net/clip/models/"
            "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt"
        ),
    }
}


class EmbeddingModelNotFound(FileNotFoundError):
    """CLIP weights are missing from the local cache directory (no auto-download)."""


class CLIPEmbedder:
    """Lazy async-free wrapper around OpenAI CLIP (ViT-B/32 by default)."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_CLIP_MODEL,
        device: str = DEFAULT_DEVICE,
        cache_dir: str | Path = DEFAULT_EMBEDDING_DIR / "clip",
    ) -> None:
        if model_name not in CLIP_MODELS:
            raise ValueError(
                f"Unsupported CLIP model {model_name!r}; supported: {sorted(CLIP_MODELS)}"
            )
        if device not in ("auto", "cpu", "cuda"):
            raise ValueError("device must be one of 'auto', 'cpu', 'cuda'")
        self.model_name = model_name
        self.requested_device = device
        self.cache_dir = Path(cache_dir)
        self._device: str | None = None
        self._model: Any = None
        self._preprocess: Any = None
        self._load_s: float | None = None

    @property
    def model_path(self) -> Path:
        return self.cache_dir / CLIP_MODELS[self.model_name]["filename"]

    @property
    def embedding_dim(self) -> int:
        return int(CLIP_MODELS[self.model_name]["embedding_dim"])

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def device(self) -> str:
        if self._device is not None:
            return self._device
        if self.requested_device != "auto":
            return self.requested_device
        try:
            import torch
        except ImportError:
            return "cpu"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def load(self) -> None:
        if self._model is not None:
            return
        model_path = self.model_path
        if not model_path.is_file():
            raise EmbeddingModelNotFound(
                f"CLIP weights missing: {model_path}. Expected SHA256 "
                f"{CLIP_MODELS[self.model_name]['sha256']} from "
                f"{CLIP_MODELS[self.model_name]['url']}"
            )
        import clip
        import torch

        device = self.device
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CLIP device='cuda' requested but CUDA is not available")
        t0 = time.perf_counter()
        model, preprocess = clip.load(str(model_path), device=device, jit=False)
        model.eval()
        self._model = model
        self._preprocess = preprocess
        self._device = device
        self._load_s = round(time.perf_counter() - t0, 4)

    def _normalize(self, feature: Any) -> np.ndarray:
        vector = feature.detach().float()
        vector = vector / vector.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return vector[0].cpu().numpy().astype(np.float32, copy=False)

    def embed_image(self, image: Image.Image | str | Path) -> np.ndarray:
        self.load()
        import torch

        if not isinstance(image, Image.Image):
            with Image.open(image) as opened:
                image = opened.convert("RGB")
        else:
            image = image.convert("RGB")
        tensor = self._preprocess(image).unsqueeze(0).to(self._device)
        with torch.inference_mode():
            feature = self._model.encode_image(tensor)
        return self._normalize(feature)

    def embed_text(self, text: str) -> np.ndarray:
        self.load()
        import clip
        import torch

        clean = " ".join(str(text or "").split())
        if not clean:
            raise ValueError("Query text is empty")
        tokens = clip.tokenize([clean], truncate=True).to(self._device)
        with torch.inference_mode():
            feature = self._model.encode_text(tokens)
        return self._normalize(feature)

    def info(self) -> dict[str, Any]:
        meta = CLIP_MODELS[self.model_name]
        model_path = self.model_path
        return {
            "engine": "clip",
            "model": self.model_name,
            "format": "OpenAI CLIP PyTorch state_dict (.pt, jit=False)",
            "embedding_dim": self.embedding_dim,
            "device": self.device,
            "requested_device": self.requested_device,
            "cache_dir": str(self.cache_dir),
            "weights_file": str(model_path),
            "weights_present": model_path.is_file(),
            "weights_size_mb": (
                round(model_path.stat().st_size / (1024 * 1024), 1) if model_path.is_file() else 0.0
            ),
            "expected_sha256": meta["sha256"],
            "source_url": meta["url"],
            "license": "MIT (OpenAI CLIP code and released weights)",
            "loaded": self.loaded,
            "load_s": self._load_s,
        }
