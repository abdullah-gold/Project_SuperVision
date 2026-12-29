"""File hashing and perceptual image hashing for duplicate detection."""

from __future__ import annotations

import hashlib
from pathlib import Path

from PIL import Image


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def dhash_image(path: Path | str, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) for an image.

    Near-duplicate images (resized, recompressed, slightly adjusted) produce hashes
    with a small Hamming distance. Use :func:`hamming_distance` to compare.
    """
    if hash_size < 1:
        raise ValueError("hash_size must be >= 1")
    with Image.open(path) as image:
        gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        pixels = gray.tobytes()

    bits = 0
    width = hash_size + 1
    for row in range(hash_size):
        base = row * width
        for col in range(hash_size):
            left = pixels[base + col]
            right = pixels[base + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)
    return f"{bits:0{hash_size * hash_size // 4}x}"


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Return the Hamming distance between two equal-length hex hashes."""
    value_a = int(hash_a, 16)
    value_b = int(hash_b, 16)
    return (value_a ^ value_b).bit_count()
