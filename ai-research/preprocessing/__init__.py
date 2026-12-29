"""Dataset preprocessing and auditing utilities for Super Vision AI."""

from .hashing import dhash_image, hamming_distance, sha256_file
from .manifest import (
    ManifestError,
    assign_group_splits,
    read_jsonl,
    write_jsonl,
)

__all__ = [
    "ManifestError",
    "assign_group_splits",
    "dhash_image",
    "hamming_distance",
    "read_jsonl",
    "sha256_file",
    "write_jsonl",
]
