"""Bengali/English-safe OCR text normalisation and error metrics.

Primary metric normalisation (deterministic and documented):
  1. Unicode NFC (keeps Bengali combining signs / conjuncts valid; handles nukta forms)
  2. casefold (only affects Latin; Bengali has no case)
  3. collapse all whitespace runs to one space and strip ends
Punctuation is kept in the primary metrics. CER is computed on Unicode code points
with Levenshtein edit distance; WER on whitespace-separated tokens. This is a
string-level evaluation, not a full Unicode grapheme-cluster implementation.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from typing import Any


def normalize_text(text: str | None, *, casefold: bool = True) -> str:
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", str(text))
    # Normalise nukta-decomposed Bengali letters to their canonical precomposed forms
    # after NFC where the font/vocab uses the precomposed code point.
    if "\u09bc" in normalized:
        normalized = (
            normalized.replace("\u09a1\u09bc", "\u09dc")
            .replace("\u09a2\u09bc", "\u09dd")
            .replace("\u09af\u09bc", "\u09df")
        )
    if casefold:
        normalized = normalized.casefold()
    return " ".join(normalized.split())


def levenshtein(reference: Sequence[str], hypothesis: Sequence[str]) -> int:
    """Unit-cost Levenshtein edit distance between two token/character sequences."""
    if reference == hypothesis:
        return 0
    n, m = len(reference), len(hypothesis)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        ref_item = reference[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ref_item == hypothesis[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return int(prev[m])


def char_error_rate(reference: str, hypothesis: str, *, casefold: bool = True) -> float:
    ref = normalize_text(reference, casefold=casefold)
    hyp = normalize_text(hypothesis, casefold=casefold)
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(list(ref), list(hyp)) / len(ref)


def word_error_rate(reference: str, hypothesis: str, *, casefold: bool = True) -> float:
    ref = normalize_text(reference, casefold=casefold).split()
    hyp = normalize_text(hypothesis, casefold=casefold).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / len(ref)


def evaluate_ocr_pairs(
    pairs: Sequence[tuple[str, str]],
    *,
    casefold: bool = True,
) -> dict[str, Any]:
    """Aggregate CER/WER/exact-match for a sequence of (reference, hypothesis) pairs.

    Reports both micro (total edits / total reference units) and macro (mean of
    per-sample rates) values, because long and short samples can differ.
    """
    n = len(pairs)
    if n == 0:
        return {
            "num_samples": 0,
            "micro_cer": None,
            "macro_cer": None,
            "micro_wer": None,
            "macro_wer": None,
            "exact_match_rate": None,
            "total_reference_chars": 0,
            "total_reference_words": 0,
            "total_char_edits": 0,
            "total_word_edits": 0,
        }
    total_chars = total_words = char_edits = word_edits = exact = 0
    per_cer: list[float] = []
    per_wer: list[float] = []
    for reference, hypothesis in pairs:
        ref_norm = normalize_text(reference, casefold=casefold)
        hyp_norm = normalize_text(hypothesis, casefold=casefold)
        ref_chars, hyp_chars = list(ref_norm), list(hyp_norm)
        ref_words, hyp_words = ref_norm.split(), hyp_norm.split()
        c_edits = levenshtein(ref_chars, hyp_chars)
        w_edits = levenshtein(ref_words, hyp_words)
        total_chars += len(ref_chars)
        total_words += len(ref_words)
        char_edits += c_edits
        word_edits += w_edits
        per_cer.append(c_edits / len(ref_chars) if ref_chars else (0.0 if not hyp_chars else 1.0))
        per_wer.append(w_edits / len(ref_words) if ref_words else (0.0 if not hyp_words else 1.0))
        if ref_norm == hyp_norm:
            exact += 1
    return {
        "num_samples": n,
        "micro_cer": round(char_edits / total_chars, 4) if total_chars else 0.0,
        "macro_cer": round(sum(per_cer) / n, 4),
        "micro_wer": round(word_edits / total_words, 4) if total_words else 0.0,
        "macro_wer": round(sum(per_wer) / n, 4),
        "exact_match_rate": round(exact / n, 4),
        "total_reference_chars": total_chars,
        "total_reference_words": total_words,
        "total_char_edits": char_edits,
        "total_word_edits": word_edits,
    }
