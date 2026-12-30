"""Bengali/English ASR text normalisation and error metrics (WER / CER).

Primary metric normalisation (deterministic and documented):
  1. Unicode NFC.
  2. Bengali nukta canonicalisation: ড+়→ড়, ঢ+়→ঢ়, য+়→য়.
  3. Remove zero-width joiners/non-joiners (U+200B/200C/200D, BOM, soft hyphen);
     ASR tokenizers do not model Bengali orthographic joiners reliably.
  4. Remove Unicode punctuation (P*) and symbols (S*) by deletion; letters, combining
     marks and digits are preserved. This means ``don't`` → ``dont`` and
     ``রাজধানী।`` → ``রাজধানী``; no words are split at punctuation.
  5. casefold (affects Latin only), collapse whitespace, strip ends.

WER is computed on whitespace-separated tokens, CER on Unicode code points, both with
unit-cost Levenshtein distance. Micro rates pool edits and reference units across
utterances; macro rates average per-utterance rates. CER over code points is not a
full Unicode grapheme-cluster metric (a Bengali vowel sign is one unit).
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from typing import Any

_ZERO_WIDTH = ("\u200b", "\u200c", "\u200d", "\ufeff", "\u00ad")


def normalize_asr_text(
    text: str | None,
    *,
    casefold: bool = True,
    strip_punctuation: bool = True,
) -> str:
    if not text:
        return ""
    normalized = unicodedata.normalize("NFC", str(text))
    if "\u09bc" in normalized:
        normalized = (
            normalized.replace("\u09a1\u09bc", "\u09dc")
            .replace("\u09a2\u09bc", "\u09dd")
            .replace("\u09af\u09bc", "\u09df")
        )
    for ch in _ZERO_WIDTH:
        if ch in normalized:
            normalized = normalized.replace(ch, "")
    if strip_punctuation:
        normalized = "".join(
            ch
            for ch in normalized
            if not unicodedata.category(ch).startswith(("P", "S"))
        )
    if casefold:
        normalized = normalized.casefold()
    return " ".join(normalized.split())


def levenshtein(reference: Sequence[Any], hypothesis: Sequence[Any]) -> int:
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


def word_edit_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> dict[str, int]:
    """Return substitution/insertion/deletion counts for the optimal word alignment."""
    n, m = len(reference), len(hypothesis)
    if n == 0:
        return {"substitutions": 0, "insertions": m, "deletions": 0}
    if m == 0:
        return {"substitutions": 0, "insertions": 0, "deletions": n}
    # dp[i][j] = edit distance between reference[:i] and hypothesis[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ref_item = reference[i - 1]
        row, prev_row = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ref_item == hypothesis[j - 1] else 1
            row[j] = min(prev_row[j] + 1, row[j - 1] + 1, prev_row[j - 1] + cost)
    subs = ins = dels = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (
            0 if reference[i - 1] == hypothesis[j - 1] else 1
        ):
            if reference[i - 1] != hypothesis[j - 1]:
                subs += 1
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dels += 1
            i -= 1
        else:
            ins += 1
            j -= 1
    return {"substitutions": subs, "insertions": ins, "deletions": dels}


def word_error_rate(
    reference: str,
    hypothesis: str,
    *,
    casefold: bool = True,
    strip_punctuation: bool = True,
) -> float:
    ref = normalize_asr_text(
        reference, casefold=casefold, strip_punctuation=strip_punctuation
    ).split()
    hyp = normalize_asr_text(
        hypothesis, casefold=casefold, strip_punctuation=strip_punctuation
    ).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(ref, hyp) / len(ref)


def char_error_rate(
    reference: str,
    hypothesis: str,
    *,
    casefold: bool = True,
    strip_punctuation: bool = True,
) -> float:
    ref = normalize_asr_text(
        reference, casefold=casefold, strip_punctuation=strip_punctuation
    )
    hyp = normalize_asr_text(
        hypothesis, casefold=casefold, strip_punctuation=strip_punctuation
    )
    if not ref:
        return 0.0 if not hyp else 1.0
    return levenshtein(list(ref), list(hyp)) / len(ref)


def evaluate_asr_pairs(
    pairs: Sequence[tuple[str, str]],
    *,
    casefold: bool = True,
    strip_punctuation: bool = True,
) -> dict[str, Any]:
    """Aggregate WER/CER/exact-match for a sequence of (reference, hypothesis) pairs."""
    n = len(pairs)
    if n == 0:
        return {
            "num_samples": 0,
            "micro_wer": None,
            "macro_wer": None,
            "micro_cer": None,
            "macro_cer": None,
            "exact_match_rate": None,
            "empty_prediction_rate": None,
            "total_reference_words": 0,
            "total_reference_chars": 0,
            "total_word_edits": 0,
            "total_char_edits": 0,
            "substitutions": 0,
            "insertions": 0,
            "deletions": 0,
        }
    total_words = total_chars = word_edits = char_edits = exact = empty = 0
    substitutions = insertions = deletions = 0
    per_wer: list[float] = []
    per_cer: list[float] = []
    for reference, hypothesis in pairs:
        ref_norm = normalize_asr_text(
            reference, casefold=casefold, strip_punctuation=strip_punctuation
        )
        hyp_norm = normalize_asr_text(
            hypothesis, casefold=casefold, strip_punctuation=strip_punctuation
        )
        ref_words, hyp_words = ref_norm.split(), hyp_norm.split()
        c_edits = levenshtein(list(ref_norm), list(hyp_norm))
        w_edits = levenshtein(ref_words, hyp_words)
        ops = word_edit_counts(ref_words, hyp_words)
        total_words += len(ref_words)
        total_chars += len(ref_norm)
        word_edits += w_edits
        char_edits += c_edits
        substitutions += ops["substitutions"]
        insertions += ops["insertions"]
        deletions += ops["deletions"]
        per_wer.append(w_edits / len(ref_words) if ref_words else (0.0 if not hyp_words else 1.0))
        per_cer.append(c_edits / len(ref_norm) if ref_norm else (0.0 if not hyp_norm else 1.0))
        if ref_norm == hyp_norm:
            exact += 1
        if not hyp_norm:
            empty += 1
    return {
        "num_samples": n,
        "micro_wer": round(word_edits / total_words, 4) if total_words else 0.0,
        "macro_wer": round(sum(per_wer) / n, 4),
        "micro_cer": round(char_edits / total_chars, 4) if total_chars else 0.0,
        "macro_cer": round(sum(per_cer) / n, 4),
        "exact_match_rate": round(exact / n, 4),
        "empty_prediction_rate": round(empty / n, 4),
        "total_reference_words": total_words,
        "total_reference_chars": total_chars,
        "total_word_edits": word_edits,
        "total_char_edits": char_edits,
        "substitutions": substitutions,
        "insertions": insertions,
        "deletions": deletions,
    }
