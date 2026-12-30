"""Text preparation and sentence/chunk segmentation for streaming TTS.

Bengali uses the danda ``।`` (and double danda ``॥``) as sentence terminators, while
English uses ``.``, ``?``, ``!`` and ``;``. Long sentences are further split at commas
or whitespace so each synthesis call stays short; shorter chunks reduce time-to-first
audio and make barge-in cancellation stop sooner.
"""

from __future__ import annotations

import re
import unicodedata

_SENTENCE_SPLIT = re.compile(r"(?<=[।॥?!.;])\s+")
_CLAUSE_SPLIT = re.compile(r"(?<=[,،;:])\s+")


def normalize_tts_text(text: str | None) -> str:
    """Unicode NFC + collapse all whitespace runs to single spaces; strip ends."""
    if not text:
        return ""
    return " ".join(unicodedata.normalize("NFC", str(text)).split())


def _split_words(text: str, max_chars: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    pieces: list[str] = []
    current: list[str] = []
    current_len = 0
    for word in words:
        if len(word) > max_chars:
            if current:
                pieces.append(" ".join(current))
                current, current_len = [], 0
            for start in range(0, len(word), max_chars):
                pieces.append(word[start : start + max_chars])
            continue
        extra = len(word) + (1 if current else 0)
        if current and current_len + extra > max_chars:
            pieces.append(" ".join(current))
            current, current_len = [word], len(word)
        else:
            current.append(word)
            current_len += extra
    if current:
        pieces.append(" ".join(current))
    return pieces


def split_text_for_tts(text: str | None, *, max_chars: int = 180) -> list[str]:
    """Split text into ordered chunks of at most ``max_chars`` Unicode code points.

    Sentence punctuation is kept attached to its sentence. Comma/semicolon clauses are
    used as secondary split points, then whitespace; a single over-long word is hard-split.
    Empty/whitespace-only text returns an empty list.
    """
    if max_chars < 8:
        raise ValueError("max_chars must be >= 8")
    clean = normalize_tts_text(text)
    if not clean:
        return []
    chunks: list[str] = []
    for sentence in (part.strip() for part in _SENTENCE_SPLIT.split(clean)):
        if not sentence:
            continue
        if len(sentence) <= max_chars:
            chunks.append(sentence)
            continue
        current = ""
        for clause in (part.strip() for part in _CLAUSE_SPLIT.split(sentence)):
            if not clause:
                continue
            candidate = f"{current} {clause}".strip()
            if len(candidate) <= max_chars:
                current = candidate
                continue
            if current:
                chunks.append(current)
                current = ""
            if len(clause) <= max_chars:
                current = clause
            else:
                chunks.extend(_split_words(clause, max_chars))
        if current:
            chunks.append(current)
    return [chunk for chunk in (c.strip() for c in chunks) if chunk]
