"""Splits page text into overlapping chunks sized for embedding.

A pure function, not a port: there's nothing external to swap out, so it
doesn't need an interface — just unit tests.
"""

from __future__ import annotations

DEFAULT_MAX_CHARS = 800
DEFAULT_OVERLAP_CHARS = 100


def chunk_text(
    text: str, *, max_chars: int = DEFAULT_MAX_CHARS, overlap: int = DEFAULT_OVERLAP_CHARS
) -> list[str]:
    """Break `text` into chunks of at most `max_chars`, each overlapping the
    previous one by `overlap` characters so context isn't lost at a boundary.
    """
    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        word_len = len(word) + (1 if current else 0)
        if current and current_len + word_len > max_chars:
            chunks.append(" ".join(current))
            current, current_len = _seed_overlap(current, overlap)
        current.append(word)
        current_len += len(word) + (1 if len(current) > 1 else 0)

    if current:
        chunks.append(" ".join(current))
    return chunks


def _seed_overlap(words: list[str], overlap: int) -> tuple[list[str], int]:
    """Carry the tail of the previous chunk forward so the next one overlaps it."""
    tail: list[str] = []
    tail_len = 0
    for word in reversed(words):
        extra = len(word) + (1 if tail else 0)
        if tail_len + extra > overlap:
            break
        tail.insert(0, word)
        tail_len += extra
    return tail, tail_len
