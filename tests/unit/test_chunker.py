from __future__ import annotations

from rag_api.ingestion.chunker import chunk_text


def test_empty_text_produces_no_chunks() -> None:
    assert chunk_text("") == []


def test_short_text_fits_in_a_single_chunk() -> None:
    chunks = chunk_text("A short sentence.", max_chars=800, overlap=100)
    assert chunks == ["A short sentence."]


def test_long_text_is_split_into_multiple_chunks_within_the_size_limit() -> None:
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_text(text, max_chars=100, overlap=20)

    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_consecutive_chunks_overlap_so_context_is_not_lost_at_the_boundary() -> None:
    text = " ".join(f"word{i}" for i in range(200))
    chunks = chunk_text(text, max_chars=100, overlap=30)

    first_tail = set(chunks[0].split()[-4:])
    second_head = set(chunks[1].split()[:4])
    assert first_tail & second_head
