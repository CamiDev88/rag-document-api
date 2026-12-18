"""Data shapes returned by use cases that aren't already domain models.

`SearchHit` is the only one needed: it's a domain `SearchResult` enriched
with the document's filename, which the vector store itself doesn't know.
Everything else a use case returns is a plain domain model or list of one.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class SearchHit:
    chunk_id: str
    document_id: str
    filename: str
    content: str
    page_number: int
    score: float
