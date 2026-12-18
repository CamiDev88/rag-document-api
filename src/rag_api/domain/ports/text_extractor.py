"""Outbound port: pulling plain text out of an uploaded file, page by page.

Not listed among the four "headline" ports (LLM, embeddings, vector store,
document repository) but kept abstract anyway so ingestion can be unit
tested without parsing real PDF bytes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class TextExtractor(ABC):
    @abstractmethod
    def extract_pages(self, content: bytes) -> list[str]:
        """Return the plain text of each page, in order, for a PDF's bytes."""
        raise NotImplementedError
