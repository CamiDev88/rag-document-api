"""Real text extractor: pulls plain text from PDF bytes, page by page."""

from __future__ import annotations

import io

from pypdf import PdfReader

from rag_api.domain.ports.text_extractor import TextExtractor


class PdfTextExtractor(TextExtractor):
    def extract_pages(self, content: bytes) -> list[str]:
        reader = PdfReader(io.BytesIO(content))
        return [page.extract_text() or "" for page in reader.pages]
