"""Deterministic text extractor used by tests. No real PDF parsing."""

from __future__ import annotations

from rag_api.domain.ports.text_extractor import TextExtractor


class FakeTextExtractor(TextExtractor):
    """Returns canned pages, or decodes the bytes as UTF-8 text per "page".

    Tests can simply pass the content they want extracted as plain bytes
    (e.g. `b"page one---PAGEBREAK---page two"`) instead of a real PDF.
    """

    PAGE_BREAK = "---PAGEBREAK---"

    def extract_pages(self, content: bytes) -> list[str]:
        text = content.decode("utf-8", errors="replace")
        return text.split(self.PAGE_BREAK) if text else [""]
