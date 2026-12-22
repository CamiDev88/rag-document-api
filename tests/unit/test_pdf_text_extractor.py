"""The only test that runs the real pypdf instead of the fake extractor.

Every other test swaps `PdfTextExtractor` for `FakeTextExtractor`, which is
what keeps the suite fast and independent of any particular PDF. The price is
that the real adapter — the single place pypdf is called, and the only code
path an uploaded file actually travels — would otherwise have nothing behind
it: a pypdf upgrade could change what the service extracts, or stop extracting
altogether, and every other test would still pass. Since the version is
pinned, that upgrade is always a deliberate act, and this is the test meant to
answer it.
"""

from __future__ import annotations

import pytest
from pypdf.errors import PdfReadError

from rag_api.adapters.outbound.pdf_text_extractor import PdfTextExtractor


def _pdf_with_pages(pages: list[str]) -> bytes:
    """A real, minimal PDF with one page per entry in `pages`, carrying its text.

    Built here rather than committed as a fixture file, so the text being
    asserted sits beside the assertion instead of inside an opaque binary the
    repository would carry forever and nobody could review in a diff.

    ASCII throughout, which is what lets the cross-reference offsets below be
    counted in characters: every character of this string is exactly one byte
    of the finished file.
    """
    # A PDF string literal is delimited by parentheses and escaped with
    # backslashes, so those three characters would need escaping to survive.
    # No case here needs them, and silently producing a corrupt PDF would make
    # a future failure look like a pypdf problem.
    for text in pages:
        assert not set("()\\") & set(text), f"unsupported characters in {text!r}"

    font_id = 3
    page_ids = [font_id + 1 + 2 * index for index in range(len(pages))]
    kids = " ".join(f"{page_id} 0 R" for page_id in page_ids)

    objects: dict[int, str] = {
        1: "<< /Type /Catalog /Pages 2 0 R >>",
        2: f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        font_id: "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }

    for page_id, text in zip(page_ids, pages, strict=True):
        content_id = page_id + 1
        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 300] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>"
        )
        stream = f"BT /F1 12 Tf 20 150 Td ({text}) Tj ET\n"
        objects[content_id] = f"<< /Length {len(stream)} >>\nstream\n{stream}endstream"

    body = "%PDF-1.4\n"
    offsets: dict[int, int] = {}
    for number in sorted(objects):
        offsets[number] = len(body)
        body += f"{number} 0 obj\n{objects[number]}\nendobj\n"

    # The cross-reference table: a fixed-width entry per object giving the byte
    # offset it starts at, which a reader seeks straight to. The offsets can
    # only be counted once the body above is assembled.
    xref_offset = len(body)
    last = max(objects)
    entries = "".join(f"{offsets[number]:010d} 00000 n \n" for number in range(1, last + 1))

    return (
        f"{body}xref\n0 {last + 1}\n0000000000 65535 f \n{entries}"
        f"trailer\n<< /Size {last + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")


def test_the_real_extractor_returns_one_string_per_page_in_order() -> None:
    # Exact equality on purpose. Page order is what every citation's page
    # number is built on, so a library that started numbering or reordering
    # differently has to fail here rather than quietly mislabel sources.
    content = _pdf_with_pages(
        ["Refunds take five business days.", "Returns are free within 30 days."]
    )

    pages = PdfTextExtractor().extract_pages(content)

    assert pages == [
        "Refunds take five business days.",
        "Returns are free within 30 days.",
    ]


def test_a_file_that_is_not_a_pdf_fails_loudly() -> None:
    # Returning an empty page list would be worse than raising: ingestion would
    # record the generic "No extractable text found in the document" and whoever
    # uploaded it would never learn the file was not a PDF at all.
    # `IngestDocumentUseCase` catches this and keeps it as the document's
    # failure reason, so it never reaches the caller of the upload endpoint.
    with pytest.raises(PdfReadError):
        PdfTextExtractor().extract_pages(b"This is plainly not a PDF.")
