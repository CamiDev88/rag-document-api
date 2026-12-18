from __future__ import annotations

import pytest

from rag_api.adapters.outbound.fakes.fake_document_repository import FakeDocumentRepository
from rag_api.adapters.outbound.fakes.fake_ingestion_queue import FakeIngestionQueue
from rag_api.adapters.outbound.fakes.fake_text_extractor import FakeTextExtractor
from rag_api.adapters.outbound.fakes.fake_vector_store import FakeVectorStore
from rag_api.application.use_cases.upload_document import UploadDocumentUseCase
from rag_api.domain.errors import UnsupportedFileTypeError
from rag_api.domain.models import DocumentStatus

WORKSPACE = "workspace-1"


async def test_upload_creates_a_pending_document(
    upload_document_use_case: UploadDocumentUseCase,
) -> None:
    document = await upload_document_use_case.execute(WORKSPACE, "invoice.pdf", b"irrelevant bytes")

    assert document.status == DocumentStatus.PENDING
    assert document.filename == "invoice.pdf"
    assert document.workspace_id == WORKSPACE


async def test_upload_rejects_non_pdf_files(
    upload_document_use_case: UploadDocumentUseCase,
) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        await upload_document_use_case.execute(WORKSPACE, "notes.txt", b"hello")


async def test_ingestion_marks_document_ready_and_indexes_chunks(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    document_repository: FakeDocumentRepository,
    vector_store: FakeVectorStore,
) -> None:
    pages = ["Invoices are paid within 30 days.", "Refunds take 5 business days."]
    content = FakeTextExtractor.PAGE_BREAK.join(pages)
    document = await upload_document_use_case.execute(WORKSPACE, "policy.pdf", content.encode())

    await ingestion_queue.flush()

    stored = await document_repository.get(WORKSPACE, document.id)
    assert stored is not None
    assert stored.status == DocumentStatus.READY
    assert stored.page_count == 2

    results = await vector_store.search(WORKSPACE, [0.0] * 64, top_k=10)
    assert len(results) == 2
    assert {r.page_number for r in results} == {1, 2}


async def test_page_count_includes_trailing_pages_with_no_extractable_text(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    document_repository: FakeDocumentRepository,
) -> None:
    # A blank/image-only last page yields zero chunks for that page, but it
    # is still a real page — page_count must come from the page list, not
    # from the highest page_number that happened to produce a chunk.
    pages = ["Invoices are paid within 30 days.", ""]
    content = FakeTextExtractor.PAGE_BREAK.join(pages)
    document = await upload_document_use_case.execute(WORKSPACE, "policy.pdf", content.encode())

    await ingestion_queue.flush()

    stored = await document_repository.get(WORKSPACE, document.id)
    assert stored is not None
    assert stored.status == DocumentStatus.READY
    assert stored.page_count == 2


async def test_ingestion_marks_document_failed_when_there_is_no_extractable_text(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    document_repository: FakeDocumentRepository,
) -> None:
    document = await upload_document_use_case.execute(WORKSPACE, "blank.pdf", b"")

    await ingestion_queue.flush()

    stored = await document_repository.get(WORKSPACE, document.id)
    assert stored is not None
    assert stored.status == DocumentStatus.FAILED
    assert stored.error_message is not None
