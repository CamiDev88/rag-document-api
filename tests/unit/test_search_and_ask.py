from __future__ import annotations

import pytest

from rag_api.adapters.outbound.fakes.fake_document_repository import FakeDocumentRepository
from rag_api.adapters.outbound.fakes.fake_embedding_provider import FakeEmbeddingProvider
from rag_api.adapters.outbound.fakes.fake_ingestion_queue import FakeIngestionQueue
from rag_api.adapters.outbound.fakes.fake_text_extractor import FakeTextExtractor
from rag_api.adapters.outbound.fakes.fake_vector_store import FakeVectorStore
from rag_api.application.use_cases.ask_question import NO_CONTEXT_ANSWER, AskQuestionUseCase
from rag_api.application.use_cases.search_documents import SearchDocumentsUseCase
from rag_api.application.use_cases.upload_document import UploadDocumentUseCase
from rag_api.domain.errors import InvalidTopKError
from rag_api.domain.models import Chunk, Document

WORKSPACE = "workspace-1"


async def _upload_and_index(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    filename: str,
    pages: list[str],
) -> None:
    content = FakeTextExtractor.PAGE_BREAK.join(pages)
    await upload_document_use_case.execute(WORKSPACE, filename, content.encode())
    await ingestion_queue.flush()


async def test_search_returns_no_hits_for_an_empty_workspace(
    search_documents_use_case: SearchDocumentsUseCase,
) -> None:
    hits = await search_documents_use_case.execute(WORKSPACE, "refund policy")
    assert hits == []


async def test_search_ranks_the_most_relevant_chunk_first(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    search_documents_use_case: SearchDocumentsUseCase,
) -> None:
    await _upload_and_index(
        upload_document_use_case,
        ingestion_queue,
        "policy.pdf",
        [
            "Refunds are processed within five business days of the request.",
            "Office hours are nine to five.",
        ],
    )

    hits = await search_documents_use_case.execute(WORKSPACE, "refund request", top_k=2)

    assert hits[0].filename == "policy.pdf"
    assert "refund" in hits[0].content.lower()
    assert hits[0].score >= hits[-1].score


async def test_search_without_top_k_uses_the_configured_default(
    embedding_provider: FakeEmbeddingProvider,
    vector_store: FakeVectorStore,
    document_repository: FakeDocumentRepository,
) -> None:
    use_case = SearchDocumentsUseCase(
        embedding_provider, vector_store, document_repository, default_top_k=1
    )

    # Three distinct documents, each with one chunk; default_top_k=1 should
    # cap the results even though top_k itself is omitted.
    for i in range(3):
        document = Document(workspace_id=WORKSPACE, filename=f"doc-{i}.pdf")
        await document_repository.save(document, b"content")
        [embedding] = await embedding_provider.embed([f"content {i}"])
        await vector_store.index(
            [
                Chunk(
                    document_id=document.id,
                    workspace_id=WORKSPACE,
                    content=f"content {i}",
                    page_number=1,
                    chunk_index=0,
                    embedding=embedding,
                )
            ]
        )

    hits = await use_case.execute(WORKSPACE, "content")
    assert len(hits) == 1


async def test_search_rejects_top_k_outside_the_allowed_range(
    search_documents_use_case: SearchDocumentsUseCase,
) -> None:
    with pytest.raises(InvalidTopKError):
        await search_documents_use_case.execute(WORKSPACE, "refund", top_k=0)

    with pytest.raises(InvalidTopKError):
        await search_documents_use_case.execute(WORKSPACE, "refund", top_k=21)


async def test_ask_question_without_any_document_returns_the_no_context_answer(
    ask_question_use_case: AskQuestionUseCase,
) -> None:
    answer = await ask_question_use_case.execute(WORKSPACE, "What is the refund policy?")

    assert answer.text == NO_CONTEXT_ANSWER
    assert answer.citations == []


async def test_ask_question_cites_the_source_page_used_to_answer(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    ask_question_use_case: AskQuestionUseCase,
) -> None:
    await _upload_and_index(
        upload_document_use_case,
        ingestion_queue,
        "policy.pdf",
        ["Refunds are processed within five business days of the request."],
    )

    answer = await ask_question_use_case.execute(WORKSPACE, "How long do refunds take?")

    assert answer.text  # the fake LLM always returns something non-empty
    assert len(answer.citations) == 1
    assert answer.citations[0].filename == "policy.pdf"
    assert answer.citations[0].page_number == 1
