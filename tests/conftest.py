"""Shared fixtures: every use case wired with fakes, no network/DB involved."""

from __future__ import annotations

import pytest

from rag_api.adapters.outbound.fakes.fake_document_repository import FakeDocumentRepository
from rag_api.adapters.outbound.fakes.fake_embedding_provider import FakeEmbeddingProvider
from rag_api.adapters.outbound.fakes.fake_ingestion_queue import FakeIngestionQueue
from rag_api.adapters.outbound.fakes.fake_llm_provider import FakeLLMProvider
from rag_api.adapters.outbound.fakes.fake_text_extractor import FakeTextExtractor
from rag_api.adapters.outbound.fakes.fake_vector_store import FakeVectorStore
from rag_api.application.use_cases.ask_question import AskQuestionUseCase
from rag_api.application.use_cases.ingest_document import IngestDocumentUseCase
from rag_api.application.use_cases.list_documents import ListDocumentsUseCase
from rag_api.application.use_cases.search_documents import SearchDocumentsUseCase
from rag_api.application.use_cases.upload_document import UploadDocumentUseCase
from rag_api.composition import Services


@pytest.fixture
def document_repository() -> FakeDocumentRepository:
    return FakeDocumentRepository()


@pytest.fixture
def embedding_provider() -> FakeEmbeddingProvider:
    return FakeEmbeddingProvider()


@pytest.fixture
def vector_store() -> FakeVectorStore:
    return FakeVectorStore()


@pytest.fixture
def llm_provider() -> FakeLLMProvider:
    return FakeLLMProvider()


@pytest.fixture
def text_extractor() -> FakeTextExtractor:
    return FakeTextExtractor()


@pytest.fixture
def ingestion_queue() -> FakeIngestionQueue:
    return FakeIngestionQueue()


@pytest.fixture
def ingest_document_use_case(
    document_repository: FakeDocumentRepository,
    text_extractor: FakeTextExtractor,
    embedding_provider: FakeEmbeddingProvider,
    vector_store: FakeVectorStore,
) -> IngestDocumentUseCase:
    return IngestDocumentUseCase(
        document_repository, text_extractor, embedding_provider, vector_store
    )


@pytest.fixture
def upload_document_use_case(
    document_repository: FakeDocumentRepository,
    ingestion_queue: FakeIngestionQueue,
    ingest_document_use_case: IngestDocumentUseCase,
) -> UploadDocumentUseCase:
    return UploadDocumentUseCase(document_repository, ingestion_queue, ingest_document_use_case)


@pytest.fixture
def search_documents_use_case(
    embedding_provider: FakeEmbeddingProvider,
    vector_store: FakeVectorStore,
    document_repository: FakeDocumentRepository,
) -> SearchDocumentsUseCase:
    return SearchDocumentsUseCase(embedding_provider, vector_store, document_repository)


@pytest.fixture
def ask_question_use_case(
    search_documents_use_case: SearchDocumentsUseCase, llm_provider: FakeLLMProvider
) -> AskQuestionUseCase:
    return AskQuestionUseCase(search_documents_use_case, llm_provider)


@pytest.fixture
def list_documents_use_case(document_repository: FakeDocumentRepository) -> ListDocumentsUseCase:
    return ListDocumentsUseCase(document_repository)


@pytest.fixture
def services(
    document_repository: FakeDocumentRepository,
    embedding_provider: FakeEmbeddingProvider,
    vector_store: FakeVectorStore,
    llm_provider: FakeLLMProvider,
    text_extractor: FakeTextExtractor,
) -> Services:
    """A Services container wired entirely to fakes, for REST integration tests."""
    return Services(
        document_repository=document_repository,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        llm_provider=llm_provider,
        text_extractor=text_extractor,
    )
