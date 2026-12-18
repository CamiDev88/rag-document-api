"""Composition root: wires ports to adapters based on Settings.

Every inbound adapter (REST, MCP) builds its use cases from this one
module — the only place in the codebase that decides which concrete
adapter backs each port.
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import BackgroundTasks

from rag_api.adapters.outbound.background_task_ingestion_queue import BackgroundTaskIngestionQueue
from rag_api.adapters.outbound.db.session import create_engine, create_session_factory
from rag_api.adapters.outbound.fakes.fake_embedding_provider import FakeEmbeddingProvider
from rag_api.adapters.outbound.fakes.fake_llm_provider import FakeLLMProvider
from rag_api.adapters.outbound.litellm_embedding_provider import LiteLLMEmbeddingProvider
from rag_api.adapters.outbound.litellm_llm_provider import LiteLLMProvider
from rag_api.adapters.outbound.pdf_text_extractor import PdfTextExtractor
from rag_api.adapters.outbound.pgvector_store import PgVectorStore
from rag_api.adapters.outbound.postgres_document_repository import PostgresDocumentRepository
from rag_api.application.use_cases.ask_question import AskQuestionUseCase
from rag_api.application.use_cases.ingest_document import IngestDocumentUseCase
from rag_api.application.use_cases.list_documents import ListDocumentsUseCase
from rag_api.application.use_cases.search_documents import DEFAULT_TOP_K, SearchDocumentsUseCase
from rag_api.application.use_cases.upload_document import UploadDocumentUseCase
from rag_api.config import ProviderBackend, Settings
from rag_api.domain.ports.document_repository import DocumentRepository
from rag_api.domain.ports.embedding_provider import EmbeddingProvider
from rag_api.domain.ports.llm_provider import LLMProvider
from rag_api.domain.ports.text_extractor import TextExtractor
from rag_api.domain.ports.vector_store import VectorStore


@dataclass(slots=True)
class Services:
    """Long-lived adapters, built once and shared across requests."""

    document_repository: DocumentRepository
    embedding_provider: EmbeddingProvider
    vector_store: VectorStore
    llm_provider: LLMProvider
    text_extractor: TextExtractor
    default_top_k: int = DEFAULT_TOP_K

    def ingest_document_use_case(self) -> IngestDocumentUseCase:
        return IngestDocumentUseCase(
            self.document_repository,
            self.text_extractor,
            self.embedding_provider,
            self.vector_store,
        )

    def search_documents_use_case(self) -> SearchDocumentsUseCase:
        return SearchDocumentsUseCase(
            self.embedding_provider,
            self.vector_store,
            self.document_repository,
            default_top_k=self.default_top_k,
        )

    def ask_question_use_case(self) -> AskQuestionUseCase:
        return AskQuestionUseCase(
            self.search_documents_use_case(), self.llm_provider, top_k=self.default_top_k
        )

    def list_documents_use_case(self) -> ListDocumentsUseCase:
        return ListDocumentsUseCase(self.document_repository)

    def upload_document_use_case(self, background_tasks: BackgroundTasks) -> UploadDocumentUseCase:
        """Builds a fresh use case per request: ingestion scheduling is
        bound to this request's own BackgroundTasks instance.
        """
        ingestion_queue = BackgroundTaskIngestionQueue(background_tasks)
        return UploadDocumentUseCase(
            self.document_repository, ingestion_queue, self.ingest_document_use_case()
        )


def build_services(settings: Settings) -> Services:
    engine = create_engine(settings.database_url)
    session_factory = create_session_factory(engine)

    llm_provider: LLMProvider
    if settings.llm_provider is ProviderBackend.FAKE:
        llm_provider = FakeLLMProvider()
    else:
        llm_provider = LiteLLMProvider(
            settings.llm_model, settings.llm_api_base, settings.llm_api_key
        )

    embedding_provider: EmbeddingProvider
    if settings.embedding_provider is ProviderBackend.FAKE:
        # Must match the Vector column's width (set by EMBEDDING_DIMENSIONS
        # at migration time), or inserts fail with a dimension mismatch.
        embedding_provider = FakeEmbeddingProvider(settings.embedding_dimensions)
    else:
        embedding_provider = LiteLLMEmbeddingProvider(
            settings.embedding_model,
            settings.embedding_dimensions,
            settings.embedding_api_base,
            settings.embedding_api_key,
        )

    return Services(
        document_repository=PostgresDocumentRepository(session_factory),
        embedding_provider=embedding_provider,
        vector_store=PgVectorStore(session_factory),
        llm_provider=llm_provider,
        text_extractor=PdfTextExtractor(),
        default_top_k=settings.default_top_k,
    )
