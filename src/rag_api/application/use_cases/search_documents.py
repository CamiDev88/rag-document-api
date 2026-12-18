"""Use case: semantic search over a workspace's indexed chunks."""

from __future__ import annotations

from rag_api.application.dto import SearchHit
from rag_api.domain.errors import InvalidTopKError
from rag_api.domain.models import SearchResult
from rag_api.domain.ports.document_repository import DocumentRepository
from rag_api.domain.ports.embedding_provider import EmbeddingProvider
from rag_api.domain.ports.vector_store import VectorStore

DEFAULT_TOP_K = 5
MIN_TOP_K = 1
MAX_TOP_K = 20


class SearchDocumentsUseCase:
    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        document_repository: DocumentRepository,
        default_top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._embeddings = embedding_provider
        self._vector_store = vector_store
        self._documents = document_repository
        self._default_top_k = default_top_k

    async def execute(
        self, workspace_id: str, query: str, top_k: int | None = None
    ) -> list[SearchHit]:
        effective_top_k = self._default_top_k if top_k is None else top_k
        if not MIN_TOP_K <= effective_top_k <= MAX_TOP_K:
            raise InvalidTopKError(effective_top_k, MIN_TOP_K, MAX_TOP_K)

        [query_embedding] = await self._embeddings.embed([query])
        results = await self._vector_store.search(workspace_id, query_embedding, effective_top_k)
        filenames = await self._filenames_by_document_id(workspace_id, results)
        return [
            SearchHit(
                chunk_id=r.chunk_id,
                document_id=r.document_id,
                filename=filenames.get(r.document_id, "unknown.pdf"),
                content=r.content,
                page_number=r.page_number,
                score=r.score,
            )
            for r in results
        ]

    async def _filenames_by_document_id(
        self, workspace_id: str, results: list[SearchResult]
    ) -> dict[str, str]:
        unique_ids = {r.document_id for r in results}
        filenames: dict[str, str] = {}
        for document_id in unique_ids:
            document = await self._documents.get(workspace_id, document_id)
            if document is not None:
                filenames[document_id] = document.filename
        return filenames
