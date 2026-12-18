"""Outbound port: persisting and searching chunk embeddings.

The real adapter is backed by Postgres + pgvector; tests use an in-memory
fake that does plain cosine similarity over Python lists.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from rag_api.domain.models import Chunk, SearchResult


class VectorStore(ABC):
    @abstractmethod
    async def index(self, chunks: list[Chunk]) -> None:
        """Persist chunks (with their embeddings) so they become searchable."""
        raise NotImplementedError

    @abstractmethod
    async def search(
        self, workspace_id: str, query_embedding: list[float], top_k: int
    ) -> list[SearchResult]:
        """Return the top_k chunks most similar to the query, scoped to a workspace."""
        raise NotImplementedError

    @abstractmethod
    async def delete_document_chunks(self, workspace_id: str, document_id: str) -> None:
        """Remove all chunks belonging to a document (e.g. on re-ingestion or failure)."""
        raise NotImplementedError
