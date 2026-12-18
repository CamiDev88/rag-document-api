"""In-memory vector store used by tests and CI. No database required."""

from __future__ import annotations

from rag_api.domain.models import Chunk, SearchResult
from rag_api.domain.ports.vector_store import VectorStore


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


class FakeVectorStore(VectorStore):
    def __init__(self) -> None:
        self._chunks_by_workspace: dict[str, list[Chunk]] = {}

    async def index(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            self._chunks_by_workspace.setdefault(chunk.workspace_id, []).append(chunk)

    async def search(
        self, workspace_id: str, query_embedding: list[float], top_k: int
    ) -> list[SearchResult]:
        candidates = self._chunks_by_workspace.get(workspace_id, [])
        scored = [
            (chunk, _cosine_similarity(query_embedding, chunk.embedding or []))
            for chunk in candidates
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [
            SearchResult(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                content=chunk.content,
                page_number=chunk.page_number,
                score=score,
            )
            for chunk, score in scored[:top_k]
        ]

    async def delete_document_chunks(self, workspace_id: str, document_id: str) -> None:
        chunks = self._chunks_by_workspace.get(workspace_id, [])
        self._chunks_by_workspace[workspace_id] = [
            c for c in chunks if c.document_id != document_id
        ]
