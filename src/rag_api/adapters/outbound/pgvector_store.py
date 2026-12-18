"""VectorStore backed by Postgres + pgvector, using cosine distance."""

from __future__ import annotations

from typing import cast

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag_api.adapters.outbound.db.models import ChunkRow
from rag_api.domain.models import Chunk, SearchResult
from rag_api.domain.ports.vector_store import VectorStore


class PgVectorStore(VectorStore):
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def index(self, chunks: list[Chunk]) -> None:
        async with self._session_factory() as session:
            for chunk in chunks:
                session.add(
                    ChunkRow(
                        id=chunk.id,
                        document_id=chunk.document_id,
                        workspace_id=chunk.workspace_id,
                        content=chunk.content,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        embedding=chunk.embedding,
                    )
                )
            await session.commit()

    async def search(
        self, workspace_id: str, query_embedding: list[float], top_k: int
    ) -> list[SearchResult]:
        async with self._session_factory() as session:
            distance = ChunkRow.embedding.cosine_distance(query_embedding)
            stmt = (
                select(ChunkRow, (1 - distance).label("score"))
                .where(ChunkRow.workspace_id == workspace_id)
                .order_by(distance)
                .limit(top_k)
            )
            rows = await session.execute(stmt)
            results: list[SearchResult] = []
            for raw_chunk, raw_score in rows.all():
                chunk = cast(ChunkRow, raw_chunk)
                results.append(
                    SearchResult(
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        content=chunk.content,
                        page_number=chunk.page_number,
                        score=float(cast(float, raw_score)),
                    )
                )
            return results

    async def delete_document_chunks(self, workspace_id: str, document_id: str) -> None:
        async with self._session_factory() as session:
            await session.execute(
                delete(ChunkRow).where(
                    ChunkRow.workspace_id == workspace_id, ChunkRow.document_id == document_id
                )
            )
            await session.commit()
