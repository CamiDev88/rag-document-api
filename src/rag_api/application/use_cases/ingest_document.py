"""Use case: the ingestion pipeline — extract, chunk, embed, index.

Runs in the background after upload. Whatever adapter schedules it (FastAPI
BackgroundTasks today, a real queue worker tomorrow), it calls this same
use case, so retrieval quality and status handling live in exactly one place.
"""

from __future__ import annotations

import logging

from rag_api.domain.errors import IngestionError
from rag_api.domain.models import Chunk, DocumentStatus
from rag_api.domain.ports.document_repository import DocumentRepository
from rag_api.domain.ports.embedding_provider import EmbeddingProvider
from rag_api.domain.ports.text_extractor import TextExtractor
from rag_api.domain.ports.vector_store import VectorStore
from rag_api.ingestion.chunker import chunk_text

logger = logging.getLogger(__name__)


class IngestDocumentUseCase:
    def __init__(
        self,
        document_repository: DocumentRepository,
        text_extractor: TextExtractor,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
    ) -> None:
        self._documents = document_repository
        self._text_extractor = text_extractor
        self._embeddings = embedding_provider
        self._vector_store = vector_store

    async def execute(self, workspace_id: str, document_id: str) -> None:
        content = await self._documents.get_content(workspace_id, document_id)
        if content is None:
            logger.warning("No content found for document %s; skipping ingestion", document_id)
            return

        try:
            chunks, page_count = self._extract_and_chunk(workspace_id, document_id, content)
            if not chunks:
                raise IngestionError("No extractable text found in the document")

            embeddings = await self._embeddings.embed([chunk.content for chunk in chunks])
            for chunk, embedding in zip(chunks, embeddings, strict=True):
                chunk.embedding = embedding

            await self._vector_store.index(chunks)
            await self._documents.update_status(
                workspace_id, document_id, DocumentStatus.READY, page_count=page_count
            )
        except Exception as exc:  # noqa: BLE001 - a background job must never raise;
            # any failure here is recorded as a document status, not propagated.
            logger.exception("Ingestion failed for document %s", document_id)
            await self._vector_store.delete_document_chunks(workspace_id, document_id)
            await self._documents.update_status(
                workspace_id, document_id, DocumentStatus.FAILED, error_message=str(exc)
            )

    def _extract_and_chunk(
        self, workspace_id: str, document_id: str, content: bytes
    ) -> tuple[list[Chunk], int]:
        # page_count comes from the extractor's own page list, not from how
        # many chunks ended up with a given page_number — a trailing blank
        # or image-only page produces zero chunks but is still a real page.
        pages = self._text_extractor.extract_pages(content)
        chunks: list[Chunk] = []
        for page_number, page_text in enumerate(pages, start=1):
            for chunk_index, piece in enumerate(chunk_text(page_text)):
                chunks.append(
                    Chunk(
                        document_id=document_id,
                        workspace_id=workspace_id,
                        content=piece,
                        page_number=page_number,
                        chunk_index=chunk_index,
                    )
                )
        return chunks, len(pages)
