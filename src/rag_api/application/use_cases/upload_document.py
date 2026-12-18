"""Use case: accept an uploaded file and schedule it for ingestion."""

from __future__ import annotations

from rag_api.application.use_cases.ingest_document import IngestDocumentUseCase
from rag_api.domain.errors import UnsupportedFileTypeError
from rag_api.domain.models import Document
from rag_api.domain.ports.document_repository import DocumentRepository
from rag_api.domain.ports.ingestion_queue import IngestionQueue

ALLOWED_EXTENSION = ".pdf"


class UploadDocumentUseCase:
    def __init__(
        self,
        document_repository: DocumentRepository,
        ingestion_queue: IngestionQueue,
        ingest_document: IngestDocumentUseCase,
    ) -> None:
        self._documents = document_repository
        self._ingestion_queue = ingestion_queue
        self._ingest_document = ingest_document

    async def execute(self, workspace_id: str, filename: str, content: bytes) -> Document:
        if not filename.lower().endswith(ALLOWED_EXTENSION):
            raise UnsupportedFileTypeError(filename)

        document = Document(workspace_id=workspace_id, filename=filename)
        await self._documents.save(document, content)

        workspace_id_, document_id = document.workspace_id, document.id

        async def run_ingestion() -> None:
            await self._ingest_document.execute(workspace_id_, document_id)

        self._ingestion_queue.enqueue(workspace_id_, document_id, run_ingestion)
        return document
