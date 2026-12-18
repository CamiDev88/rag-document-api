"""Use case: list every document uploaded to a workspace."""

from __future__ import annotations

from rag_api.domain.models import Document
from rag_api.domain.ports.document_repository import DocumentRepository


class ListDocumentsUseCase:
    def __init__(self, document_repository: DocumentRepository) -> None:
        self._documents = document_repository

    async def execute(self, workspace_id: str) -> list[Document]:
        documents = await self._documents.list_by_workspace(workspace_id)
        documents.sort(key=lambda doc: doc.uploaded_at, reverse=True)
        return documents
