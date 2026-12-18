"""In-memory document repository used by tests and CI. No database required."""

from __future__ import annotations

from rag_api.domain.models import Document, DocumentStatus
from rag_api.domain.ports.document_repository import DocumentRepository


class FakeDocumentRepository(DocumentRepository):
    def __init__(self) -> None:
        self._documents: dict[tuple[str, str], Document] = {}
        self._content: dict[tuple[str, str], bytes] = {}

    async def save(self, document: Document, content: bytes) -> None:
        key = (document.workspace_id, document.id)
        self._documents[key] = document
        self._content[key] = content

    async def get(self, workspace_id: str, document_id: str) -> Document | None:
        return self._documents.get((workspace_id, document_id))

    async def get_content(self, workspace_id: str, document_id: str) -> bytes | None:
        return self._content.get((workspace_id, document_id))

    async def list_by_workspace(self, workspace_id: str) -> list[Document]:
        return [doc for (ws, _), doc in self._documents.items() if ws == workspace_id]

    async def update_status(
        self,
        workspace_id: str,
        document_id: str,
        status: DocumentStatus,
        *,
        page_count: int | None = None,
        error_message: str | None = None,
    ) -> None:
        document = self._documents.get((workspace_id, document_id))
        if document is None:
            return
        document.status = status
        document.page_count = page_count
        document.error_message = error_message
