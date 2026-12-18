"""Outbound port: persisting document metadata and raw file content.

Keeping file content here (rather than a separate storage port) avoids
needing an extra moving part (e.g. S3/MinIO) for a portfolio-sized service;
the Postgres adapter stores the bytes in a `bytea` column.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from rag_api.domain.models import Document, DocumentStatus


class DocumentRepository(ABC):
    @abstractmethod
    async def save(self, document: Document, content: bytes) -> None:
        """Persist a new document's metadata and its raw file content."""
        raise NotImplementedError

    @abstractmethod
    async def get(self, workspace_id: str, document_id: str) -> Document | None:
        raise NotImplementedError

    @abstractmethod
    async def get_content(self, workspace_id: str, document_id: str) -> bytes | None:
        raise NotImplementedError

    @abstractmethod
    async def list_by_workspace(self, workspace_id: str) -> list[Document]:
        raise NotImplementedError

    @abstractmethod
    async def update_status(
        self,
        workspace_id: str,
        document_id: str,
        status: DocumentStatus,
        *,
        page_count: int | None = None,
        error_message: str | None = None,
    ) -> None:
        raise NotImplementedError
