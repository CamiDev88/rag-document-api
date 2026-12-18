"""DocumentRepository backed by Postgres (metadata + raw file bytes)."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from rag_api.adapters.outbound.db.models import DocumentRow
from rag_api.domain.models import Document, DocumentStatus
from rag_api.domain.ports.document_repository import DocumentRepository


class PostgresDocumentRepository(DocumentRepository):
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def save(self, document: Document, content: bytes) -> None:
        async with self._session_factory() as session:
            session.add(
                DocumentRow(
                    id=document.id,
                    workspace_id=document.workspace_id,
                    filename=document.filename,
                    status=document.status.value,
                    error_message=document.error_message,
                    page_count=document.page_count,
                    uploaded_at=document.uploaded_at,
                    content=content,
                )
            )
            await session.commit()

    async def get(self, workspace_id: str, document_id: str) -> Document | None:
        async with self._session_factory() as session:
            row = await self._scoped_row(session, workspace_id, document_id)
            return None if row is None else self._to_domain(row)

    async def get_content(self, workspace_id: str, document_id: str) -> bytes | None:
        async with self._session_factory() as session:
            row = await self._scoped_row(session, workspace_id, document_id)
            return None if row is None else row.content

    async def list_by_workspace(self, workspace_id: str) -> list[Document]:
        async with self._session_factory() as session:
            result = await session.execute(
                select(DocumentRow).where(DocumentRow.workspace_id == workspace_id)
            )
            return [self._to_domain(row) for row in result.scalars().all()]

    async def update_status(
        self,
        workspace_id: str,
        document_id: str,
        status: DocumentStatus,
        *,
        page_count: int | None = None,
        error_message: str | None = None,
    ) -> None:
        async with self._session_factory() as session:
            row = await self._scoped_row(session, workspace_id, document_id)
            if row is None:
                return
            row.status = status.value
            row.page_count = page_count
            row.error_message = error_message
            await session.commit()

    @staticmethod
    async def _scoped_row(
        session: AsyncSession, workspace_id: str, document_id: str
    ) -> DocumentRow | None:
        """Fetch a document scoped to its workspace in one query, instead of
        fetching by id alone and checking workspace_id in Python afterwards.
        """
        result = await session.execute(
            select(DocumentRow).where(
                DocumentRow.id == document_id, DocumentRow.workspace_id == workspace_id
            )
        )
        return result.scalar_one_or_none()

    @staticmethod
    def _to_domain(row: DocumentRow) -> Document:
        return Document(
            id=row.id,
            workspace_id=row.workspace_id,
            filename=row.filename,
            status=DocumentStatus(row.status),
            error_message=row.error_message,
            page_count=row.page_count,
            uploaded_at=row.uploaded_at,
        )
