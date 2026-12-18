"""SQLAlchemy ORM models — the only place that knows about table structure.

Domain entities (`rag_api.domain.models`) stay plain dataclasses; these
`Row` classes are a persistence detail private to the Postgres adapters.
"""

from __future__ import annotations

from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    DateTime,
    ForeignKeyConstraint,
    Integer,
    LargeBinary,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from rag_api.config import get_settings


class Base(DeclarativeBase):
    pass


class DocumentRow(Base):
    __tablename__ = "documents"
    __table_args__ = (
        # What the composite foreign key below points at. Redundant with the
        # primary key, which is what makes it almost free.
        UniqueConstraint("id", "workspace_id", name="uq_documents_id_workspace_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    workspace_id: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    page_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    uploaded_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    content: Mapped[bytes] = mapped_column(LargeBinary, nullable=False)


class ChunkRow(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        # workspace_id duplicates the document's, so that similarity search can
        # filter by workspace without joining documents. The pair is one
        # foreign key rather than two separate ones, which is what makes the
        # duplicate impossible to get wrong: a chunk filed under a workspace
        # that is not its document's cannot be inserted at all. Tenant
        # isolation then holds in the schema, not only in the code above it.
        ForeignKeyConstraint(
            ["document_id", "workspace_id"],
            ["documents.id", "documents.workspace_id"],
            ondelete="CASCADE",
            name="fk_chunks_document_workspace",
        ),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    document_id: Mapped[str] = mapped_column(String(36), index=True, nullable=False)
    workspace_id: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(
        Vector(get_settings().embedding_dimensions), nullable=False
    )
