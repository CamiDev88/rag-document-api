"""Core domain entities and value objects.

Plain data classes with no framework dependencies (no FastAPI, no SQLAlchemy).
This keeps the domain layer testable and reusable across any adapter.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from uuid import uuid4


class DocumentStatus(StrEnum):
    """Lifecycle of a document as it moves through the ingestion pipeline."""

    PENDING = "pending"
    READY = "ready"
    FAILED = "failed"


def _utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(slots=True)
class Document:
    """A file uploaded to a workspace, tracked through ingestion."""

    workspace_id: str
    filename: str
    id: str = field(default_factory=lambda: str(uuid4()))
    status: DocumentStatus = DocumentStatus.PENDING
    error_message: str | None = None
    page_count: int | None = None
    uploaded_at: datetime = field(default_factory=_utcnow)


@dataclass(slots=True)
class Chunk:
    """A piece of a document's text, small enough to embed and retrieve."""

    document_id: str
    workspace_id: str
    content: str
    page_number: int
    chunk_index: int
    id: str = field(default_factory=lambda: str(uuid4()))
    embedding: list[float] | None = None


@dataclass(slots=True)
class SearchResult:
    """A chunk retrieved by similarity search, ranked by relevance.

    Deliberately store-only: the vector store knows chunks and scores, not
    document metadata. Use cases enrich this with the filename by asking
    the DocumentRepository, keeping each port responsible for one thing.
    """

    chunk_id: str
    document_id: str
    content: str
    page_number: int
    score: float


@dataclass(slots=True)
class ConversationTurn:
    """One exchange that already happened, supplied as context for the next.

    The service stores no conversations: a caller that wants follow-up
    questions to make sense sends the preceding turns with each request. That
    keeps this API horizontally scalable and leaves conversation ownership
    with the consumer, which is the component that already knows who the user
    is and which tenant they belong to.
    """

    question: str
    answer: str


@dataclass(slots=True)
class Citation:
    """A source reference backing part of an answer."""

    document_id: str
    filename: str
    page_number: int
    snippet: str


@dataclass(slots=True)
class Answer:
    """The result of asking a question: generated text plus its sources."""

    text: str
    citations: list[Citation]
    resolved_question: str | None = None
    """The self-contained question retrieval actually ran on.

    Set only when conversation turns were supplied and the question was
    rewritten against them — "and how many pages?" cannot retrieve anything
    on its own. Exposing it keeps the mechanism inspectable instead of
    magic: a caller can show what it understood, and a developer can see why
    a follow-up found what it found.
    """
