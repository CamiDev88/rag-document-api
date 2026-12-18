"""Integration tests against a real Postgres + pgvector instance.

Skipped unless a Postgres is actually reachable (`docker compose up -d db`
locally, or a GitHub Actions service container in CI). No AI calls here —
these only exercise SQL, never the LLM/embedding ports.
"""

from __future__ import annotations

import os
import socket
import uuid

import pytest
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError

from rag_api.adapters.outbound.db.session import create_engine, create_session_factory
from rag_api.adapters.outbound.pgvector_store import PgVectorStore
from rag_api.adapters.outbound.postgres_document_repository import PostgresDocumentRepository
from rag_api.config import get_settings
from rag_api.domain.models import Chunk, Document, DocumentStatus

# NOTE: importing rag_api.composition anywhere in this test session (e.g.
# via conftest.py's `services` fixture) imports litellm, which loads .env
# at import time and populates os.environ — including DATABASE_URL from
# this repo's own .env, even when no Postgres is actually running. So
# "is DATABASE_URL set" is not a reliable skip signal; check reachability
# instead.
DATABASE_URL = os.environ.get("DATABASE_URL", "postgresql+asyncpg://rag:rag@localhost:5432/rag")


def _postgres_is_reachable(database_url: str, timeout: float = 1.0) -> bool:
    url = make_url(database_url)
    try:
        with socket.create_connection((url.host, url.port or 5432), timeout=timeout):
            return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not _postgres_is_reachable(DATABASE_URL),
    reason=f"No Postgres reachable at {DATABASE_URL!r} — run `docker compose up -d db` first.",
)

# Matches whatever EMBEDDING_DIMENSIONS the running app is configured with,
# so these tests still pass if that's changed (e.g. for the Ollama path).
EMBEDDING_DIMENSIONS = get_settings().embedding_dimensions


def _vector(seed: float) -> list[float]:
    return [seed] * EMBEDDING_DIMENSIONS


@pytest.fixture
def session_factory():
    engine = create_engine(DATABASE_URL)
    return create_session_factory(engine)


@pytest.fixture
def document_repository(session_factory) -> PostgresDocumentRepository:
    return PostgresDocumentRepository(session_factory)


@pytest.fixture
def vector_store(session_factory) -> PgVectorStore:
    return PgVectorStore(session_factory)


async def _seed_document(document_repository: PostgresDocumentRepository, workspace_id: str) -> str:
    """Chunks have a foreign key to documents, so vector-store tests need
    a parent row too — this mirrors how IngestDocumentUseCase always runs
    after UploadDocumentUseCase has already created the Document.
    """
    document = Document(workspace_id=workspace_id, filename="seed.pdf")
    await document_repository.save(document, b"%PDF-1.4 seed")
    return document.id


async def test_document_roundtrip(document_repository: PostgresDocumentRepository) -> None:
    workspace_id = f"ws-{uuid.uuid4()}"
    document = Document(workspace_id=workspace_id, filename="test.pdf")
    await document_repository.save(document, b"%PDF-1.4 fake content")

    fetched = await document_repository.get(workspace_id, document.id)
    assert fetched is not None
    assert fetched.filename == "test.pdf"
    assert fetched.status == DocumentStatus.PENDING

    content = await document_repository.get_content(workspace_id, document.id)
    assert content == b"%PDF-1.4 fake content"

    await document_repository.update_status(
        workspace_id, document.id, DocumentStatus.READY, page_count=3
    )
    updated = await document_repository.get(workspace_id, document.id)
    assert updated is not None
    assert updated.status == DocumentStatus.READY
    assert updated.page_count == 3

    documents = await document_repository.list_by_workspace(workspace_id)
    assert [d.id for d in documents] == [document.id]


async def test_document_isolation_across_workspaces(
    document_repository: PostgresDocumentRepository,
) -> None:
    doc = Document(workspace_id="ws-a", filename="a.pdf")
    await document_repository.save(doc, b"content")

    assert await document_repository.get("ws-b", doc.id) is None
    assert await document_repository.list_by_workspace("ws-b") == []


async def test_vector_search_ranks_by_cosine_similarity(
    document_repository: PostgresDocumentRepository, vector_store: PgVectorStore
) -> None:
    workspace_id = f"ws-{uuid.uuid4()}"
    document_id = await _seed_document(document_repository, workspace_id)
    close = Chunk(
        document_id=document_id,
        workspace_id=workspace_id,
        content="close",
        page_number=1,
        chunk_index=0,
        embedding=_vector(1.0),
    )
    far = Chunk(
        document_id=document_id,
        workspace_id=workspace_id,
        content="far",
        page_number=1,
        chunk_index=1,
        embedding=_vector(-1.0),
    )
    await vector_store.index([close, far])

    results = await vector_store.search(workspace_id, _vector(1.0), top_k=2)

    assert results[0].content == "close"
    assert results[0].score > results[1].score


async def test_vector_search_is_isolated_by_workspace(
    document_repository: PostgresDocumentRepository, vector_store: PgVectorStore
) -> None:
    document_id = await _seed_document(document_repository, "ws-a")
    chunk = Chunk(
        document_id=document_id,
        workspace_id="ws-a",
        content="secret",
        page_number=1,
        chunk_index=0,
        embedding=_vector(1.0),
    )
    await vector_store.index([chunk])

    results = await vector_store.search("ws-b", _vector(1.0), top_k=5)
    assert results == []


async def test_delete_document_chunks(
    document_repository: PostgresDocumentRepository, vector_store: PgVectorStore
) -> None:
    workspace_id = f"ws-{uuid.uuid4()}"
    document_id = await _seed_document(document_repository, workspace_id)
    chunk = Chunk(
        document_id=document_id,
        workspace_id=workspace_id,
        content="x",
        page_number=1,
        chunk_index=0,
        embedding=_vector(0.5),
    )
    await vector_store.index([chunk])

    await vector_store.delete_document_chunks(workspace_id, document_id)

    results = await vector_store.search(workspace_id, _vector(0.5), top_k=5)
    assert results == []


async def test_a_chunk_cannot_be_filed_under_another_workspace(
    document_repository: PostgresDocumentRepository, vector_store: PgVectorStore
) -> None:
    # A chunk carries its document's workspace so that search can filter
    # without a join, and the schema is what keeps that copy honest: the pair
    # is one foreign key into documents. Were it only enforced above the
    # database, one wrong assignment would file a tenant's text under someone
    # else's workspace — retrievable there, with a citation to a document that
    # workspace cannot even see.
    owner = f"ws-{uuid.uuid4()}"
    other = f"ws-{uuid.uuid4()}"
    document_id = await _seed_document(document_repository, owner)

    misfiled = Chunk(
        document_id=document_id,
        workspace_id=other,
        content="text out of another workspace's document",
        page_number=1,
        chunk_index=0,
        embedding=_vector(0.25),
    )

    with pytest.raises(IntegrityError):
        await vector_store.index([misfiled])

    assert await vector_store.search(other, _vector(0.25), top_k=5) == []
