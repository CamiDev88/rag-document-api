"""In-memory ingestion queue used by tests. Jobs run only when explicitly flushed.

This makes tests deterministic: upload a document, assert it is "pending",
flush the queue, then assert the document became "ready"/"failed".
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from rag_api.domain.ports.ingestion_queue import IngestionQueue


class FakeIngestionQueue(IngestionQueue):
    def __init__(self) -> None:
        self._pending: list[Callable[[], Awaitable[None]]] = []

    def enqueue(
        self,
        workspace_id: str,
        document_id: str,
        job: Callable[[], Awaitable[None]],
    ) -> None:
        self._pending.append(job)

    async def flush(self) -> None:
        """Run every pending job, in the order it was enqueued."""
        jobs, self._pending = self._pending, []
        for job in jobs:
            await job()
