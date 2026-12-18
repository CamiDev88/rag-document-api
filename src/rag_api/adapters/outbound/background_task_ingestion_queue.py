"""IngestionQueue adapter backed by FastAPI's BackgroundTasks.

Request-scoped by nature (FastAPI hands each request its own BackgroundTasks
instance), so this adapter is built per-request in the REST layer rather
than once at startup. Swap it for a Celery/RQ/SQS-backed adapter later
without touching any use case.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable

from fastapi import BackgroundTasks

from rag_api.domain.ports.ingestion_queue import IngestionQueue


class BackgroundTaskIngestionQueue(IngestionQueue):
    def __init__(self, background_tasks: BackgroundTasks) -> None:
        self._background_tasks = background_tasks

    def enqueue(
        self,
        workspace_id: str,
        document_id: str,
        job: Callable[[], Awaitable[None]],
    ) -> None:
        self._background_tasks.add_task(job)
