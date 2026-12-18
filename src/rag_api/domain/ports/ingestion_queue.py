"""Outbound port: scheduling background ingestion work.

The default adapter runs the job inline via FastAPI's BackgroundTasks.
Swap in a Celery/RQ/SQS-backed adapter later without touching use cases.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable


class IngestionQueue(ABC):
    @abstractmethod
    def enqueue(
        self,
        workspace_id: str,
        document_id: str,
        job: Callable[[], Awaitable[None]],
    ) -> None:
        """Schedule `job` to run in the background for the given document."""
        raise NotImplementedError
