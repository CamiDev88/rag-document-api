"""Outbound port: turning text into vector embeddings.

Implementations live in `adapters/outbound` (a real one backed by LiteLLM,
a fake one for tests). The domain and application layers only ever depend
on this abstract interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input text, same order as input."""
        raise NotImplementedError

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Size of the vectors this provider produces.

        The vector store adapter needs this to size its column/index.
        """
        raise NotImplementedError
