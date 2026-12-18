"""Embedding provider backed by LiteLLM — same model-agnostic story as the
LLM provider: "text-embedding-3-small" (OpenAI) or "ollama/nomic-embed-text"
(local) are both just a `model` string away.
"""

from __future__ import annotations

import litellm

from rag_api.domain.ports.embedding_provider import EmbeddingProvider


class LiteLLMEmbeddingProvider(EmbeddingProvider):
    def __init__(
        self,
        model: str,
        dimensions: int,
        api_base: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self._model = model
        self._dimensions = dimensions
        self._api_base = api_base
        self._api_key = api_key

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        response = await litellm.aembedding(
            model=self._model,
            input=texts,
            api_base=self._api_base,
            api_key=self._api_key,
        )
        return [item["embedding"] for item in response.data]
