"""In-memory embedding provider used by tests and CI.

No network calls, no API keys. It turns each text into a small bag-of-words
vector so that texts sharing vocabulary score as more similar — enough for
unit/integration tests to exercise real ranking behavior without real AI.

`dimensions` defaults to a small size for fast unit tests, but the
composition root passes `settings.embedding_dimensions` when this backs
the actually-running app, so it always matches the vector column's width.
"""

from __future__ import annotations

import hashlib
import re

from rag_api.domain.ports.embedding_provider import EmbeddingProvider

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_DEFAULT_DIMENSIONS = 64


def _bucket(token: str, dimensions: int) -> int:
    digest = hashlib.sha256(token.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % dimensions


class FakeEmbeddingProvider(EmbeddingProvider):
    def __init__(self, dimensions: int = _DEFAULT_DIMENSIONS) -> None:
        self._dimensions = dimensions
        self.calls: list[list[str]] = []
        """Every batch this was asked to embed, in order.

        Retrieval is a similarity search over whatever text reaches here, so
        this is how a test states what was actually searched for rather than
        inferring it from the ranking that came back.
        """

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))

        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self._dimensions
        tokens = _TOKEN_RE.findall(text.lower())
        for token in tokens:
            vector[_bucket(token, self._dimensions)] += 1.0
        norm = sum(v * v for v in vector) ** 0.5
        if norm == 0:
            return vector
        return [v / norm for v in vector]
