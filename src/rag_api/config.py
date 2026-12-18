"""Application configuration, loaded from environment variables / .env.

Model-agnostic by design: `llm_model` / `embedding_model` are plain LiteLLM
model strings, so switching between a cloud provider and a local Ollama
model is a config change, never a code change. See .env.example.
"""

from __future__ import annotations

from enum import StrEnum
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class ProviderBackend(StrEnum):
    """Which adapter backs the LLM/embedding ports.

    FAKE needs no API key and no network access — used in CI and for a
    zero-setup first run. LITELLM is model-agnostic: it reads `llm_model` /
    `embedding_model` and routes to whichever provider that string names.
    """

    LITELLM = "litellm"
    FAKE = "fake"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Inbound auth: callers (e.g. the Knowledge Base Portal) must send this
    # value in the `X-API-Key` header. Empty disables auth — only ever
    # acceptable for local development.
    api_key: str = ""

    # Database
    database_url: str = "postgresql+asyncpg://rag:rag@localhost:5432/rag"

    # Chat model
    llm_provider: ProviderBackend = ProviderBackend.FAKE
    llm_model: str = "gpt-4o-mini"
    llm_api_base: str | None = None
    llm_api_key: str | None = None

    # Embedding model — dimensions MUST match the model in use; changing
    # it after data has been ingested requires a new migration (the vector
    # column is fixed-width) and re-ingesting every document.
    embedding_provider: ProviderBackend = ProviderBackend.FAKE
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    embedding_api_base: str | None = None
    embedding_api_key: str | None = None

    # Retrieval
    default_top_k: int = 5


@lru_cache
def get_settings() -> Settings:
    """Settings are read once per process and cached; override in tests via
    dependency injection instead of mutating this cache.
    """
    return Settings()
