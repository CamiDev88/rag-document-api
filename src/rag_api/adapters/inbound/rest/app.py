"""FastAPI application factory.

Services are built once at startup (lifespan) and handed to routers via
`dependencies.get_services` — tests override that one callable instead of
touching any route.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from rag_api.adapters.inbound.rest.routers import documents, questions, search
from rag_api.composition import build_services
from rag_api.config import get_settings

API_PREFIX = "/v1"


def create_app() -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = build_services(get_settings())
        yield

    app = FastAPI(
        title="RAG Document API",
        description=(
            "Upload PDF documents, search them semantically, and ask questions "
            "answered with citations back to the source page."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    app.include_router(documents.router, prefix=API_PREFIX)
    app.include_router(search.router, prefix=API_PREFIX)
    app.include_router(questions.router, prefix=API_PREFIX)

    return app


app = create_app()
