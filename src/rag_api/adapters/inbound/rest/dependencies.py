"""FastAPI dependency that hands routers the Services built at startup.

Kept in its own module (rather than inline in app.py) so tests can import
and override just this one callable via `app.dependency_overrides`.
"""

from __future__ import annotations

from fastapi import Request

from rag_api.composition import Services


def get_services(request: Request) -> Services:
    return request.app.state.services
