"""Inbound auth: a static API key plus a required workspace scope.

Both are plain FastAPI dependencies so every route declares its own
requirements explicitly instead of relying on global middleware.
"""

from __future__ import annotations

from fastapi import Depends, Header, HTTPException, status

from rag_api.config import Settings, get_settings


async def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    settings: Settings = Depends(get_settings),
) -> None:
    if not settings.api_key:
        # Empty api_key disables auth — fine for local dev, never for a
        # deployment reachable by anyone but the caller you trust.
        return
    if x_api_key != settings.api_key:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key")


async def require_workspace_id(
    x_workspace_id: str | None = Header(default=None, alias="X-Workspace-Id"),
) -> str:
    if not x_workspace_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "X-Workspace-Id header is required")
    return x_workspace_id
