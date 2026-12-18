"""Semantic search endpoint — returns ranked chunks, no generation involved."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from rag_api.adapters.inbound.rest.dependencies import get_services
from rag_api.adapters.inbound.rest.schemas import SearchHitResponse, SearchRequest, SearchResponse
from rag_api.adapters.inbound.rest.security import require_api_key, require_workspace_id
from rag_api.composition import Services
from rag_api.domain.errors import InvalidTopKError

router = APIRouter(tags=["search"], dependencies=[Depends(require_api_key)])


@router.post("/search", response_model=SearchResponse)
async def search_documents(
    request: SearchRequest,
    workspace_id: str = Depends(require_workspace_id),
    services: Services = Depends(get_services),
) -> SearchResponse:
    try:
        hits = await services.search_documents_use_case().execute(
            workspace_id, request.query, request.top_k
        )
    except InvalidTopKError as exc:
        # SearchRequest.top_k already enforces ge=1/le=20; this only guards
        # against that constraint ever drifting out of sync with the use case.
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return SearchResponse(results=[SearchHitResponse.from_domain(hit) for hit in hits])
