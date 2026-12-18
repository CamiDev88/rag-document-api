"""Ask-a-question endpoint — retrieval-augmented generation with citations."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from rag_api.adapters.inbound.rest.dependencies import get_services
from rag_api.adapters.inbound.rest.schemas import AskQuestionRequest, AskQuestionResponse
from rag_api.adapters.inbound.rest.security import require_api_key, require_workspace_id
from rag_api.composition import Services

router = APIRouter(tags=["questions"], dependencies=[Depends(require_api_key)])


@router.post("/questions", response_model=AskQuestionResponse)
async def ask_question(
    request: AskQuestionRequest,
    workspace_id: str = Depends(require_workspace_id),
    services: Services = Depends(get_services),
) -> AskQuestionResponse:
    answer = await services.ask_question_use_case().execute(
        workspace_id,
        request.question,
        [turn.to_domain() for turn in request.history],
    )
    return AskQuestionResponse.from_domain(answer)
