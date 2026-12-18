"""Upload and list endpoints. Both just adapt HTTP to the same use cases
the MCP server calls — no business logic lives here.
"""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile, status

from rag_api.adapters.inbound.rest.dependencies import get_services
from rag_api.adapters.inbound.rest.schemas import DocumentResponse
from rag_api.adapters.inbound.rest.security import require_api_key, require_workspace_id
from rag_api.composition import Services
from rag_api.domain.errors import UnsupportedFileTypeError

router = APIRouter(tags=["documents"], dependencies=[Depends(require_api_key)])


@router.post("/documents", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    workspace_id: str = Depends(require_workspace_id),
    services: Services = Depends(get_services),
) -> DocumentResponse:
    content = await file.read()
    use_case = services.upload_document_use_case(background_tasks)
    try:
        document = await use_case.execute(workspace_id, file.filename or "upload.pdf", content)
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
    return DocumentResponse.from_domain(document)


@router.get("/documents", response_model=list[DocumentResponse])
async def list_documents(
    workspace_id: str = Depends(require_workspace_id),
    services: Services = Depends(get_services),
) -> list[DocumentResponse]:
    documents = await services.list_documents_use_case().execute(workspace_id)
    return [DocumentResponse.from_domain(document) for document in documents]
