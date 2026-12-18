from __future__ import annotations

from rag_api.application.use_cases.list_documents import ListDocumentsUseCase
from rag_api.application.use_cases.upload_document import UploadDocumentUseCase

WORKSPACE = "workspace-1"
OTHER_WORKSPACE = "workspace-2"


async def test_list_documents_is_scoped_to_a_single_workspace(
    upload_document_use_case: UploadDocumentUseCase,
    list_documents_use_case: ListDocumentsUseCase,
) -> None:
    await upload_document_use_case.execute(WORKSPACE, "a.pdf", b"a")
    await upload_document_use_case.execute(WORKSPACE, "b.pdf", b"b")
    await upload_document_use_case.execute(OTHER_WORKSPACE, "secret.pdf", b"c")

    documents = await list_documents_use_case.execute(WORKSPACE)

    assert {doc.filename for doc in documents} == {"a.pdf", "b.pdf"}


async def test_list_documents_returns_empty_for_an_unknown_workspace(
    list_documents_use_case: ListDocumentsUseCase,
) -> None:
    documents = await list_documents_use_case.execute("no-such-workspace")
    assert documents == []
