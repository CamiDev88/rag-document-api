"""Pydantic request/response models — these shape the exported OpenAPI contract.

Each response model has a `from_domain` constructor so routers never build
dicts by hand; mapping domain -> wire format lives in exactly one place.
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from rag_api.application.dto import SearchHit
from rag_api.domain.models import (
    Answer,
    Citation,
    ConversationTurn,
    Document,
    DocumentStatus,
)

MAX_QUESTION_CHARS = 2_000
"""An upper bound on the free text a request may carry into a prompt.

Without one, a single request can hand a megabyte of prose to the model
provider and be refused there instead of here — the caller gets a failure from
somewhere downstream where a 422 would have said which field was wrong, and the
tokens are spent on the way. The portal that consumes this service caps a
question well below this; the bound here is the contract's own, for every other
caller.
"""


class DocumentResponse(BaseModel):
    id: str
    filename: str
    status: DocumentStatus
    error_message: str | None = None
    page_count: int | None = None
    uploaded_at: datetime

    @classmethod
    def from_domain(cls, document: Document) -> DocumentResponse:
        return cls(
            id=document.id,
            filename=document.filename,
            status=document.status,
            error_message=document.error_message,
            page_count=document.page_count,
            uploaded_at=document.uploaded_at,
        )


class SearchRequest(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_CHARS,
        description="Natural-language search query",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Maximum number of chunks to return (defaults to the server's DEFAULT_TOP_K)",
    )


class SearchHitResponse(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    content: str
    page_number: int
    score: float

    @classmethod
    def from_domain(cls, hit: SearchHit) -> SearchHitResponse:
        return cls(
            chunk_id=hit.chunk_id,
            document_id=hit.document_id,
            filename=hit.filename,
            content=hit.content,
            page_number=hit.page_number,
            score=hit.score,
        )


class SearchResponse(BaseModel):
    results: list[SearchHitResponse]


class ConversationTurnRequest(BaseModel):
    """One earlier exchange, sent so a follow-up question can be understood."""

    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    # An answer is a model's output rather than something typed, so it gets a
    # far wider bound; the prompt builder truncates it in any case.
    answer: str = Field(min_length=1, max_length=20_000)

    def to_domain(self) -> ConversationTurn:
        return ConversationTurn(question=self.question, answer=self.answer)


class AskQuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)

    history: list[ConversationTurnRequest] = Field(
        default_factory=list,
        max_length=20,
        description=(
            "Preceding turns of the same conversation, oldest first. This service "
            "stores no conversations: send them and a follow-up question is "
            "resolved against them before retrieval. Only the most recent turns "
            "are used."
        ),
    )


class CitationResponse(BaseModel):
    document_id: str
    filename: str
    page_number: int
    snippet: str

    @classmethod
    def from_domain(cls, citation: Citation) -> CitationResponse:
        return cls(
            document_id=citation.document_id,
            filename=citation.filename,
            page_number=citation.page_number,
            snippet=citation.snippet,
        )


class AskQuestionResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]

    resolved_question: str | None = Field(
        default=None,
        description=(
            "The self-contained question retrieval ran on. Present only when "
            "history was supplied and the question was rewritten against it."
        ),
    )

    @classmethod
    def from_domain(cls, answer: Answer) -> AskQuestionResponse:
        return cls(
            answer=answer.text,
            citations=[CitationResponse.from_domain(c) for c in answer.citations],
            resolved_question=answer.resolved_question,
        )


class ErrorResponse(BaseModel):
    detail: str
