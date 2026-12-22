"""MCP server exposing the RAG use cases as tools for any compatible client
(e.g. Claude Desktop). Wraps the exact same use cases as the REST API —
this module is the only MCP-specific code in the whole project.
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from rag_api.composition import Services, build_services
from rag_api.config import get_settings
from rag_api.domain.models import ConversationTurn

INSTRUCTIONS = (
    "Tools for searching and asking questions over PDF documents already uploaded "
    "to the RAG Document API. Every workspace is isolated: pass the workspace_id "
    "you want to query with each call. Answers from ask_question are grounded in "
    "citations back to the source document and page. Nothing is remembered "
    "between calls: pass the preceding exchanges as ask_question's history for a "
    "follow-up question to be understood."
)

# Behavioural hints the MCP spec defines, so a client knows what a call costs
# before making it: an assistant can run these without asking for confirmation,
# and can retry one that timed out without wondering what it did the first time.
#
# All three tools qualify. Not one of them writes: uploading and deleting are
# REST-only, and answering a question stores nothing, which is also why the
# server has to be handed the conversation so far on every call.
#
# The spec marks `destructiveHint` and `idempotentHint` as meaningful only when
# `readOnlyHint` is false. They are still declared, because a client is free to
# read them without checking `readOnlyHint` first, and the defaults it would
# otherwise assume are the pessimistic ones — destructive, non-idempotent.
# `openWorldHint` is false because a tool's reach stops at the workspace it was
# given: answers are grounded in documents already uploaded there, never in
# anything fetched from the open internet.
READ_ONLY_TOOL = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)


def create_mcp_server(services: Services) -> FastMCP:
    """Builds the MCP server with `services` already wired in — the MCP
    counterpart of `rest.app.create_app`. Tools close over `services` directly
    instead of fetching it from request context, which keeps them trivially
    testable: no session or lifespan needs to be running to call them.
    """
    server = FastMCP(name="rag-document-api", instructions=INSTRUCTIONS)

    @server.tool(annotations=READ_ONLY_TOOL)
    async def list_documents(workspace_id: str) -> list[dict[str, object]]:
        """List every document uploaded to a workspace, with its ingestion status."""
        documents = await services.list_documents_use_case().execute(workspace_id)
        return [
            {
                "id": document.id,
                "filename": document.filename,
                "status": document.status.value,
                "page_count": document.page_count,
                "error_message": document.error_message,
            }
            for document in documents
        ]

    @server.tool(annotations=READ_ONLY_TOOL)
    async def search_documents(
        workspace_id: str, query: str, top_k: int | None = None
    ) -> list[dict[str, object]]:
        """Semantic search over a workspace's indexed chunks. Returns ranked
        excerpts with their source — no answer generation involved. top_k
        must be between 1 and 20; omit it to use the server's default.
        """
        hits = await services.search_documents_use_case().execute(workspace_id, query, top_k)
        return [
            {
                "document_id": hit.document_id,
                "filename": hit.filename,
                "page_number": hit.page_number,
                "content": hit.content,
                "score": hit.score,
            }
            for hit in hits
        ]

    @server.tool(annotations=READ_ONLY_TOOL)
    async def ask_question(
        workspace_id: str,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, object]:
        """Answer a question using the workspace's documents, grounded with citations.

        For a follow-up question, pass the preceding exchanges as `history` —
        a list of {"question": ..., "answer": ...}, oldest first. Nothing is
        remembered between calls, so without it a question like "and how many
        pages?" has nothing to refer to.
        """
        answer = await services.ask_question_use_case().execute(
            workspace_id,
            question,
            _conversation_turns(history),
        )
        return {
            "answer": answer.text,
            "resolved_question": answer.resolved_question,
            "citations": [
                {
                    "document_id": citation.document_id,
                    "filename": citation.filename,
                    "page_number": citation.page_number,
                    "snippet": citation.snippet,
                }
                for citation in answer.citations
            ],
        }

    return server


def _conversation_turns(history: list[dict[str, str]] | None) -> list[ConversationTurn]:
    """Validate the history an MCP client sent.

    A half-written turn is not context, and taking it silently would change
    what the next question gets resolved against. A missing key would
    otherwise surface as a bare KeyError, which tells the client nothing
    about what to send instead.
    """
    turns = []

    for index, turn in enumerate(history or []):
        if not isinstance(turn, dict) or not turn.get("question") or not turn.get("answer"):
            raise ValueError(
                f"history[{index}] must be an object with a non-empty 'question' and 'answer'."
            )

        turns.append(ConversationTurn(question=turn["question"], answer=turn["answer"]))

    return turns


def main() -> None:
    server = create_mcp_server(build_services(get_settings()))
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
