"""Integration tests for the MCP server — same shape as the REST tests,
but calling MCP tools directly instead of making HTTP requests. Confirms
both inbound adapters really do share the same use cases.
"""

from __future__ import annotations

from typing import Any, cast

import pytest
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from rag_api.adapters.inbound.mcp.server import create_mcp_server
from rag_api.adapters.outbound.fakes.fake_llm_provider import FakeLLMProvider
from rag_api.composition import Services
from rag_api.domain.models import Chunk, Document

WORKSPACE_ID = "workspace-1"


async def _call_tool(server: FastMCP, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """`call_tool` returns `(content_blocks, structured_result)`; tests only
    care about the structured half. The SDK's type stubs don't model the
    tuple shape `convert_result=True` actually returns, hence the cast.
    """
    _content, structured = cast(tuple[Any, dict[str, Any]], await server.call_tool(name, arguments))
    return structured


async def test_lists_the_three_expected_tools(services: Services) -> None:
    server = create_mcp_server(services)

    tools = await server.list_tools()

    assert {tool.name for tool in tools} == {"list_documents", "search_documents", "ask_question"}


async def test_every_tool_declares_itself_read_only(services: Services) -> None:
    # The hints travel to the client inside the tool listing, not just in the
    # decorator, so this asserts what a client would actually receive. An
    # assistant reads them to decide whether a call needs confirmation and
    # whether a timed-out call is safe to retry; a tool that writes must not
    # be in here, so a future write tool failing this test is the point.
    server = create_mcp_server(services)

    tools = await server.list_tools()

    assert len(tools) == 3
    for tool in tools:
        assert tool.annotations is not None, f"{tool.name} publishes no annotations"
        assert tool.annotations.readOnlyHint is True, tool.name
        assert tool.annotations.destructiveHint is False, tool.name
        assert tool.annotations.idempotentHint is True, tool.name
        assert tool.annotations.openWorldHint is False, tool.name


async def test_list_documents_tool_is_scoped_per_workspace(services: Services) -> None:
    server = create_mcp_server(services)
    await services.document_repository.save(
        Document(workspace_id=WORKSPACE_ID, filename="a.pdf"), b"x"
    )

    own_workspace = await _call_tool(server, "list_documents", {"workspace_id": WORKSPACE_ID})
    assert [d["filename"] for d in own_workspace["result"]] == ["a.pdf"]

    other_workspace = await _call_tool(server, "list_documents", {"workspace_id": "other"})
    assert other_workspace["result"] == []


async def test_search_and_ask_tools_use_the_same_retrieval_as_the_rest_api(
    services: Services,
) -> None:
    server = create_mcp_server(services)
    document = Document(workspace_id=WORKSPACE_ID, filename="policy.pdf")
    await services.document_repository.save(document, b"x")
    [embedding] = await services.embedding_provider.embed(
        ["Refunds are processed within five business days."]
    )
    await services.vector_store.index(
        [
            Chunk(
                document_id=document.id,
                workspace_id=WORKSPACE_ID,
                content="Refunds are processed within five business days.",
                page_number=1,
                chunk_index=0,
                embedding=embedding,
            )
        ]
    )

    search_result = await _call_tool(
        server, "search_documents", {"workspace_id": WORKSPACE_ID, "query": "refund", "top_k": 3}
    )
    assert search_result["result"][0]["filename"] == "policy.pdf"

    ask_result = await _call_tool(
        server,
        "ask_question",
        {"workspace_id": WORKSPACE_ID, "question": "How long for a refund?"},
    )
    assert len(ask_result["citations"]) == 1
    assert ask_result["citations"][0]["filename"] == "policy.pdf"


async def test_ask_question_tool_without_any_document_has_no_citations(services: Services) -> None:
    server = create_mcp_server(services)

    result = await _call_tool(
        server, "ask_question", {"workspace_id": "empty-workspace", "question": "anything?"}
    )

    assert result["citations"] == []


async def test_ask_question_tool_accepts_the_conversation_so_far(
    services: Services,
    llm_provider: FakeLLMProvider,
) -> None:
    # An MCP client holds the conversation; this tool has to be able to pass
    # it along, or a follow-up asked through an assistant means nothing.
    document = Document(workspace_id=WORKSPACE_ID, filename="policy.pdf")
    await services.document_repository.save(document, b"x")
    [embedding] = await services.embedding_provider.embed(["Refunds take five business days."])
    await services.vector_store.index(
        [
            Chunk(
                document_id=document.id,
                workspace_id=WORKSPACE_ID,
                content="Refunds take five business days.",
                page_number=1,
                chunk_index=0,
                embedding=embedding,
            )
        ]
    )

    llm_provider.will_reply("How long do refunds take?")

    server = create_mcp_server(services)
    result = await _call_tool(
        server,
        "ask_question",
        {
            "workspace_id": WORKSPACE_ID,
            "question": "And how long does that take?",
            "history": [{"question": "Do you refund?", "answer": "Yes."}],
        },
    )

    assert result["resolved_question"] == "How long do refunds take?"


async def test_ask_question_tool_rejects_a_half_written_turn(services: Services) -> None:
    # Dropping it silently would change what the question is resolved
    # against, and a bare KeyError would not tell the client what to send.
    server = create_mcp_server(services)

    with pytest.raises(ToolError, match="history\\[0\\]"):
        await _call_tool(
            server,
            "ask_question",
            {
                "workspace_id": WORKSPACE_ID,
                "question": "And then?",
                "history": [{"question": "Why?"}],
            },
        )


async def test_search_documents_tool_rejects_top_k_outside_the_allowed_range(
    services: Services,
) -> None:
    # Same bound the REST SearchRequest schema enforces — both inbound
    # adapters share it via SearchDocumentsUseCase, not a copy each.
    server = create_mcp_server(services)

    with pytest.raises(ToolError, match="top_k must be between 1 and 20"):
        await server.call_tool(
            "search_documents", {"workspace_id": WORKSPACE_ID, "query": "x", "top_k": 0}
        )
