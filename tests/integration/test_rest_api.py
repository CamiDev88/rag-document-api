"""End-to-end tests against the FastAPI app, wired to fakes (no AI, no DB).

Validates the REST adapter itself: routing, headers, status codes, and
response shapes — the use cases underneath are already covered by the
unit tests.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from rag_api.adapters.inbound.rest.app import create_app
from rag_api.adapters.inbound.rest.dependencies import get_services
from rag_api.adapters.inbound.rest.schemas import MAX_QUESTION_CHARS
from rag_api.adapters.outbound.fakes.fake_llm_provider import FakeLLMProvider
from rag_api.composition import Services
from rag_api.config import Settings, get_settings

WORKSPACE_HEADERS = {"X-Workspace-Id": "workspace-1"}


@pytest.fixture
def app(services: Services) -> FastAPI:
    application = create_app()
    application.dependency_overrides[get_services] = lambda: services
    return application


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def test_health_check_needs_no_auth(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_upload_requires_a_workspace_header(client: TestClient) -> None:
    response = client.post(
        "/v1/documents", files={"file": ("a.pdf", b"content", "application/pdf")}
    )
    assert response.status_code == 400


def test_upload_rejects_non_pdf_files(client: TestClient) -> None:
    response = client.post(
        "/v1/documents",
        headers=WORKSPACE_HEADERS,
        files={"file": ("notes.txt", b"hi", "text/plain")},
    )
    assert response.status_code == 422


def test_full_flow_upload_list_search_ask(client: TestClient) -> None:
    content = b"Refunds are processed within five business days of the request."

    upload = client.post(
        "/v1/documents",
        headers=WORKSPACE_HEADERS,
        files={"file": ("policy.pdf", content, "application/pdf")},
    )
    assert upload.status_code == 201
    # The response reflects state at the moment of upload — ingestion runs
    # after the response is already serialized, so it is still "pending".
    assert upload.json()["status"] == "pending"

    # TestClient runs the background task before returning control, so the
    # document is already ingested by the time we list it.
    listed = client.get("/v1/documents", headers=WORKSPACE_HEADERS)
    assert listed.status_code == 200
    [document] = listed.json()
    assert document["filename"] == "policy.pdf"
    assert document["status"] == "ready"

    search = client.post("/v1/search", headers=WORKSPACE_HEADERS, json={"query": "refund"})
    assert search.status_code == 200
    assert search.json()["results"][0]["filename"] == "policy.pdf"

    ask = client.post(
        "/v1/questions", headers=WORKSPACE_HEADERS, json={"question": "How long do refunds take?"}
    )
    assert ask.status_code == 200
    assert len(ask.json()["citations"]) == 1


def test_a_question_may_carry_the_conversation_it_belongs_to(
    client: TestClient,
    llm_provider: FakeLLMProvider,
) -> None:
    # The service keeps no conversations, so a follow-up arrives with the
    # turns that preceded it and is resolved against them.
    client.post(
        "/v1/documents",
        headers=WORKSPACE_HEADERS,
        files={"file": ("policy.pdf", b"Refunds take five business days.", "application/pdf")},
    )

    llm_provider.will_reply("How long do refunds take?")

    response = client.post(
        "/v1/questions",
        headers=WORKSPACE_HEADERS,
        json={
            "question": "And how long does that take?",
            "history": [{"question": "Do you refund?", "answer": "Yes, refunds are available."}],
        },
    )

    assert response.status_code == 200
    assert response.json()["resolved_question"] == "How long do refunds take?"


def test_a_question_asked_without_history_reports_no_rewriting(client: TestClient) -> None:
    client.post(
        "/v1/documents",
        headers=WORKSPACE_HEADERS,
        files={"file": ("policy.pdf", b"Refunds take five business days.", "application/pdf")},
    )

    response = client.post(
        "/v1/questions", headers=WORKSPACE_HEADERS, json={"question": "How long do refunds take?"}
    )

    assert response.status_code == 200
    assert response.json()["resolved_question"] is None


def test_a_conversation_turn_must_be_complete(client: TestClient) -> None:
    # Half a turn is not context, and silently dropping it would quietly
    # change what the question gets resolved against.
    response = client.post(
        "/v1/questions",
        headers=WORKSPACE_HEADERS,
        json={"question": "And then?", "history": [{"question": "Why?"}]},
    )

    assert response.status_code == 422


def test_free_text_longer_than_the_contract_allows_is_rejected_here(client: TestClient) -> None:
    # Not merely tidiness: an unbounded field ends up in a prompt, so without
    # this the request is refused by the model provider instead — a failure
    # from somewhere downstream, after the tokens have been spent, where the
    # caller could have been told which field was wrong.
    too_long = "a" * (MAX_QUESTION_CHARS + 1)

    assert (
        client.post(
            "/v1/questions", headers=WORKSPACE_HEADERS, json={"question": too_long}
        ).status_code
        == 422
    )
    assert (
        client.post("/v1/search", headers=WORKSPACE_HEADERS, json={"query": too_long}).status_code
        == 422
    )
    assert (
        client.post(
            "/v1/questions",
            headers=WORKSPACE_HEADERS,
            json={
                "question": "And then?",
                "history": [{"question": too_long, "answer": "Because."}],
            },
        ).status_code
        == 422
    )


def test_documents_are_isolated_per_workspace(client: TestClient) -> None:
    client.post(
        "/v1/documents",
        headers={"X-Workspace-Id": "ws-a"},
        files={"file": ("a.pdf", b"hello", "application/pdf")},
    )

    other_workspace = client.get("/v1/documents", headers={"X-Workspace-Id": "ws-b"})
    assert other_workspace.json() == []


def test_api_key_is_enforced_once_configured(services: Services) -> None:
    application = create_app()
    application.dependency_overrides[get_services] = lambda: services
    application.dependency_overrides[get_settings] = lambda: Settings(api_key="secret")

    with TestClient(application) as client:
        unauthorized = client.get("/v1/documents", headers=WORKSPACE_HEADERS)
        assert unauthorized.status_code == 401

        authorized = client.get(
            "/v1/documents", headers={**WORKSPACE_HEADERS, "X-API-Key": "secret"}
        )
        assert authorized.status_code == 200
