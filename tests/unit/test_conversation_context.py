"""A follow-up question has to be resolved before it can retrieve anything.

The service stores no conversations. A caller sends the preceding turns, and
the question is rewritten into a self-contained one — because retrieval is a
similarity search, and "and how many pages?" is not similar to anything in a
document. These tests pin that rewriting: that it happens, that it is what
retrieval runs on, and that a bad rewrite falls back to the user's own words
rather than searching for noise.
"""

from __future__ import annotations

from rag_api.adapters.outbound.fakes.fake_embedding_provider import FakeEmbeddingProvider
from rag_api.adapters.outbound.fakes.fake_ingestion_queue import FakeIngestionQueue
from rag_api.adapters.outbound.fakes.fake_llm_provider import FakeLLMProvider
from rag_api.adapters.outbound.fakes.fake_text_extractor import FakeTextExtractor
from rag_api.application.use_cases.ask_question import (
    MAX_HISTORY_QUESTION_CHARS,
    MAX_HISTORY_TURNS,
    MAX_RESOLVED_QUESTION_CHARS,
    RESOLVE_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    AskQuestionUseCase,
)
from rag_api.application.use_cases.upload_document import UploadDocumentUseCase
from rag_api.domain.models import ConversationTurn

WORKSPACE = "workspace-1"

HANDBOOK = [
    "The employee handbook grants twenty days of paid leave per year.",
    "Unused leave expires at the end of the calendar year.",
]


async def _index_handbook(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
) -> None:
    content = FakeTextExtractor.PAGE_BREAK.join(HANDBOOK)
    await upload_document_use_case.execute(WORKSPACE, "handbook.pdf", content.encode())
    await ingestion_queue.flush()


async def test_a_question_asked_alone_is_not_rewritten(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    ask_question_use_case: AskQuestionUseCase,
    llm_provider: FakeLLMProvider,
) -> None:
    # No conversation means nothing to resolve, and paying for an extra model
    # call to rewrite a question that already stands on its own would be waste.
    await _index_handbook(upload_document_use_case, ingestion_queue)

    answer = await ask_question_use_case.execute(WORKSPACE, "How much paid leave is granted?")

    assert answer.resolved_question is None
    assert [system for system, _ in llm_provider.calls] == [SYSTEM_PROMPT]


async def test_a_follow_up_is_rewritten_before_retrieval(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    search_documents_use_case: object,
    embedding_provider: FakeEmbeddingProvider,
) -> None:
    await _index_handbook(upload_document_use_case, ingestion_queue)

    llm_provider = FakeLLMProvider(replies=["When does unused paid leave expire?"])
    use_case = AskQuestionUseCase(search_documents_use_case, llm_provider)  # type: ignore[arg-type]

    answer = await use_case.execute(
        WORKSPACE,
        "And when does it expire?",
        [ConversationTurn(question="How much paid leave?", answer="Twenty days per year.")],
    )

    assert answer.resolved_question == "When does unused paid leave expire?"

    # Two calls, in order: resolve the question, then answer it.
    assert [system for system, _ in llm_provider.calls] == [RESOLVE_SYSTEM_PROMPT, SYSTEM_PROMPT]

    # The claim that matters: the search ran on the rewritten question, not on
    # the words the user typed. Asserting the ranking instead would depend on
    # how the fake scores similarity rather than on this behaviour.
    assert embedding_provider.calls[-1] == ["When does unused paid leave expire?"]
    assert answer.citations[0].page_number == 2


async def test_the_conversation_reaches_the_answering_prompt(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    search_documents_use_case: object,
) -> None:
    # Rewriting fixes retrieval; the model still needs the conversation to
    # phrase an answer that follows from it.
    await _index_handbook(upload_document_use_case, ingestion_queue)

    llm_provider = FakeLLMProvider(replies=["How much paid leave does the handbook grant?"])
    use_case = AskQuestionUseCase(search_documents_use_case, llm_provider)  # type: ignore[arg-type]

    await use_case.execute(
        WORKSPACE,
        "And how much is it?",
        [ConversationTurn(question="Is there paid leave?", answer="Yes, the handbook grants it.")],
    )

    _, answering_prompt = llm_provider.calls[-1]
    assert "Conversation so far:" in answering_prompt
    assert "Is there paid leave?" in answering_prompt
    assert "And how much is it?" in answering_prompt


async def test_only_the_most_recent_turns_are_sent(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    search_documents_use_case: object,
) -> None:
    # A transcript grows without bound; the prompt must not.
    await _index_handbook(upload_document_use_case, ingestion_queue)

    llm_provider = FakeLLMProvider(replies=["What does the handbook say about leave?"])
    use_case = AskQuestionUseCase(search_documents_use_case, llm_provider)  # type: ignore[arg-type]

    history = [
        ConversationTurn(question=f"Question {index}", answer=f"Answer {index}")
        for index in range(MAX_HISTORY_TURNS + 4)
    ]

    await use_case.execute(WORKSPACE, "And what else?", history)

    _, resolve_prompt = llm_provider.calls[0]
    assert "Question 0" not in resolve_prompt
    assert f"Question {MAX_HISTORY_TURNS + 3}" in resolve_prompt
    assert resolve_prompt.count("Q: ") == MAX_HISTORY_TURNS


async def test_an_empty_rewrite_falls_back_to_the_question_as_asked(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    search_documents_use_case: object,
) -> None:
    # Models sometimes return nothing. Retrieving on an empty string would
    # answer from whatever happened to rank first.
    await _index_handbook(upload_document_use_case, ingestion_queue)

    llm_provider = FakeLLMProvider(replies=["   "])
    use_case = AskQuestionUseCase(search_documents_use_case, llm_provider)  # type: ignore[arg-type]

    answer = await use_case.execute(
        WORKSPACE,
        "How much paid leave is granted?",
        [ConversationTurn(question="Hello", answer="Hi.")],
    )

    assert answer.resolved_question is None
    assert answer.citations, "the question as asked should still have retrieved something"


async def test_a_rewrite_that_is_not_a_question_is_discarded(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    search_documents_use_case: object,
) -> None:
    # Asked for a question, a model can return an essay or an apology. Only a
    # plausible length is accepted.
    await _index_handbook(upload_document_use_case, ingestion_queue)

    llm_provider = FakeLLMProvider(replies=["x" * (MAX_RESOLVED_QUESTION_CHARS + 1)])
    use_case = AskQuestionUseCase(search_documents_use_case, llm_provider)  # type: ignore[arg-type]

    answer = await use_case.execute(
        WORKSPACE,
        "How much paid leave is granted?",
        [ConversationTurn(question="Hello", answer="Hi.")],
    )

    assert answer.resolved_question is None
    assert answer.citations


async def test_a_multi_line_rewrite_is_discarded(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    search_documents_use_case: object,
) -> None:
    # Observed behaviour, not a hypothetical: a model that echoes its prompt
    # back returns the transcript, which is short enough to pass every other
    # check. Retrieving on it searches the documents for the conversation.
    await _index_handbook(upload_document_use_case, ingestion_queue)

    llm_provider = FakeLLMProvider(
        replies=["Here is the rewritten question:\nHow much paid leave is granted?"]
    )
    use_case = AskQuestionUseCase(search_documents_use_case, llm_provider)  # type: ignore[arg-type]

    answer = await use_case.execute(
        WORKSPACE,
        "How much paid leave is granted?",
        [ConversationTurn(question="Hello", answer="Hi.")],
    )

    assert answer.resolved_question is None
    assert answer.citations


async def test_a_failed_rewrite_still_answers_the_question(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    search_documents_use_case: object,
) -> None:
    # Rewriting improves a follow-up; it is not what answers it. A timeout, a
    # refusal or a rate limit on that one call must not cost the user their
    # answer, the same way unusable output does not.
    await _index_handbook(upload_document_use_case, ingestion_queue)

    class FailsToResolve(FakeLLMProvider):
        async def generate(self, system_prompt: str, user_prompt: str) -> str:
            if system_prompt == RESOLVE_SYSTEM_PROMPT:
                raise RuntimeError("the provider refused this call")

            return await super().generate(system_prompt, user_prompt)

    use_case = AskQuestionUseCase(search_documents_use_case, FailsToResolve())  # type: ignore[arg-type]

    answer = await use_case.execute(
        WORKSPACE,
        "How much paid leave is granted?",
        [ConversationTurn(question="Hello", answer="Hi.")],
    )

    assert answer.resolved_question is None
    assert answer.citations, "the question as asked should still have retrieved something"
    assert answer.text


async def test_long_earlier_answers_are_truncated_in_the_prompt(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    search_documents_use_case: object,
) -> None:
    # An earlier answer is context for reading the next question, not material
    # to answer from — left whole, one of them would crowd out the excerpts.
    await _index_handbook(upload_document_use_case, ingestion_queue)

    llm_provider = FakeLLMProvider(replies=["What does the handbook grant?"])
    use_case = AskQuestionUseCase(search_documents_use_case, llm_provider)  # type: ignore[arg-type]

    await use_case.execute(
        WORKSPACE,
        "And that?",
        [ConversationTurn(question="Summarise it", answer="word " * 1_000)],
    )

    _, resolve_prompt = llm_provider.calls[0]
    assert len(resolve_prompt) < 1_500


async def test_a_long_earlier_question_is_truncated_in_the_prompt(
    upload_document_use_case: UploadDocumentUseCase,
    ingestion_queue: FakeIngestionQueue,
    search_documents_use_case: object,
) -> None:
    # The REST contract bounds a turn's question, so this guards the other
    # inbound adapter: the MCP tools pass on whatever history a client sends,
    # and the prompt assembled here has to stay a sane size either way.
    await _index_handbook(upload_document_use_case, ingestion_queue)

    llm_provider = FakeLLMProvider(replies=["What does the handbook grant?"])
    use_case = AskQuestionUseCase(search_documents_use_case, llm_provider)  # type: ignore[arg-type]

    await use_case.execute(
        WORKSPACE,
        "And that?",
        [ConversationTurn(question="word " * 2_000, answer="Twenty days.")],
    )

    _, resolve_prompt = llm_provider.calls[0]
    assert len(resolve_prompt) < MAX_HISTORY_QUESTION_CHARS + 500
