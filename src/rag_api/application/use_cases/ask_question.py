"""Use case: answer a question using retrieved chunks as grounding, with citations."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from rag_api.application.dto import SearchHit
from rag_api.application.use_cases.search_documents import (
    DEFAULT_TOP_K,
    SearchDocumentsUseCase,
)
from rag_api.domain.models import Answer, Citation, ConversationTurn
from rag_api.domain.ports.llm_provider import LLMProvider

SYSTEM_PROMPT = (
    "You are a precise assistant that answers questions using ONLY the provided "
    "context excerpts. If the context does not contain the answer, say so plainly "
    "instead of guessing."
)

RESOLVE_SYSTEM_PROMPT = (
    "Rewrite the user's latest question so that it can be understood on its own, "
    "without the conversation. Resolve pronouns and references using the "
    "conversation, keep the user's original language and intent, and add nothing "
    "that was not asked. If the question already stands on its own, repeat it "
    "unchanged. Reply with the rewritten question and nothing else."
)

logger = logging.getLogger(__name__)

NO_CONTEXT_ANSWER = "I don't have any indexed content relevant to that question in this workspace."

MAX_HISTORY_TURNS = 6
"""How many preceding turns reach the model.

Retrieval quality does not improve with a longer transcript, while prompt size
and cost grow with every turn. Callers may send more; only the most recent of
them are used.
"""

MAX_HISTORY_ANSWER_CHARS = 500
"""Earlier answers are summarised by truncation.

A previous answer is context for interpreting the next question, not material
to re-answer from — that is what the retrieved excerpts are for. Keeping them
whole would let one long answer crowd the excerpts out of the prompt.
"""

MAX_HISTORY_QUESTION_CHARS = 2_000
"""And the same bound on an earlier question, for the same reason.

Set where the REST contract caps a turn's question, so a caller that respects
it is never truncated. It is not the REST adapter this guards: the MCP tools
take whatever history a client passes, and a prompt assembled here must stay a
sane size whichever inbound adapter filled it.
"""

MAX_RESOLVED_QUESTION_CHARS = 500
"""An upper bound on what the rewriting step is allowed to return.

A model asked for a question can return an essay, an apology, or nothing.
Anything implausible is discarded in favour of the user's own words, so a bad
rewrite degrades to today's single-turn behaviour instead of retrieving
against noise.
"""


class AskQuestionUseCase:
    """Composes search + generation. Reuses SearchDocumentsUseCase so both
    endpoints share one retrieval + citation-building code path.

    Follow-up questions are handled by rewriting, not by remembering: given
    the preceding turns, the question is first resolved into a self-contained
    one, because retrieval is a similarity search and "and how many pages?"
    is not similar to anything useful. The conversation itself lives with the
    caller; this service still stores nothing between requests.
    """

    def __init__(
        self,
        search_documents: SearchDocumentsUseCase,
        llm_provider: LLMProvider,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._search_documents = search_documents
        self._llm = llm_provider
        self._top_k = top_k

    async def execute(
        self,
        workspace_id: str,
        question: str,
        history: Sequence[ConversationTurn] | None = None,
    ) -> Answer:
        turns = list(history or ())[-MAX_HISTORY_TURNS:]
        resolved = await self._resolve(question, turns) if turns else None

        hits = await self._search_documents.execute(workspace_id, resolved or question, self._top_k)
        if not hits:
            return Answer(text=NO_CONTEXT_ANSWER, citations=[], resolved_question=resolved)

        text = await self._llm.generate(SYSTEM_PROMPT, self._build_prompt(question, hits, turns))
        citations = [
            Citation(
                document_id=hit.document_id,
                filename=hit.filename,
                page_number=hit.page_number,
                snippet=hit.content[:200],
            )
            for hit in hits
        ]
        return Answer(text=text, citations=citations, resolved_question=resolved)

    async def _resolve(self, question: str, turns: list[ConversationTurn]) -> str | None:
        """Rewrite `question` to stand on its own, or None if that failed.

        None means "use the question as asked". Rewriting improves a follow-up;
        it is not what answers it, so every way it can go wrong degrades to the
        single-turn behaviour rather than failing the request: output that is
        not a question, and the call itself failing — a timeout, a refusal, a
        rate limit on this one call. Tolerating bad output but not an exception
        would be an odd place to draw the line.
        """
        try:
            reply = await self._llm.generate(
                RESOLVE_SYSTEM_PROMPT,
                f"{self._format_turns(turns)}\n\nLatest question: {question}",
            )
        except Exception:
            logger.warning(
                "Could not resolve a follow-up question against its conversation; "
                "retrieving on the question as asked.",
                exc_info=True,
            )

            return None

        rewritten = reply.strip()

        # A question is one line. More than one means the model explained
        # itself, echoed the conversation back, or answered instead of
        # rewriting — each of which retrieves worse than the user's own words.
        if not rewritten or "\n" in rewritten or len(rewritten) > MAX_RESOLVED_QUESTION_CHARS:
            logger.info("Discarded an implausible rewrite of a follow-up question.")

            return None

        return rewritten

    @classmethod
    def _build_prompt(
        cls,
        question: str,
        hits: list[SearchHit],
        turns: list[ConversationTurn],
    ) -> str:
        excerpts = "\n\n".join(
            f"[Source: {hit.filename}, page {hit.page_number}]\n{hit.content}" for hit in hits
        )
        sections = [f"Context excerpts:\n{excerpts}"]

        if turns:
            sections.append(f"Conversation so far:\n{cls._format_turns(turns)}")

        sections.append(f"Question: {question}")

        return "\n\n".join(sections)

    @staticmethod
    def _format_turns(turns: Sequence[ConversationTurn]) -> str:
        return "\n".join(
            f"Q: {turn.question[:MAX_HISTORY_QUESTION_CHARS]}\n"
            f"A: {turn.answer[:MAX_HISTORY_ANSWER_CHARS]}"
            for turn in turns
        )
