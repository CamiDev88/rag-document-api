"""In-memory LLM provider used by tests and CI. No network calls."""

from __future__ import annotations

from rag_api.domain.ports.llm_provider import LLMProvider


class FakeLLMProvider(LLMProvider):
    """Returns a deterministic reply derived from the prompt it received.

    Good enough to assert on in tests (e.g. "does the use case forward the
    retrieved context into the prompt?") without calling any real model.

    `replies` scripts the answers in order, which is what a test needs once a
    single request makes more than one call — asking a follow-up question
    rewrites it first and then answers it. Every call is recorded in `calls`,
    so a test can assert what the model was actually asked.
    """

    def __init__(self, replies: list[str] | None = None) -> None:
        self.calls: list[tuple[str, str]] = []
        self._replies = list(replies or [])

    def will_reply(self, text: str) -> None:
        """Queue one scripted reply behind any already waiting."""
        self._replies.append(text)

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))

        if self._replies:
            return self._replies.pop(0)

        return f"[fake-answer based on {len(user_prompt)} chars of context] {user_prompt[:120]}"
