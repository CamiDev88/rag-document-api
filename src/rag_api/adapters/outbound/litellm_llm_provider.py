"""LLM provider backed by LiteLLM: one client for any cloud or local model.

`model` follows LiteLLM's naming convention, e.g. "gpt-4o-mini" (OpenAI),
"anthropic/claude-sonnet-5", or "ollama/llama3" for a local model served
by the Ollama container — swapping providers is just an env var change.
"""

from __future__ import annotations

import litellm

from rag_api.domain.ports.llm_provider import LLMProvider


class LiteLLMProvider(LLMProvider):
    def __init__(self, model: str, api_base: str | None = None, api_key: str | None = None) -> None:
        self._model = model
        self._api_base = api_base
        self._api_key = api_key

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = await litellm.acompletion(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            api_base=self._api_base,
            api_key=self._api_key,
        )
        content = response.choices[0].message.content
        return content or ""
