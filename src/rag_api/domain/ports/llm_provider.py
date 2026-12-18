"""Outbound port: generating text with a language model.

Deliberately generic — it knows nothing about documents, chunks, or
citations. Prompt construction for RAG happens in the application layer;
this port just turns (system, user) prompts into text.
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    @abstractmethod
    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Return the model's reply to the user prompt, given a system prompt."""
        raise NotImplementedError
