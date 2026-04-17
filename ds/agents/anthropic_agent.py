"""Anthropic/Claude agent — closed-book deep-research baseline."""

from __future__ import annotations

import time
from typing import Any

from ds.agent import Agent, AgentResult
from ds.config import get_anthropic_key


_SYSTEM_PROMPT = (
    "You are a deep-research assistant. Answer the question as precisely "
    "and completely as possible. For list questions, provide each item on "
    "its own line."
)


class AnthropicAgent(Agent):
    name = "anthropic"

    def __init__(
        self,
        model: str = "claude-sonnet-4-5",
        api_key: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int = 4096,
    ) -> None:
        self.model = model
        self.name = f"anthropic-{model}"
        self._api_key = api_key
        self.system_prompt = system_prompt or _SYSTEM_PROMPT
        self.max_tokens = max_tokens
        self._client = None

    def setup(self) -> None:
        import anthropic
        self._client = anthropic.Anthropic(api_key=get_anthropic_key(self._api_key))

    def answer(self, question: str, **_: Any) -> AgentResult:
        t0 = time.time()
        resp = self._client.messages.create(  # type: ignore[union-attr]
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=[{"role": "user", "content": question}],
        )
        latency = time.time() - t0
        text = resp.content[0].text if resp.content else ""  # type: ignore[union-attr]
        return AgentResult(
            answer=text,
            metadata={
                "model": self.model,
                "latency": latency,
                "input_tokens": resp.usage.input_tokens,
                "output_tokens": resp.usage.output_tokens,
            },
        )
