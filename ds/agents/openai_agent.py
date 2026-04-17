"""OpenAI agent — closed-book deep-research baseline."""

from __future__ import annotations

import time
from typing import Any

from ds.agent import Agent, AgentResult
from ds.config import get_openai_key


_SYSTEM_PROMPT = (
    "You are a deep-research assistant. Answer the question as precisely "
    "and completely as possible. For list questions, provide each item on "
    "its own line."
)


class OpenAIAgent(Agent):
    name = "openai"

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: str | None = None,
        system_prompt: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        self.model = model
        self.name = f"openai-{model}"
        self._api_key = api_key
        self.system_prompt = system_prompt or _SYSTEM_PROMPT
        self.temperature = temperature
        self._client = None

    def setup(self) -> None:
        from openai import OpenAI
        self._client = OpenAI(api_key=get_openai_key(self._api_key))

    def answer(self, question: str, **_: Any) -> AgentResult:
        t0 = time.time()
        resp = self._client.chat.completions.create(  # type: ignore[union-attr]
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": question},
            ],
            temperature=self.temperature,
        )
        latency = time.time() - t0
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        return AgentResult(
            answer=text,
            metadata={
                "model": self.model,
                "latency": latency,
                "prompt_tokens": usage.prompt_tokens if usage else 0,
                "completion_tokens": usage.completion_tokens if usage else 0,
            },
        )
