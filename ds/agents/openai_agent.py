"""OpenAI agents:

- :class:`OpenAIAgent` — closed-book baseline (one chat completion).
- :class:`OpenAICodeExecAgent` — Responses API with the built-in
  ``code_interpreter`` tool. The model can write and execute Python in
  OpenAI's sandbox between turns (arithmetic, data parsing, small
  simulations). Useful for questions that benefit from computation but
  don't need web access.
"""

from __future__ import annotations

import time
from typing import Any

from ds.agent import Agent, AgentResult
from ds.config import get_openai_key

_SYSTEM_PROMPT = (
    "You are a deep-research assistant. Answer the question as precisely "
    "and completely as possible. For list questions, provide each item on "
    "its own line.\n\n"
    "Benchmark integrity: the question may come from a public benchmark "
    "whose answer key is published online. Do NOT repeat an answer you "
    "recall verbatim from a benchmark dataset card, leaderboard, or "
    "paper. Reason from what you actually know about the underlying "
    "subject matter (primary sources, not benchmark publications). If "
    "you are uncertain, say so — fabricating a confident answer drawn "
    "from benchmark leakage defeats the evaluation."
)


class OpenAIAgent(Agent):
    name = "openai"

    def __init__(
        self,
        model: str = "gpt-5.4",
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


class OpenAICodeExecAgent(OpenAIAgent):
    """OpenAI Responses API + built-in ``code_interpreter``.

    The model may call ``code_interpreter`` to run Python in OpenAI's
    sandbox. The Responses API itself loops internally until the model
    stops calling tools; we just read the final text output.

    Leaderboard entry this matches: "GPT X.Y with code execution".
    """

    name = "openai-code"

    def __init__(
        self,
        model: str = "gpt-5.4",
        api_key: str | None = None,
        system_prompt: str | None = None,
        max_output_tokens: int = 4096,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            system_prompt=system_prompt,
            temperature=0.0,
        )
        self.name = f"openai-code-{model}"
        self.max_output_tokens = max_output_tokens

    def answer(self, question: str, **_: Any) -> AgentResult:
        t0 = time.time()
        resp = self._client.responses.create(  # type: ignore[union-attr]
            model=self.model,
            instructions=self.system_prompt,
            input=question,
            tools=[{"type": "code_interpreter", "container": {"type": "auto"}}],
            max_output_tokens=self.max_output_tokens,
        )
        latency = time.time() - t0

        # Prefer the SDK's convenience property; fall back to extracting
        # text chunks from the output if unavailable.
        text = getattr(resp, "output_text", None) or _extract_output_text(resp)

        usage = getattr(resp, "usage", None)
        prompt_tokens = int(getattr(usage, "input_tokens", 0) or 0) if usage else 0
        completion_tokens = int(getattr(usage, "output_tokens", 0) or 0) if usage else 0
        tool_calls = _count_tool_calls(resp)
        from ds.agents._cost import cost_block

        return AgentResult(
            answer=text or "",
            metadata={
                "model": self.model,
                "latency": latency,
                "input_tokens": prompt_tokens,
                "output_tokens": completion_tokens,
                "tool_calls": tool_calls,
                "cost": cost_block(
                    model=self.model,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    calls=1,
                ),
            },
        )


def _extract_output_text(resp: Any) -> str:
    """Walk the Responses API output list and concatenate text chunks.

    ``resp.output`` is a list of typed items: ``message`` items carry
    ``content`` with ``output_text`` parts; tool-call items carry no
    user-facing text and are skipped.
    """
    pieces: list[str] = []
    for item in getattr(resp, "output", None) or []:
        if getattr(item, "type", "") != "message":
            continue
        for part in getattr(item, "content", None) or []:
            if getattr(part, "type", "") == "output_text":
                pieces.append(getattr(part, "text", "") or "")
    return "".join(pieces)


def _count_tool_calls(resp: Any) -> int:
    n = 0
    for item in getattr(resp, "output", None) or []:
        itype = getattr(item, "type", "")
        if itype in {"code_interpreter_call", "tool_call"}:
            n += 1
    return n
