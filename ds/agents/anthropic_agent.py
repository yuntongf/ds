"""Anthropic/Claude agents:

- :class:`AnthropicAgent` — closed-book baseline (one ``messages.create``).
- :class:`AnthropicPTCAgent` — Programmatic Tool Calling. The model
  writes Python that invokes tools as function calls, executed in
  Anthropic's ``code_execution`` sandbox; results stream back into the
  conversation and the loop continues until the model stops calling
  tools.

PTC vs. classic tool_use: classic tool use emits one JSON
``tool_use`` block at a time, round-tripping control per call. PTC
lets the model write a script that chains tools programmatically
(variables, loops, conditionals), so multi-step tool workflows don't
each cost a turn. Leaderboard entry this matches: "Opus X.Y WITH PTC".
"""

from __future__ import annotations

import time
from typing import Any

from ds.agent import Agent, AgentResult
from ds.config import get_anthropic_key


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


# ── Anthropic Programmatic Tool Calling (PTC) ──────────────────────────

# The code_execution beta lets the model write and run Python in an
# Anthropic-hosted sandbox. With no custom tools defined, PTC reduces
# to "Claude + a Python REPL" — good for arithmetic, data parsing, and
# small simulations that the leaderboard's "WITH PTC" configurations
# typically exercise. Beta header / tool type ids move over time; the
# defaults below match Anthropic's public release; override via
# constructor kwargs if your SDK is newer.
_DEFAULT_PTC_BETA = "code-execution-2025-05-22"
_DEFAULT_PTC_TOOL_TYPE = "code_execution_20250522"
_DEFAULT_PTC_TOOL_NAME = "code_execution"


class AnthropicPTCAgent(AnthropicAgent):
    """Anthropic + Programmatic Tool Calling (code execution sandbox).

    The loop re-invokes ``messages.create`` until the response's
    ``stop_reason`` is no longer ``tool_use`` — i.e., the model stops
    issuing tool calls and emits a final text block. ``server_tool_use``
    / ``code_execution_tool_result`` content blocks are passed back
    verbatim per Anthropic's protocol; the SDK handles the server-side
    execution, so we just shuttle messages.
    """

    name = "anthropic-ptc"

    def __init__(
        self,
        model: str = "claude-opus-4-6",
        api_key: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int = 4096,
        max_rounds: int = 25,
        beta_header: str = _DEFAULT_PTC_BETA,
        tool_type: str = _DEFAULT_PTC_TOOL_TYPE,
        tool_name: str = _DEFAULT_PTC_TOOL_NAME,
    ) -> None:
        super().__init__(
            model=model,
            api_key=api_key,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
        )
        self.name = f"anthropic-ptc-{model}"
        self.max_rounds = max_rounds
        self.beta_header = beta_header
        self.tool_type = tool_type
        self.tool_name = tool_name

    def answer(self, question: str, **kwargs: Any) -> AgentResult:
        del kwargs
        t0 = time.time()
        messages: list[dict[str, Any]] = [
            {"role": "user", "content": question},
        ]
        tools = [{"type": self.tool_type, "name": self.tool_name}]

        input_tokens = 0
        output_tokens = 0
        tool_calls = 0
        rounds = 0
        final_text = ""

        while rounds < self.max_rounds:
            rounds += 1
            resp = self._client.beta.messages.create(  # type: ignore[union-attr]
                model=self.model,
                max_tokens=self.max_tokens,
                system=self.system_prompt,
                messages=messages,
                tools=tools,
                betas=[self.beta_header],
            )
            usage = getattr(resp, "usage", None)
            if usage is not None:
                input_tokens += getattr(usage, "input_tokens", 0) or 0
                output_tokens += getattr(usage, "output_tokens", 0) or 0

            # Append the assistant turn verbatim — tool-result blocks
            # need the exact block ids from the model's own output.
            assistant_blocks = [_block_as_dict(b) for b in (resp.content or [])]
            messages.append({"role": "assistant", "content": assistant_blocks})

            stop = getattr(resp, "stop_reason", "")
            tool_calls += sum(
                1 for b in (resp.content or [])
                if getattr(b, "type", "") in {"server_tool_use", "tool_use"}
            )

            if stop != "tool_use":
                # The model is done issuing tool calls — collect the
                # final text blocks and exit the loop.
                final_text = _collect_text(resp.content)
                break
            # Otherwise the server already executed the tool call and
            # injected its own result blocks into resp.content — nothing
            # for us to run locally; loop again so the model can read
            # those results and continue.
        latency = time.time() - t0

        from ds.agents._cost import cost_block

        return AgentResult(
            answer=final_text,
            metadata={
                "model": self.model,
                "latency": latency,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "rounds": rounds,
                "tool_calls": tool_calls,
                "cost": cost_block(
                    model=self.model,
                    prompt_tokens=input_tokens,
                    completion_tokens=output_tokens,
                    calls=rounds,
                ),
            },
        )


def _block_as_dict(block: Any) -> dict[str, Any]:
    """Serialize a content block to a plain dict for re-sending."""
    if hasattr(block, "model_dump"):
        return block.model_dump(exclude_none=True)  # pydantic v2
    if hasattr(block, "dict"):
        return block.dict(exclude_none=True)  # pydantic v1
    return dict(block) if isinstance(block, dict) else {"type": "text", "text": str(block)}


def _collect_text(content: Any) -> str:
    pieces: list[str] = []
    for b in content or []:
        if getattr(b, "type", "") == "text":
            pieces.append(getattr(b, "text", "") or "")
    return "".join(pieces)
