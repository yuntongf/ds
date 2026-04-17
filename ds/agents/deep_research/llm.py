"""LLM client abstraction.

The base `LLMClient` accumulates `cumulative_cost` across every call so the
orchestrator can charge the budget without each component knowing about it.
Subclasses implement `_complete_impl` (and optionally `_complete_json_impl` if
they have a faster JSON path).
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class LLMResponse:
    text: str
    cost: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


class LLMClient(ABC):
    """Public API: `complete` and `complete_json`. Both update `cumulative_cost`.

    Subclasses must implement `_complete_impl`. Override `_complete_json_impl`
    only when you have a true JSON-mode call (e.g. OpenAI `response_format`);
    otherwise the base reuses `_complete_impl` and parses the result.
    """

    def __init__(self) -> None:
        self.cumulative_cost: float = 0.0
        self.call_count: int = 0

    @abstractmethod
    def _complete_impl(self, system: str, user: str, max_tokens: int) -> LLMResponse: ...

    def _complete_json_impl(self, system: str, user: str, max_tokens: int) -> LLMResponse:
        return self._complete_impl(system, user, max_tokens)

    def complete(self, system: str, user: str, max_tokens: int = 2048) -> LLMResponse:
        resp = self._complete_impl(system, user, max_tokens)
        self._record(resp)
        return resp

    def complete_json(
        self, system: str, user: str, max_tokens: int = 2048
    ) -> tuple[Any, LLMResponse]:
        resp = self._complete_json_impl(system, user, max_tokens)
        self._record(resp)
        try:
            parsed = _extract_json(resp.text)
        except ValueError as e:
            raise ValueError(f"LLM did not return valid JSON: {e}\n--- raw ---\n{resp.text}") from e
        return parsed, resp

    def _record(self, resp: LLMResponse) -> None:
        self.cumulative_cost += resp.cost
        self.call_count += 1


def _extract_json(text: str) -> Any:
    """Find the first JSON object/array in text. Supports ```json fences and bare JSON."""
    fence = re.search(r"```(?:json)?\s*(\{.*?\}|\[.*?\])\s*```", text, re.DOTALL)
    if fence:
        return json.loads(fence.group(1))
    for opener, closer in (("{", "}"), ("[", "]")):
        start = text.find(opener)
        if start == -1:
            continue
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == opener:
                depth += 1
            elif ch == closer:
                depth -= 1
                if depth == 0:
                    return json.loads(text[start : i + 1])
    raise ValueError("no JSON object or array found")


# --- Anthropic --------------------------------------------------------------

_ANTHROPIC_PRICES = {
    "claude-sonnet-4-5": (3.0, 15.0),
    "claude-opus-4-6": (15.0, 75.0),
    "claude-haiku-4-5-20251001": (1.0, 5.0),
    "claude-haiku-4-5": (1.0, 5.0),
}


class AnthropicLLMClient(LLMClient):
    """Wraps the Anthropic SDK. Lazy-imports anthropic to keep the package light."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-5",
        api_key: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        super().__init__()
        self.model = model
        self.temperature = temperature
        self._api_key = api_key
        self._client: Any = None

    def _ensure_client(self) -> None:
        if self._client is None:
            import anthropic
            from ds.config import get_anthropic_key
            self._client = anthropic.Anthropic(api_key=get_anthropic_key(self._api_key))

    def _complete_impl(self, system: str, user: str, max_tokens: int) -> LLMResponse:
        self._ensure_client()
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            temperature=self.temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = resp.content[0].text if resp.content else ""
        in_tok = getattr(resp.usage, "input_tokens", 0)
        out_tok = getattr(resp.usage, "output_tokens", 0)
        in_rate, out_rate = _ANTHROPIC_PRICES.get(self.model, (3.0, 15.0))
        cost = (in_tok / 1_000_000) * in_rate + (out_tok / 1_000_000) * out_rate
        return LLMResponse(
            text=text,
            cost=cost,
            metadata={"model": self.model, "input_tokens": in_tok, "output_tokens": out_tok},
        )


# --- OpenAI ----------------------------------------------------------------

_OPENAI_PRICES = {
    "gpt-4o":          (2.50, 10.00),
    "gpt-4o-mini":     (0.15,  0.60),
    "gpt-4.1":         (2.00,  8.00),
    "gpt-4.1-mini":    (0.40,  1.60),
    "gpt-4.1-nano":    (0.10,  0.40),
    "o4-mini":         (1.10,  4.40),
}


class OpenAILLMClient(LLMClient):
    """Wraps the OpenAI SDK. Uses `response_format=json_object` for JSON calls."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        super().__init__()
        self.model = model
        self.temperature = temperature
        self._api_key = api_key
        self._client: Any = None

    def _ensure_client(self) -> None:
        if self._client is None:
            from openai import OpenAI
            from ds.config import get_openai_key
            self._client = OpenAI(api_key=get_openai_key(self._api_key))

    def _complete_impl(self, system: str, user: str, max_tokens: int) -> LLMResponse:
        return self._chat(system, user, max_tokens=max_tokens, json_mode=False)

    def _complete_json_impl(self, system: str, user: str, max_tokens: int) -> LLMResponse:
        return self._chat(system, user, max_tokens=max_tokens, json_mode=True)

    def _chat(self, system: str, user: str, *, max_tokens: int, json_mode: bool) -> LLMResponse:
        self._ensure_client()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self._client.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content or ""
        usage = resp.usage
        in_tok = getattr(usage, "prompt_tokens", 0) if usage else 0
        out_tok = getattr(usage, "completion_tokens", 0) if usage else 0
        in_rate, out_rate = _OPENAI_PRICES.get(self.model, (1.0, 4.0))
        cost = (in_tok / 1_000_000) * in_rate + (out_tok / 1_000_000) * out_rate
        return LLMResponse(
            text=text,
            cost=cost,
            metadata={"model": self.model, "input_tokens": in_tok, "output_tokens": out_tok},
        )


# --- Mock -------------------------------------------------------------------

def _default_mock_route(system: str, user: str) -> str:
    del system, user
    return '{"ok": true}'


class MockLLMClient(LLMClient):
    """Returns canned responses based on a route function. Used for tests/demos."""

    def __init__(
        self,
        route: Callable[[str, str], str] | None = None,
        fixed_cost: float = 0.0,
    ) -> None:
        super().__init__()
        self.route = route or _default_mock_route
        self.fixed_cost = fixed_cost
        self.calls: list[tuple[str, str]] = []

    def _complete_impl(self, system: str, user: str, max_tokens: int) -> LLMResponse:
        del max_tokens
        self.calls.append((system, user))
        return LLMResponse(text=self.route(system, user), cost=self.fixed_cost)
