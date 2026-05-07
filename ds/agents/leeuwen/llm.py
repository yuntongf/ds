"""LLM tiering + a litellm-backed default client.

The design uses three cost tiers — cheap (proposers, leaf extracts),
mid (reconciler, judge), expensive (final synthesis). This module:

- defines :class:`LLMClient`, a tiny protocol agents call;
- resolves a tier name (``"cheap"`` / ``"mid"`` / ``"expensive"``) to a
  concrete model id from env vars, with sensible defaults;
- ships a :class:`LiteLLMClient` that routes to whatever provider
  litellm supports, prefixing with ``openrouter/`` when an OpenRouter
  key is set (matching dsql's behavior so config carries over).
"""

from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Callable

from ds.agents.dsql.cost import CostTracker

DEFAULT_CHEAP = "openai/gpt-4o-mini"
DEFAULT_MID = "openai/gpt-4o"
DEFAULT_EXPENSIVE = "openai/gpt-4o"

_TIER_ENV: dict[str, str] = {
    "cheap": "LEEUWEN_CHEAP_MODEL",
    "mid": "LEEUWEN_MID_MODEL",
    "expensive": "LEEUWEN_EXPENSIVE_MODEL",
}
_TIER_DEFAULT: dict[str, str] = {
    "cheap": DEFAULT_CHEAP,
    "mid": DEFAULT_MID,
    "expensive": DEFAULT_EXPENSIVE,
}


def resolve_model(tier: str = "cheap", explicit: str | None = None) -> str:
    """Pick a model id for a tier, applying OpenRouter routing rules.

    Priority: explicit arg > tier-specific env var > ``LEEUWEN_MODEL`` >
    ``DSQL_MODEL`` (so a single env var configures both agents) >
    tier default. OpenRouter prefixing follows the dsql convention:
    when ``OPENROUTER_API_KEY`` is set, every model is routed through
    OpenRouter; when it isn't, an ``openrouter/`` prefix is stripped so
    direct-provider routing works without re-editing env vars."""
    base = (
        explicit
        or os.environ.get(_TIER_ENV.get(tier, ""))
        or os.environ.get("LEEUWEN_MODEL")
        or os.environ.get("DSQL_MODEL")
        or _TIER_DEFAULT.get(tier, DEFAULT_CHEAP)
    )
    has_or = bool(os.environ.get("OPENROUTER_API_KEY"))
    if base.startswith("openrouter/"):
        return base if has_or else base[len("openrouter/") :]
    return f"openrouter/{base}" if has_or else base


class LLMClient(ABC):
    """Minimal protocol the agent depends on.

    Implementations may route to entirely different backends per tier.
    The agent only ever sees this surface, so swapping the default
    LiteLLM client for a fake in tests is one line."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        *,
        tier: str = "cheap",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        tools: list[dict] | None = None,
        response_format: dict | None = None,
        caller: str = "leeuwen",
    ) -> Any:
        """Return the raw response object — caller knows what to pull out."""

    @abstractmethod
    def embed(self, texts: list[str], *, caller: str = "leeuwen") -> list[list[float]]:
        """Return one vector per input string."""


_NOISY_LOGGERS = (
    "LiteLLM", "LiteLLM Router", "litellm", "httpx", "httpcore",
    "openai", "anthropic",
)


def _quiet_litellm() -> None:
    try:
        import litellm
        litellm.suppress_debug_info = True
        litellm.set_verbose = False
    except Exception:  # noqa: BLE001
        pass
    for name in _NOISY_LOGGERS:
        logger = logging.getLogger(name)
        logger.setLevel(logging.WARNING)
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
        logger.propagate = False


_quiet_litellm()


class LiteLLMClient(LLMClient):
    """Default :class:`LLMClient` — routes every tier through litellm.

    Tools, response_format, and embeddings all pass through verbatim.
    A single :class:`CostTracker` covers every call across every tier."""

    def __init__(
        self,
        cheap_model: str | None = None,
        mid_model: str | None = None,
        expensive_model: str | None = None,
        embedding_model: str | None = None,
        cost_tracker: CostTracker | None = None,
        on_call: Callable[[dict], None] | None = None,
    ) -> None:
        self.models = {
            "cheap": resolve_model("cheap", cheap_model),
            "mid": resolve_model("mid", mid_model),
            "expensive": resolve_model("expensive", expensive_model),
        }
        self.embedding_model = (
            embedding_model
            or os.environ.get("LEEUWEN_EMBEDDING_MODEL")
            or "openai/text-embedding-3-small"
        )
        self.cost_tracker = cost_tracker
        self.on_call = on_call
        self._completion: Any = None
        self._embedding: Any = None

    def _ensure_litellm(self) -> None:
        if self._completion is None:
            import litellm
            _quiet_litellm()
            self._completion = litellm.completion
            self._embedding = litellm.embedding

    def chat(
        self,
        messages: list[dict],
        *,
        tier: str = "cheap",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        tools: list[dict] | None = None,
        response_format: dict | None = None,
        caller: str = "leeuwen",
    ) -> Any:
        self._ensure_litellm()
        model = self.models.get(tier, self.models["cheap"])
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if response_format:
            kwargs["response_format"] = response_format
        if model.startswith("openrouter/"):
            kwargs["extra_body"] = {"usage": {"include": True}}
        resp = self._completion(**kwargs)
        if self.cost_tracker is not None:
            info = self.cost_tracker.record(resp, model, caller=f"leeuwen.{caller}")
            if self.on_call is not None:
                self.on_call(info)
        return resp

    def embed(self, texts: list[str], *, caller: str = "leeuwen") -> list[list[float]]:
        del caller
        self._ensure_litellm()
        if not texts:
            return []
        resp = self._embedding(model=self.embedding_model, input=texts)
        # litellm normalizes embedding responses to OpenAI-compatible shape.
        data = getattr(resp, "data", None) or resp.get("data", [])
        return [list(getattr(d, "embedding", None) or d["embedding"]) for d in data]


# ── Helpers for chat-completions plumbing ────────────────────────────────


def message_text(msg: Any) -> str:
    """Pull a clean string out of a chat-completions message object."""
    content = getattr(msg, "content", None)
    if content is None and isinstance(msg, dict):
        content = msg.get("content")
    return content or ""


def message_to_dict(msg: Any) -> dict:
    """Convert a chat-completions message into a plain dict for replay.

    The litellm response objects are pydantic-ish — they assist with
    typing inside a single call but break when fed back as the next
    turn's history. This flattens them losslessly for that purpose."""
    if isinstance(msg, dict):
        return msg
    out: dict[str, Any] = {
        "role": getattr(msg, "role", "assistant"),
        "content": getattr(msg, "content", None),
    }
    tcs = getattr(msg, "tool_calls", None) or []
    if tcs:
        out["tool_calls"] = []
        for tc in tcs:
            out["tool_calls"].append(
                {
                    "id": getattr(tc, "id", None),
                    "type": getattr(tc, "type", "function"),
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
            )
    return {k: v for k, v in out.items() if v is not None}


def parse_tool_args(raw: str) -> dict:
    """Parse a tool-call arguments string. Tolerates the common
    cheap-model failure mode of a trailing comma or smart quotes."""
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        try:
            return json.loads(raw.replace("'", '"'))
        except json.JSONDecodeError:
            return {}
