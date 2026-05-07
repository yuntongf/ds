from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class CostTracker:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    total_cost: float = 0.0
    call_count: int = 0

    def record(self, resp: Any, model: str, caller: str = "dsql") -> dict[str, Any]:
        usage = getattr(resp, "usage", None)
        prompt = int(_read(usage, "prompt_tokens", default=0) or 0)
        completion = int(_read(usage, "completion_tokens", default=0) or 0)
        total = int(_read(usage, "total_tokens", default=0) or (prompt + completion))

        cost = extract_cost(resp, model)

        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += total
        self.total_cost += cost
        self.call_count += 1

        return {
            "call_num": self.call_count,
            "caller": caller,
            "model": model,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
            "cost": cost,
            # Cumulative cost across every call recorded on this
            # tracker so far (after this call has been counted in).
            "total_cost": self.total_cost,
        }

    def summary(self) -> dict[str, Any]:
        return {
            "calls": self.call_count,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "total_cost": round(self.total_cost, 6),
        }


def extract_cost(resp: Any, model: str) -> float:
    for strategy in (
        _cost_from_usage,
        _cost_from_hidden_params,
        _cost_from_openrouter_header,
        lambda r: _cost_from_litellm(r, model),
    ):
        value = strategy(resp)
        if value and value > 0.0:
            return float(value)
    return 0.0


def _read(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    value = getattr(obj, key, None)
    if value is not None:
        return value
    if isinstance(obj, dict):
        return obj.get(key, default)
    try:
        return obj[key]
    except (KeyError, TypeError, IndexError):
        return default


def _cost_from_usage(resp: Any) -> float:
    usage = getattr(resp, "usage", None)
    if usage is None:
        return 0.0
    for key in ("cost", "total_cost"):
        raw = _read(usage, key)
        cost = _as_float(raw)
        if cost > 0.0:
            return cost
    return 0.0


def _cost_from_hidden_params(resp: Any) -> float:
    hidden = getattr(resp, "_hidden_params", None) or {}
    if not isinstance(hidden, dict):
        return 0.0
    for key in ("response_cost", "total_cost"):
        cost = _as_float(hidden.get(key))
        if cost > 0.0:
            return cost
    return 0.0


def _cost_from_openrouter_header(resp: Any) -> float:
    hidden = getattr(resp, "_hidden_params", None) or {}
    if not isinstance(hidden, dict):
        return 0.0
    headers = hidden.get("additional_headers") or {}
    if not isinstance(headers, dict):
        return 0.0
    for key in ("x-openrouter-cost", "x-response-cost"):
        cost = _as_float(headers.get(key))
        if cost > 0.0:
            return cost
    return 0.0


def _cost_from_litellm(resp: Any, model: str) -> float:
    try:
        import litellm
    except ImportError:
        return 0.0
    candidates: list[str] = [model]
    if model.startswith("openrouter/"):
        candidates.append(model[len("openrouter/") :])
    for candidate in candidates:
        try:
            cost = float(litellm.completion_cost(completion_response=resp, model=candidate))
        except Exception:  # noqa: BLE001
            continue
        if cost > 0.0:
            return cost
    return 0.0


def _as_float(value: Any) -> float:
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
