"""CostTracker — per-turn token and USD accounting.

Ported from friday. Reads the OpenRouter ``x-openrouter-cost`` hint from
``_hidden_params.additional_headers`` when available; falls back to
``litellm.completion_cost`` for direct-provider responses.
"""

from __future__ import annotations


class CostTracker:
    """Accumulates token usage and cost across LLM calls within one user turn."""

    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.total_cost = 0.0
        self.call_count = 0

    def record(self, resp, model: str) -> dict:
        usage = getattr(resp, "usage", None)
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        completion = getattr(usage, "completion_tokens", 0) or 0
        total = getattr(usage, "total_tokens", 0) or (prompt + completion)

        cost = 0.0
        try:
            hidden = getattr(resp, "_hidden_params", {}) or {}
            headers = hidden.get("additional_headers", {}) or {}
            or_cost = headers.get("x-openrouter-cost")
            if or_cost:
                cost = float(or_cost)
        except (ValueError, TypeError, AttributeError):
            pass

        if cost == 0.0:
            try:
                import litellm

                cost = litellm.completion_cost(completion_response=resp, model=model)
            except Exception:  # noqa: BLE001
                pass

        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.total_tokens += total
        self.total_cost += cost
        self.call_count += 1

        return {
            "model": model,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": total,
            "cost": round(cost, 6),
            "call_number": self.call_count,
        }

    def summary(self) -> dict:
        return {
            "calls": self.call_count,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "total_cost": round(self.total_cost, 6),
        }
