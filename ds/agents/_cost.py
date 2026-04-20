"""Shared cost helpers for the closed-book / light-tool agents.

The sundae agent has its own :class:`CostTracker` wired to the LiteLLM
router. The baseline agents (OpenAI, Anthropic, code-exec, PTC) use
their providers' SDKs directly, so they don't go through LiteLLM — but
they can still use LiteLLM's pricing table to turn raw usage counts
into USD.

Cost is returned in the same shape the runner aggregates::

    metadata["cost"] = {
        "total_cost": <float>,
        "total_tokens": <int>,
        "prompt_tokens": <int>,
        "completion_tokens": <int>,
        "calls": <int>,
    }
"""

from __future__ import annotations


def price_per_token(model: str) -> tuple[float, float]:
    """Return ``(prompt_usd_per_token, completion_usd_per_token)`` for
    ``model``. Returns ``(0.0, 0.0)`` if the model isn't in the pricing
    table or LiteLLM isn't installed — callers treat unknown models as
    zero-cost rather than crashing.
    """
    try:
        import litellm

        # cost_per_token(model, prompt_tokens, completion_tokens) returns
        # USD for the given counts; scale back to per-token by dividing.
        p, c = litellm.cost_per_token(
            model=model, prompt_tokens=1_000_000, completion_tokens=1_000_000
        )
        return (p / 1_000_000.0, c / 1_000_000.0)
    except Exception:  # noqa: BLE001
        return (0.0, 0.0)


def cost_block(
    *, model: str, prompt_tokens: int, completion_tokens: int, calls: int
) -> dict:
    """Build the ``metadata["cost"]`` dict the runner expects."""
    p_rate, c_rate = price_per_token(model)
    total_cost = (prompt_tokens * p_rate) + (completion_tokens * c_rate)
    return {
        "total_cost": round(total_cost, 6),
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "calls": calls,
    }
