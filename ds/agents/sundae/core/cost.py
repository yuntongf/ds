"""CostTracker — per-turn token and USD accounting.

Extracts per-call cost from a litellm response object by walking a
priority order of cost-carrying fields:

1. ``resp.usage.cost`` — populated by some providers in-band
   (OpenRouter non-stream).
2. ``resp._hidden_params["response_cost"]`` — litellm-computed
   (direct providers, OpenRouter non-stream).
3. ``additional_headers["llm_provider-x-litellm-response-cost"]`` —
   litellm cost header on the underlying response.
4. **Manual calc** from litellm's price table (``get_model_info`` ×
   token counts). Catches the streaming-OpenRouter case where all
   three in-band paths return 0 and ``litellm.completion_cost`` also
   returns 0 (it sees ``custom_llm_provider="openrouter"`` and the
   prefixed form isn't in the table, even though the bare form is).
5. ``litellm.completion_cost(...)`` — last resort.
"""

from __future__ import annotations


def _extract_cost(resp) -> float:
    """Walk every known cost-carrying field until we find one > 0.

    Returns 0.0 if nothing matches. Defensive on every access: a
    field being missing or wrong-typed never raises, it just moves
    to the next source.
    """
    # 1. Usage-level cost (OpenRouter / modern litellm).
    usage = getattr(resp, "usage", None)
    if usage is not None:
        c = _as_float(getattr(usage, "cost", None))
        if c is not None and c > 0:
            return c
        # usage.cost_details.upstream_inference_cost — backup field
        # OpenRouter also emits. Pull the total here if usage.cost
        # itself was absent.
        details = getattr(usage, "cost_details", None)
        if details is not None:
            c = _as_float(getattr(details, "upstream_inference_cost", None))
            if c is not None and c > 0:
                return c

    # 2. litellm's _hidden_params["response_cost"] — works for most
    # providers including OpenRouter. Well-populated by litellm
    # regardless of whether the pricing table has the model.
    hidden = getattr(resp, "_hidden_params", {}) or {}
    if isinstance(hidden, dict):
        c = _as_float(hidden.get("response_cost"))
        if c is not None and c > 0:
            return c

        headers = hidden.get("additional_headers") or {}
        if isinstance(headers, dict):
            # 3. litellm's own cost header (case-insensitive).
            for k, v in headers.items():
                if isinstance(k, str) and k.lower() == "llm_provider-x-litellm-response-cost":
                    c = _as_float(v)
                    if c is not None and c > 0:
                        return c
            # 4. Legacy OpenRouter cost header.
            c = _as_float(headers.get("x-openrouter-cost"))
            if c is not None and c > 0:
                return c

    # 4. Manual calc from litellm's price table. Reliable for
    # streaming-OpenRouter: ``resp.model`` is the bare form (e.g.
    # ``"openai/gpt-5.4-nano"``) which IS in the table even when
    # ``completion_cost`` refuses to resolve it (because litellm's
    # internal resolver honors ``custom_llm_provider="openrouter"``
    # and looks up the prefixed form that isn't in the table).
    model_name = _base_model(getattr(resp, "model", "") or "")
    usage = getattr(resp, "usage", None)
    if model_name and usage is not None:
        try:
            import litellm

            info = litellm.get_model_info(model_name) or {}
        except Exception:  # noqa: BLE001
            info = {}
        in_cost = _as_float(info.get("input_cost_per_token"))
        out_cost = _as_float(info.get("output_cost_per_token"))
        if (in_cost is not None and in_cost > 0) or (
            out_cost is not None and out_cost > 0
        ):
            prompt_toks = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_toks = int(getattr(usage, "completion_tokens", 0) or 0)
            computed = (prompt_toks * (in_cost or 0.0)) + (
                completion_toks * (out_cost or 0.0)
            )
            if computed > 0:
                return computed

    # 5. Last resort — ``litellm.completion_cost``. Works for
    # direct-provider non-streamed responses; tends to return 0 for
    # OpenRouter-routed calls (see path 4 for why).
    try:
        import litellm

        c = _as_float(
            litellm.completion_cost(
                completion_response=resp,
                model=_base_model(getattr(resp, "model", "") or ""),
            )
        )
        if c is not None and c > 0:
            return c
    except Exception:  # noqa: BLE001
        pass

    return 0.0


def _as_float(v) -> float | None:
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _base_model(model: str) -> str:
    """Strip the ``openrouter/`` prefix (if any) so litellm's pricing
    table has a chance of resolving the underlying provider model.
    No-op for non-prefixed strings.
    """
    if not model:
        return ""
    if model.startswith("openrouter/"):
        return model[len("openrouter/") :]
    return model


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

        cost = _extract_cost(resp)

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
            # Round to 6 decimals for display — enough precision for
            # sub-cent amounts without scientific notation in the logs.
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
