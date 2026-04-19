"""LLM client wrapper for sundae.

Thin layer over ``litellm.Router``. The resolver mirrors friday's pattern:
honor ``SUNDAE_MODEL`` (falls back to ``FRIDAY_MODEL`` for parity) and
prefer OpenRouter when ``OPENROUTER_API_KEY`` is present, otherwise let
litellm route to a direct provider (Anthropic/OpenAI) using whatever key
is in the environment.

Why litellm: friday uses it for automatic cost calculation, prompt
caching through Anthropic-style message blocks, retries, and a
provider-agnostic streaming shape.
"""

from __future__ import annotations

import logging
import os
from typing import Any

DEFAULT_BASE = "openai/gpt-5.4"


_LITELLM_LOGGER_NAMES = (
    "LiteLLM",
    "LiteLLM Router",  # note the space — litellm.verbose_router_logger
    "LiteLLM Proxy",
    "LiteLLM Caching",
    "litellm",
    "litellm.router",
    "httpx",
    "httpcore",
    "openai",
    "anthropic",
)


def _quiet_litellm() -> None:
    """Silence litellm / httpx / httpcore chatter so our own log is clean.

    Order matters: litellm registers its own StreamHandlers when its
    ``_logging`` module loads. We import litellm FIRST to trigger that
    setup, then override by clearing handlers + clamping levels +
    disabling propagation. Without the import, we'd be mutating
    loggers that get overwritten seconds later.
    """
    try:
        import litellm

        litellm.suppress_debug_info = True
        litellm.set_verbose = False
    except Exception:  # noqa: BLE001
        pass

    for name in _LITELLM_LOGGER_NAMES:
        logger = logging.getLogger(name)
        logger.setLevel(logging.WARNING)
        for h in list(logger.handlers):
            logger.removeHandler(h)
        logger.propagate = False


_quiet_litellm()


def resolve_model(spec: str, base: str | None = None) -> str:
    """Turn a model spec into a litellm-compatible model string.

    spec:
        ``"auto"``   — use the base model via OpenRouter if the key is set.
        ``"free"``   — append ``:free`` tag for OpenRouter free tier.
        other        — literal model id; prefixed with ``openrouter/`` when
                       the OpenRouter key is set (unless already prefixed).
    """
    base = base or os.environ.get("SUNDAE_MODEL") or os.environ.get("FRIDAY_MODEL") or DEFAULT_BASE
    has_or = bool(os.environ.get("OPENROUTER_API_KEY"))

    if spec == "free":
        if not has_or:
            raise ValueError("'free' model requires OPENROUTER_API_KEY")
        return f"openrouter/{base}:free"
    if spec == "auto":
        if has_or:
            return f"openrouter/{base}"
        return base
    if has_or and not spec.startswith("openrouter/") and "/" not in spec.split(":", 1)[0]:
        return f"openrouter/{spec}"
    return spec


def get_default_model() -> str:
    base = os.environ.get("SUNDAE_MODEL") or os.environ.get("FRIDAY_MODEL") or DEFAULT_BASE
    return resolve_model("auto", base=base)


def get_subagent_model(explicit: str = "") -> str:
    """Resolve the model used for sub-LLM work (``ask_url``, ``batch``'s
    per-candidate fan-out, ``delegate``'s sub-agents).

    Resolution order:

    1. Explicit value passed in (e.g. from ``SundaeAgent.subagent_model``).
    2. ``SUNDAE_SUBAGENT_MODEL`` env var (loaded from ``.env`` by
       ``ds/config.py``).
    3. Empty string — caller should fall back to the main model.

    Returns the resolved litellm model id, or ``""`` when no override
    is configured (caller decides what to do)."""
    spec = explicit or os.environ.get("SUNDAE_SUBAGENT_MODEL", "")
    if not spec:
        return ""
    return resolve_model(spec)


def build_router(models: list[str] | None = None) -> Any:
    """Build a ``litellm.Router`` covering the given models.

    The router provides retries, cooldowns and pre-call checks. The
    ``model_list`` maps logical names to litellm params; we use the
    resolved model id as both name and param target so callers can
    pass the same id to ``router.completion(model=...)``.
    """
    import litellm

    base = os.environ.get("SUNDAE_MODEL") or os.environ.get("FRIDAY_MODEL") or DEFAULT_BASE
    seen: set[str] = set()
    model_list: list[dict] = []
    if models is None:
        models = [get_default_model()]
    for spec in models:
        try:
            resolved = resolve_model(spec, base=base)
        except ValueError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        model_list.append(
            {
                "model_name": resolved,
                "litellm_params": {"model": resolved},
            }
        )

    return litellm.Router(
        model_list=model_list,
        num_retries=3,
        allowed_fails=2,
        cooldown_time=10,
        enable_pre_call_checks=True,
    )
