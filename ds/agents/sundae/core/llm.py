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

    Also disables litellm's async success/failure callbacks. Sundae
    calls ``router.completion(...)`` from worker threads (parallel
    tool calls + sub-agent loops), and litellm's default
    ``Logging.async_success_handler`` schedules a coroutine on an
    ad-hoc event loop in each worker thread. That coroutine is never
    awaited before the thread exits, producing ``coroutine ... was
    never awaited`` warnings and — at GC time — the
    ``_UnixSelectorEventLoop object has no attribute '_ssock'``
    AttributeError from asyncio's event-loop destructor. Turning the
    callbacks off at startup stops the coroutine from being scheduled
    at all. Cost tracking lives on our ``CostTracker``, not litellm's
    logger, so nothing evidence-critical is lost.
    """
    try:
        import litellm

        litellm.suppress_debug_info = True
        litellm.set_verbose = False
        litellm.success_callback = []
        litellm.failure_callback = []
        litellm._async_success_callback = []
        litellm._async_failure_callback = []
        litellm.callbacks = []
        if hasattr(litellm, "turn_off_message_logging"):
            litellm.turn_off_message_logging = True
    except Exception:  # noqa: BLE001
        pass

    for name in _LITELLM_LOGGER_NAMES:
        logger = logging.getLogger(name)
        logger.setLevel(logging.WARNING)
        for h in list(logger.handlers):
            logger.removeHandler(h)
        logger.propagate = False

    # Belt-and-suspenders: if a stray coroutine still gets scheduled
    # somewhere deeper in litellm, suppress the specific GC warning
    # rather than scrubbing the class.
    import warnings

    warnings.filterwarnings(
        "ignore",
        message=r".*coroutine '.*async_success_handler.*' was never awaited.*",
    )

    _install_asyncio_shutdown_hook()


def _install_asyncio_shutdown_hook() -> None:
    """Swallow benign asyncio loop teardown errors at process exit.

    Even with litellm's async callbacks disabled, streaming responses
    spin up per-thread asyncio loops inside ``router.completion(stream=
    True)``. At interpreter shutdown those loops are GC'd in arbitrary
    order; the loop's ``_ssock`` / ``_csock`` self-pipe attrs may
    already have been collected by the time
    ``BaseEventLoop.__del__`` fires, producing
    ``AttributeError: '_UnixSelectorEventLoop' object has no attribute
    '_ssock'``. Hundreds of these per run flood stderr but represent
    no real problem — there is no work left to flush.

    ``sys.unraisablehook`` is Python's standard mechanism for handling
    exceptions raised during ``__del__``; we filter that one specific
    pattern and pass everything else through untouched.
    """
    import sys

    try:
        import asyncio
    except Exception:  # noqa: BLE001
        return

    base_event_loop_cls = getattr(
        getattr(asyncio, "base_events", None), "BaseEventLoop", None
    )

    orig_hook = sys.unraisablehook

    def _hook(unraisable):
        exc = getattr(unraisable, "exc_value", None)
        obj = getattr(unraisable, "object", None)
        is_loop_del = (
            base_event_loop_cls is not None
            and isinstance(obj, base_event_loop_cls)
        )
        if (
            is_loop_del
            and isinstance(exc, AttributeError)
            and any(attr in str(exc) for attr in ("_ssock", "_csock", "_selector"))
        ):
            return  # benign GC-time noise — drop it.
        try:
            orig_hook(unraisable)
        except Exception:  # noqa: BLE001
            pass

    sys.unraisablehook = _hook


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
