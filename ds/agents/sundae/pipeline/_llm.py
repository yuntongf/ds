"""Non-streaming LLM helper for pipeline stages.

The planner / critic emit structured JSON; the synthesizer emits plain
text. Both go through :func:`call_llm`, which runs a single
``router.completion`` call, records cost, and returns the content.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ds.agents.sundae.core.cost import CostTracker
from ds.agents.sundae.core.eventbus import Event, bus


def call_llm(
    *,
    router: Any,
    model: str,
    system: str,
    user: str,
    caller: str,
    cost_tracker: CostTracker | None = None,
    json_mode: bool = False,
    timeout: int = 120,
) -> str:
    """Run one non-streaming completion and return the assistant text.

    When ``json_mode`` is True, request ``response_format={"type":
    "json_object"}`` — most providers on litellm honour this, and
    callers that fail to get JSON back can fall back to regex extraction.
    """
    kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "timeout": timeout,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    bus.emit(Event("llm.call", {"caller": caller, "model": model}))
    resp = router.completion(**kwargs)

    if cost_tracker is not None:
        try:
            cost_tracker.record(resp, model=model)
        except Exception:  # noqa: BLE001
            pass

    try:
        content = resp.choices[0].message.content or ""
    except (AttributeError, IndexError, KeyError):
        content = ""
    return content


def parse_json_obj(text: str) -> dict | None:
    """Extract the first JSON object from ``text``.

    Tries strict parse first, then a greedy ``{…}`` regex as fallback.
    Returns ``None`` if nothing parseable is found.
    """
    if not text:
        return None
    text = text.strip()
    try:
        v = json.loads(text)
        if isinstance(v, dict):
            return v
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        return None
    try:
        v = json.loads(match.group(0))
        if isinstance(v, dict):
            return v
    except json.JSONDecodeError:
        return None
    return None
