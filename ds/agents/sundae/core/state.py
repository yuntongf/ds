"""Per-turn mutable state shared across tool calls.

One :class:`SundaeState` lives for the duration of a single
``SundaeAgent.answer(question)`` call. Tools that mutate shared state
receive it via the ``_state`` private kwarg (filtered in by the
registry).

Intentionally minimal: the agent uses the sandbox (files + extractors
+ extractions) for evidence, not an in-context document collection.
The state holds only what's cheap to carry — the question string for
tracing and a keyed scratchpad for the ``scratchpad`` tool.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ds.agents.sundae.core.facts import FactStore


@dataclass
class SundaeState:
    question: str = ""
    scratchpad: dict[str, str] = field(default_factory=dict)
    trace: list[dict] = field(default_factory=list)
    fact_store: FactStore = field(default_factory=FactStore)
