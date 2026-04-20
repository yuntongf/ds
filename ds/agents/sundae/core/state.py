"""Per-turn mutable state shared across tool calls.

One :class:`SundaeState` lives for the duration of a single
``SundaeAgent.answer(question)`` call. Tools that mutate shared state
receive it via the ``_state`` private kwarg (filtered in by the
registry).

Intentionally minimal: evidence lives in the sandbox (files on disk),
not in an in-context document collection. The state holds only what's
cheap to carry — the question string for tracing and a trace list.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SundaeState:
    question: str = ""
    trace: list[dict] = field(default_factory=list)
