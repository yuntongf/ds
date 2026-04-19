"""Per-turn mutable state shared across tool calls.

One :class:`SundaeState` lives for the duration of a single
``SundaeAgent.answer(question)`` call. Tools that mutate shared state
receive it via the ``_state`` private kwarg (filtered in by the
registry).

Intentionally minimal: the agent uses the sandbox (files + extractors
+ extractions) for evidence, not an in-context document collection.
The state holds the question, a keyed scratchpad, and a
:class:`SemanticStore` — the structured working memory that the loop
projects into each LLM turn instead of accumulating raw conversation
history.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ds.agents.sundae.core.store import SemanticStore


@dataclass
class SundaeState:
    question: str = ""
    scratchpad: dict[str, str] = field(default_factory=dict)
    trace: list[dict] = field(default_factory=list)
    store: SemanticStore = field(default_factory=SemanticStore)
