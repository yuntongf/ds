"""sundae-sandbox — stateless sundae: full tool surface, no state projection.

Fills the "no-state / full-tools" corner of the 2×2 ablation matrix:

    ┌─────────────┬──── tools ────────────────────┐
    │             │  minimal (7)  │   full sundae │
    ├─────────────┼───────────────┼───────────────┤
    │ no state    │ sundae-bare   │ sundae-sandbox│
    │ state on    │ sundae-state  │ sundae        │
    └─────────────┴───────────────┴───────────────┘

- ``sundae-bare``    → no state, minimal retrieval tools (7).
- ``sundae-state``   → + semantic store / projection / directives.
- ``sundae-sandbox`` → full sundae toolset (search / fetch / batch /
                       download / python_exec), state OFF — this module.
- ``sundae``         → full sundae toolset + state ON.

Use this rung to isolate the contribution of the semantic store on
its own. ``sundae`` − ``sundae-sandbox`` = quality/cost delta
attributable to state projection alone, with every tool-surface
variable held constant.
"""

from __future__ import annotations

from ds.agents.sundae_sandbox.agent import SundaeSandboxAgent

__all__ = ["SundaeSandboxAgent"]
