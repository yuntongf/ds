"""sundae-state — state projection + minimal tools.

Fills the "state-on / minimal-tools" corner of the 2×2 ablation matrix:

    ┌─────────────┬──── tools ────────────────────┐
    │             │  minimal (7)  │   full sundae │
    ├─────────────┼───────────────┼───────────────┤
    │ no state    │ sundae-bare   │ sundae-sandbox│
    │ state on    │ sundae-state  │ sundae        │   ← this rung
    └─────────────┴───────────────┴───────────────┘

- ``sundae-bare``    → no state, minimal retrieval tools.
- ``sundae-state``   → + semantic store / projection / directives (this module).
- ``sundae-sandbox`` → full sundae toolset, state OFF.
- ``sundae``         → full sundae toolset + state ON.

Same 7-tool retrieval surface as ``sundae-bare`` (search, read_url,
extract_from_url, fetch_json, fetch_js, scratchpad, join_lists), but
with the full working-memory machinery turned on: CLAIM / CANDIDATE /
CONDITION / INFER / ELIMINATE / DEAD_END / OPEN_QUESTION / SHORTCUT
directives absorbed into a :class:`SemanticStore`, projected into
every turn's prompt as a WORKING MEMORY block, sliding window over
recent rounds, one-shot absorption rule.

Use this baseline to measure the contribution of the state /
projection system alone (``sundae-bare`` → ``sundae-state``),
isolated from the tool-surface axis.
"""

from __future__ import annotations

from ds.agents.sundae_state.agent import SundaeStateAgent

__all__ = ["SundaeStateAgent"]
