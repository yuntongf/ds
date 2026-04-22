"""sundae-bare — minimum-tools baseline, no state projection.

Fills the "no-state / minimal-tools" corner of the 2×2 ablation matrix:

    ┌─────────────┬──── tools ────────────────────┐
    │             │  minimal (7)  │   full sundae │
    ├─────────────┼───────────────┼───────────────┤
    │ no state    │ sundae-bare   │ sundae-sandbox│   ← this rung
    │ state on    │ sundae-state  │ sundae        │
    └─────────────┴───────────────┴───────────────┘

- ``sundae-bare``    → no state, minimal retrieval tools (this module).
- ``sundae-state``   → + semantic store / projection / directives.
- ``sundae-sandbox`` → full sundae toolset, state OFF.
- ``sundae``         → full sundae toolset + state ON.

What's stripped vs every other rung:

- **No state store / projection / directives.** ``use_state_store=False``
  puts the loop in flat-history mode — messages accumulate, there's
  no WORKING MEMORY block, no CLAIM / INFER / CANDIDATE parsing, no
  sliding window compaction. Memory is just the raw conversation.
- **No sandbox tools** (python_exec, bash_exec, download, extractors).
- **No sub-LLM tools** (ask_url, batch, fetch with question=, delegate).

The agent uses its own context as memory and seven deterministic
tools (search + 4 URL readers + scratchpad + join_lists). Lowest-
capability reference point for the ladder.
"""

from __future__ import annotations

from ds.agents.sundae_bare.agent import SundaeBareAgent

__all__ = ["SundaeBareAgent"]
