"""baseline-react — single-proposer ReAct baseline for leeuwen.

One LLM-driven ReAct loop per question, the same tool surface as
leeuwen (search, fetch, extract, commit, rerank, rewrite_query), no
planner / judge / synthesizer / DAG / perturbations. Used as the "no
orchestration" control in eval comparisons against leeuwen."""

import ds.config  # noqa: F401  # populate .env vars before any LLM client wakes

from .agent import BaselineReActAgent

__all__ = ["BaselineReActAgent"]
