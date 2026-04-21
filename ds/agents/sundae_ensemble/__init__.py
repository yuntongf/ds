"""Sundae-ensemble — query-rewrite + multi-actor + critic + synthesize.

Wraps N :class:`SundaeAgent` actors behind an orchestrator:

1. A **rewriter** produces N equivalent queries from the user's question.
2. **N sundae actors** run in parallel, each on one rewrite, returning an
   answer + semantic-store projection (the structured evidence trail).
3. A **critic** evaluates the answers against the question and traces.
4. A **synthesizer** emits the final answer, informed by the critique.

Public surface: :class:`SundaeEnsembleAgent` (implements ``ds.Agent``).
"""

from __future__ import annotations

from ds.agents.sundae_ensemble.agent import SundaeEnsembleAgent

__all__ = ["SundaeEnsembleAgent"]
