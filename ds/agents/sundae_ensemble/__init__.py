"""Sundae-ensemble — scout → planner → workers → verify → synthesize.

Four-phase pipeline wrapping :class:`SundaeAgent`:

1. **Scout** — one actor runs a broad investigation on the question
   and flags open questions with uncertainty markers.
2. **Planner** — one LLM call turns the scout's open questions into
   targeted sub-questions for specialist workers.
3. **Workers** — ``n_workers`` actors run in parallel, each assigned
   one sub-question and each inheriting a deep-copied scout state so
   they skip entity identification.
4. **Verify + synthesize** — the critic runs code to sanity-check the
   union of claims; the synthesizer merges scout + workers into the
   final answer.

Public surface: :class:`SundaeEnsembleAgent` (implements ``ds.Agent``).
"""

from __future__ import annotations

from ds.agents.sundae_ensemble.agent import SundaeEnsembleAgent

__all__ = ["SundaeEnsembleAgent"]
