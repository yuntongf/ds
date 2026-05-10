"""Leeuwen — adaptive multi-iteration deep-search QA.

Per question:

1. **Iteration 1** — for each perturbation (one per adaptive-hint
   variant, N total), a mid-tier LLM decomposes the QUESTION into
   ordered hops.
2. **Execute** — per perturbation, hops at the same order run in
   parallel; orders serial; failure of any hop cancels higher orders
   in that perturbation only. Each hop sees the prior hops' answers
   as upstream context.
3. **Reconcile** — per-hop ``JobResult``s accumulate into a single
   merged hop DAG (cited-evidence extraction from each commit + goal-
   similarity merging across perturbations).
4. **Judge** — the judge reads the DAG. Confident → return its
   answer and terminate. Not confident → it picks up to N frontier
   nodes (any depth in the DAG) and authors a hint per pick.
5. **Iteration k>1** — the planner re-roots one plan per frontier,
   extending from each frontier's resolved value toward the
   QUESTION. Loop until confident or ``max_iterations``.
6. **Synthesize fallback** — when the cap is hit without confidence,
   the leaf-pick synthesizer emits a best-effort final answer over
   the accumulated DAG.

Public entry point: :class:`LeeuwenAgent`."""

import ds.config  # noqa: F401  # populate .env vars before any LLM client wakes

from .agent import LeeuwenAgent
from .execution import ExecutionResult, JobResult
from .judge import Frontier, Judgment, judge
from .logger import (
    FileLogger,
    Logger,
    LogEvent,
    MultiLogger,
    NullLogger,
    TerminalLogger,
)
from .planning import (
    Hop,
    Job,
    Plan,
    PlanError,
    PlanParseError,
    StartingContext,
)
from .reconcile import HopDAG, HopMember, HopNode

__all__ = [
    "LeeuwenAgent",
    # Logger surface
    "Logger",
    "LogEvent",
    "NullLogger",
    "TerminalLogger",
    "FileLogger",
    "MultiLogger",
    # Planning surface
    "Hop",
    "Plan",
    "Job",
    "StartingContext",
    "PlanError",
    "PlanParseError",
    # Execution surface
    "JobResult",
    "ExecutionResult",
    # Judge surface
    "Frontier",
    "Judgment",
    "judge",
    # Reconcile surface (hop DAG)
    "HopDAG",
    "HopNode",
    "HopMember",
]
