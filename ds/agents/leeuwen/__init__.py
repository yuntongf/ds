"""Leeuwen — cheap-agent ensemble for deep-search QA, with explicit
planning + execution split.

Per question:

1. **Plan** — for each perturbation (one per system-prompt hint, N
   total), a mid-tier LLM decomposes the question into ordered hops.
2. **Execute** — workers run the resulting jobs. Per perturbation:
   hops at the same order in parallel; orders serial; failure of any
   hop cancels all higher orders in that perturbation only. Each hop
   sees the prior hops' answers as upstream context.
3. **Reconcile** — per-hop ``JobResult``s feed into the hop-centric
   reconciler. Each successful commit becomes a ``HopMember`` whose
   lineage (the search/fetch/extract chain that produced the
   committed value) is extracted via ``derived_from`` backtracking
   from the commit (with a surrogate fallback when the LLM passed a
   literal answer string). Members are merged across perturbations
   by goal similarity into a ``HopDAG`` — the only structure the
   synth sees.
4. **Synthesize** — single expensive call reads the DAG and picks
   the final answer from the leaf hops' committed values. Output is
   structurally validated — the synth cannot emit a value the DAG
   didn't surface.

Public entry point: :class:`LeeuwenAgent`."""

import ds.config  # noqa: F401  # populate .env vars before any LLM client wakes

from .agent import LeeuwenAgent
from .execution import ExecutionResult, JobResult
from .logger import (
    FileLogger,
    Logger,
    LogEvent,
    MultiLogger,
    NullLogger,
    TerminalLogger,
)
from .planning import Hop, Job, Plan, PlanError, PlanParseError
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
    "PlanError",
    "PlanParseError",
    # Execution surface
    "JobResult",
    "ExecutionResult",
    # Reconcile surface (hop DAG)
    "HopDAG",
    "HopNode",
    "HopMember",
]
