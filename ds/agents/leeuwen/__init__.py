"""Leeuwen — cheap-agent ensemble for deep-search QA, with explicit
planning + execution split.

Per question:

1. **Plan** — for each perturbation (one per system-prompt hint, N
   total), a mid-tier LLM decomposes the question into ordered hops.
2. **Execute** — workers run the resulting jobs. Per perturbation:
   hops at the same order in parallel; orders serial; failure of any
   hop cancels all higher orders in that perturbation only. Each hop
   sees the prior hops' answers as upstream context.
3. **Reconcile** — flat list of surviving traces feeds into the
   merged-DAG reconciler. Layers (search → fetch → extract) are
   merged by per-layer equivalence (URL identity for fetch, query +
   URL overlap for search, shared inputs + prompt similarity for
   extract). A pure-Python deterministic analyzer walks the merged
   DAG and produces a structured `GraphInsights` report (candidates,
   conflicts, dead branches, cross-validations).
4. **Synthesize** — single expensive call reads the structured
   report and picks the final answer. Output is structurally
   validated against the candidate list — the synth cannot emit a
   value the analyzer didn't surface.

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
from .reconcile import (
    AnswerCandidate,
    ConflictPoint,
    CrossValidation,
    DeadBranch,
    GraphInsights,
    MergedDAG,
    ProvenanceStep,
    SuperNode,
)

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
    # Reconcile surface (merged-DAG analyzer)
    "GraphInsights",
    "AnswerCandidate",
    "ConflictPoint",
    "CrossValidation",
    "DeadBranch",
    "MergedDAG",
    "SuperNode",
    "ProvenanceStep",
]
