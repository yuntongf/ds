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
   reconciler (clusters by extract intent, votes per cluster, judge
   only on conflicts).
4. **Synthesize** — single expensive call composes the final answer.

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
]
