"""Execution layer: run a list of `Plan`s as ordered, parallel-within-order jobs.

Per-perturbation contract (each perturbation runs independently):
- Hops with the same ``order`` run in parallel.
- Different orders run sequentially: order 0 completes (or fails) before
  order 1 starts.
- A job at order N sees the answers from completed jobs at orders < N
  in its perturbation, prepended to its proposer prompt as upstream
  context.
- If any job at order N fails (Python exception) OR completes with an
  empty answer (budget exhausted, proposer never committed, etc.), all
  jobs at orders > N **in the same perturbation** are cancelled; other
  perturbations are unaffected. Empty-answer hops keep their partial
  trace — only their downstream peers get cancelled.

The level-grouping pattern is similar to
``deep_research/execution_layer.py:117-137``'s Kahn-style grouping but
much simpler: ``order`` IS the level, no dependency analysis needed.

The reconciler reads the per-hop ``JobResult``s directly. Cross-hop
lineage is reconstructed at reconcile time from each hop's
(perturbation_id, order) pair — no synthetic hop_init markers, no
combined per-perturbation trace.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from .budget import Budget
from .llm import LLMClient
from .logger import Logger, NullLogger, perturbation_scope
from .planning import Job, Plan, StartingContext
from .primitives import PrimitiveSet
from .proposer import react_proposer
from .trace import Trace

# Type alias: maps a synthetic hop URL (`prior-hop-pX.hY:goal`) to the
# (url, excerpt) pairs the corresponding hop cited at commit time. Those
# pairs may themselves contain synthetic hop URLs — the synth resolves
# the chain recursively to surface real source provenance.
EvidenceRegistry = dict[str, list[tuple[str, str]]]


# Structured upstream-hop reference — what `_run_perturbation` knows
# about each completed upstream hop in the chain. The tuple shape lets
# callers seed downstream evidence pools with synthetic URLs without
# needing the heavier `JobResult` import.
UpstreamHopRef = tuple[int, int, str, str]  # (perturbation_id, order, goal, answer)


@dataclass
class JobResult:
    """Outcome of one hop's execution.

    `status="ok"` covers both natural completion (proposer emitted an
    answer) AND budget exhaustion (partial trace is still useful and
    downstream hops still run). `status="failed"` means a Python
    exception bubbled out of `react_proposer` — only this triggers the
    cascade. `status="cancelled"` is for downstream hops skipped by an
    earlier failure in the same perturbation."""

    job: Job
    trace: Trace | None = None
    status: str = "ok"
    error: str | None = None


# ── Upstream-context formatting ─────────────────────────────────────────


def _format_upstream(
    completed: list[JobResult],
    *,
    starting_contexts: tuple[StartingContext, ...] = (),
) -> str:
    """Render completed-job answers as a value-bearing block for the
    next hop's proposer prompt.

    Style cribbed from ``dsql/interpreter.py:1262-1281``'s parent-history
    pattern, but value-bearing (the next hop needs the actual prior
    answers to chain on). Skips cancelled and failed jobs — the failure
    cascade means a cancelled job's downstream peers won't run anyway,
    and a failed job has no answer to share.

    When ``starting_contexts`` is non-empty (the plan was re-rooted at
    one or more DAG nodes the judge picked — single-anchor extension or
    fan-in), prepend each anchor as a "known fact" block. Multiple
    anchors render as a numbered FACT list so the agent (and the
    planner's RECONCILE prompt) can refer to each unambiguously. The
    blocks are always emitted first; subsequent in-perturbation answers
    stack on top as additional hops."""
    blocks: list[str] = []
    if len(starting_contexts) == 1:
        sc = starting_contexts[0]
        blocks.append(
            f"### Known fact (from prior research; goal: {sc.goal})\n"
            f"Answer: {sc.value}"
        )
    elif len(starting_contexts) > 1:
        lines = ["### Known facts (from prior research)"]
        for i, sc in enumerate(starting_contexts, start=1):
            lines.append(f"FACT {i} (goal: {sc.goal}):")
            lines.append(f"  Answer: {sc.value}")
        blocks.append("\n".join(lines))
    for r in completed:
        if r.status != "ok" or r.trace is None:
            continue
        answer = r.trace.return_value or "(no answer)"
        if not isinstance(answer, str):
            answer = str(answer)
        blocks.append(
            f"### Hop {r.job.order} (goal: {r.job.goal})\n"
            f"Answer: {answer}"
        )
    return "\n\n".join(blocks)


# ── Per-job execution ───────────────────────────────────────────────────


def _run_job(
    job: Job,
    upstream: str,
    *,
    root_question: str,
    llm: LLMClient,
    primitives: PrimitiveSet,
    budget_factory: Callable[[], Budget],
    tier: str,
    logger: Logger,
    upstream_hops: list[UpstreamHopRef] | None = None,
    evidence_registry: EvidenceRegistry | None = None,
) -> JobResult:
    """Execute a single hop. Wraps `react_proposer` with the right
    `goal`, `upstream_context`, and a fresh `Budget`. Inside
    `perturbation_scope` so all child events inherit the `[pN.hK]` tag."""
    logger.log(
        "job.start",
        {"goal": job.goal, "hint": job.hint},
        perturbation_id=job.perturbation_id,
        order=job.order,
    )
    with perturbation_scope(job.perturbation_id, job.order):
        try:
            trace = react_proposer(
                root_question,
                llm=llm,
                primitives=primitives,
                budget=budget_factory(),
                system_hint=job.hint,
                tier=tier,
                logger=logger,
                proposer_id=job.perturbation_id,
                order=job.order,
                goal=job.goal,
                upstream_context=upstream,
                upstream_hops=upstream_hops or [],
                evidence_registry=evidence_registry,
            )
        except Exception as e:  # noqa: BLE001
            import traceback as _tb
            tb_text = _tb.format_exc()
            logger.log(
                "job.end",
                {
                    "status": "failed",
                    "n_calls": 0,
                    "answer": "",
                    "goal": job.goal,
                    "error": repr(e),
                    "traceback": tb_text,
                },
                perturbation_id=job.perturbation_id,
                order=job.order,
            )
            return JobResult(job=job, trace=None, status="failed", error=repr(e))
    logger.log(
        "job.end",
        {
            "status": "ok",
            "n_calls": len(trace.calls),
            "answer": (trace.return_value or "")[:200],
            "goal": job.goal,
        },
        perturbation_id=job.perturbation_id,
        order=job.order,
    )
    return JobResult(job=job, trace=trace, status="ok", error=None)


# ── Per-perturbation orchestration ──────────────────────────────────────


def _build_upstream_hops(
    completed: list[JobResult],
    *,
    starting_contexts: tuple[StartingContext, ...] = (),
) -> list[UpstreamHopRef]:
    """Same chain `_format_upstream` renders, but as structured tuples
    so the proposer can seed its evidence pool with synthetic-URL
    entries (one per upstream hop's committed answer). Every anchor in
    ``starting_contexts`` becomes its own seed entry, so the downstream
    agent can quote any of them verbatim."""
    out: list[UpstreamHopRef] = []
    for sc in starting_contexts:
        pid, order = sc.member_key
        out.append((pid, order, sc.goal, sc.value))
    for r in completed:
        if r.status != "ok" or r.trace is None:
            continue
        answer = r.trace.return_value or ""
        if not isinstance(answer, str):
            answer = str(answer)
        if not answer.strip():
            continue
        out.append((r.job.perturbation_id, r.job.order, r.job.goal, answer))
    return out


def _run_perturbation(
    plan: Plan,
    *,
    root_question: str,
    llm: LLMClient,
    primitives: PrimitiveSet,
    budget_factory: Callable[[], Budget],
    tier: str,
    logger: Logger,
    evidence_registry: EvidenceRegistry | None = None,
) -> list[JobResult]:
    """Run one perturbation's hops: serial across orders, parallel within."""
    if not plan.hops:
        return []
    # Group hops by order. Stable order within a level (preserves the
    # planner's emission order, which is convenient for logs).
    #
    # For re-rooted plans, only the order==0 hop carries the anchor
    # member keys — the reconciler reads them to wire one parent edge
    # per anchor super-node via member-key lookup. Subsequent hops keep
    # the linear within-perturbation parent rule.
    starting_keys: tuple = tuple(
        c.member_key for c in plan.starting_contexts
    )
    levels: dict[int, list[Job]] = {}
    for hop in plan.hops:
        job = Job(
            perturbation_id=plan.perturbation_id,
            order=hop.order,
            goal=hop.goal,
            hint=plan.hint,
            starting_member_keys=starting_keys if hop.order == 0 else (),
        )
        levels.setdefault(hop.order, []).append(job)

    completed: list[JobResult] = []
    for level in sorted(levels):
        upstream = _format_upstream(
            completed, starting_contexts=plan.starting_contexts
        )
        upstream_hops = _build_upstream_hops(
            completed, starting_contexts=plan.starting_contexts
        )
        jobs_at_level = levels[level]
        if len(jobs_at_level) == 1:
            results = [
                _run_job(
                    jobs_at_level[0],
                    upstream,
                    root_question=root_question,
                    llm=llm,
                    primitives=primitives,
                    budget_factory=budget_factory,
                    tier=tier,
                    logger=logger,
                    upstream_hops=upstream_hops,
                    evidence_registry=evidence_registry,
                )
            ]
        else:
            with ThreadPoolExecutor(max_workers=len(jobs_at_level)) as ex:
                results = list(
                    ex.map(
                        lambda j: _run_job(
                            j,
                            upstream,
                            root_question=root_question,
                            llm=llm,
                            primitives=primitives,
                            budget_factory=budget_factory,
                            tier=tier,
                            logger=logger,
                            upstream_hops=upstream_hops,
                            evidence_registry=evidence_registry,
                        ),
                        jobs_at_level,
                    )
                )
        completed.extend(results)
        # Cascade triggers: a hard failure (Python exception) OR a hop
        # that completed with no answer (budget exhausted, proposer
        # never committed, etc.). The latter is "ok" status — its
        # partial trace still feeds the merged DAG — but downstream
        # hops can't reasonably chain on an empty value, so we cancel
        # them. The empty hop's own trace is kept.
        cascade_reason = _cascade_reason(results)
        if cascade_reason is not None:
            higher_orders = [lv for lv in levels if lv > level]
            for higher in sorted(higher_orders):
                for j in levels[higher]:
                    logger.log(
                        "job.cancelled",
                        {"goal": j.goal, "reason": cascade_reason},
                        perturbation_id=j.perturbation_id,
                        order=j.order,
                    )
                    completed.append(
                        JobResult(
                            job=j,
                            trace=None,
                            status="cancelled",
                            error=cascade_reason,
                        )
                    )
            return completed
    return completed


def _cascade_reason(results: list[JobResult]) -> str | None:
    """If any result in this level should trigger the failure cascade,
    return a short reason string for logging; otherwise None.

    Triggers: Python exception (`status="failed"`), or `status="ok"`
    with an empty `trace.return_value` (the proposer never committed
    an answer — budget exhaustion, max_steps, etc.). In both cases
    downstream hops have nothing meaningful to chain on."""
    for r in results:
        if r.status == "failed":
            return "upstream hop failed"
        if r.status == "ok" and (
            r.trace is None or not (r.trace.return_value or "").strip()
        ):
            return "upstream hop returned empty answer"
    return None


# ── Top-level driver ────────────────────────────────────────────────────


@dataclass
class ExecutionResult:
    """All `JobResult`s across every perturbation, plus the flat list of
    surviving traces ready for the reconciler."""
    job_results: list[JobResult] = field(default_factory=list)
    traces: list[Trace] = field(default_factory=list)

    def summary(self) -> dict:
        n_ok = sum(1 for r in self.job_results if r.status == "ok")
        n_failed = sum(1 for r in self.job_results if r.status == "failed")
        n_cancelled = sum(1 for r in self.job_results if r.status == "cancelled")
        return {
            "n_jobs": len(self.job_results),
            "n_ok": n_ok,
            "n_failed": n_failed,
            "n_cancelled": n_cancelled,
            "n_traces": len(self.traces),
        }


def execute_plans(
    plans: list[Plan],
    root_question: str,
    *,
    llm: LLMClient,
    primitives: PrimitiveSet,
    budget_factory: Callable[[], Budget],
    tier: str = "cheap",
    logger: Logger | None = None,
    max_workers: int | None = None,
    evidence_registry: EvidenceRegistry | None = None,
) -> ExecutionResult:
    """Run every perturbation in parallel; within each, hops run
    serially across orders + parallel within. Returns an
    :class:`ExecutionResult` with all per-job outcomes and the flat
    list of surviving traces (cancelled/failed jobs have no trace and
    are not in `traces`)."""
    log = logger or NullLogger()
    n_jobs = sum(len(p.hops) for p in plans)
    log.log(
        "exec.start",
        {"n_jobs": n_jobs, "n_perturbations": len(plans)},
    )

    def _one(plan: Plan) -> list[JobResult]:
        return _run_perturbation(
            plan,
            root_question=root_question,
            llm=llm,
            primitives=primitives,
            budget_factory=budget_factory,
            tier=tier,
            logger=log,
            evidence_registry=evidence_registry,
        )

    if len(plans) == 1:
        all_results = [_one(plans[0])]
    else:
        workers = max_workers or len(plans)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            all_results = list(ex.map(_one, plans))

    flat: list[JobResult] = [r for sub in all_results for r in sub]
    # One trace per ok-status hop (cancelled/failed jobs have None).
    # The reconciler walks `JobResult`s directly to build the hop DAG
    # — no per-perturbation concatenation needed.
    traces = [r.trace for r in flat if r.trace is not None]
    n_failed = sum(1 for r in flat if r.status == "failed")
    n_cancelled = sum(1 for r in flat if r.status == "cancelled")
    log.log(
        "exec.end",
        {"n_traces": len(traces), "n_failed": n_failed, "n_cancelled": n_cancelled},
    )
    return ExecutionResult(job_results=flat, traces=traces)


__all__ = [
    "JobResult",
    "ExecutionResult",
    "execute_plans",
]
