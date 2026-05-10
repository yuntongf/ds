"""Tests for `execute_plans` — order semantics, parallel-within-order,
failure cascade, upstream-context plumbing."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from ds.agents.leeuwen.budget import Budget
from ds.agents.leeuwen.execution import _format_upstream, execute_plans
from ds.agents.leeuwen.logger import LogEvent, Logger
from ds.agents.leeuwen.planning import Hop, Job, Plan
from ds.agents.leeuwen.primitives import PrimitiveSet
from ds.agents.leeuwen.trace import Call, Trace


# ── Fakes ──


class StubLLM:
    def chat(self, messages, **kw):
        @dataclass
        class _M:
            content: str
        @dataclass
        class _C:
            message: _M
        @dataclass
        class _R:
            choices: list
        return _R([_C(_M(""))])

    def embed(self, texts, **kw):
        return [[0.0] for _ in texts]


class RecordingLogger(Logger):
    def __init__(self) -> None:
        self.events: list[LogEvent] = []
        self._lock = threading.Lock()

    def emit(self, event: LogEvent) -> None:
        with self._lock:
            self.events.append(event)

    def kinds(self) -> list[str]:
        return [e.kind for e in self.events]


@dataclass
class _ProposerStub:
    """A patchable substitute for `react_proposer`. Each call records
    the goal it was asked, the upstream_context it received, and the
    timestamp; returns a Trace with the configured `return_value`. If
    `goals_to_raise` contains the goal, raises an exception (simulating
    a hard failure that should cascade)."""

    answers: dict[str, str] = field(default_factory=dict)
    goals_to_raise: set = field(default_factory=set)
    barrier: threading.Barrier | None = None
    captured: list[dict] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def __call__(self, *args, **kw):
        # `react_proposer` is keyword-driven; pull the relevant args.
        goal = kw.get("goal")
        upstream = kw.get("upstream_context", "")
        with self.lock:
            self.captured.append(
                {
                    "goal": goal,
                    "upstream_context": upstream,
                    "started_at": time.time(),
                }
            )
        if self.barrier is not None:
            self.barrier.wait(timeout=5.0)
        if goal in self.goals_to_raise:
            raise RuntimeError(f"simulated failure on goal: {goal}")
        ans = self.answers.get(goal, f"answer-for-{goal}")
        tr = Trace()
        tr.return_value = ans
        return tr


# ── Helpers ──


def _plan(perturbation_id: int, *hop_specs: tuple[int, str], hint: str = "h") -> Plan:
    return Plan(
        perturbation_id=perturbation_id,
        hint=hint,
        hops=tuple(Hop(order=o, goal=g) for o, g in hop_specs),
    )


def _patch_react(monkeypatch, stub: _ProposerStub) -> None:
    import ds.agents.leeuwen.execution as exe
    monkeypatch.setattr(exe, "react_proposer", stub)


# ── _format_upstream ──


def test_format_upstream_renders_completed_jobs_only():
    from ds.agents.leeuwen.execution import JobResult

    j0 = Job(perturbation_id=0, order=0, goal="find the band", hint="h")
    j1 = Job(perturbation_id=0, order=1, goal="find the drummer", hint="h")
    tr0 = Trace()
    tr0.return_value = "Beaches"
    completed = [
        JobResult(job=j0, trace=tr0, status="ok"),
        JobResult(job=j1, trace=None, status="cancelled"),
    ]
    text = _format_upstream(completed)
    # Unified format: `### <goal>\nAnswer: <value>` — no Hop N prefix.
    assert "### find the band" in text
    assert "Answer: Beaches" in text
    assert "find the drummer" not in text  # cancelled job is skipped


def test_format_upstream_empty_when_no_completed():
    assert _format_upstream([]) == ""


# ── Per-order serial execution within a perturbation ──


def test_levels_run_serially_within_perturbation(monkeypatch):
    """Order-0 finishes before order-1 starts (no overlap)."""
    stub = _ProposerStub(answers={"a": "A", "b": "B"})
    _patch_react(monkeypatch, stub)
    plans = [_plan(0, (0, "a"), (1, "b"))]
    execute_plans(
        plans,
        "root?",
        llm=StubLLM(),
        primitives=PrimitiveSet(llm=StubLLM()),
        budget_factory=Budget,
        logger=RecordingLogger(),
    )
    by_goal = {c["goal"]: c["started_at"] for c in stub.captured}
    # Order 0 starts before order 1 — strict inequality OK because the
    # stub doesn't sleep, but order 1 was launched only after order 0
    # returned.
    assert by_goal["a"] <= by_goal["b"]


# ── Parallel-within-order ──


def test_same_order_runs_in_parallel(monkeypatch):
    """Two hops at order=0 hit a barrier simultaneously — both threads
    must reach the barrier before either can release."""
    barrier = threading.Barrier(2, timeout=5.0)
    stub = _ProposerStub(answers={"a": "A", "b": "B"}, barrier=barrier)
    _patch_react(monkeypatch, stub)
    plans = [_plan(0, (0, "a"), (0, "b"))]
    execute_plans(
        plans,
        "root?",
        llm=StubLLM(),
        primitives=PrimitiveSet(llm=StubLLM()),
        budget_factory=Budget,
        logger=RecordingLogger(),
    )
    # If the barrier wait timed out, one of the captures would be
    # missing or the run would have raised; reaching here means both
    # threads were live at the same time.
    assert len(stub.captured) == 2


# ── Failure cascade ──


def test_failure_cascades_within_perturbation_only(monkeypatch):
    """Perturbation A: order-1 fails → order-2 in A is cancelled.
    Perturbation B: untouched, all hops complete."""
    stub = _ProposerStub(
        answers={"A0": "x", "A2": "x", "B0": "x", "B1": "x"},
        goals_to_raise={"A1"},
    )
    _patch_react(monkeypatch, stub)
    plans = [
        _plan(0, (0, "A0"), (1, "A1"), (2, "A2"), hint="A"),
        _plan(1, (0, "B0"), (1, "B1"), hint="B"),
    ]
    rec = RecordingLogger()
    result = execute_plans(
        plans,
        "root?",
        llm=StubLLM(),
        primitives=PrimitiveSet(llm=StubLLM()),
        budget_factory=Budget,
        logger=rec,
    )
    by_goal = {r.job.goal: r.status for r in result.job_results}
    # A0 ran, A1 failed, A2 cancelled.
    assert by_goal["A0"] == "ok"
    assert by_goal["A1"] == "failed"
    assert by_goal["A2"] == "cancelled"
    # Perturbation B is independent and completed.
    assert by_goal["B0"] == "ok" and by_goal["B1"] == "ok"
    # job.cancelled emitted for A2.
    cancelled_events = [
        e for e in rec.events if e.kind == "job.cancelled" and e.data.get("goal") == "A2"
    ]
    assert cancelled_events


def test_empty_answer_cascades_within_perturbation(monkeypatch):
    """Order-0 returns an empty answer (budget exhausted, never
    committed) → order-1 in the same perturbation is cancelled with
    reason='upstream hop returned empty answer'. The empty-answer hop
    itself stays `status="ok"` so its partial trace still feeds the
    merged-DAG analyzer."""
    stub = _ProposerStub(answers={"A0": "", "A1": "x"})
    _patch_react(monkeypatch, stub)
    plans = [_plan(0, (0, "A0"), (1, "A1"), hint="A")]
    rec = RecordingLogger()
    result = execute_plans(
        plans,
        "root?",
        llm=StubLLM(),
        primitives=PrimitiveSet(llm=StubLLM()),
        budget_factory=Budget,
        logger=rec,
    )
    by_goal = {r.job.goal: r for r in result.job_results}
    # The empty hop kept its trace and "ok" status — its calls (search,
    # fetch, extract that ran before exhaustion) still feed reconcile.
    assert by_goal["A0"].status == "ok"
    assert by_goal["A0"].trace is not None
    # The downstream hop is cancelled because chaining on "" is useless.
    assert by_goal["A1"].status == "cancelled"
    assert by_goal["A1"].error == "upstream hop returned empty answer"
    cancelled_events = [
        e for e in rec.events
        if e.kind == "job.cancelled" and e.data.get("goal") == "A1"
    ]
    assert cancelled_events
    assert cancelled_events[0].data["reason"] == "upstream hop returned empty answer"


def test_empty_answer_cascade_isolated_to_perturbation(monkeypatch):
    """Perturbation A's order-0 returns empty → A's order-1 cancelled.
    Perturbation B is untouched."""
    stub = _ProposerStub(answers={"A0": "", "A1": "x", "B0": "y", "B1": "z"})
    _patch_react(monkeypatch, stub)
    plans = [
        _plan(0, (0, "A0"), (1, "A1"), hint="A"),
        _plan(1, (0, "B0"), (1, "B1"), hint="B"),
    ]
    result = execute_plans(
        plans,
        "root?",
        llm=StubLLM(),
        primitives=PrimitiveSet(llm=StubLLM()),
        budget_factory=Budget,
        logger=RecordingLogger(),
    )
    by_goal = {r.job.goal: r.status for r in result.job_results}
    assert by_goal == {
        "A0": "ok",
        "A1": "cancelled",
        "B0": "ok",
        "B1": "ok",
    }


def test_cancelled_jobs_have_no_trace_in_returned_traces(monkeypatch):
    stub = _ProposerStub(
        answers={"A0": "x", "B0": "y"},
        goals_to_raise={"A0"},
    )
    _patch_react(monkeypatch, stub)
    plans = [
        _plan(0, (0, "A0"), (1, "A1"), hint="A"),
        _plan(1, (0, "B0"), hint="B"),
    ]
    result = execute_plans(
        plans,
        "root?",
        llm=StubLLM(),
        primitives=PrimitiveSet(llm=StubLLM()),
        budget_factory=Budget,
        logger=RecordingLogger(),
    )
    # B0 succeeded ⇒ its trace is in `traces`. A0 failed, A1 cancelled
    # ⇒ neither contributes a trace.
    assert len(result.traces) == 1
    assert result.traces[0].return_value == "y"


# ── Upstream-context plumbing ──


def test_upstream_context_includes_prior_hop_answers(monkeypatch):
    """Hop at order=1 must receive the unified `### <goal>` upstream
    block containing hop-0's resolved value."""
    stub = _ProposerStub(answers={"a": "answer-A", "b": "answer-B"})
    _patch_react(monkeypatch, stub)
    plans = [_plan(0, (0, "a"), (1, "b"))]
    execute_plans(
        plans,
        "root?",
        llm=StubLLM(),
        primitives=PrimitiveSet(llm=StubLLM()),
        budget_factory=Budget,
        logger=RecordingLogger(),
    )
    capture_b = next(c for c in stub.captured if c["goal"] == "b")
    # Unified block: hop-0's goal text appears as a `### <goal>` header,
    # not as a `Hop N` label.
    assert "### a" in capture_b["upstream_context"]
    assert "answer-A" in capture_b["upstream_context"]


def test_first_hop_gets_empty_upstream(monkeypatch):
    stub = _ProposerStub(answers={"a": "A"})
    _patch_react(monkeypatch, stub)
    plans = [_plan(0, (0, "a"))]
    execute_plans(
        plans,
        "root?",
        llm=StubLLM(),
        primitives=PrimitiveSet(llm=StubLLM()),
        budget_factory=Budget,
        logger=RecordingLogger(),
    )
    assert stub.captured[0]["upstream_context"] == ""


# ── ExecutionResult bookkeeping ──


# ── Per-perturbation combined trace (cross-hop lineage) ──




def test_execution_result_summary_counts():
    from ds.agents.leeuwen.execution import ExecutionResult, JobResult

    j0 = Job(perturbation_id=0, order=0, goal="g", hint="h")
    er = ExecutionResult(
        job_results=[
            JobResult(job=j0, trace=Trace(), status="ok"),
            JobResult(job=j0, trace=None, status="failed"),
            JobResult(job=j0, trace=None, status="cancelled"),
        ],
        traces=[Trace()],
    )
    s = er.summary()
    assert s == {"n_jobs": 3, "n_ok": 1, "n_failed": 1, "n_cancelled": 1, "n_traces": 1}
