"""LeeuwenAgent — split planning + execution wrapped as a `ds.Agent`.

Per-question flow:

1. **Plan** — for each perturbation (one per system-prompt hint, N total),
   a mid-tier LLM decomposes the question into ordered hops. Same
   ``order`` runs in parallel; different orders run sequentially.
2. **Execute** — workers run the resulting jobs. Per perturbation: hops
   at the same order in parallel; orders serial; failure of any hop
   cancels all higher orders in *that* perturbation only. Each hop
   sees the prior hops' answers as upstream context.
3. **Reconcile** — flat list of surviving traces feeds into the
   existing reconciler (same as before; clusters across hops will
   often be singletons but the synthesizer handles that).
4. **Synthesize** — single expensive call composes the final answer
   from verified clusters + singleton contributions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

from ds.agent import Agent, AgentResult
from ds.agents.dsql.cost import CostTracker
from ds.agents.dsql.primitives import Fetcher, SearchProvider

from .budget import Budget
from .execution import execute_plans
from .llm import LiteLLMClient, LLMClient
from .logger import Logger, build_default_logger, current_proposer_id
from .planning import Plan, build_plans, generate_hints
from .primitives import PrimitiveSet
from .proposer import DECOMPOSITION_HINTS, current_budget
from .reconcile import GraphInsights, reconcile_traces
from .synthesize import synthesize, to_metadata


def _default_termination(insights: GraphInsights, iteration: int) -> bool:
    """Default iteration-loop termination: stop when the analyzer
    surfaces at least one candidate that survived its filters. The
    iteration count is available for criteria that want to enforce a
    minimum (e.g. "always run ≥2 iterations regardless of candidate
    count") — this default ignores it."""
    del iteration
    return len(insights.candidates) >= 1


@dataclass
class LeeuwenAgent(Agent):
    """Cheap-agent ensemble for deep-search QA, with a planning phase
    that decomposes the question into ordered hops per perturbation.

    Pass ``llm`` or ``primitives`` explicitly to wire mocks for tests;
    the bare constructor is production-ready when an OpenRouter / OpenAI
    key is set."""

    name: str = "leeuwen"

    # Ensemble shape
    # Default = 3 — minimum for meaningful cross-perturbation
    # corroboration without paying the full N=6-8 cost. Each
    # perturbation runs its own decomposition + hop chain in parallel;
    # the merged-DAG analyzer consolidates by URL identity (fetches),
    # query similarity (searches), and shared inputs + prompt
    # similarity (extracts). Bump to 6-8 for accuracy-critical runs.
    n_perturbations: int = 3
    # Cap on hops per perturbation. The decomposer is told this limit
    # explicitly; it retries on overrun. Three is a sensible default —
    # most multi-hop questions in deep-search benchmarks have 2-4 hops.
    max_hops_per_perturbation: int = 3
    # How many times the planner can re-prompt itself with a correction
    # before raising `PlanError`. The user opted for hard failure rather
    # than a fallback to single-hop, so the planner must succeed within
    # `max_retries + 1` attempts.
    decomposer_max_retries: int = 2

    # Iteration loop. Each iteration runs `n_perturbations` plans in
    # parallel; the resulting traces accumulate into a running list that
    # rebuilds the merged DAG end-of-iteration. The loop terminates
    # when `termination_criterion(insights, iteration)` returns True OR
    # `max_iterations` is reached. The planner sees prior plans as
    # anti-context on iterations 2+, so subsequent decompositions take
    # structurally different angles.
    #
    # Default termination: ≥1 candidate survives the analyzer's
    # filters. Pluggable via the `termination_criterion` field below.
    max_iterations: int = 3

    proposer_tier: str = "cheap"
    judge_tier: str = "mid"
    planner_tier: str = "mid"
    synth_tier: str = "expensive"

    # Per-hop budget (each hop gets a fresh copy)
    proposer_budget: Budget = field(default_factory=Budget)
    # Static fallback hints. Used directly when `use_adaptive_hints` is
    # False, OR as a backstop when adaptive generation fails (LLM error,
    # malformed JSON, etc.). Cycled by index to fill `n_perturbations`.
    decomposition_hints: list[str] = field(
        default_factory=lambda: list(DECOMPOSITION_HINTS)
    )

    # Adaptive hints. When True, each iteration generates a fresh batch
    # of `n_perturbations` hints via a cheap-tier LLM call that sees the
    # question (and on iteration 2+ the prior plans + hints) and is
    # asked to produce diverse research angles tailored to the question
    # — and on subsequent iterations, structurally different from what
    # was already tried. Falls back to the static `decomposition_hints`
    # list on any failure (logged as `hints.generated` with
    # `source="fallback"`).
    use_adaptive_hints: bool = True
    hint_tier: str = "cheap"

    # Reconciliation (v2 merged-DAG analyzer; no LLM judge inside).
    # When True, the search/extract merging layers use the LLM's
    # embedding model for similarity; otherwise they fall back to
    # BoW cosine over tokens. Embeddings are more accurate but cost a
    # bit per question; the BoW fallback is free and usually adequate.
    use_embeddings_for_merging: bool = False

    # Wiring slots — leave any None and a sensible default is built.
    llm: LLMClient | None = None
    primitives: PrimitiveSet | None = None
    search: SearchProvider | None = None
    fetcher: Fetcher | None = None

    # Model overrides (used only when `llm` is not provided)
    cheap_model: str | None = None
    mid_model: str | None = None
    expensive_model: str | None = None

    # Iteration termination criterion. Called after each iteration with
    # the latest GraphInsights and the 1-based iteration count. Returns
    # True to stop the loop. Default: ≥1 candidate survives. Override
    # to require corroboration (e.g. ≥2 candidates), cross-validation,
    # or higher member counts.
    termination_criterion: Callable[[GraphInsights, int], bool] = field(
        default=_default_termination
    )

    # Telemetry
    # `logger` is the structured-event sink — terminal by default, set
    # to `NullLogger()` to silence, or pass a `MultiLogger([...])` to
    # tee. `log_to_terminal=False` + `log_file=...` swaps stderr for a
    # JSONL file. `on_event` is the legacy raw-callback hook; if set,
    # it sees the same events as the logger (handy for tests).
    logger: Logger | None = None
    log_to_terminal: bool = True
    log_file: str | None = None
    on_event: Callable[[str, dict], None] | None = None

    _cost_tracker: CostTracker | None = field(default=None, init=False, repr=False)
    _ready: bool = field(default=False, init=False, repr=False)

    def setup(self) -> None:
        if self._ready:
            return
        self._cost_tracker = CostTracker()
        if self.logger is None:
            self.logger = build_default_logger(
                log_to_terminal=self.log_to_terminal,
                log_file=self.log_file,
            )
        if self.llm is None:
            self.llm = LiteLLMClient(
                cheap_model=self.cheap_model,
                mid_model=self.mid_model,
                expensive_model=self.expensive_model,
                cost_tracker=self._cost_tracker,
                on_call=self._on_llm_call,
            )
        if self.primitives is None:
            kwargs: dict[str, Any] = {"llm": self.llm}
            if self.search is not None:
                kwargs["search_provider"] = self.search
            if self.fetcher is not None:
                kwargs["fetcher"] = self.fetcher
            self.primitives = PrimitiveSet(**kwargs)
        self._ready = True

    def _on_llm_call(self, info: dict) -> None:
        # Per-call telemetry → terminal/file logger AND the legacy
        # callback. Proposer + perturbation tags flow in via contextvars
        # so reconciliation- and synthesis-stage LLM calls show up
        # un-tagged while per-hop ones inherit the right ``[pN.hK]`` prefix.
        #
        # `max_tokens` enforcement: the active proposer's `Budget` lives
        # in the `current_budget()` contextvar. We credit prompt +
        # completion (preferring `total_tokens` when the provider gave
        # one) against `tokens_used`. Reconcile + synthesis + planner
        # calls run outside any `budget_scope`, so they aren't counted.
        budget = current_budget()
        if budget is not None:
            tokens = int(info.get("total_tokens") or 0)
            if tokens == 0:
                tokens = int(info.get("prompt_tokens") or 0) + int(
                    info.get("completion_tokens") or 0
                )
            if tokens > 0:
                budget.tokens_used += tokens
        if self.logger is not None:
            self.logger.log("llm_call", info, proposer_id=current_proposer_id())
        if self.on_event is not None:
            self.on_event("llm_call", info)

    def _budget_factory(self) -> Budget:
        b = self.proposer_budget
        return Budget(
            max_steps=b.max_steps,
            max_searches=b.max_searches,
            max_fetches=b.max_fetches,
            max_tokens=b.max_tokens,
            max_seconds=b.max_seconds,
        )

    def answer(self, question: str, **_: Any) -> AgentResult:
        if not self._ready:
            self.setup()
        assert self.llm is not None and self.primitives is not None
        assert self.logger is not None

        t0 = time.time()
        self.logger.log(
            "run.start",
            {
                "question": question,
                "n_perturbations": self.n_perturbations,
                "max_iterations": self.max_iterations,
            },
        )
        if self.on_event is not None:
            self.on_event(
                "question.start",
                {
                    "question": question,
                    "n_perturbations": self.n_perturbations,
                    "max_iterations": self.max_iterations,
                },
            )

        # Iteration state — survives across iterations; reset per call.
        # `accumulated_traces` rebuilds the merged DAG end-of-iteration
        # (equivalent to incremental merge but simpler to reason about).
        # `prior_plans` flows back into the planner as anti-context so
        # subsequent iterations take structurally different angles.
        accumulated_traces = []
        prior_plans: list[Plan] = []
        accumulated_exec = {"n_jobs": 0, "n_ok": 0, "n_failed": 0, "n_cancelled": 0}
        embed_fn = self.llm.embed if self.use_embeddings_for_merging else None

        insights: GraphInsights | None = None
        terminated = False
        terminated_iteration = 0

        for iteration in range(1, self.max_iterations + 1):
            self.logger.log(
                "iteration.start",
                {
                    "iteration": iteration,
                    "max_iterations": self.max_iterations,
                    "n_prior_plans": len(prior_plans),
                    "n_accumulated_traces": len(accumulated_traces),
                },
            )

            # 1. Hints — adaptive (LLM-generated, question-tailored,
            # iteration-aware via prior_plans anti-context) or static
            # (cycled from the fallback list). Either way we end up
            # with exactly `n_perturbations` strings to feed the
            # planner.
            if self.use_adaptive_hints:
                iteration_hints = generate_hints(
                    question,
                    n_hints=self.n_perturbations,
                    llm=self.llm,
                    fallback=self.decomposition_hints,
                    tier=self.hint_tier,
                    prior_plans=prior_plans,
                    logger=self.logger,
                )
            else:
                iteration_hints = self.decomposition_hints

            # 2. Plan: one decomposition per perturbation, with prior
            # plans as anti-context (empty on iteration 1). Perturbation
            # ids are offset so they don't collide across iterations.
            iteration_plans = build_plans(
                question,
                hints=iteration_hints,
                n_perturbations=self.n_perturbations,
                max_hops=self.max_hops_per_perturbation,
                llm=self.llm,
                tier=self.planner_tier,
                max_retries=self.decomposer_max_retries,
                logger=self.logger,
                prior_plans=prior_plans,
                perturbation_id_offset=(iteration - 1) * self.n_perturbations,
            )
            prior_plans.extend(iteration_plans)

            # 3. Execute: per-perturbation ordered execution.
            exec_result = execute_plans(
                iteration_plans,
                question,
                llm=self.llm,
                primitives=self.primitives,
                budget_factory=self._budget_factory,
                tier=self.proposer_tier,
                logger=self.logger,
            )
            accumulated_traces.extend(exec_result.traces)
            iter_summary = exec_result.summary()
            for k in accumulated_exec:
                accumulated_exec[k] += iter_summary.get(k, 0)

            # 4. Reconcile: rebuild the merged DAG over EVERY trace
            # accumulated so far. Pure-Python; no LLM calls inside.
            current_insights: GraphInsights = reconcile_traces(
                accumulated_traces,
                embed_fn=embed_fn,
                logger=self.logger,
            )
            insights = current_insights

            # 5. Termination check. The default criterion stops on ≥1
            # candidate; override via `termination_criterion=` for
            # stricter rules (e.g. require cross-validation).
            terminated = self.termination_criterion(current_insights, iteration)

            self.logger.log(
                "iteration.end",
                {
                    "iteration": iteration,
                    "n_traces_added": len(exec_result.traces),
                    "n_accumulated_traces": len(accumulated_traces),
                    "n_candidates": len(current_insights.candidates),
                    "n_conflicts": len(current_insights.conflicts),
                    "n_dead_branches": len(current_insights.dead_branches),
                    "n_cross_validations": len(current_insights.cross_validations),
                    "fatal_issues": list(current_insights.fatal_issues),
                    "terminated": terminated,
                },
            )
            if self.on_event is not None:
                self.on_event(
                    "reconcile.done",
                    {
                        "iteration": iteration,
                        "n_candidates": len(current_insights.candidates),
                        "n_conflicts": len(current_insights.conflicts),
                        "terminated": terminated,
                    },
                )

            if terminated:
                terminated_iteration = iteration
                break

        if not terminated:
            terminated_iteration = self.max_iterations
        # Defensive: `insights` must be set (loop ran ≥1 iteration).
        assert insights is not None

        # 5. Synthesize over the final GraphInsights. The synth's
        # output validator enforces structural derivability from the
        # candidate list.
        synth = synthesize(
            question,
            insights,
            llm=self.llm,
            tier=self.synth_tier,
            logger=self.logger,
        )
        latency = time.time() - t0

        meta = to_metadata(insights, synth)
        meta["latency"] = latency
        meta["plans"] = [
            {
                "perturbation_id": p.perturbation_id,
                "hint": p.hint,
                "hops": [{"order": h.order, "goal": h.goal} for h in p.hops],
            }
            for p in prior_plans
        ]
        meta["execution"] = accumulated_exec | {"n_traces": len(accumulated_traces)}
        meta["n_iterations"] = terminated_iteration
        meta["terminated_early"] = (
            terminated and terminated_iteration < self.max_iterations
        )
        if self._cost_tracker is not None:
            meta["cost"] = self._cost_tracker.summary()
            # Same final cost line dsql emits — calls / total tokens / total $.
            self.logger.log("cost.summary", self._cost_tracker.summary())
        self.logger.log("run.end", {"answer": synth.answer, "latency": latency})
        if self.on_event is not None:
            self.on_event(
                "question.end",
                {"answer": synth.answer, "cost": meta.get("cost"), "latency": latency},
            )

        return AgentResult(answer=synth.answer, metadata=meta)

    def teardown(self) -> None:
        if self.logger is not None:
            self.logger.close()
