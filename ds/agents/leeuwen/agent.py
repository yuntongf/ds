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
from .planning import build_plans
from .primitives import PrimitiveSet
from .proposer import DECOMPOSITION_HINTS, current_budget
from .reconcile import reconcile_traces
from .synthesize import synthesize, to_metadata


@dataclass
class LeeuwenAgent(Agent):
    """Cheap-agent ensemble for deep-search QA, with a planning phase
    that decomposes the question into ordered hops per perturbation.

    Pass ``llm`` or ``primitives`` explicitly to wire mocks for tests;
    the bare constructor is production-ready when an OpenRouter / OpenAI
    key is set."""

    name: str = "leeuwen"

    # Ensemble shape
    # Default = 8 — fully into the design's "5-8 perturbations" sweet
    # spot. Each perturbation runs its own decomposition + hop chain in
    # parallel; cost scales linearly with N but reconciliation across
    # perturbations clusters compatible sub-question answers and the
    # mid-tier judge resolves conflicts. Drop to 1-2 for debug traces.
    n_perturbations: int = 6
    # Cap on hops per perturbation. The decomposer is told this limit
    # explicitly; it retries on overrun. Three is a sensible default —
    # most multi-hop questions in deep-search benchmarks have 2-4 hops.
    max_hops_per_perturbation: int = 3
    # How many times the planner can re-prompt itself with a correction
    # before raising `PlanError`. The user opted for hard failure rather
    # than a fallback to single-hop, so the planner must succeed within
    # `max_retries + 1` attempts.
    decomposer_max_retries: int = 2

    proposer_tier: str = "cheap"
    judge_tier: str = "mid"
    planner_tier: str = "mid"
    synth_tier: str = "expensive"

    # Per-hop budget (each hop gets a fresh copy)
    proposer_budget: Budget = field(default_factory=Budget)
    decomposition_hints: list[str] = field(
        default_factory=lambda: list(DECOMPOSITION_HINTS)
    )

    # Reconciliation
    cluster_threshold: float = 0.55
    use_embeddings_for_clustering: bool = False

    # Wiring slots — leave any None and a sensible default is built.
    llm: LLMClient | None = None
    primitives: PrimitiveSet | None = None
    search: SearchProvider | None = None
    fetcher: Fetcher | None = None

    # Model overrides (used only when `llm` is not provided)
    cheap_model: str | None = None
    mid_model: str | None = None
    expensive_model: str | None = None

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
            {"question": question, "n_perturbations": self.n_perturbations},
        )
        if self.on_event is not None:
            self.on_event(
                "question.start",
                {"question": question, "n_perturbations": self.n_perturbations},
            )

        # 1. Plan: one decomposition per perturbation. PlanError on
        # repeated decomposer failures propagates — the user opted for
        # hard failure rather than a fallback to single-hop.
        plans = build_plans(
            question,
            hints=self.decomposition_hints,
            n_perturbations=self.n_perturbations,
            max_hops=self.max_hops_per_perturbation,
            llm=self.llm,
            tier=self.planner_tier,
            max_retries=self.decomposer_max_retries,
            logger=self.logger,
        )

        # 2. Execute: per-perturbation ordered execution with parallel-
        # within-order and per-perturbation failure cascade.
        exec_result = execute_plans(
            plans,
            question,
            llm=self.llm,
            primitives=self.primitives,
            budget_factory=self._budget_factory,
            tier=self.proposer_tier,
            logger=self.logger,
        )

        # 3. Reconcile (unchanged): flat list of surviving traces in.
        embed_fn = self.llm.embed if self.use_embeddings_for_clustering else None
        reconciled = reconcile_traces(
            exec_result.traces,
            llm=self.llm,
            embed_fn=embed_fn,
            cluster_threshold=self.cluster_threshold,
            judge_tier=self.judge_tier,
            logger=self.logger,
        )
        if self.on_event is not None:
            self.on_event(
                "reconcile.done",
                {
                    "n_clusters": len(reconciled.clusters),
                    "n_verified": len(reconciled.verified()),
                    "n_singletons": len(reconciled.singletons()),
                },
            )

        # 4. Synthesize (unchanged).
        synth = synthesize(
            question,
            reconciled,
            llm=self.llm,
            tier=self.synth_tier,
            logger=self.logger,
        )
        latency = time.time() - t0

        meta = to_metadata(reconciled, synth)
        meta["latency"] = latency
        meta["plans"] = [
            {
                "perturbation_id": p.perturbation_id,
                "hint": p.hint,
                "hops": [{"order": h.order, "goal": h.goal} for h in p.hops],
            }
            for p in plans
        ]
        meta["execution"] = exec_result.summary()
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
