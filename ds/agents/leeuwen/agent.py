"""LeeuwenAgent — adaptive multi-iteration deep-search QA.

Per-question flow:

1. **Iteration 1** — adaptive hints, then for each perturbation a
   mid-tier LLM decomposes the QUESTION into ordered hops. Same
   ``order`` runs in parallel; different orders run sequentially.
2. **Execute** — per perturbation: hops at the same order in parallel,
   orders serial, failure of any hop cancels higher orders in *that*
   perturbation only. Each hop sees the prior hops' answers as
   upstream context.
3. **Reconcile** — per-hop ``JobResult``s accumulate across iterations
   into a single merged hop DAG.
4. **Judge** — the judge (``judge.py``) reads the DAG. If a leaf
   confidently answers the QUESTION, we terminate and return that
   answer. Otherwise the judge picks up to ``n_perturbations`` frontier
   nodes (any depth in the DAG) and authors a hint per pick.
5. **Iteration k>1** — the planner re-roots one plan per frontier,
   building hops that EXTEND from each frontier's resolved value
   toward the QUESTION. Execute, reconcile, judge again.
6. **Termination** — ``judge.confident`` is the canonical termination
   signal; ``max_iterations`` is a hard budget cap;
   ``termination_criterion`` is a pluggable early-stop hook (default:
   never fires). When the cap is hit without judge confidence, the
   leaf-pick synthesizer (``synthesize.py``) emits a best-effort
   final answer over the accumulated DAG.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, ClassVar

from ds.agent import Agent, AgentResult
from ds.agents.dsql.cost import CostTracker
from ds.agents.dsql.primitives import Fetcher, SearchProvider

from .budget import Budget
from .execution import execute_plans
from .judge import Frontier, Judgment, judge
from .llm import LiteLLMClient, LLMClient
from .logger import Logger, build_default_logger, current_proposer_id
from .planning import (
    Plan,
    StartingContext,
    build_plans,
    build_plans_from_frontiers,
    generate_hints,
)
from .primitives import PrimitiveSet
from .proposer import DECOMPOSITION_HINTS, current_budget
from .reconcile import HopDAG, reconcile_traces
from .synthesize import synthesize, to_metadata


def _default_termination(dag: HopDAG, iteration: int) -> bool:
    """Default early-stop hook: never fires.

    The judge's confidence is the canonical termination signal — see
    ``LeeuwenAgent.answer``. ``termination_criterion`` is preserved as
    a pluggable override for tests / eval harnesses that want to short-
    circuit before the judge runs (e.g. fixed iteration counts in
    deterministic test setups). Set it to ``lambda dag, i: True`` to
    force-stop after each iteration."""
    del dag, iteration
    return False


def _stringify_committed(value: Any) -> str:
    """Coerce a committed value to a one-line string for
    ``StartingContext.value``. Mirrors the reconciler's ``_stringify``
    convention so the judge and the planner-from-node see the same
    text shape for any given node."""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str, sort_keys=True)
    except Exception:  # noqa: BLE001
        return str(value)


def _find_member(dag: HopDAG, member_key: tuple[Any, int]) -> Any:
    """Look up the specific :class:`HopMember` in the DAG by its
    member key. Returns the first match (member keys are unique in
    practice — one member per (perturbation_id, order) pair), or None
    if the key isn't present."""
    for node in dag.nodes.values():
        for m in node.members:
            if m.key == member_key:
                return m
    return None


def _starting_contexts_from_frontier(
    dag: HopDAG, frontier: "Frontier"
) -> tuple[StartingContext, ...] | None:
    """Snapshot every member the judge named in this frontier-pick
    into a tuple of :class:`StartingContext`. Returns ``None`` when
    ANY member key is missing from the DAG (partial fan-in changes
    semantics; reject the whole pick rather than silently dropping
    anchors). The judge's filter should already prevent this — we
    double-check at use site."""
    contexts: list[StartingContext] = []
    for key in frontier.member_keys:
        member = _find_member(dag, key)
        if member is None:
            return None
        contexts.append(
            StartingContext(
                member_key=member.key,
                goal=member.goal,
                value=_stringify_committed(member.committed_value),
                evidence=member.evidence,
            )
        )
    if not contexts:
        return None
    return tuple(contexts)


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
    max_hops_per_perturbation: int = 5
    # How many times the planner can re-prompt itself with a correction
    # before raising `PlanError`. The user opted for hard failure rather
    # than a fallback to single-hop, so the planner must succeed within
    # `max_retries + 1` attempts.
    decomposer_max_retries: int = 2

    # Iteration loop. Each iteration runs `n_perturbations` plans in
    # parallel; the resulting traces accumulate into a running list
    # that rebuilds the merged hop DAG end-of-iteration. After
    # iteration 1's root-mode decomposition, the judge reads the DAG
    # at the end of every iteration: confident → terminate with the
    # judge's answer; otherwise it picks up to `n_perturbations`
    # frontier nodes that next iteration's re-rooted plans extend
    # from. `max_iterations` is the hard budget cap; the judge's
    # confidence is the canonical termination signal.
    max_iterations: int = 10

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
    use_embeddings_for_merging: bool = True

    # Wiring slots — leave any None and a sensible default is built.
    llm: LLMClient | None = None
    primitives: PrimitiveSet | None = None
    search: SearchProvider | None = None
    fetcher: Fetcher | None = None

    # Model overrides (used only when `llm` is not provided)
    cheap_model: str | None = None
    mid_model: str | None = None
    expensive_model: str | None = None

    # Pluggable early-stop hook, called AFTER each iteration's reconcile
    # but BEFORE the judge runs. Default: never fires — the judge's
    # confidence is the canonical termination signal. Override (e.g. in
    # tests / eval harnesses) to short-circuit before the judge:
    # `lambda dag, i: i >= 2` forces a 2-iteration cap; `lambda dag, i:
    # len(dag.leaves()) >= 2` reproduces the legacy ≥1-leaf default
    # extended to multi-leaf agreement.
    termination_criterion: Callable[[HopDAG, int], bool] = field(
        default=_default_termination
    )

    # Telemetry
    # `logger` is the structured-event sink — terminal by default, set
    # to `NullLogger()` to silence, or pass a `MultiLogger([...])` to
    # tee. `log_to_terminal=False` + `log_file=...` swaps stderr for a
    # JSONL file. `on_event` is the legacy raw-callback hook; if set,
    # it sees the same events as the logger (handy for tests).
    #
    # `log_dir` is the integration point with the CLI / `Runner`: when
    # the runner spawns the agent with `--log-dir foo/`, it sets this
    # field via the `setattr(agent, "log_dir", ...)` hook in
    # `runner.py`. On `setup()`, an unset `log_file` defaults to
    # `<log_dir>/events.jsonl` so the structured event stream lands on
    # disk alongside the runner's `questions.jsonl` / `summary.json`.
    # Pass `log_file` explicitly to override the default location.
    logger: Logger | None = None
    log_to_terminal: bool = True
    log_dir: str | Path | None = None
    log_file: str | None = None
    on_event: Callable[[str, dict], None] | None = None

    _cost_tracker: CostTracker | None = field(default=None, init=False, repr=False)
    _ready: bool = field(default=False, init=False, repr=False)

    def setup(self) -> None:
        if self._ready:
            return
        self._cost_tracker = CostTracker()
        # When the runner has set `log_dir` (via `--log-dir` on the CLI)
        # but no explicit `log_file`, default the file sink to
        # `<log_dir>/events.jsonl`. Ensures structured events are
        # captured on disk by default whenever a run is being archived.
        if self.log_file is None and self.log_dir is not None:
            log_dir_path = Path(self.log_dir)
            log_dir_path.mkdir(parents=True, exist_ok=True)
            self.log_file = str(log_dir_path / "events.jsonl")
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

    # Floor on the per-iteration perturbation count when the
    # decreasing schedule kicks in. With a floor of 2, the agent keeps
    # at least one perturbation pair to cross-reference each iteration
    # — a singleton iteration loses the multi-perturbation signal
    # entirely.
    _PERTURBATION_FLOOR: ClassVar[int] = 2

    def _n_perturbations_for_iteration(self, iteration: int) -> int:
        """Decrease the perturbation count by one each iteration after
        the first, floored. Iteration 1 uses the configured
        ``n_perturbations``; iteration K uses
        ``max(floor, n_perturbations - (K - 1))``.

        The floor is ``min(n_perturbations, _PERTURBATION_FLOOR)`` —
        usually 2, but capped at the configured count so a user who
        explicitly asked for fewer (e.g. ``n_perturbations=1``) gets
        what they asked for instead of being clamped up.

        Rationale: early iterations need wide exploration (many
        perturbations × diverse hints) to surface candidate facts. Once
        the judge has something concrete to extend from, fewer parallel
        branches are needed — each subsequent iteration is more
        targeted. The floor of 2 preserves cross-reference; single-
        member iterations defeat the multi-perturbation contract."""
        floor = min(self.n_perturbations, self._PERTURBATION_FLOOR)
        target = self.n_perturbations - (iteration - 1)
        return max(floor, target)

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

        # Snapshot the cost tracker so we can report THIS question's
        # spend separately. The tracker itself is shared across every
        # `answer()` call on this agent instance (so the run-total is
        # available too) — but `meta["cost"]` should be per-question,
        # otherwise multi-question runs see ever-growing cost lines that
        # over-count when summed downstream.
        cost_pre = (
            self._cost_tracker.summary() if self._cost_tracker is not None else None
        )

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
        # `accumulated_jobs` accumulates per-hop JobResults across
        # iterations; the reconciler rebuilds the hop DAG over all of
        # them at the end of each iteration. `prior_plans` carries
        # every plan emitted so far for hint-generation anti-context
        # and end-of-run metadata.
        accumulated_jobs: list = []
        prior_plans: list[Plan] = []
        accumulated_exec = {"n_jobs": 0, "n_ok": 0, "n_failed": 0, "n_cancelled": 0}
        embed_fn = self.llm.embed if self.use_embeddings_for_merging else None
        # Per-run registry of synthetic-hop-source URLs to the (url,
        # excerpt) pairs the corresponding hop cited at commit time.
        # Populated by the proposer's commit dispatcher; consumed by
        # the synth's pre-resolution pass to flatten synthetic IDs back
        # to real source attribution. One dict per `answer()` call so
        # concurrent runs don't share state.
        evidence_registry: dict[str, list[tuple[str, str]]] = {}

        # Running count of perturbations consumed so far. Used as the
        # `perturbation_id_offset` for each iteration's plans so ids
        # never collide across iterations even when the per-iteration
        # count decreases.
        perturbations_consumed = 0

        dag: HopDAG = HopDAG(nodes={})
        # Set when the judge ends the loop with a confident answer; the
        # agent returns this directly without calling the leaf-pick
        # synth.
        confident_judgment: Judgment | None = None
        # The plans queued to run NEXT iteration. iter 1 always uses
        # root-mode adaptive-hint plans; subsequent iterations may
        # switch to frontier-anchored plans depending on the judge.
        n_pert_iter1 = self._n_perturbations_for_iteration(1)
        next_plans: list[Plan] = self._plan_root_iteration(
            question,
            iteration=1,
            n_perturbations=n_pert_iter1,
            perturbation_id_offset=perturbations_consumed,
            prior_plans=prior_plans,
        )
        perturbations_consumed += n_pert_iter1

        iteration = 0
        for iteration in range(1, self.max_iterations + 1):
            self.logger.log(
                "iteration.start",
                {
                    "iteration": iteration,
                    "max_iterations": self.max_iterations,
                    "n_plans": len(next_plans),
                    "n_prior_plans": len(prior_plans),
                    "n_accumulated_jobs": len(accumulated_jobs),
                    "mode": (
                        "from_frontiers"
                        if any(p.starting_contexts for p in next_plans)
                        else "root"
                    ),
                },
            )
            iteration_plans = next_plans
            prior_plans.extend(iteration_plans)

            # Execute the iteration's plans.
            exec_result = execute_plans(
                iteration_plans,
                question,
                llm=self.llm,
                primitives=self.primitives,
                budget_factory=self._budget_factory,
                tier=self.proposer_tier,
                logger=self.logger,
                evidence_registry=evidence_registry,
            )
            accumulated_jobs.extend(exec_result.job_results)
            iter_summary = exec_result.summary()
            for k in accumulated_exec:
                accumulated_exec[k] += iter_summary.get(k, 0)

            # Rebuild the merged hop DAG over every JobResult so far.
            dag = reconcile_traces(
                accumulated_jobs,
                embed_fn=embed_fn,
                logger=self.logger,
            )

            self.logger.log(
                "iteration.end",
                {
                    "iteration": iteration,
                    "n_jobs_added": len(exec_result.job_results),
                    "n_accumulated_jobs": len(accumulated_jobs),
                    "n_nodes": len(dag.nodes),
                    "n_leaves": len(dag.leaves()),
                    "n_roots": len(dag.roots()),
                },
            )
            if self.on_event is not None:
                self.on_event(
                    "reconcile.done",
                    {
                        "iteration": iteration,
                        "n_nodes": len(dag.nodes),
                        "n_leaves": len(dag.leaves()),
                    },
                )

            # Pluggable early-stop (default: never fires). Runs BEFORE
            # the judge so eval harnesses can bypass the judge entirely.
            if self.termination_criterion(dag, iteration):
                self.logger.log(
                    "iteration.early_stop",
                    {"iteration": iteration, "source": "termination_criterion"},
                )
                break

            # No more iterations available — skip the judge call (its
            # output would be discarded) and fall through to the synth
            # fallback below.
            if iteration >= self.max_iterations:
                break

            # The judge picks frontiers for the NEXT iteration. Cap its
            # frontier budget at the next iteration's perturbation count
            # (decreasing schedule with a floor). This is also the
            # number the planner uses to build plans below.
            next_iter = iteration + 1
            n_pert_next = self._n_perturbations_for_iteration(next_iter)
            # Judge the DAG. Confident → terminate with the judge's
            # answer. Not confident → use the picked frontiers to build
            # next iteration's plans. Empty DAG / empty frontiers →
            # fall back to root-mode adaptive-hint re-decomposition.
            judgment = judge(
                question,
                dag,
                n_frontiers=n_pert_next,
                llm=self.llm,
                tier=self.judge_tier,
                logger=self.logger,
                evidence_registry=evidence_registry,
            )
            if judgment.confident and judgment.answer:
                confident_judgment = judgment
                break

            if judgment.frontiers:
                next_plans = self._plan_frontier_iteration(
                    question,
                    iteration=next_iter,
                    frontiers=list(judgment.frontiers),
                    dag=dag,
                    perturbation_id_offset=perturbations_consumed,
                )
            else:
                next_plans = self._plan_root_iteration(
                    question,
                    iteration=next_iter,
                    n_perturbations=n_pert_next,
                    perturbation_id_offset=perturbations_consumed,
                    prior_plans=prior_plans,
                )
            perturbations_consumed += len(next_plans)

        terminated_iteration = iteration

        latency = time.time() - t0

        # Choose the final answer. When the judge ended the loop with
        # confidence, return its answer directly; otherwise fall back
        # to the leaf-pick synthesizer over the accumulated DAG.
        if confident_judgment is not None and confident_judgment.answer:
            answer_text = confident_judgment.answer
            from .reconcile.format import collect_sources

            sources = collect_sources(dag)
            meta: dict[str, Any] = {
                "n_nodes": len(dag.nodes),
                "n_leaves": len(dag.leaves()),
                "n_roots": len(dag.roots()),
                "sources": sources,
                "answer_source": "judge",
                "judge_reasoning": confident_judgment.reasoning,
            }
            self.logger.log(
                "run.end",
                {
                    "answer": answer_text,
                    "latency": latency,
                    "answer_source": "judge",
                },
            )
        else:
            synth = synthesize(
                question,
                dag,
                llm=self.llm,
                tier=self.synth_tier,
                logger=self.logger,
                evidence_registry=evidence_registry,
            )
            answer_text = synth.answer
            meta = to_metadata(dag, synth)
            meta["answer_source"] = "synth"
            self.logger.log(
                "run.end",
                {
                    "answer": answer_text,
                    "latency": latency,
                    "answer_source": "synth",
                },
            )

        meta["latency"] = latency
        meta["plans"] = [
            {
                "perturbation_id": p.perturbation_id,
                "hint": p.hint,
                "starting_member_ids": [
                    f"p{c.member_key[0]}.h{c.member_key[1]}"
                    for c in p.starting_contexts
                ],
                "hops": [{"order": h.order, "goal": h.goal} for h in p.hops],
            }
            for p in prior_plans
        ]
        meta["execution"] = accumulated_exec | {"n_jobs_total": len(accumulated_jobs)}
        meta["n_iterations"] = terminated_iteration
        meta["terminated_early"] = (
            confident_judgment is not None
            and terminated_iteration < self.max_iterations
        )
        if self._cost_tracker is not None:
            cost_post = self._cost_tracker.summary()
            # Per-question diff: subtract pre-question totals so this
            # question's spend stands alone. The tracker's lifetime
            # cumulative is preserved as `cost_run_total` for callers
            # that want whole-run totals.
            assert cost_pre is not None
            meta["cost"] = {
                "calls": cost_post["calls"] - cost_pre["calls"],
                "prompt_tokens": cost_post["prompt_tokens"] - cost_pre["prompt_tokens"],
                "completion_tokens": (
                    cost_post["completion_tokens"] - cost_pre["completion_tokens"]
                ),
                "total_tokens": cost_post["total_tokens"] - cost_pre["total_tokens"],
                "total_cost": round(
                    cost_post["total_cost"] - cost_pre["total_cost"], 6
                ),
            }
            meta["cost_run_total"] = cost_post
            # Same final cost line dsql emits — calls / total tokens / total $
            # — but per-question, matching `meta["cost"]`.
            self.logger.log("cost.summary", meta["cost"])
        if self.on_event is not None:
            self.on_event(
                "question.end",
                {"answer": answer_text, "cost": meta.get("cost"), "latency": latency},
            )

        return AgentResult(answer=answer_text, metadata=meta)

    # ── Iteration helpers ─────────────────────────────────────────────

    def _plan_root_iteration(
        self,
        question: str,
        *,
        iteration: int,
        n_perturbations: int,
        perturbation_id_offset: int,
        prior_plans: list[Plan],
    ) -> list[Plan]:
        """Build ``n_perturbations`` root-mode plans: adaptive (or
        static) hints feeding the standard decomposer. Used for
        iteration 1 and as the fallback when the judge has nothing
        useful to extend (empty DAG, no valid frontiers).

        ``n_perturbations`` decreases each iteration per
        :meth:`_n_perturbations_for_iteration`'s schedule.
        ``perturbation_id_offset`` is a running cumulative count
        (variable per-iter sizes mean a fixed-stride offset would
        collide)."""
        assert self.llm is not None and self.logger is not None
        if self.use_adaptive_hints:
            iteration_hints = generate_hints(
                question,
                n_hints=n_perturbations,
                llm=self.llm,
                fallback=self.decomposition_hints,
                tier=self.hint_tier,
                prior_plans=prior_plans,
                logger=self.logger,
            )
        else:
            iteration_hints = self.decomposition_hints
        return build_plans(
            question,
            hints=iteration_hints,
            n_perturbations=n_perturbations,
            max_hops=self.max_hops_per_perturbation,
            llm=self.llm,
            tier=self.planner_tier,
            max_retries=self.decomposer_max_retries,
            logger=self.logger,
            prior_plans=prior_plans,
            perturbation_id_offset=perturbation_id_offset,
        )

    def _plan_frontier_iteration(
        self,
        question: str,
        *,
        iteration: int,
        frontiers: list[Frontier],
        dag: HopDAG,
        perturbation_id_offset: int,
    ) -> list[Plan]:
        """Build one re-rooted plan per frontier-pick the judge
        emitted. Each pick may be single-anchor (one member) or fan-in
        (multiple members). The judge already filters out hallucinated
        member keys; we double-check by skipping any pick whose anchors
        can't all be located in the DAG."""
        assert self.llm is not None and self.logger is not None
        starting_contexts: list[tuple[StartingContext, ...]] = []
        valid_frontiers: list[Frontier] = []
        for f in frontiers:
            ctxs = _starting_contexts_from_frontier(dag, f)
            if ctxs is None:
                continue
            starting_contexts.append(ctxs)
            valid_frontiers.append(f)
        return build_plans_from_frontiers(
            question,
            frontiers=valid_frontiers,
            starting_contexts=starting_contexts,
            max_hops=self.max_hops_per_perturbation,
            llm=self.llm,
            tier=self.planner_tier,
            max_retries=self.decomposer_max_retries,
            logger=self.logger,
            perturbation_id_offset=perturbation_id_offset,
        )

    def teardown(self) -> None:
        if self.logger is not None:
            self.logger.close()
