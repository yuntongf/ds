"""Ensemble orchestrator — scout → planner → workers → verify → synthesize.

Four-phase pipeline (:class:`SundaeEnsembleAgent`):

1. **Scout** — one :class:`SundaeAgent` runs on the original question
   with a scout-mode instruction that emphasizes BREADTH (find the
   right entities/domain) and liberal OPEN_QUESTION emission. Draft
   answer + populated :class:`SundaeState` come out.

2. **Planner** — one LLM call reads the scout's draft + state +
   open-questions and emits up to ``n_workers`` concrete, targeted
   sub-questions. Zero workers if the scout already nailed it.

3. **Workers** — each spins up a :class:`SundaeAgent` that inherits
   a deep-copied scout state (so it sees every claim / shortcut /
   dead end the scout found) plus its sub-question as the
   ``instruction``. Run in parallel; each focused on a distinct
   piece of the search space.

4. **Verify + synthesize** — the existing agentic critic runs code
   to sanity-check the union of (scout + workers) claims, flags
   cross-actor contradictions, and scores each contribution. The
   synthesizer then composes the final answer by combining clean
   contributions across scout and workers.
"""

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ds.agent import Agent, AgentResult
from ds.agents.sundae import SundaeAgent
from ds.agents.sundae.core.cost import CostTracker
from ds.agents.sundae.core.eventbus import Event, FileSink, bus
from ds.agents.sundae.core.llm import build_router, get_default_model, resolve_model
from ds.agents.sundae.core.sinks import StderrSink, TextFileSink
from ds.agents.sundae_ensemble.critic import ActorRun, critique
from ds.agents.sundae_ensemble.planner import (
    PlanResult,
    WorkerAssignment,
    plan_workers,
)
from ds.agents.sundae_ensemble.synthesizer import synthesize


SCOUT_INSTRUCTION = """\
SCOUT MODE: You are the first actor in a scout-then-workers pipeline.
Your job is to produce a first-draft answer AND clearly mark every
piece you couldn't fully resolve. Specialist workers will investigate
those open pieces in parallel next.

Two priorities, in order:

1. Identify the right entities / city / domain / primary sources.
   Get the scope of the question nailed down before chasing detail.
   Half-finished breadth beats deep work on the wrong target.

2. Emit an OPEN_QUESTION directive for every fact you couldn't
   confirm. Unresolved year, unconfirmed completion date, a matrix
   cell still showing ``?``, a candidate you couldn't verify —
   every one gets an OPEN_QUESTION with a specific description of
   what would resolve it. Be liberal: over-marking is cheap,
   under-marking means workers have no targets.

A partial draft answer with explicit uncertainty markers (e.g.
"construction started Aug 2023 but completion date unverified") is
BETTER than a confident-looking answer with hidden gaps. Workers need
signal about what to investigate; hidden gaps deprive them of that.
"""


WORKER_INSTRUCTION_TEMPLATE = """\
WORKER MODE: You are a specialist in a scout-then-workers pipeline.
The scout has already investigated the question at the top level;
its findings are in your WORKING MEMORY below (matrix, claims,
shortcuts, dead ends). Your job is ONE focused sub-question, not the
full question.

Your sub-question:
{sub_question}

Why it matters for the final answer:
{rationale}

Success criteria — what counts as resolved:
{success_criteria}

Constraints:
- Do NOT redo entity identification; the scout already did that.
- USE the shortcuts in your working memory — they encode URL
  patterns the scout verified work.
- AVOID the dead ends the scout logged — same failure mode.
- Emit CLAIMs with source + evidence for the facts you find.
- Emit INFER for any arithmetic / threshold / entailment.
- When your sub-question is resolved, STOP and emit a short
  confirmation (one line: the resolved value + source id).
- Do NOT try to compose the final answer to the original question —
  that's the synthesizer's job after all workers finish.
"""


@dataclass
class SundaeEnsembleAgent(Agent):
    """Scout + planner + N workers + verify/synthesize ensemble."""

    model: str = "auto"
    subagent_model: str = ""
    # Per-role model overrides. Empty string ⇒ fall back to ``model``.
    scout_model: str = ""
    worker_model: str = ""
    planner_model: str = ""
    critic_model: str = ""
    synthesizer_model: str = ""

    # Number of parallel workers in phase 3. Planner may emit fewer
    # if the scout resolved most of the question already.
    n_workers: int = 3
    parallel: bool = True
    # Per-actor ReAct round cap (applies to scout + workers alike).
    # Tight by design: workers are doing FOCUSED sub-tasks, not full
    # investigations, so they should terminate quickly.
    max_rounds: int = 35
    max_parallel_tools: int = 10
    cleanup_sandbox: bool = False

    # Logging knobs mirror SundaeAgent.
    log_events: bool = True
    log_dir: Any = None

    # Benchmark leak-URL blocklist — set by the Runner.
    blocked_url_patterns: list[str] = field(default_factory=list)

    name: str = "sundae-ensemble"

    _router: Any = field(default=None, init=False, repr=False)
    _resolved_model: str = field(default="", init=False, repr=False)
    _stderr_sink: StderrSink | None = field(default=None, init=False, repr=False)
    _file_sinks: list = field(default_factory=list, init=False, repr=False)

    def setup(self) -> None:
        specs = {
            self.model,
            self.scout_model or self.model,
            self.worker_model or self.model,
            self.planner_model or self.model,
            self.critic_model or self.model,
            self.synthesizer_model or self.model,
        }
        if self.subagent_model:
            specs.add(self.subagent_model)
        self._router = build_router(sorted(s for s in specs if s))
        self._resolved_model = (
            resolve_model(self.model) if self.model != "auto" else get_default_model()
        )
        # Propagate the benchmark blocklist so actors (which run
        # SundaeAgent.setup themselves) still see it via the shared
        # ds.url_blocklist module.
        from ds.url_blocklist import set_blocked_patterns as _set_blocked

        _set_blocked(self.blocked_url_patterns)

        if self.log_events and self._stderr_sink is None:
            self._stderr_sink = StderrSink()
            bus.add_sink(self._stderr_sink)
        if self.log_dir and not self._file_sinks:
            d = Path(self.log_dir)
            d.mkdir(parents=True, exist_ok=True)
            jsonl = FileSink(d / "events.jsonl")
            text = TextFileSink(d / "events.log")
            bus.add_sink(jsonl)
            bus.add_sink(text)
            self._file_sinks = [jsonl, text]
            bus.emit(
                Event(
                    "run.started",
                    {
                        "agent": self.name,
                        "model": self._resolved_model,
                        "n_workers": self.n_workers,
                        "log_dir": str(d),
                    },
                )
            )

    def _resolve(self, spec: str) -> str:
        """Resolve a per-role model override, falling back to ``self.model``."""
        if not spec:
            return self._resolved_model
        return resolve_model(spec) if spec != "auto" else self._resolved_model

    def _make_actor(self, label: str, model_spec: str) -> SundaeAgent:
        """Fresh SundaeAgent for one slot (scout or worker).

        ``label`` becomes the caller tag so parallel traces are
        separable in the shared event bus (e.g. ``sundae/scout``,
        ``sundae/worker_0``). ``log_dir`` is subdir'd per-actor when
        the ensemble has one.
        """
        actor_log_dir = None
        if self.log_dir:
            actor_log_dir = str(Path(self.log_dir) / label)
        return SundaeAgent(
            model=model_spec or self.model,
            subagent_model=self.subagent_model,
            max_rounds=self.max_rounds,
            max_parallel_tools=self.max_parallel_tools,
            cleanup_sandbox=self.cleanup_sandbox,
            log_events=False,
            log_dir=actor_log_dir,
            blocked_url_patterns=list(self.blocked_url_patterns),
            name=f"sundae-ensemble/{label}",
            caller=f"sundae/{label}",
        )

    def _run_actor(
        self,
        *,
        label: str,
        model_spec: str,
        query: str,
        qid: str,
        index: int,
        resume_state: Any = None,
        instruction: str = "",
    ) -> ActorRun:
        """Run one actor (scout or worker) and capture its findings.

        ``index`` is the position in the final ``[scout, *workers]``
        cohort (0 for scout, 1+ for workers) — used so the critic +
        synthesizer can refer to actors by index.
        """
        start_data: dict[str, Any] = {
            "qid": qid,
            "index": index,
            "label": label,
            "query": query[:200],
        }
        if instruction:
            start_data["instruction"] = instruction[:200]
        if resume_state is not None:
            start_data["resumed"] = True
        bus.emit(Event("ensemble.actor.start", start_data))

        actor = self._make_actor(label, model_spec)
        try:
            actor.setup()
            answer_kwargs: dict[str, Any] = {"qid": f"{qid}#{label}"}
            if resume_state is not None:
                answer_kwargs["state"] = resume_state
            if instruction:
                answer_kwargs["instruction"] = instruction
            result = actor.answer(query, **answer_kwargs)
            run = ActorRun(
                index=index,
                query=query,
                answer=result.answer,
                store_projection=str(result.metadata.get("store_projection") or ""),
                store_projection_verbose=str(
                    result.metadata.get("store_projection_verbose") or ""
                ),
                cost=dict(result.metadata.get("cost") or {}),
            )
            # Attach the live state as a private attr so downstream
            # phases (workers inheriting from scout) can grab it. Not
            # part of ActorRun's public schema — avoid relying on this
            # outside the orchestrator.
            run._state = result.metadata.get("state")  # type: ignore[attr-defined]
        except Exception as e:  # noqa: BLE001
            run = ActorRun(
                index=index,
                query=query,
                answer="",
                store_projection="",
                cost={},
                error=f"{type(e).__name__}: {e}",
            )
            run._state = None  # type: ignore[attr-defined]
        finally:
            try:
                actor.teardown()
            except Exception:  # noqa: BLE001
                pass

        end_data: dict[str, Any] = {
            "qid": qid,
            "index": index,
            "label": label,
            "error": run.error,
            "answer_preview": (run.answer or "")[:160],
            "cost": run.cost,
        }
        if resume_state is not None:
            end_data["resumed"] = not run.error
        bus.emit(Event("ensemble.actor.end", end_data))
        return run

    def _run_workers(
        self,
        *,
        question: str,
        scout: ActorRun,
        plan: PlanResult,
        qid: str,
    ) -> list[ActorRun]:
        """Fan out workers, one per planned sub-question.

        Each worker deep-copies the scout's state — so it inherits
        the scout's claims, shortcuts, and dead ends as first-class
        store entries — and receives its sub-question via the
        ``instruction`` kwarg.
        """
        if not plan.workers:
            return []

        scout_state = getattr(scout, "_state", None)

        def _one(slot: int, assign: WorkerAssignment) -> ActorRun:
            # Cohort index is slot + 1: scout occupies 0.
            index = slot + 1
            instruction = WORKER_INSTRUCTION_TEMPLATE.format(
                sub_question=assign.sub_question,
                rationale=assign.rationale or "(no rationale provided)",
                success_criteria=assign.success_criteria
                or "(no explicit success criteria — stop when the sub-question is answered)",
            )
            resumed = _safe_deepcopy_state(scout_state)
            return self._run_actor(
                label=f"worker_{slot}",
                model_spec=self._resolve(self.worker_model),
                # Workers still see the original question as the root
                # task — their instruction scopes them to one piece.
                query=question,
                qid=qid,
                index=index,
                resume_state=resumed,
                instruction=instruction,
            )

        workers: list[ActorRun] = []
        if self.parallel and len(plan.workers) > 1:
            with ThreadPoolExecutor(max_workers=len(plan.workers)) as pool:
                futures = [
                    pool.submit(_one, slot, assign)
                    for slot, assign in enumerate(plan.workers)
                ]
                for fut in as_completed(futures):
                    workers.append(fut.result())
            workers.sort(key=lambda a: a.index)
        else:
            for slot, assign in enumerate(plan.workers):
                workers.append(_one(slot, assign))
        return workers

    def answer(self, question: str, **kwargs: Any) -> AgentResult:
        if self._router is None:
            self.setup()
        assert self._router is not None

        qid = str(kwargs.get("qid", ""))
        bus.emit(
            Event(
                "ensemble.start",
                {
                    "qid": qid,
                    "question": question[:200],
                    "n_workers": self.n_workers,
                },
            )
        )

        # Ensemble-level cost accumulator for the aux pipeline LLM
        # calls (planner / critic / synthesizer). Actor costs come
        # back via AgentResult and merge in at the end.
        aux_cost = CostTracker()

        def _emit_aux(stage: str, info: dict) -> None:
            bus.emit(
                Event(
                    "llm.call",
                    {"caller": f"ensemble-{stage}", "qid": qid, **info},
                )
            )

        # ── Phase 1: Scout ──────────────────────────────────────────
        bus.emit(Event("ensemble.scout.start", {"qid": qid}))
        scout = self._run_actor(
            label="scout",
            model_spec=self._resolve(self.scout_model),
            query=question,
            qid=qid,
            index=0,
            instruction=SCOUT_INSTRUCTION,
        )
        bus.emit(
            Event(
                "ensemble.scout.end",
                {
                    "qid": qid,
                    "error": scout.error,
                    "answer_preview": (scout.answer or "")[:200],
                },
            )
        )

        # ── Phase 2: Planner ────────────────────────────────────────
        bus.emit(Event("ensemble.planner.start", {"qid": qid}))
        plan = plan_workers(
            question=question,
            scout=scout,
            max_workers=self.n_workers,
            router=self._router,
            model=self._resolve(self.planner_model),
            cost_tracker=aux_cost,
            emit_event=_emit_aux,
        )
        bus.emit(
            Event(
                "ensemble.planner.end",
                {
                    "qid": qid,
                    "strategy": plan.strategy,
                    "n_workers_planned": len(plan.workers),
                    "workers": [
                        {
                            "slot": i,
                            "sub_question": w.sub_question[:200],
                            "rationale": w.rationale[:200],
                            "success_criteria": w.success_criteria[:200],
                        }
                        for i, w in enumerate(plan.workers)
                    ],
                },
            )
        )

        # ── Phase 3: Workers ────────────────────────────────────────
        workers = self._run_workers(
            question=question, scout=scout, plan=plan, qid=qid
        )

        cohort: list[ActorRun] = [scout, *workers]

        # ── Phase 4a: Verify (critic) ───────────────────────────────
        crit = critique(
            question=question,
            actors=cohort,
            router=self._router,
            model=self._resolve(self.critic_model),
            cost_tracker=aux_cost,
            emit_event=_emit_aux,
        )
        bus.emit(Event("ensemble.critique", {"qid": qid, "critique": crit}))

        # ── Phase 4b: Synthesize ────────────────────────────────────
        syn = synthesize(
            question=question,
            actors=cohort,
            critique=crit,
            router=self._router,
            model=self._resolve(self.synthesizer_model),
            cost_tracker=aux_cost,
            emit_event=_emit_aux,
        )
        bus.emit(
            Event(
                "ensemble.synthesis",
                {
                    "qid": qid,
                    "answer_preview": syn.answer[:200] if syn.answer else "",
                    "reasoning": syn.reasoning,
                },
            )
        )

        final_answer = syn.answer or _first_live_actor_answer(cohort)

        # ── Cost rollup ─────────────────────────────────────────────
        actor_total = _sum_costs([a.cost for a in cohort])
        aux_summary = aux_cost.summary()
        grand_total = _merge_cost_summaries(actor_total, aux_summary)

        bus.emit(
            Event(
                "ensemble.cost.summary",
                {
                    "qid": qid,
                    "actors": actor_total,
                    "aux": aux_summary,
                    "total": grand_total,
                },
            )
        )
        bus.emit(
            Event(
                "ensemble.end",
                {
                    "qid": qid,
                    "answer_preview": final_answer[:200],
                    "n_workers": len(workers),
                    "n_errored": sum(1 for a in cohort if a.error),
                    "total_cost": grand_total,
                },
            )
        )

        return AgentResult(
            answer=final_answer,
            metadata={
                "model": self._resolved_model,
                "scout": {
                    "query": scout.query,
                    "answer": scout.answer,
                    "cost": scout.cost,
                    "error": scout.error,
                },
                "plan": {
                    "strategy": plan.strategy,
                    "workers": [
                        {
                            "slot": i,
                            "sub_question": w.sub_question,
                            "rationale": w.rationale,
                            "success_criteria": w.success_criteria,
                        }
                        for i, w in enumerate(plan.workers)
                    ],
                },
                "workers": [
                    {
                        "index": a.index,
                        "answer": a.answer,
                        "cost": a.cost,
                        "error": a.error,
                    }
                    for a in workers
                ],
                "critique": crit,
                "synthesis": {
                    "answer": syn.answer,
                    "reasoning": syn.reasoning,
                },
                "cost": grand_total,
                "cost_breakdown": {"actors": actor_total, "aux": aux_summary},
            },
        )

    def teardown(self) -> None:
        if self._file_sinks:
            bus.emit(Event("run.ended", {"agent": self.name}))
            for s in self._file_sinks:
                try:
                    s.flush()
                except Exception:  # noqa: BLE001
                    pass
                bus.remove_sink(s)
            self._file_sinks = []
        if self._stderr_sink is not None:
            bus.remove_sink(self._stderr_sink)
            self._stderr_sink = None
        self._router = None


def _safe_deepcopy_state(state: Any) -> Any:
    """Deep-copy the scout's SundaeState for a worker, or return None.

    Workers need independent mutable state objects so their concurrent
    writes don't collide. If the scout errored out without producing a
    state, we pass ``None`` — the worker will start fresh.
    """
    if state is None:
        return None
    try:
        return copy.deepcopy(state)
    except Exception:  # noqa: BLE001
        # Defensive: if anything in the state isn't deep-copyable,
        # fall back to a fresh worker rather than crashing the run.
        return None


def _sum_costs(costs: list[dict]) -> dict[str, float]:
    """Element-wise sum of cost dicts across actors."""
    total: dict[str, float] = {}
    for c in costs:
        for k, v in (c or {}).items():
            if isinstance(v, (int, float)):
                total[k] = total.get(k, 0.0) + float(v)
    if "total_cost" in total:
        total["total_cost"] = round(total["total_cost"], 6)
    return total


def _merge_cost_summaries(*summaries: dict) -> dict[str, float]:
    return _sum_costs(list(summaries))


def _first_live_actor_answer(actors: list[ActorRun]) -> str:
    """Fallback: first non-errored actor's answer, else empty string.

    Canned "defeat" strings like "Insufficient evidence" are
    explicitly not emitted — the synthesizer prompt forbids them and
    this fallback matches. If every actor failed, we return an empty
    string so the real failure surfaces.
    """
    for a in actors:
        if a.answer and not a.error:
            return a.answer
    return ""
