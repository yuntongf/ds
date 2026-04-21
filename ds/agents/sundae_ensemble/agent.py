"""Ensemble orchestrator — single-shot rewriter → N actors → critic → synthesizer.

``SundaeEnsembleAgent`` implements :class:`ds.Agent`. Each call to
``answer(question)`` runs the four-stage pipeline:

1. The rewriter produces N equivalent queries (original included).
2. N :class:`SundaeAgent` actors run in parallel, one query each.
3. The critic — an agentic pass with ``python_exec`` + ``bash_exec``
   — mechanically verifies numeric claims, flags contradictions, and
   scores each actor on a 0-10 scale.
4. The synthesizer composes the final answer by *combining* the
   well-supported parts of every actor's output (no retry loop, no
   dispatch — one shot, one answer).
"""

from __future__ import annotations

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
from ds.agents.sundae_ensemble.rewriter import rewrite_query
from ds.agents.sundae_ensemble.synthesizer import synthesize


@dataclass
class SundaeEnsembleAgent(Agent):
    """Single-shot ensemble: rewriter → N actors → critic → synthesizer."""

    model: str = "auto"
    subagent_model: str = ""
    rewriter_model: str = ""  # empty → use ``model``
    critic_model: str = ""    # empty → use ``model``
    synthesizer_model: str = ""  # empty → use ``model``

    n_actors: int = 3
    parallel: bool = True
    # Per-actor ReAct round cap. Tight by design: even at n_actors=3 the
    # pipeline does 3 × 35 = 105 actor rounds per question, enough for
    # real work but bounded enough that a stuck actor can't torch the
    # cost budget on its own.
    max_rounds: int = 35
    max_parallel_tools: int = 10
    cleanup_sandbox: bool = False

    # Logging knobs mirror SundaeAgent. The ensemble itself emits phase
    # events; actor events (if enabled) run through the same global bus.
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
            self.rewriter_model or self.model,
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
                        "n_actors": self.n_actors,
                        "log_dir": str(d),
                    },
                )
            )

    def _resolve(self, spec: str) -> str:
        """Resolve a per-role model override, falling back to ``self.model``."""
        if not spec:
            return self._resolved_model
        return resolve_model(spec) if spec != "auto" else self._resolved_model

    def _make_actor(self, index: int) -> SundaeAgent:
        """Fresh SundaeAgent for one actor slot.

        Key choices:
        - ``log_events=False`` — the ensemble owns stderr output; actor
          stderr would multiplex incomprehensibly under parallel fan-out.
        - ``log_dir`` is subdir'd per actor when the ensemble has one,
          so each actor's event stream is separable after the fact.
        - ``caller`` tags every event this actor emits so parallel
          actor traces in the shared sinks render as ``[sundae/actor_N]``.
        """
        actor_log_dir = None
        if self.log_dir:
            actor_log_dir = str(Path(self.log_dir) / f"actor_{index}")
        return SundaeAgent(
            model=self.model,
            subagent_model=self.subagent_model,
            max_rounds=self.max_rounds,
            max_parallel_tools=self.max_parallel_tools,
            cleanup_sandbox=self.cleanup_sandbox,
            log_events=False,
            log_dir=actor_log_dir,
            blocked_url_patterns=list(self.blocked_url_patterns),
            name=f"sundae-ensemble/actor_{index}",
            caller=f"sundae/actor_{index}",
        )

    def _run_one_actor(self, index: int, query: str, qid: str) -> ActorRun:
        """Run one sundae actor and capture its answer + evidence trail."""
        bus.emit(
            Event(
                "ensemble.actor.start",
                {"qid": qid, "index": index, "query": query[:200]},
            )
        )
        actor = self._make_actor(index)
        try:
            actor.setup()
            result = actor.answer(query, qid=f"{qid}#actor_{index}")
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
        except Exception as e:  # noqa: BLE001
            run = ActorRun(
                index=index,
                query=query,
                answer="",
                store_projection="",
                cost={},
                error=f"{type(e).__name__}: {e}",
            )
        finally:
            try:
                actor.teardown()
            except Exception:  # noqa: BLE001
                pass
        bus.emit(
            Event(
                "ensemble.actor.end",
                {
                    "qid": qid,
                    "index": index,
                    "error": run.error,
                    "answer_preview": (run.answer or "")[:160],
                    "cost": run.cost,
                },
            )
        )
        return run

    def _run_actors(self, queries: list[str], qid: str) -> list[ActorRun]:
        """Fan out one query per actor and collect their results."""
        actors: list[ActorRun] = []
        if self.parallel and len(queries) > 1:
            with ThreadPoolExecutor(max_workers=len(queries)) as pool:
                futures = {
                    pool.submit(self._run_one_actor, i, q, qid): i
                    for i, q in enumerate(queries)
                }
                for fut in as_completed(futures):
                    actors.append(fut.result())
            actors.sort(key=lambda a: a.index)
        else:
            for i, q in enumerate(queries):
                actors.append(self._run_one_actor(i, q, qid))
        return actors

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
                    "n_actors": self.n_actors,
                },
            )
        )

        # Ensemble-level cost accumulator. Covers rewriter / critic /
        # synthesizer calls; actor costs come back via AgentResult and
        # are merged into the grand total at the end.
        aux_cost = CostTracker()

        def _emit_aux(stage: str, info: dict) -> None:
            """Mirror sundae's ``llm.call`` shape for the aux pipeline
            calls so the same downstream sinks render them without a
            special case."""
            bus.emit(
                Event(
                    "llm.call",
                    {"caller": f"ensemble-{stage}", "qid": qid, **info},
                )
            )

        # ── Stage 1: rewrite ────────────────────────────────────────
        queries = rewrite_query(
            question=question,
            n=self.n_actors,
            router=self._router,
            model=self._resolve(self.rewriter_model),
            cost_tracker=aux_cost,
            emit_event=_emit_aux,
        )
        bus.emit(Event("ensemble.rewrites", {"qid": qid, "queries": queries}))

        # ── Stage 2: fan out sundae actors ──────────────────────────
        actors = self._run_actors(queries, qid=qid)

        # ── Stage 3: critique (agentic, code-verified, relative) ────
        crit = critique(
            question=question,
            actors=actors,
            router=self._router,
            model=self._resolve(self.critic_model),
            cost_tracker=aux_cost,
            emit_event=_emit_aux,
        )
        bus.emit(Event("ensemble.critique", {"qid": qid, "critique": crit}))

        # ── Stage 4: synthesize final answer ────────────────────────
        syn = synthesize(
            question=question,
            actors=actors,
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

        final_answer = syn.answer or _first_live_actor_answer(actors)

        # ── Cost rollup: actors + aux ───────────────────────────────
        actor_total = _sum_costs([a.cost for a in actors])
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
                    "n_actors": len(actors),
                    "n_errored": sum(1 for a in actors if a.error),
                    "total_cost": grand_total,
                },
            )
        )

        return AgentResult(
            answer=final_answer,
            metadata={
                "model": self._resolved_model,
                "queries": queries,
                "per_actor": [
                    {
                        "index": a.index,
                        "query": a.query,
                        "answer": a.answer,
                        "cost": a.cost,
                        "error": a.error,
                    }
                    for a in actors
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


def _sum_costs(costs: list[dict]) -> dict[str, float]:
    """Element-wise sum of cost dicts across actors.

    Cost summaries from :class:`CostTracker` are flat ``{field: number}``
    maps; non-numeric fields are skipped so model strings don't trip
    the accumulator.
    """
    total: dict[str, float] = {}
    for c in costs:
        for k, v in (c or {}).items():
            if isinstance(v, (int, float)):
                total[k] = total.get(k, 0.0) + float(v)
    if "total_cost" in total:
        total["total_cost"] = round(total["total_cost"], 6)
    return total


def _merge_cost_summaries(*summaries: dict) -> dict[str, float]:
    """Sum two or more ``CostTracker.summary()`` dicts into one grand total."""
    return _sum_costs(list(summaries))


def _first_live_actor_answer(actors: list[ActorRun]) -> str:
    """Fallback: take the first non-errored actor's answer, else a canned string.

    Used only when the synthesizer falls through without producing
    text. Keeps the ensemble from ever returning an empty
    ``AgentResult.answer``.
    """
    for a in actors:
        if a.answer and not a.error:
            return a.answer
    return "Insufficient evidence"
