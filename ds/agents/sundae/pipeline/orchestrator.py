"""Orchestrator — planner → parallel actors → critic → synthesizer.

This is the public entry point for the multi-agent sundae pipeline.
It implements :class:`ds.Agent` so ``ds-bench`` can run it alongside
other agents.

Call shape::

    user question
        │
        ▼
    Planner.plan(question)         → [SubQuery, …]
        │
        ▼
    ThreadPoolExecutor fans out    → each SundaeAgent.answer(sub.query)
        │
        ▼
    Critic.score(...) per actor    → [CriticScore, …]
        │
        ▼
    Synthesizer.synthesize(...)    → final text

Actors are instances of :class:`SundaeAgent` — one per sub-query.
They each own a fresh sandbox and run the normal tool loop.
Planner, critic, and synthesizer share one litellm router.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from ds.agent import Agent, AgentResult
from ds.agents.deep_research.acquisition import SearchProvider
from ds.agents.sundae.agent import SundaeAgent
from ds.agents.sundae.core.cost import CostTracker
from ds.agents.sundae.core.eventbus import Event, FileSink, bus
from ds.agents.sundae.core.llm import build_router, get_default_model, resolve_model
from ds.agents.sundae.core.sinks import StderrSink, TextFileSink
from ds.agents.sundae.pipeline.critic import Critic
from ds.agents.sundae.pipeline.planner import Planner, SubQuery
from ds.agents.sundae.pipeline.synthesizer import ScoredActor, Synthesizer


@dataclass
class SundaePipelineAgent(Agent):
    """Planner → parallel actors → critic → synthesizer."""

    # Model used for planner / critic / synthesizer LLM calls.
    model: str = "auto"
    # Model used for each actor — defaults to ``model`` when unset.
    actor_model: str | None = None

    # How many sub-queries the planner should emit (= number of actors).
    n_actors: int = 3
    # Max actors running in parallel. Lower if rate-limited.
    max_parallel_actors: int = 3

    # Per-actor ceilings. Actors are full SundaeAgents.
    actor_max_rounds: int = 80
    actor_max_parallel_tools: int = 10

    # Optional: restrict actor tools. Empty = all default tools.
    actor_tool_names: list[str] = field(default_factory=list)

    # Logging.
    log_events: bool = True
    log_dir: Any = None

    # Search provider propagated to actors (matches SundaeAgent API).
    search: SearchProvider | None = None

    name: str = "sundae-pipeline"

    _router: Any = field(default=None, init=False, repr=False)
    _stderr_sink: StderrSink | None = field(default=None, init=False, repr=False)
    _file_sinks: list = field(default_factory=list, init=False, repr=False)

    def setup(self) -> None:
        if self._router is None:
            self._router = build_router([self.model])
        if self.log_events and self._stderr_sink is None:
            self._stderr_sink = StderrSink()
            bus.add_sink(self._stderr_sink)
        if self.log_dir and not self._file_sinks:
            from pathlib import Path as _Path

            d = _Path(self.log_dir)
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
                        "model": self.model,
                        "actor_model": self.actor_model or self.model,
                        "n_actors": self.n_actors,
                        "max_parallel_actors": self.max_parallel_actors,
                        "log_dir": str(d),
                    },
                )
            )

    def answer(self, question: str, **kwargs: Any) -> AgentResult:
        if self._router is None:
            self.setup()
        assert self._router is not None

        qid = str(kwargs.get("qid", ""))
        bus.emit(Event("pipeline.question.start", {"qid": qid, "question": question}))

        planner_model = (
            resolve_model(self.model) if self.model != "auto" else get_default_model()
        )
        actor_model_spec = self.actor_model or self.model
        actor_model = (
            resolve_model(actor_model_spec)
            if actor_model_spec != "auto"
            else get_default_model()
        )

        cost = CostTracker()

        planner = Planner(
            router=self._router,
            model=planner_model,
            n_queries=self.n_actors,
            cost_tracker=cost,
        )
        critic = Critic(router=self._router, model=planner_model, cost_tracker=cost)
        synthesizer = Synthesizer(
            router=self._router, model=planner_model, cost_tracker=cost
        )

        sub_queries = planner.plan(question)
        actor_outputs = self._run_actors(sub_queries, qid=qid)

        scored: list[ScoredActor] = []
        for sub, actor_answer in zip(sub_queries, actor_outputs):
            ans_text = actor_answer.get("answer", "")
            score = critic.score(
                original_question=question,
                sub_query=sub.query,
                actor_answer=ans_text,
            )
            scored.append(
                ScoredActor(
                    sub_query=sub.query,
                    answer=ans_text,
                    score=score.as_dict(),
                )
            )

        final_text = synthesizer.synthesize(
            original_question=question, actors=scored
        )

        bus.emit(
            Event(
                "pipeline.question.end",
                {
                    "qid": qid,
                    "actors": len(scored),
                    "cost": cost.summary(),
                    "chars": len(final_text),
                },
            )
        )

        return AgentResult(
            answer=final_text,
            metadata={
                "pipeline": {
                    "sub_queries": [
                        {"query": s.query, "angle": s.angle, "why": s.why}
                        for s in sub_queries
                    ],
                    "actors": [
                        {
                            "sub_query": s.sub_query,
                            "answer": s.answer,
                            "score": s.score,
                        }
                        for s in scored
                    ],
                },
                "planner_model": planner_model,
                "actor_model": actor_model,
                "cost": cost.summary(),
            },
        )

    # ── Internals ─────────────────────────────────────────────────

    def _run_actors(
        self, sub_queries: list[SubQuery], *, qid: str
    ) -> list[dict]:
        """Dispatch one SundaeAgent per sub-query in parallel.

        Returns a list aligned with ``sub_queries``. Each entry is
        ``{"answer": str, "metadata": dict}``. Failures become an empty
        answer + an ``"error"`` field; synthesis can still run.
        """
        if not sub_queries:
            return []

        n = len(sub_queries)
        workers = max(1, min(self.max_parallel_actors, n))

        def run_one(index: int, sub: SubQuery) -> tuple[int, dict]:
            bus.emit(
                Event(
                    "pipeline.actor.start",
                    {"index": index, "sub_query": sub.query[:160], "angle": sub.angle},
                )
            )
            actor = SundaeAgent(
                model=self.actor_model or self.model,
                max_rounds=self.actor_max_rounds,
                max_parallel_tools=self.actor_max_parallel_tools,
                tool_names=list(self.actor_tool_names),
                log_events=False,  # orchestrator owns the stderr sink
                cleanup_sandbox=True,
                search=self.search,
                name=f"sundae-actor-{index}",
            )
            try:
                actor.setup()
                result = actor.answer(sub.query, qid=f"{qid}:{index}")
                payload = {
                    "answer": result.answer or "",
                    "metadata": result.metadata or {},
                }
            except Exception as e:  # noqa: BLE001
                payload = {
                    "answer": "",
                    "metadata": {},
                    "error": f"{type(e).__name__}: {e}",
                }
            finally:
                try:
                    actor.teardown()
                except Exception:  # noqa: BLE001
                    pass
            bus.emit(
                Event(
                    "pipeline.actor.end",
                    {
                        "index": index,
                        "chars": len(payload.get("answer") or ""),
                        "error": payload.get("error", ""),
                    },
                )
            )
            return index, payload

        results: list[dict | None] = [None] * n
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(run_one, i, sub) for i, sub in enumerate(sub_queries)
            ]
            for fut in as_completed(futures):
                idx, payload = fut.result()
                results[idx] = payload

        return [r or {"answer": "", "metadata": {}} for r in results]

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
