"""BaselineReActAgent — single-proposer ReAct baseline for leeuwen.

A deliberately minimal control loop: one LLM-driven ReAct loop per
question, the same tool surface leeuwen's proposer exposes — currently
``search``, ``fetch_extract``, ``python``, plus ``commit`` to finish —
no planner, no judge, no synthesizer, no DAG, no perturbations. Used as
the "no orchestration" control in eval comparisons against leeuwen.

The tool surface is inherited automatically from
:func:`ds.agents.leeuwen.proposer._tool_schemas` since this agent calls
``react_proposer`` directly: any tool added / removed there shows up
here without code changes. The verbatim hard-gate on ``commit``'s
``evidence_excerpt`` still applies — search snippets are seeded into
the evidence pool, so a single-loop agent can quote them just like a
leeuwen hop would.

The proposer is invoked with ``goal=None`` so it runs in whole-question
mode (``PROPOSER_SYSTEM`` in ``proposer.py``) — the same single-loop
behavior the LLM would have if leeuwen's planning + iteration layers
didn't exist. The cheap tier (``LEEUWEN_CHEAP_MODEL``) is the only one
used; mid / expensive aren't relevant here since there's no planner /
judge / synth call.

Cost accounting and log-file wiring mirror leeuwen so the runner's
``--log-dir`` flag produces a comparable ``events.jsonl`` for the
baseline run."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ds.agent import Agent, AgentResult
from ds.agents.dsql.cost import CostTracker
from ds.agents.dsql.primitives import Fetcher, SearchProvider
from ds.agents.leeuwen.budget import Budget
from ds.agents.leeuwen.llm import LiteLLMClient, LLMClient
from ds.agents.leeuwen.logger import (
    Logger,
    build_default_logger,
    current_proposer_id,
)
from ds.agents.leeuwen.primitives import PrimitiveSet
from ds.agents.leeuwen.proposer import current_budget, react_proposer


@dataclass
class BaselineReActAgent(Agent):
    """One LLM-driven ReAct loop per question, leeuwen's tool surface,
    cheap-tier model. Holds no DAG and no per-iteration state.

    Pass ``llm`` or ``primitives`` to wire mocks for tests; the bare
    constructor is production-ready when an OpenRouter / OpenAI key is
    set and the leeuwen tier env vars are configured."""

    name: str = "baseline-react"

    # Per-question budget. Each `answer()` call gets a fresh copy.
    proposer_budget: Budget = field(default_factory=Budget)
    proposer_tier: str = "cheap"

    # Wiring slots — leave any None and a sensible default is built.
    llm: LLMClient | None = None
    primitives: PrimitiveSet | None = None
    search: SearchProvider | None = None
    fetcher: Fetcher | None = None

    # Model overrides (used only when `llm` is not provided). Only the
    # cheap model matters for this agent; mid / expensive are passed
    # through so callers that already share env via ``LEEUWEN_*`` keep
    # working, but they're never read by the ReAct loop itself.
    cheap_model: str | None = None
    mid_model: str | None = None
    expensive_model: str | None = None

    # Telemetry — same shape as leeuwen so the runner's --log-dir hook
    # lands at `<log_dir>/events.jsonl` here too.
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
        # Token-budget bookkeeping, matching leeuwen's pattern: credit
        # prompt+completion (or `total_tokens` when present) against the
        # active proposer's `Budget`. Any LLM call outside a budget
        # scope (there shouldn't be any for this agent, but defensive)
        # is left uncounted.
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

        # Snapshot cost so `meta["cost"]` is per-question (the tracker
        # itself accumulates across questions on the same agent).
        cost_pre = (
            self._cost_tracker.summary()
            if self._cost_tracker is not None
            else None
        )

        t0 = time.time()
        self.logger.log("run.start", {"question": question})
        if self.on_event is not None:
            self.on_event("question.start", {"question": question})

        # Single ReAct loop: whole-question mode (no goal), cheap tier.
        # The proposer's @PROPOSER_SYSTEM tells the LLM to decompose
        # mentally and chain through search/fetch/extract/commit.
        trace = react_proposer(
            question,
            llm=self.llm,
            primitives=self.primitives,
            budget=self._budget_factory(),
            tier=self.proposer_tier,
            logger=self.logger,
            goal=None,
        )

        answer_text = trace.return_value or ""
        if not isinstance(answer_text, str):
            answer_text = str(answer_text)
        latency = time.time() - t0

        meta: dict[str, Any] = {
            "n_calls": len(trace.calls),
            "latency": latency,
        }
        if self._cost_tracker is not None and cost_pre is not None:
            cost_post = self._cost_tracker.summary()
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
            self.logger.log("cost.summary", meta["cost"])

        self.logger.log("run.end", {"answer": answer_text, "latency": latency})
        if self.on_event is not None:
            self.on_event(
                "question.end",
                {"answer": answer_text, "cost": meta.get("cost"), "latency": latency},
            )

        return AgentResult(answer=answer_text, metadata=meta)

    def teardown(self) -> None:
        if self.logger is not None:
            self.logger.close()
