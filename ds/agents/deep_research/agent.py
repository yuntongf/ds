"""Adapter that exposes the orchestrator as a `ds.Agent`.

This is the integration point with the rest of `ds-bench`. Construct it with
already-wired components, or use `DeepResearchAgent.with_defaults()` to get a
ready-to-run instance using Anthropic + Gemini search.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from ds.agent import Agent, AgentResult

from .acquisition import (
    AcquisitionBackend,
    DefaultAcquisitionBackend,
    Extractor,
    Fetcher,
    HttpFetcher,
    LLMExtractor,
    MockSearchProvider,
    SearchProvider,
)
from .budget import Budget
from .llm import LLMClient, OpenAILLMClient
from .orchestrator import Orchestrator


@dataclass
class DeepResearchAgent(Agent):
    """LLM + acquisition + planning loop, wrapped as a ds.Agent.

    Parameters
    ----------
    llm        : the LLMClient used by every sub-component (planner, extractor,
                 init, synthesis). Pass an alternative to swap models.
    backend    : the AcquisitionBackend. Build via DefaultAcquisitionBackend(...)
                 or implement AcquisitionBackend directly.
    budget     : dollar cap per question.
    max_turns  : safety cap on planning iterations.
    log_events : if true, prints orchestrator events to stderr; useful for demos.
    """

    llm: LLMClient
    backend: AcquisitionBackend
    budget_per_question: float = 1.0
    max_turns: int = 8
    log_events: bool = False
    name: str = "deep-research"

    def __post_init__(self) -> None:
        self._orchestrator: Orchestrator | None = None

    def setup(self) -> None:
        self._orchestrator = Orchestrator(
            llm=self.llm,
            backend=self.backend,
            max_turns=self.max_turns,
            on_event=_print_event if self.log_events else None,
        )

    def answer(self, question: str, **_: Any) -> AgentResult:
        if self._orchestrator is None:
            self.setup()
        assert self._orchestrator is not None
        t0 = time.time()
        budget = Budget(initial=self.budget_per_question)
        result = self._orchestrator.run(question, budget)
        latency = time.time() - t0
        return AgentResult(
            answer=result.answer,
            metadata={
                "cost": result.cost,
                "turns": len(result.transcript),
                "terminated_reason": result.terminated_reason,
                "binding_count": len(result.bindings),
                "latency": latency,
            },
        )

    # --- Construction helpers --------------------------------------------

    @classmethod
    def with_defaults(
        cls,
        *,
        llm: LLMClient | None = None,
        search: SearchProvider | None = None,
        fetcher: Fetcher | None = None,
        extractor: Extractor | None = None,
        budget_per_question: float = 1.0,
        max_turns: int = 8,
        log_events: bool = False,
        openai_model: str = "gpt-4o-mini",
    ) -> "DeepResearchAgent":
        """Build with sensible defaults: OpenAI LLM + mock search + http fetch.

        For real-web research, pass a real `search` (e.g. GeminiSearchProvider).
        """
        llm = llm or OpenAILLMClient(model=openai_model)
        search = search or MockSearchProvider()
        fetcher = fetcher or HttpFetcher()
        extractor = extractor or LLMExtractor(llm=llm)
        backend = DefaultAcquisitionBackend(search=search, fetcher=fetcher, extractor=extractor)
        return cls(
            llm=llm,
            backend=backend,
            budget_per_question=budget_per_question,
            max_turns=max_turns,
            log_events=log_events,
        )


def _print_event(kind: str, payload: dict) -> None:
    import sys
    print(f"[deep-research] {kind}: {payload}", file=sys.stderr)
