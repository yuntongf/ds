"""Planner — expand a user query into N distinct research angles.

The planner does NOT answer the question. It only reframes it into
several standalone sub-queries that a downstream actor can take at
face value. The goal is breadth: each sub-query should cover a
different angle so that parallel research surfaces complementary
evidence rather than duplicating work.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ds.agents.sundae.core.cost import CostTracker
from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.pipeline._llm import call_llm, parse_json_obj


PLANNER_PROMPT = """\
You are the PLANNER stage of a multi-agent research pipeline.

Your job: take the user's question and produce N distinct sub-queries
that will each be dispatched to an independent research actor. The
actors run in parallel and do not see each other's work. Your
sub-queries determine the shape and breadth of the final answer.

## Goals

1. **Breadth, not redundancy.** Each sub-query must attack the
   question from a structurally different angle — a different source
   type, a different time window, a different sub-aspect, or a
   different logical decomposition. Do not rephrase the same search.
2. **Standalone.** Each sub-query is read by an actor with no other
   context. It must make sense on its own.
3. **Faithful.** Do not add constraints the user did not ask for. Do
   not narrow the question. Expanding an angle is fine; inventing
   new criteria is not.
4. **Actionable.** Each sub-query should be researchable. Prefer
   concrete entities, dates, jurisdictions, or data sources over
   abstract framings.

## Angle types (pick a mix — not all apply to every question)

- **Direct / primary-source** — "Find the authoritative source for X."
- **Contrasting view** — "What do critics / alternatives / opposing
  analyses say about X?"
- **Temporal** — "How has X changed over time / what is the current
  state / historical baseline?"
- **Quantitative** — "Numbers, rankings, measurements of X."
- **Contextual / causal** — "Why X / what led to X / mechanism of X."
- **Adjacent comparison** — "How does X compare to Y, a known
  reference point?"
- **Edge cases / exceptions** — "Where does the general claim about X
  break down?"

## Output

Return a JSON object with this exact shape::

    {
      "sub_queries": [
        {"query": "…", "angle": "primary-source | temporal | …",
         "why": "one sentence explaining the angle"},
        …
      ]
    }

Produce exactly N sub-queries. No extra keys. No prose outside JSON.
"""


@dataclass
class SubQuery:
    query: str
    angle: str = ""
    why: str = ""


class Planner:
    def __init__(
        self,
        *,
        router: Any,
        model: str,
        n_queries: int = 3,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        self.router = router
        self.model = model
        self.n_queries = max(1, int(n_queries))
        self.cost_tracker = cost_tracker

    def plan(self, question: str) -> list[SubQuery]:
        user = (
            f"User question:\n{question}\n\n"
            f"Produce exactly {self.n_queries} sub-queries."
        )
        bus.emit(Event("pipeline.plan.start", {"question": question[:200], "n": self.n_queries}))

        content = call_llm(
            router=self.router,
            model=self.model,
            system=PLANNER_PROMPT,
            user=user,
            caller="pipeline/planner",
            cost_tracker=self.cost_tracker,
            json_mode=True,
        )
        parsed = parse_json_obj(content)
        sub_queries = self._extract_sub_queries(parsed)

        if not sub_queries:
            # Fallback: return the original question unchanged so the
            # pipeline can still run a single actor.
            sub_queries = [SubQuery(query=question, angle="fallback", why="planner returned no parseable output")]

        bus.emit(
            Event(
                "pipeline.plan.end",
                {"count": len(sub_queries), "queries": [s.query[:160] for s in sub_queries]},
            )
        )
        return sub_queries[: self.n_queries]

    @staticmethod
    def _extract_sub_queries(parsed: dict | None) -> list[SubQuery]:
        if not parsed:
            return []
        raw = parsed.get("sub_queries") or parsed.get("queries") or []
        if not isinstance(raw, list):
            return []
        out: list[SubQuery] = []
        for item in raw:
            if isinstance(item, str):
                out.append(SubQuery(query=item.strip()))
            elif isinstance(item, dict):
                q = str(item.get("query") or "").strip()
                if not q:
                    continue
                out.append(
                    SubQuery(
                        query=q,
                        angle=str(item.get("angle") or ""),
                        why=str(item.get("why") or ""),
                    )
                )
        return out
