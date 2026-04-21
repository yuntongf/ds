"""Critic — score one actor's result along several dimensions.

The critic runs once per actor. It sees the ORIGINAL question, the
SUB-QUERY the actor was given, and the actor's ANSWER, and returns a
structured score. It does not see the other actors' work — scoring is
independent so synthesis can use the scores as weights rather than a
ranking.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ds.agents.sundae.core.cost import CostTracker
from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.pipeline._llm import call_llm, parse_json_obj


CRITIC_PROMPT = """\
You are the CRITIC stage of a multi-agent research pipeline.

An actor agent was dispatched to research a SUB-QUERY derived from
the user's ORIGINAL QUESTION. You now see:

1. The original user question.
2. The sub-query the actor worked on.
3. The actor's final answer.

Your job is to score the actor's answer on four dimensions, each
0.0-1.0, plus a short qualitative note. Be honest — this score will
weight the answer in downstream synthesis.

## Dimensions

- **relevance**: How well does the answer address the SUB-QUERY AND
  contribute to answering the ORIGINAL question? An answer that
  solves a different problem scores low here even if it is otherwise
  excellent.
- **source_quality**: Do specific, citeable sources appear in the
  answer? Are they authoritative (primary, named, dated) or vague
  ("according to some reports…")? Unsupported assertions score low.
- **completeness**: Does the answer cover the sub-query fully, or
  does it stop partway? Known gaps explicitly acknowledged by the
  actor are better than silent ones.
- **factual_confidence**: Based on internal consistency, specificity,
  and whether the answer contains hedging/uncertainty language, how
  likely is the answer to be correct? A confident-but-unsupported
  answer should NOT score high here — support matters.

## Output

Return a JSON object with this exact shape::

    {
      "relevance": 0.0,
      "source_quality": 0.0,
      "completeness": 0.0,
      "factual_confidence": 0.0,
      "overall": 0.0,
      "strengths": "one sentence",
      "weaknesses": "one sentence",
      "trust": "high | medium | low"
    }

``overall`` is YOUR weighted aggregate — not a mechanical average.
Weight the dimensions by what matters most for THIS question. No
prose outside JSON.
"""


@dataclass
class CriticScore:
    relevance: float = 0.0
    source_quality: float = 0.0
    completeness: float = 0.0
    factual_confidence: float = 0.0
    overall: float = 0.0
    strengths: str = ""
    weaknesses: str = ""
    trust: str = ""
    raw: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "relevance": self.relevance,
            "source_quality": self.source_quality,
            "completeness": self.completeness,
            "factual_confidence": self.factual_confidence,
            "overall": self.overall,
            "strengths": self.strengths,
            "weaknesses": self.weaknesses,
            "trust": self.trust,
        }


class Critic:
    def __init__(
        self,
        *,
        router: Any,
        model: str,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        self.router = router
        self.model = model
        self.cost_tracker = cost_tracker

    def score(
        self,
        *,
        original_question: str,
        sub_query: str,
        actor_answer: str,
    ) -> CriticScore:
        user = (
            f"ORIGINAL QUESTION:\n{original_question}\n\n"
            f"SUB-QUERY GIVEN TO ACTOR:\n{sub_query}\n\n"
            f"ACTOR ANSWER:\n{actor_answer}\n"
        )
        bus.emit(Event("pipeline.critic.start", {"sub_query": sub_query[:160]}))

        content = call_llm(
            router=self.router,
            model=self.model,
            system=CRITIC_PROMPT,
            user=user,
            caller="pipeline/critic",
            cost_tracker=self.cost_tracker,
            json_mode=True,
        )
        parsed = parse_json_obj(content) or {}
        score = self._to_score(parsed)
        bus.emit(
            Event(
                "pipeline.critic.end",
                {"overall": score.overall, "trust": score.trust},
            )
        )
        return score

    @staticmethod
    def _to_score(parsed: dict) -> CriticScore:
        def _f(key: str) -> float:
            try:
                v = float(parsed.get(key, 0.0) or 0.0)
            except (TypeError, ValueError):
                return 0.0
            return max(0.0, min(1.0, v))

        return CriticScore(
            relevance=_f("relevance"),
            source_quality=_f("source_quality"),
            completeness=_f("completeness"),
            factual_confidence=_f("factual_confidence"),
            overall=_f("overall"),
            strengths=str(parsed.get("strengths") or ""),
            weaknesses=str(parsed.get("weaknesses") or ""),
            trust=str(parsed.get("trust") or ""),
            raw=parsed,
        )
