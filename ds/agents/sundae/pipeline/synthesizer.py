"""Synthesizer — merge scored actor results into a final answer.

Unlike planner/critic, the synthesizer emits free text, not JSON.
It gets the original user question and every actor's (sub-query,
answer, score) tuple, and is expected to produce the final response
in whatever format the user asked for.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ds.agents.sundae.core.cost import CostTracker
from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.pipeline._llm import call_llm


SYNTHESIZER_PROMPT = """\
You are the SYNTHESIZER stage of a multi-agent research pipeline.

Several actor agents worked in parallel, each on a sub-query derived
from the user's original question. A critic has scored each actor's
answer along four dimensions (relevance, source_quality,
completeness, factual_confidence, 0-1 each) plus an overall score
and a trust label (high/medium/low).

You now have to produce the FINAL answer to the user's ORIGINAL
question.

## Rules

1. Answer the ORIGINAL question. Not any individual sub-query.
2. Weight by the critic's scores. Prefer evidence from high-trust
   actors. When sources conflict, lean toward the higher-scored one
   but call out the conflict if the low-scoring one has specific
   evidence that disputes it.
3. Reconcile, don't average. If actors disagree on a fact, pick the
   better-supported one — do not invent a compromise number.
4. Do not claim anything that no actor actually said. Missing is
   missing. If the actors collectively couldn't answer, say so in one
   line — no apology, no methodology recap.
5. Do not include: "Based on my research…", tool-call citations,
   agent names, score breakdowns, or meta-commentary about the
   pipeline. The user sees only the final answer.

## Format

Match the format the user's question calls for:
- Lists: one item per line, no bullets or numbering.
- Numbers: the number. Units only if asked.
- Pairs: "Name, Value" per line.
- Otherwise: concise prose.

Use exact spellings from the source material.
"""


@dataclass
class ScoredActor:
    sub_query: str
    answer: str
    score: dict


class Synthesizer:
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

    def synthesize(
        self,
        *,
        original_question: str,
        actors: list[ScoredActor],
    ) -> str:
        blocks = []
        for i, a in enumerate(actors, start=1):
            blocks.append(
                f"--- ACTOR {i} ---\n"
                f"sub-query: {a.sub_query}\n"
                f"critic score: {json.dumps(a.score, ensure_ascii=False)}\n"
                f"answer:\n{a.answer}\n"
            )
        user = (
            f"ORIGINAL QUESTION:\n{original_question}\n\n"
            + "\n".join(blocks)
            + "\nWrite the final answer now."
        )

        bus.emit(
            Event(
                "pipeline.synth.start",
                {"actors": len(actors), "question": original_question[:200]},
            )
        )
        content = call_llm(
            router=self.router,
            model=self.model,
            system=SYNTHESIZER_PROMPT,
            user=user,
            caller="pipeline/synthesizer",
            cost_tracker=self.cost_tracker,
            json_mode=False,
            timeout=180,
        )
        bus.emit(Event("pipeline.synth.end", {"chars": len(content)}))
        return (content or "").strip()
