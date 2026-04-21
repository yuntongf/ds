"""Synthesizer — collaborative combination of actor answers.

Single-shot: one LLM call, one action (``emit``), one final answer
composed from the actor outputs and the critic's assessment. No retry
loop, no dispatch, no debate — the synthesizer commits whatever
combined answer the evidence best supports.

The combination is *collaborative*: the synthesizer takes the union
of well-supported items across actors rather than picking one winner.
When actors disagree on a load-bearing value, the critic's
``inconsistencies`` (with verdicts from code verification where
available) guide which side to trust.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ds.agents.sundae_ensemble.critic import ActorRun


SYSTEM_PROMPT = """\
You are the SYNTHESIZER for an ensemble of research agents. The actors
answered the same question; the critic has scored them, flagged
failed verifications, and surfaced cross-actor contradictions. Your
job: commit the final answer by combining the best of every actor's
work.

## Combine — don't pick

Do NOT pick one actor's answer wholesale. Compose the final answer
from the union of what each actor's evidence chain actually supports:

- **Set answers** (list of N items): include any item that is
  well-supported by ANY actor's evidence, unless another actor's
  evidence clearly contradicts it with better sourcing. If actor A
  has {x, y} and actor B has {y, z} and both are clean, emit {x, y,
  z}. If actor C has {x, y, w} but w traces to an UNSOURCED /
  UNVERIFIABLE flag in the critic, drop w.
- **Single answers**: if actors agree, emit the agreed value. If
  they disagree, use the critic's ``inconsistencies`` list + the
  evidence chains to decide which actor's sourcing the answer
  actually supports. Commit — do not hedge or average numeric
  values.
- **Structured answers** (pairs, mappings): merge keys where actors
  agree; for disputed keys, prefer the best-supported value.

Treat the critic's ``concerns`` prefixes as veto signals: MISMATCH,
UNVERIFIABLE, UNSOURCED, UNSUPPORTED all mean "don't let this claim
drive the final answer." An actor with one bad claim isn't useless —
its OTHER well-supported claims can still contribute. Combine at the
claim level, not the actor level.

## Fallback

If no actor produced any defensible claim — all errored or all
hallucinated — emit ``Insufficient evidence``. This is a last resort;
prefer to commit to the best-supported answer you can extract even if
it's partial.

## Output format

Match the user's question format exactly:
- Lists: one item per line, no bullets or numbering.
- Numbers: the number. Units only if the question asked for them.
- Pairs: "Name, Value" per line.
- Use exact spellings from the source claims.

DO NOT include: "Based on my research…", methodology recaps,
verification matrices, tool-call citations, caveats, confidence
statements, or references to the critic or other actors. ONLY the
final answer.

## Output — ONLY a JSON object, no prose wrapper

{"answer": "final combined answer",
 "reasoning": "one sentence on how you combined the actors' outputs"}
"""


@dataclass
class SynthesisResult:
    """Output of the synthesizer — answer + short reasoning."""

    answer: str = ""
    reasoning: str = ""
    raw: dict = field(default_factory=dict)


def _strip_fences(text: str) -> str:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
    return cleaned


def _extract_json(text: str) -> dict:
    cleaned = _strip_fences(text)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        return {}
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return {}


def _format_actor_block(actor: ActorRun, trace_char_budget: int) -> str:
    trace = actor.store_projection_verbose or actor.store_projection or "(no evidence)"
    if len(trace) > trace_char_budget:
        trace = trace[:trace_char_budget] + "\n… [trace truncated]"
    err = f"\nERROR: {actor.error}" if actor.error else ""
    return (
        f"=== Actor {actor.index} ==={err}\n"
        f"Answer:\n{actor.answer or '(empty)'}\n\n"
        f"Evidence chain:\n{trace}\n"
    )


def _pick_fallback_answer(actors: list[ActorRun]) -> str:
    """Last-resort answer when the synthesizer JSON is junk.

    Take the first non-errored actor's answer, or "Insufficient
    evidence" if all failed. Keeps the ensemble from ever returning
    an empty ``AgentResult.answer``.
    """
    for a in actors:
        if a.answer and not a.error:
            return a.answer
    return "Insufficient evidence"


def synthesize(
    *,
    question: str,
    actors: list[ActorRun],
    critique: dict,
    router: Any,
    model: str,
    trace_char_budget: int = 5000,
    cost_tracker: Any = None,
    emit_event: Any = None,
) -> SynthesisResult:
    """Run one synthesizer LLM call and return the final answer.

    Single-shot: no retry, no dispatch. The synthesizer MUST commit;
    failures degrade to a best-effort fallback drawn from the actor
    pool rather than throwing.
    """
    if not actors:
        return SynthesisResult(answer="", reasoning="no actors")

    actor_blocks = [_format_actor_block(a, trace_char_budget) for a in actors]
    user_parts: list[str] = [
        f"Question:\n{question}",
        "",
        f"Critic assessment:\n{json.dumps(critique, indent=2)}",
        "",
        "Actor outputs:",
        *actor_blocks,
        "\nEmit the JSON object per the schema. Nothing else.",
    ]
    user_prompt = "\n".join(user_parts)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    try:
        resp = router.completion(
            model=model,
            messages=messages,
            timeout=180,
            stream=False,
        )
        if cost_tracker is not None:
            info = cost_tracker.record(resp, model)
            if emit_event is not None:
                emit_event("synthesizer", info)
        text = (resp.choices[0].message.content or "").strip()
    except Exception:  # noqa: BLE001
        return SynthesisResult(
            answer=_pick_fallback_answer(actors),
            reasoning="synthesizer LLM failed — fell back to first live actor's answer",
        )

    parsed = _extract_json(text)
    if not parsed:
        return SynthesisResult(
            answer=_pick_fallback_answer(actors),
            reasoning="synthesizer response was not valid JSON — fell back to first live actor's answer",
            raw={"text": text[:400]},
        )

    answer = str(parsed.get("answer") or "").strip()
    if not answer:
        answer = _pick_fallback_answer(actors)
    reasoning = str(parsed.get("reasoning") or "").strip()
    return SynthesisResult(answer=answer, reasoning=reasoning, raw=parsed)
