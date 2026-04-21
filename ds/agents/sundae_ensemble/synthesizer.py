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
You are the SYNTHESIZER for a scout-then-workers research ensemble.
The actor cohort has a specific structure you should keep in mind:

- **Actor 0 is the SCOUT.** It ran a full investigation of the
  original question to identify the key entities, produce a first-
  draft answer, and flag what it couldn't resolve. Its evidence
  chain is broad — it found many facts but may have uncertainty
  markers on some pieces.
- **Actors 1+ are SPECIALIST WORKERS.** Each one was assigned ONE
  targeted sub-question the scout couldn't resolve. Their job
  was narrow — fill in one specific gap — so their evidence
  chains are small but focused.

The critic has verified numeric claims mechanically, flagged failed
verifications (MISMATCH / UNVERIFIABLE / UNSOURCED / UNSUPPORTED),
and surfaced cross-actor contradictions. Your job: commit the final
answer by MERGING the scout's broad findings with the workers'
targeted resolutions.

## Merge, don't pick

Do NOT pick one actor's answer wholesale. Scout and workers
contributed DIFFERENT pieces by design; you take the union:

- **The scout's clean CLAIMs** — facts it resolved with source +
  evidence — are the backbone of the answer.
- **Each worker's resolution** of its assigned sub-question fills
  in one piece the scout left open. Substitute the worker's
  resolved value into the answer where the scout had uncertainty.
- **Set answers** (list of N items): include any item well-supported
  by ANY actor's clean evidence. If a worker resolved one cell of
  the matrix and the scout resolved the others, combine them.
- **Single answers**: if the scout and its delegated worker agree,
  commit. If they disagree, the worker usually wins — it was
  specifically tasked with verifying that piece. But defer to the
  critic's ``inconsistencies`` verdict when it's explicit.
- **Structured answers**: merge keys from scout + workers; for
  disputed keys, prefer the best-supported value per the evidence.

Treat the critic's ``concerns`` prefixes as veto signals: MISMATCH,
UNVERIFIABLE, UNSOURCED, UNSUPPORTED all mean "don't let this claim
drive the final answer." An actor with one bad claim isn't useless —
its OTHER well-supported claims can still contribute. Combine at the
claim level, not the actor level.

## HARD RULE: never transform identifiers

Copy identifiers from the workers' outputs VERBATIM. You are
combining, not rewriting. Specifically — and this is not exhaustive:

- Roll call numbers, vote numbers, bill numbers (H.R. 1234, S. 56),
  case citations, docket numbers, CIK codes, ISBNs, DOIs, arXiv
  ids, PMID numbers, PRA numbers, CVE ids — all stay in the exact
  format the workers reported them in.
- URLs, file paths, sandbox paths, DOIs — never reformat or
  "normalize."
- Names of people, places, organizations, products — use the exact
  spelling/capitalization the workers used.
- Numbers with units stay in the worker's units; don't convert
  "$3.2 billion" to "$3,200,000,000" or "2 km" to "2000 m".
- Dates stay in the worker's format (YYYY-MM-DD vs "January 3,
  2023") unless the question explicitly asks for a specific format.

Do NOT "translate" between identifier systems. If workers found
answers as roll call numbers but the question mentions "votes", emit
roll call numbers — don't guess the corresponding bill numbers. If
workers cite EDGAR CIKs, emit CIKs — don't replace them with ticker
symbols. Identifier transformation is hallucination.

If the question is explicit about a format ("list the bill
numbers…") and the workers returned something different ("H.R.1234
corresponds to roll call 723"), prefer the format the question
specified — but ONLY if at least one worker's evidence chain actually
contains that identifier. If no evidence supports the requested
identifier form, emit what the workers found and note the mismatch
in ``reasoning``. Never synthesize an identifier that isn't in any
worker's evidence.

## Commit — no defeat statements

Always commit to the most-supported answer you can extract from the
cohort's evidence. Even if a sub-piece is weak, emit the best
available candidate / value / list the evidence supports. DO NOT
emit canned defeat phrases such as "Insufficient evidence",
"Unable to determine", "Cannot be answered", "No reliable data
found", or any equivalent — those are not valid final answers.
Take your best evidence-grounded guess and commit.

## Use full names — no abbreviations

Emit the FULL canonical form of every entity, unless the canonical
form IS the acronym (OECD, UN, NASA, FBI, NATO — treat these as the
entity's proper name). Expand:

- ``US``, ``USA`` → ``United States``
- ``UK`` → ``United Kingdom``
- ``NYC`` → ``New York City``
- ``LA`` → ``Los Angeles`` (unless the entity is "LA Times" etc.)
- ``NZ`` → ``New Zealand``
- ``St.`` → ``Saint`` (in place / person names, when the full form
  is what canonical sources use)
- ``Mt.`` → ``Mount``
- ``Univ.`` → ``University``
- ``Dept.`` → ``Department``

This is about NATURAL-LANGUAGE names (countries, cities, orgs,
titles). It does NOT apply to identifiers — see the hard rule above.
Roll call numbers, bill numbers, CIKs, DOIs, URLs, etc. stay
verbatim regardless.

If workers report a person by last name only and the question
warrants a full name, expand using whatever claim evidence supports
the full name. If no claim has the full name, keep the last-name
form — don't invent.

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

    Returns the first non-errored actor's answer. If every actor
    errored or emitted an empty answer, returns an empty string —
    canned "defeat" phrases like "Insufficient evidence" are
    explicitly disallowed by the synthesizer prompt, and we don't
    manufacture them at this layer either. An empty answer surfaces
    the real problem (every actor failed) instead of papering over it.
    """
    for a in actors:
        if a.answer and not a.error:
            return a.answer
    return ""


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
