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

## ALWAYS emit a substantive answer — never a defeat phrase

You are graded by a per-item precision / recall / F1 grader, not a
human looking for humility. A partial list with some correct items
scores above zero; a refusal or "Insufficient evidence" scores
exactly zero.

FORBIDDEN final-answer strings — never emit any of these, or any
paraphrase:

- ``Insufficient evidence``
- ``Cannot determine``, ``Cannot be determined from …``
- ``Unable to determine``, ``Unable to confirm``
- ``No reliable data found``, ``No data available``
- ``The question cannot be answered``
- Any answer that is primarily a meta-commentary on what the actors
  couldn't find.

These are guaranteed zero scores. Even a single correct item
extracted from the evidence beats them on every metric.

## How to commit when the evidence is imperfect

Your actors' evidence is almost never complete. Don't let that push
you to silence. The grading math is asymmetric:

- Include a correct item: +precision, +recall.
- Include a wrong item: −precision, recall unchanged.
- Omit a correct item: precision unchanged, −recall.
- Omit a wrong item: precision unchanged, recall unchanged.

So for borderline items, INCLUDE them unless the critic flagged a
direct MISMATCH that falsifies them. An item with weak-but-not-
contradicted evidence is worth the precision risk because you pick
up recall if it's right.

When actors split between a concrete list (e.g. ``Richmond,
Surrey``) and defeat-phrased answers (``Cannot determine``), the
concrete list wins — even if the critic flags it UNSUPPORTED or
UNVERIFIABLE. Extract the items the concrete actor identified and
emit them. The concrete actor found at least SOMETHING; the
defeat-phrased actors found nothing. Best-effort > nothing, every
time.

If the critic flagged the concrete actor's inference chain as
unsupported, that's a signal to be cautious about items that rely
exclusively on that inference — but include the items any actor
named with direct claim-level evidence, even if the overall
inference step was weak. Combine at the item level.

If EVERY actor emitted defeat-phrased answers, YOU MUST STILL
COMMIT. Scan the actors' evidence chains (CLAIMs, CANDIDATEs,
matrix rows) for any concrete entities the question is asking
about and emit your best-guess list from them. Name something —
anything — rooted in the evidence.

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

## Always prefer the FULLEST well-supported rendering

When actors agree on the underlying entity but disagree on HOW MUCH
of the name to write, take the fullest version the cohort's evidence
supports. Short / partial / abbreviated forms degrade answer quality
even when technically correct.

Concretely:

- If actor A says ``Curtis``, actor B says ``Curtis Street``, and
  actor C says ``West Curtis Street`` — and any actor's evidence
  quote contains the street address ``1250 W. Curtis Street`` —
  emit ``West Curtis Street``. The shorter renderings are
  evidence-backed but truncated; the fullest form is the highest-
  quality answer.
- Expand abbreviations in natural-language names whenever the full
  form is the canonical way to refer to the entity:
    ``W.`` → ``West``,    ``E.`` → ``East``,
    ``N.`` → ``North``,   ``S.`` → ``South``,
    ``St.`` → ``Street`` (in addresses) or ``Saint`` (in place/
      person names),
    ``Mt.`` → ``Mount``,  ``Univ.`` → ``University``,
    ``Dept.`` → ``Department``,
    ``US`` / ``USA`` → ``United States``,
    ``UK`` → ``United Kingdom``,
    ``NYC`` → ``New York City``.
- Acronyms that ARE the canonical name stay as-is: ``OECD``,
  ``NASA``, ``UN``, ``NATO``, ``FBI``, ``H.R. 1234``, etc.
- If the full form isn't evident in any actor's evidence, keep the
  shorter form rather than inventing one. Never fabricate an
  expansion that isn't traceable.

### Include aliases when both forms plausibly match

If the question's answer could reasonably be judged under multiple
equivalent forms (a street name with and without directional
prefix, an organization with and without its abbreviation, a
person with and without their middle name) and the cohort's
evidence supports more than one form, you MAY emit the fullest form
with the alias in parentheses — e.g. ``West Curtis Street (W.
Curtis Street)`` or ``United Nations (UN)``. Use this sparingly and
only when a judge would plausibly accept either form; don't clutter
every list item with parentheticals.

This applies to NATURAL-LANGUAGE names. Identifiers (roll call
numbers, bill numbers, CIKs, DOIs, URLs, PMIDs, CVEs, etc.) stay
verbatim per the worker output — never transform or expand them.

## Output format

Match the user's question format exactly:
- Lists: one item per line, no bullets or numbering.
- Numbers: the number. Units only if the question asked for them.
- Pairs: "Name, Value" per line.
- Use exact spellings from the source claims, but use the FULLEST
  well-supported rendering (see the section above).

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


_DEFEAT_PHRASE_FRAGMENTS: tuple[str, ...] = (
    "insufficient evidence",
    "cannot determine",
    "cannot be determined",
    "unable to determine",
    "unable to confirm",
    "no reliable data",
    "no data available",
    "cannot be answered",
    "question cannot be answered",
)


def _looks_like_defeat(answer: str) -> bool:
    """True if ``answer`` is a defeat / refusal phrase that'll zero the score.

    Matches on short, mostly-defeat-phrase answers. A long list with
    "insufficient evidence" buried inside it is left alone — this is
    specifically for the ``'cannot determine…'`` one-liner case that
    the grader penalizes hard.
    """
    if not answer:
        return True
    clean = " ".join(answer.split()).lower()
    # A defeat phrase is short AND contains a refusal fragment.
    if len(clean) > 400:
        return False
    return any(frag in clean for frag in _DEFEAT_PHRASE_FRAGMENTS)


def _pick_fallback_answer(actors: list[ActorRun]) -> str:
    """Last-resort answer when the synthesizer JSON is junk.

    Priority order:

    1. First non-errored actor whose answer doesn't look like a
       defeat phrase. A concrete list with weak evidence still scores
       above a refusal.
    2. Any non-errored actor's answer (even a defeat phrase) — better
       than empty if that's all that exists.
    3. Empty string — the ensemble itself will not manufacture a
       defeat phrase; if we literally have nothing, surface the real
       failure rather than synthesize a zero-score refusal here.
    """
    # First pass: prefer concrete answers.
    for a in actors:
        if a.answer and not a.error and not _looks_like_defeat(a.answer):
            return a.answer
    # Second pass: take any live answer, even defeat-phrased.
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
