"""Agentic critic — evaluates actor runs by actually running code.

Ordinary LLM critics eyeball the evidence and hand-wave about whether
numbers "look plausible." This critic runs a real ``agentic_loop``
with ``python_exec`` and ``bash_exec`` available, so it can:

- **Mechanically verify numeric claims**: recompute deltas, sums,
  threshold checks, unit conversions from the raw evidence quotes.
- **Investigate disagreements**: when two actors report different
  values for the same fact, fetch-free inspection via ``python_exec``
  against the claim text can often identify which one was transcribed
  correctly (or if both are wrong in different ways).
- **Score relatively**: the final JSON must rank the actors against
  each other on the 0-10 scale — the strongest actor anchors near the
  top of the scale, the weakest near the bottom, gaps reflecting
  actual differences in evidence quality.

Output contract matches the prior LLM-only critic exactly:

    {
      "per_actor": [{"index": N, "score": X, "strengths": "...", "concerns": "..."}],
      "inconsistencies": ["..."],
      "recommendation": "..."
    }

Downstream synthesizer/orchestrator code stays unchanged.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ds.agents.sundae.core.cost import CostTracker
from ds.agents.sundae.core.loop import agentic_loop
from ds.agents.sundae.core.tool import registry as _global_registry
from ds.agents.sundae.sandbox import Sandbox


SYSTEM_PROMPT = """\
You are a CRITIC evaluating a scout-then-workers research cohort.
Actor 0 is the SCOUT (ran a broad investigation on the full
question); actors 1+ are SPECIALIST WORKERS (each assigned one
targeted sub-question the scout couldn't resolve). Their evidence
chains differ in SHAPE — the scout's is broad, workers' are narrow
and focused — so don't penalize workers for having small matrices
or few claims.

You have two compute tools: ``python_exec`` and ``bash_exec``. USE
them. This is a mechanical verification pass, not an eyeballing
exercise.

## Mandatory verification steps

Before scoring, you MUST:

1. **Numeric verification.** For every numeric claim that bears on an
   answer (deltas, sums, thresholds, percentages), extract the raw
   evidence strings from the verbose projection and recompute the
   value with ``python_exec``. A claim that reports "19.2%" whose
   evidence quote actually shows "19%" is a transcription error the
   critic must catch.

2. **Cross-actor disagreement investigation.** When two actors
   disagree on a value, do NOT average their scores and move on.
   Instead: line up their evidence strings side by side in
   ``python_exec``, identify which one's source the evidence actually
   supports, and score the two actors asymmetrically based on which
   one got it right. Emit an entry in ``inconsistencies`` naming the
   claim, the two values, and (if determinable) which is correct.

3. **Source traceability.** If an actor's CLAIM has no ``source`` or
   no ``evidence`` quote, treat it as unverifiable. That alone drops
   the score to 3 or below.

4. **Entailment check.** Does the actor's final answer actually
   follow from its stated claims and inferences? An actor that
   fetched the right data but answered differently from its own
   matrix is giving an unsupported answer — a severe concern.

## Scoring — RELATIVE to the cohort, 0-10 scale

Scores must rank the actors against each other, not be hung on
absolute anchors. After verification:

- The **best actor in the cohort** anchors near the top of the band
  its evidence quality supports (strong evidence → ~8-9, mediocre
  evidence → ~6).
- The **worst actor** anchors noticeably lower — at least ~2 points
  below the best if their work is weaker, more if they hallucinated.
- Equal-quality actors get equal scores; do not invent gaps that
  aren't there.

Ceiling guidance: if the best actor's evidence has a verified gap or
unverified claim, the cap for the cohort is ~7. Reserve 8+ for
answers that survive mechanical recomputation with no issues.

Floor guidance: hallucinated / unsourced / wrong-answer actors get
≤3. Mid-band (4-6) is for partial-but-plausible.

## Working style

- Emit ``python_exec`` scripts that print verification verdicts —
  ``MISMATCH: …`` when you find a transcription / arithmetic / source
  error, ``UNVERIFIABLE: …`` when evidence is missing. Do NOT print
  "VERIFIED: …" lines; successful verifications belong in your head,
  not the output.
- Don't fetch anything — you have no fetch tool. If an actor's
  evidence is missing a field you'd need to verify, that's an
  information gap you score against them, not a signal to search.
- When you've finished verifying, stop calling tools and emit the
  final JSON. Nothing else.

## Output format — ONLY a JSON object, no prose wrapper

Do NOT include a ``recommendation`` field — the synthesizer makes
that call, not you. Do NOT include successful verifications — you
already filtered them out. ``concerns`` is the ONLY place you report
verification findings, and it lists only FAILURES (mismatches,
unverifiable claims, entailment gaps, unsourced facts).

Include each actor's final ``answer`` verbatim so the output of this
pass is standalone — downstream readers and the synthesizer see the
full picture (score + answer + strengths + concerns) in one block.

{
  "per_actor": [
    {
      "index": 0,
      "answer": "verbatim copy of the actor's final answer text",
      "score": 0-10,
      "strengths": "what this actor got right — kept brief",
      "concerns": "FAILED verifications only. Each failure on its own
                    line with a MISMATCH / UNVERIFIABLE / UNSOURCED /
                    UNSUPPORTED prefix. Empty string is valid when
                    nothing failed."
    }
  ],
  "inconsistencies": [
    "short description of each cross-actor disagreement, with your
     verdict on which (if either) is correct"
  ]
}
"""


@dataclass
class ActorRun:
    """One completed sundae actor in the ensemble.

    ``store_projection`` is the compact working-memory block (claims +
    matrix + eliminations — no source URLs, no evidence quotes).
    ``store_projection_verbose`` is the full evidence chain with
    sources, evidence quotes, rules, and parent claim ids. The critic
    and synthesizer read ``_verbose`` so they can mechanically verify
    that the stated answer actually derives from what the actor
    fetched.
    """

    index: int
    query: str
    answer: str
    store_projection: str
    cost: dict[str, Any]
    error: str = ""
    store_projection_verbose: str = ""


# ── JSON extraction helpers ────────────────────────────────────────────


def _strip_json_fences(text: str) -> str:
    if not text:
        return ""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
    return cleaned


def _extract_json_object(text: str) -> dict:
    cleaned = _strip_json_fences(text)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        return {}
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return {}


# ── Score hygiene ──────────────────────────────────────────────────────


def _clamp_scores(critique: dict) -> None:
    """Clamp per-actor scores to ``[0, 10]`` and coerce to float.

    Defensive: the LLM occasionally emits 15 or "N/A" or a negative.
    Downstream math assumes clean in-range numerics.
    """
    for row in critique.get("per_actor", []) or []:
        try:
            s = float(row.get("score"))
        except (TypeError, ValueError):
            s = 0.0
        if s != s:  # NaN guard
            s = 0.0
        row["score"] = max(0.0, min(10.0, s))


def _fallback_critique(actors: list[ActorRun]) -> dict:
    """Minimal critique used when the critic agent fails outright.

    Every live actor gets a uniform mid score so the synthesizer can
    still proceed. Better than aborting over a transient hiccup. The
    actor's answer is preserved so downstream readers + the
    synthesizer still see the full picture.
    """
    per_actor = []
    for a in actors:
        if a.error:
            per_actor.append(
                {
                    "index": a.index,
                    "answer": a.answer or "",
                    "score": 0.0,
                    "strengths": "",
                    "concerns": f"UNSUPPORTED: actor errored: {a.error}",
                }
            )
        else:
            per_actor.append(
                {
                    "index": a.index,
                    "answer": a.answer or "",
                    "score": 5.0,
                    "strengths": "",
                    "concerns": "UNVERIFIABLE: critic unavailable — uniform score",
                }
            )
    return {
        "per_actor": per_actor,
        "inconsistencies": [],
    }


def _sanitize_critique(critique: dict, actors: list[ActorRun]) -> None:
    """Strip fields the critic shouldn't emit and normalize the shape.

    - Drops any ``recommendation`` key (synthesizer's call, not critic's).
    - Drops any ``verification`` key from per-actor rows (successes are
      not reported; failures go in ``concerns``).
    - Backfills ``answer`` on each per-actor row from the matching
      :class:`ActorRun` if the critic forgot to include it. The field
      is part of the documented output contract, so downstream readers
      shouldn't have to defensively check for its absence.
    - Ensures ``inconsistencies`` exists as a list.

    Defensive against prompt drift: if the critic LLM slips a
    recommendation in anyway, we quietly strip it rather than warn.
    """
    critique.pop("recommendation", None)
    actors_by_idx = {a.index: a for a in actors}
    for row in critique.get("per_actor", []) or []:
        row.pop("verification", None)
        # Backfill answer if missing or non-string.
        current = row.get("answer")
        if not isinstance(current, str) or not current.strip():
            try:
                idx = int(row.get("index"))
            except (TypeError, ValueError):
                idx = None
            actor = actors_by_idx.get(idx) if idx is not None else None
            row["answer"] = actor.answer if actor else ""
    critique.setdefault("inconsistencies", [])


# ── Actor-block formatter for the critic prompt ────────────────────────


def _format_actor_block(actor: ActorRun, trace_char_budget: int) -> str:
    """Build the per-actor context block the critic sees.

    Includes the *verbose* projection (source URLs, evidence quotes,
    rules, parents) so the critic can recompute numbers from the
    literal evidence text via ``python_exec`` without needing any
    retrieval tool of its own.
    """
    trace = actor.store_projection_verbose or actor.store_projection or "(no evidence)"
    if len(trace) > trace_char_budget:
        trace = trace[:trace_char_budget] + "\n… [trace truncated]"
    err = f"\nERROR: {actor.error}" if actor.error else ""
    return (
        f"=== Actor {actor.index} ==={err}\n"
        f"Query: {actor.query}\n\n"
        f"Answer:\n{actor.answer or '(empty)'}\n\n"
        f"Evidence chain (verbose):\n{trace}\n"
    )


# ── Main entry point ───────────────────────────────────────────────────


def critique(
    *,
    question: str,
    actors: list[ActorRun],
    router: Any,
    model: str,
    trace_char_budget: int = 8000,
    cost_tracker: Any = None,
    emit_event: Any = None,
    max_rounds: int = 12,
) -> dict:
    """Run an agentic critic pass over the actor runs.

    Returns the standard critique JSON (``per_actor`` / ``inconsistencies``).
    Spins up a small sandbox + calls ``agentic_loop`` with
    ``python_exec`` + ``bash_exec`` in scope so the critic can verify
    numerics mechanically.
    """
    if not actors:
        return {"per_actor": [], "inconsistencies": []}

    blocks = [_format_actor_block(a, trace_char_budget) for a in actors]
    user_prompt = (
        f"Original question:\n{question}\n\n"
        + f"{len(actors)} actors ran. Verify their work with "
        f"``python_exec``, investigate any cross-actor disagreements, "
        f"then emit the final JSON per the schema.\n\n"
        + "\n".join(blocks)
    )

    # Spin up a minimal critic sandbox so python_exec / bash_exec have
    # a cwd to work from. The critic never touches the actors' sandboxes.
    sandbox = Sandbox(cleanup_on_close=True)
    local_cost = CostTracker()

    # Restrict the critic's toolset to compute only. No fetch/search/
    # download — the critic scores what the actors gathered; it's not
    # re-doing retrieval.
    critic_tool_names = ["python_exec", "bash_exec"]
    try:
        schemas = _global_registry.get_schemas(critic_tool_names)
    except Exception:  # noqa: BLE001
        schemas = _global_registry.get_schemas(["python_exec"])

    tool_extras = {
        "_sandbox": sandbox,
        "_router": router,
        "_registry": _global_registry,
        "_model": model,
        "_subagent_model": "",
        "_cost_tracker": local_cost,
    }
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    try:
        final_text = agentic_loop(
            router=router,
            registry=_global_registry,
            messages=messages,
            tool_schemas=schemas,
            tool_extras=tool_extras,
            max_rounds=max_rounds,
            model=model,
            caller="ensemble-critic",
            cost_tracker=local_cost,
            max_parallel_tools=4,
            store=None,  # no semantic store — the critic doesn't emit directives
        )
    except Exception:  # noqa: BLE001
        sandbox.close()
        return _fallback_critique(actors)
    finally:
        try:
            sandbox.close()
        except Exception:  # noqa: BLE001
            pass

    # Fold the critic's token/cost accounting into the caller's tracker
    # so the ensemble's grand total is correct. We tally once under a
    # single "ensemble-critic" caller regardless of how many LLM turns
    # the agentic loop took.
    if cost_tracker is not None and local_cost.call_count > 0:
        summary = local_cost.summary()
        # Fold accumulated critic usage into the caller's tracker by
        # adjusting its scalar counters directly; no recorded-response
        # object exists at this layer.
        cost_tracker.prompt_tokens += summary["prompt_tokens"]
        cost_tracker.completion_tokens += summary["completion_tokens"]
        cost_tracker.total_tokens += summary["total_tokens"]
        cost_tracker.total_cost += summary["total_cost"]
        cost_tracker.call_count += summary["calls"]
        if emit_event is not None:
            emit_event(
                "critic",
                {
                    "model": model,
                    "prompt_tokens": summary["prompt_tokens"],
                    "completion_tokens": summary["completion_tokens"],
                    "total_tokens": summary["total_tokens"],
                    "cost": round(summary["total_cost"], 6),
                    "call_number": cost_tracker.call_count,
                    "agentic_turns": summary["calls"],
                },
            )

    parsed = _extract_json_object(final_text or "")
    if not parsed or "per_actor" not in parsed:
        return _fallback_critique(actors)
    _sanitize_critique(parsed, actors)
    _clamp_scores(parsed)
    return parsed
