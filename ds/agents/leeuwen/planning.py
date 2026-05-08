"""Planning layer: perturb the question + decompose each variant into ordered hops.

For each perturbation (one per system-prompt hint), a mid-tier LLM call
breaks the question into a list of ordered sub-questions (``Hop``s).
Same ``order`` runs in parallel; different orders run sequentially.

The decomposer enforces a JSON-object schema by post-hoc validation
(matches the rest of leeuwen — no per-field schema in the LiteLLM call).
On invalid output it re-prompts with the previous error string,
matching ``dsql/code_generator.py``'s correction-feedback pattern. No
fallback to a single-hop plan: the planner must succeed within
``max_retries + 1`` attempts or it raises ``PlanError``.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

from .llm import LLMClient, message_text
from .logger import Logger, NullLogger


@dataclass(frozen=True)
class Hop:
    order: int  # 0-indexed; ties = parallel within a perturbation
    goal: str  # natural-language sub-question


@dataclass(frozen=True)
class Plan:
    perturbation_id: int
    hint: str
    hops: tuple[Hop, ...]


@dataclass(frozen=True)
class Job:
    perturbation_id: int
    order: int
    goal: str
    hint: str


class PlanError(Exception):
    """Raised when the decomposer can't produce a valid plan after retries.

    The user opted for a hard failure (no fallback to single-hop) — the
    intuition is that with a mid-tier model, repeated failure means the
    question is genuinely unanswerable in the requested decomposed form,
    not that the model needs another nudge."""


class PlanParseError(Exception):
    """Validation error from ``_parse_hops``; carried into the next
    correction prompt as ``last_error`` so the model can see what was
    wrong with its previous attempt."""


# ── Decomposer ──────────────────────────────────────────────────────────


_DECOMPOSER_SYSTEM = """\
You are a planning assistant. Break the user's QUESTION into a small \
ordered list of sub-questions ("hops"). Each hop will be answered by a \
research agent that sees the answers of all hops with strictly lower \
`order` as upstream context.

== ORDER SEMANTICS ==
- Hops with the SAME `order` run in PARALLEL — they MUST NOT depend on \
each other's answers.
- Hops with DIFFERENT orders run SEQUENTIALLY: a hop at order N sees \
the resolved answers of every hop with order < N before it runs.
- Maximum {max_hops} hops total. Use as few as possible. Single-hop \
questions get exactly one hop at order=0.

== HOP OPS (each hop performs ONE op) ==
Adapted from dsql's Decomposer. Pick the right op for each hop, then \
phrase the `goal` accordingly.

| Op | Does | When to emit a hop for it |
|---|---|---|
| SELECT | Resolve an entity / set from a description | Yes, separate hop |
| PROJECT | Look up attribute Y of a known entity X | Yes; chains on a prior hop's answer via upstream context |
| FILTER | Narrow a set by a predicate that needs a lookup | Yes, separate hop |
| GROUP | Per-item lookup over a known list | ONE joint hop if a single index / ranking / leaderboard / official table covers the whole set; per-item fan-out (parallel hops at the same order) only as a fallback |
| AGGREGATE | Count / sum / min / max over a set | Yes, single hop. Don't decompose into per-item hops when the set is unknown |
| UNION | Combine bound values into a list | NO hop — pure composition. The synthesizer handles this. |
| ARITHMETIC / COMPARE | Math, ranking | NO hop — the synthesizer applies arithmetic over hop answers |

== DECOMPOSITION RULES ==

1. **One op per hop.** Never combine "find X then also find Y" in one goal.
2. **State the return shape in every goal.** Scalar / list of N / format / type. Example: "Return scalar: name only." or "Return list of 5 scalars: country names."
3. **Carry constraints verbatim from the user's question into each hop.** Proper nouns, years, units, qualifiers, named sources — copy them, don't paraphrase. Reference upstream answers in the prose of your hop's goal (e.g. "for the band identified above, return its drummer").
4. **Skip SELECT when the entity is already named in the question.** "Who was Obama's first VP" needs no SELECT — start with PROJECT.
5. **Joint-source GROUP beats per-item fan-out.** Before emitting one hop per item, ask: is there a single index / ranking / league-table / leaderboard / official-statistics page that covers the whole set with the attribute I need? If yes, emit ONE hop whose goal is to fetch that joint page and extract every item's value at once. Per-item fan-out is where most retrieval failures originate.
6. **No ARITHMETIC / UNION / COMPARE hops.** Those are composition over already-resolved values; the synthesizer applies them after all hops complete. Don't waste a hop on `larger of X and Y` — emit one hop for X, one for Y, and let the synth pick.
7. **Same `order` for genuinely parallel hops.** If two PROJECTs both need a known entity that's already in the question (no chain), emit them at the same order so they run in parallel.
8. **Increment `order` only when there's a real dependency.** A hop that needs a prior hop's answer goes at a strictly higher order. A hop that doesn't, doesn't.

== PERSPECTIVE ==
You'll receive a structured hint shaped as:
  [anchor=X, direction=Y, skepticism=W]
  <one-sentence research strategy>

(Or, on iteration-1 fallback, just a plain phrase.) When the structured \
form is present, use the axes to shape the decomposition. Source choice \
is INTENTIONALLY not an axis — leave that to the research agent. Don't \
pin a particular source type in the hop goals.

- **anchor** — which slot to resolve first
  * `primary_entity`        → emit a SELECT hop on the main subject first.
  * `secondary_entity`      → emit a SELECT on the secondary subject first \
                              (the qualifier, the person/place named alongside).
  * `distinguishing_metric` → start with the year / number / qualifier; \
                              the entity is derived from it.
  * `answer_shape`          → start with a fetch-anchored hop targeting \
                              the source whose native FORMAT contains the \
                              answer (table, index, ranked list). The \
                              kind of source is the agent's call.
- **direction**
  * `forward`  → anchor → fact, chained PROJECTs.
  * `backward` → start with a hop that fetches the canonical source whose \
                 native shape is the answer's shape; extract from that \
                 single page.
- **skepticism**
  * `trust`       → use distinctive phrases as proper nouns; the SELECT \
                    keeps the literal phrase.
  * `interrogate` → distinctive phrases may be paraphrase, not named \
                    entities; emit a SELECT that derives the entity from \
                    DESCRIPTIVE features (the underlying property, the \
                    year, the awarding body) rather than keyword-matching \
                    the phrase. Add a sub-step that disambiguates if needed.

THE HINT:
{hint}

== OUTPUT ==
Return STRICT JSON in this shape — nothing else, no prose, no fences:
{{"hops": [{{"order": 0, "goal": "..."}}, {{"order": 1, "goal": "..."}}]}}

Examples (illustrative, not for the current question):
- Linear chain (SELECT → PROJECT → PROJECT):
  {{"hops": [
    {{"order": 0, "goal": "SELECT: identify the band that won the 2006 Phoenix New Times Best Local Band award. Return scalar: band name only."}},
    {{"order": 1, "goal": "PROJECT: for the band identified above, return the name of its drummer between 2016 and 2021. Return scalar: name only."}},
    {{"order": 2, "goal": "PROJECT: for the drummer identified above, return their three most-streamed TikTok songs. Return list of 3 scalars: song titles only."}}
  ]}}

- Parallel PROJECTs over a question-named entity:
  {{"hops": [
    {{"order": 0, "goal": "PROJECT: return the area of Iceland in square kilometers. Return scalar: number with units."}},
    {{"order": 0, "goal": "PROJECT: return the population of Iceland as of 2024. Return scalar: number with units."}}
  ]}}
"""


def _format_prior_plans(prior_plans: list["Plan"]) -> str:
    """Render previously-tried plans for the decomposer's anti-context
    block. The decomposer is told these failed to produce a confident
    answer and asked to take a structurally different angle."""
    if not prior_plans:
        return ""
    lines: list[str] = []
    for i, p in enumerate(prior_plans, start=1):
        hint_str = p.hint if p.hint else "(no specific hint)"
        lines.append(f'PRIOR PLAN {i} (hint: "{hint_str}"):')
        for h in p.hops:
            lines.append(f"  HOP {h.order}: {h.goal}")
    return "\n".join(lines)


def _build_messages(
    question: str,
    hint: str,
    max_hops: int,
    *,
    correction: str | None,
    prior_plans: list["Plan"] | None = None,
) -> list[dict]:
    sys = _DECOMPOSER_SYSTEM.format(
        max_hops=max_hops, hint=hint or "(no specific lens — use your default)"
    )
    user = f"QUESTION:\n{question}"
    # When prior iterations produced plans that didn't yield a
    # confident answer, surface them as anti-context so the decomposer
    # knows to take a DIFFERENT angle. Capped at the most recent 6
    # plans to keep the prompt bounded.
    if prior_plans:
        recent = prior_plans[-6:]
        user += (
            "\n\n## PRIOR ATTEMPTS (failed to produce a confident answer)\n"
            + _format_prior_plans(recent)
            + "\n\n"
            "These prior plans did not produce a confident answer. "
            "Take a STRUCTURALLY DIFFERENT angle: a different entity to "
            "anchor on, a different attribute to look up first, a "
            "different decomposition shape, or a different source family. "
            "Do NOT repeat the decomposition strategy of any prior plan."
        )
    if correction:
        # Surface the previous attempt's failure so the model can fix it
        # — same shape dsql's code-generator uses.
        user += (
            f"\n\n## CORRECTION\n"
            f"Your previous attempt failed validation: {correction}\n"
            f"Re-emit corrected JSON conforming to the schema above."
        )
    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": user},
    ]


def _parse_hops(raw: str, *, max_hops: int) -> tuple[Hop, ...]:
    """Validate the decomposer's JSON output. Each error names the field
    so the next correction prompt has a useful hint to fix on."""
    text = (raw or "").strip()
    if not text:
        raise PlanParseError("model returned an empty response")
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as e:
        raise PlanParseError(f"output is not valid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise PlanParseError(
            f"top-level JSON must be an object, got {type(obj).__name__}"
        )
    if "hops" not in obj:
        raise PlanParseError("missing required key 'hops'")
    raw_hops = obj["hops"]
    if not isinstance(raw_hops, list):
        raise PlanParseError(
            f"'hops' must be a list, got {type(raw_hops).__name__}"
        )
    if not raw_hops:
        raise PlanParseError("'hops' list is empty — emit at least one hop")
    if len(raw_hops) > max_hops:
        raise PlanParseError(
            f"too many hops ({len(raw_hops)}); maximum is {max_hops}"
        )
    out: list[Hop] = []
    for i, item in enumerate(raw_hops):
        if not isinstance(item, dict):
            raise PlanParseError(f"hop {i} is not an object")
        if "order" not in item or "goal" not in item:
            raise PlanParseError(f"hop {i} missing required keys 'order' and 'goal'")
        order = item["order"]
        if not isinstance(order, int) or isinstance(order, bool):
            raise PlanParseError(
                f"hop {i} 'order' must be an integer, got {type(order).__name__}"
            )
        if order < 0:
            raise PlanParseError(f"hop {i} 'order' must be >= 0, got {order}")
        goal = item["goal"]
        if not isinstance(goal, str) or not goal.strip():
            raise PlanParseError(f"hop {i} 'goal' must be a non-empty string")
        out.append(Hop(order=order, goal=goal.strip()))
    return tuple(out)


def decompose(
    question: str,
    hint: str,
    *,
    llm: LLMClient,
    max_hops: int,
    tier: str = "mid",
    max_retries: int = 2,
    logger: Logger | None = None,
    perturbation_id: int | None = None,
    prior_plans: list["Plan"] | None = None,
) -> tuple[Hop, ...]:
    """Decompose a question into ordered hops via a mid-tier LLM call.

    Retries up to ``max_retries`` times on parse/validation failure,
    feeding the previous error back into the next prompt as a
    `## CORRECTION` block. Raises :class:`PlanError` if every attempt
    fails.

    When ``prior_plans`` is non-empty (iteration > 1 in the agent's
    iteration loop), they're surfaced in the user message as
    anti-context so the decomposer takes a structurally different
    angle from prior attempts."""
    log = logger or NullLogger()
    last_error: str | None = None
    for attempt in range(max_retries + 1):
        messages = _build_messages(
            question, hint, max_hops,
            correction=last_error,
            prior_plans=prior_plans,
        )
        resp = llm.chat(
            messages,
            tier=tier,
            temperature=0.0,
            max_tokens=1024,
            response_format={"type": "json_object"},
            caller="planner",
        )
        raw = message_text(resp.choices[0].message)
        try:
            hops = _parse_hops(raw, max_hops=max_hops)
            return hops
        except PlanParseError as e:
            last_error = str(e)
            log.log(
                "plan.retry",
                {
                    "perturbation_id": perturbation_id,
                    "attempt": attempt,
                    "error": last_error,
                },
                proposer_id=None,
            )
            continue
    raise PlanError(
        f"decomposer gave up after {max_retries + 1} attempts; "
        f"last error: {last_error}"
    )


# ── Adaptive hint generation ────────────────────────────────────────────


_HINT_SYSTEM = """\
You generate N_HINTS angle hints. Each hint is a research STRATEGY,
not a paraphrase of the question.

You MUST diversify along these axes. No two hints may share the same
(anchor, direction, skepticism) tuple.

axes:
  anchor          — which slot to resolve first
    {primary_entity, secondary_entity, distinguishing_metric, answer_shape}
  direction
    forward       — anchor → fact, chain forward to the answer
    backward      — start from the answer's expected shape (e.g. "list of 3
                    named categories") and locate the canonical source that
                    natively contains that shape
  skepticism
    trust         — treat distinctive phrases as proper nouns
    interrogate   — assume distinctive phrases may be descriptive paraphrase;
                    do NOT lexical-match them as named entities

Source preference is intentionally NOT an axis. Don't pin the strategy
to a particular kind of source (encyclopedic vs. news vs. official
records, etc.); leave the source decision to the research agent. Hints
that differ only in source preference are anti-patterns.

REQUIRED COVERAGE (when N_HINTS >= 3):
  - at least one hint with direction=backward
  - at least one hint with skepticism=interrogate
  - at least one hint anchored on something other than primary_entity

ANTI-PATTERNS (do not produce):
  - hints that all start "Identify X, then find Y"
  - hints that pin a specific source family (encyclopedic / official /
    leaderboard / news / community / database) — the agent picks
  - hints that paraphrase the question without committing to a strategy

Each phrase: one imperative sentence, ≤25 words.

OUTPUT (strict JSON, no prose, no fences):
{"hints": [
  {"anchor": "...", "direction": "...", "skepticism": "...",
   "phrase": "..."},
  ...
]}
"""


# Allowed axis values — used by `generate_hints` to validate the
# structured response. A hint with any out-of-domain axis is dropped.
_HINT_ANCHORS = frozenset(
    {"primary_entity", "secondary_entity", "distinguishing_metric", "answer_shape"}
)
_HINT_DIRECTIONS = frozenset({"forward", "backward"})
_HINT_SKEPTICISMS = frozenset({"trust", "interrogate"})


def _render_structured_hint(h: dict) -> str:
    """Render a parsed hint dict into the single-string shape that
    flows through the rest of the system (planner template + proposer
    system-hint append).

    Format::

        [anchor=<a>, direction=<d>, skepticism=<sk>]
        <phrase>

    Both the planner and the proposer treat the hint as opaque text,
    so embedding the axes inline is enough — the decomposer system
    prompt explains how to read them."""
    return (
        f"[anchor={h['anchor']}, direction={h['direction']}, "
        f"skepticism={h['skepticism']}]\n"
        f"{h['phrase'].strip()}"
    )


def _validate_structured_hint(h: object) -> dict | None:
    """Coerce one LLM-emitted hint object into a clean dict, or
    None when any required field is missing or out-of-domain."""
    if not isinstance(h, dict):
        return None
    try:
        anchor = str(h["anchor"]).strip()
        direction = str(h["direction"]).strip()
        skepticism = str(h["skepticism"]).strip()
        phrase = str(h["phrase"]).strip()
    except (KeyError, TypeError):
        return None
    if anchor not in _HINT_ANCHORS:
        return None
    if direction not in _HINT_DIRECTIONS:
        return None
    if skepticism not in _HINT_SKEPTICISMS:
        return None
    if not phrase:
        return None
    return {
        "anchor": anchor,
        "direction": direction,
        "skepticism": skepticism,
        "phrase": phrase,
    }


def _format_prior_hints_block(prior_plans: list["Plan"]) -> str:
    """Render previously-used hints as a deduplicated bullet list. Hints
    are the per-perturbation angle string carried on each Plan; multiple
    plans may share a hint (it cycles), so dedupe in emission order."""
    seen: set[str] = set()
    out: list[str] = []
    for p in prior_plans:
        h = (p.hint or "").strip() or "(no specific hint)"
        if h in seen:
            continue
        seen.add(h)
        out.append(f"- {h}")
    return "\n".join(out)


def generate_hints(
    question: str,
    *,
    n_hints: int,
    llm: LLMClient,
    fallback: list[str],
    tier: str = "cheap",
    prior_plans: list["Plan"] | None = None,
    logger: Logger | None = None,
) -> list[str]:
    """Ask an LLM to generate ``n_hints`` diverse research-angle hints
    tailored to the question. Each hint becomes one perturbation's
    framing for both planning and execution.

    When ``prior_plans`` is non-empty (iteration > 1 in the agent's loop),
    the prompt surfaces the hints already used and the plans they
    produced as anti-context, so the new hints complement what failed.

    On any failure (LLM error, parse failure, empty/malformed list) the
    function falls back to cycling the static ``fallback`` list — the
    iteration loop never bails on hint-generation flake."""
    log = logger or NullLogger()

    def _from_fallback() -> list[str]:
        if not fallback:
            return [""] * n_hints
        return [fallback[i % len(fallback)] for i in range(n_hints)]

    if n_hints <= 0:
        return []

    user = f"QUESTION:\n{question}\n\nN_HINTS: {n_hints}"
    if prior_plans:
        user += (
            "\n\n## PRIOR HINTS (already used; do NOT repeat the same strategy)\n"
            + _format_prior_hints_block(prior_plans)
        )
        user += (
            "\n\n## PRIOR PLANS (these hints produced these decompositions; "
            "none yielded a confident answer)\n"
            + _format_prior_plans(prior_plans[-6:])
            + "\n\nGenerate NEW hints that take structurally different angles "
            "from every prior hint above."
        )

    try:
        resp = llm.chat(
            [
                {"role": "system", "content": _HINT_SYSTEM},
                {"role": "user", "content": user},
            ],
            tier=tier,
            temperature=0.7,
            max_tokens=512,
            response_format={"type": "json_object"},
            caller="hints",
        )
        raw = message_text(resp.choices[0].message)
        obj = json.loads(raw or "{}")
        if not isinstance(obj, dict):
            raise ValueError(f"top-level not an object: {type(obj).__name__}")
        raw_hints = obj.get("hints")
        if not isinstance(raw_hints, list):
            raise ValueError("'hints' is missing or not a list")

        # Validate each hint object; drop malformed entries; dedupe by
        # the (anchor, direction, skepticism) tuple so we don't emit
        # two perturbations with the same strategy.
        validated: list[dict] = []
        seen_tuples: set[tuple[str, str, str]] = set()
        for h in raw_hints:
            v = _validate_structured_hint(h)
            if v is None:
                continue
            key = (v["anchor"], v["direction"], v["skepticism"])
            if key in seen_tuples:
                continue
            seen_tuples.add(key)
            validated.append(v)
        if not validated:
            raise ValueError("no usable hints in response")
        rendered = [_render_structured_hint(v) for v in validated]

        # Pad with fallback strings if the LLM returned fewer valid
        # hints than requested. Fallback hints don't carry axes — they
        # flow through as plain strings (the planner's perspective
        # block handles either shape).
        if len(rendered) < n_hints and fallback:
            for fb in fallback:
                if len(rendered) >= n_hints:
                    break
                if fb and fb not in rendered:
                    rendered.append(fb)
        i = 0
        while len(rendered) < n_hints:
            rendered.append(fallback[i % len(fallback)] if fallback else "")
            i += 1
        result = rendered[:n_hints]
        log.log("hints.generated", {"hints": result, "source": "llm"})
        return result
    except Exception as e:  # noqa: BLE001
        result = _from_fallback()
        log.log(
            "hints.generated",
            {"hints": result, "source": "fallback", "error": repr(e)},
        )
        return result


# ── Perturbation fan-out ────────────────────────────────────────────────


def build_plans(
    question: str,
    *,
    hints: list[str],
    n_perturbations: int,
    max_hops: int,
    llm: LLMClient,
    tier: str = "mid",
    max_retries: int = 2,
    logger: Logger | None = None,
    max_workers: int | None = None,
    prior_plans: list[Plan] | None = None,
    perturbation_id_offset: int = 0,
) -> list[Plan]:
    """Run one ``decompose`` per perturbation in parallel.

    Picks the first ``n_perturbations`` hints (cycling if needed) so the
    caller can simply pass ``DECOMPOSITION_HINTS`` and a count. Any
    individual perturbation failure raises :class:`PlanError` — there is
    no salvage path; the user opted for hard failure.

    ``prior_plans`` (when non-empty) flows into each decompose call as
    anti-context — the planner is told these failed and asked to take
    a different angle. Used by the agent's iteration loop to avoid
    repeating decomposition strategies that didn't yield candidates.

    ``perturbation_id_offset`` lets the caller produce non-overlapping
    perturbation ids across iterations (iteration 1 emits 0..N-1,
    iteration 2 emits N..2N-1, etc.) so the merged DAG can disambiguate
    which iteration each member came from."""
    log = logger or NullLogger()
    if n_perturbations <= 0:
        raise ValueError(f"n_perturbations must be >= 1, got {n_perturbations}")
    if not hints:
        hints = [""]
    chosen_hints = [hints[i % len(hints)] for i in range(n_perturbations)]

    log.log(
        "plan.start",
        {
            "n_perturbations": n_perturbations,
            "max_hops": max_hops,
            "tier": tier,
            "n_prior_plans": len(prior_plans or []),
        },
    )

    def _one(i: int) -> Plan:
        hint = chosen_hints[i]
        pid = perturbation_id_offset + i
        try:
            hops = decompose(
                question,
                hint,
                llm=llm,
                max_hops=max_hops,
                tier=tier,
                max_retries=max_retries,
                logger=log,
                perturbation_id=pid,
                prior_plans=prior_plans,
            )
        except PlanError as e:
            log.log("plan.failed", {"perturbation_id": pid, "error": str(e)})
            raise
        plan = Plan(perturbation_id=pid, hint=hint, hops=hops)
        log.log(
            "plan.decomposed",
            {
                "perturbation_id": pid,
                "hint": hint,
                "hops": [{"order": h.order, "goal": h.goal} for h in hops],
            },
        )
        return plan

    if n_perturbations == 1:
        return [_one(0)]
    workers = max_workers or n_perturbations
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_one, range(n_perturbations)))


def flatten_to_jobs(plans: list[Plan]) -> list[Job]:
    """Flatten a list of :class:`Plan`s into a list of :class:`Job`s."""
    jobs: list[Job] = []
    for plan in plans:
        for hop in plan.hops:
            jobs.append(
                Job(
                    perturbation_id=plan.perturbation_id,
                    order=hop.order,
                    goal=hop.goal,
                    hint=plan.hint,
                )
            )
    return jobs


__all__ = [
    "Hop",
    "Plan",
    "Job",
    "PlanError",
    "PlanParseError",
    "decompose",
    "build_plans",
    "flatten_to_jobs",
    "generate_hints",
]


# `Any` import sentinel — used in type annotations of internal helpers
# we don't currently expose.
_ = Any
