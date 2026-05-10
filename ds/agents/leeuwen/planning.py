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
from .reconcile.types import MemberKey


@dataclass(frozen=True)
class Hop:
    order: int  # 0-indexed; ties = parallel within a perturbation
    goal: str  # natural-language sub-question


@dataclass(frozen=True)
class UpstreamHopRef:
    """Per-hop reference passed into the downstream proposer to seed
    its evidence pool AND render the `## Established sub-answers` block.

    Covers both frontier anchors (snapshotted from a prior iteration's
    DAG member) and in-plan completed hops (lifted from the executor's
    JobResults). Identical shape for both so the proposer doesn't need
    to distinguish them.

    ``evidence`` is the (url, excerpt) tuple the hop self-reported at
    commit time — those pairs flow into the verbatim-check pool under
    their REAL URLs, so the downstream proposer can quote any of them
    directly in its own commit's ``evidence_excerpt``. The ``answer``
    string also gets seeded under a synthetic ``prior-hop-pX.hY:goal``
    URL, so the agent can quote the prior hop's value verbatim too."""

    perturbation_id: int
    order: int
    goal: str
    answer: str
    evidence: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class StartingContext:
    """Snapshot of a specific DAG member taken at plan-build time.

    Used when the judge picks a frontier and the planner re-roots a new
    plan at it. The snapshot freezes the anchor's member key (stable
    across reconcile passes), its goal, its committed value, and the
    cited (url, excerpt) evidence the anchor self-reported — so the
    executor can render the value PLUS the original sources as the
    new plan's upstream context, and downstream hops can quote those
    real-URL excerpts directly in their own commit's evidence_excerpt.

    ``member_key`` is the ``(perturbation_id, order)`` of the EXACT
    member the judge picked. Even when a super-node has multiple
    members that agreed, the judge names the single best one — so the
    rendered block is unambiguous and we don't need value
    reconciliation across members.

    ``evidence`` mirrors :attr:`HopMember.evidence` — the (url,
    excerpt) pairs the anchor cited at commit time. Empty tuple when
    the anchor predates the cited-evidence contract or when the
    snapshot was built without evidence access."""

    member_key: MemberKey
    goal: str
    value: str  # already-stringified committed_value of the anchor
    evidence: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Plan:
    perturbation_id: int
    hint: str
    hops: tuple[Hop, ...]
    # Set when the plan was built by `build_plans_from_frontiers` —
    # i.e. the planner extended from one or more DAG members the judge
    # picked. Length 1 = single-anchor extension; length > 1 = fan-in
    # (the new chain combines / reconciles multiple anchors). Empty
    # tuple = root-mode plan rooted at the original question.
    starting_contexts: tuple[StartingContext, ...] = ()


@dataclass(frozen=True)
class Job:
    perturbation_id: int
    order: int
    goal: str
    hint: str
    # Carried from `Plan.starting_contexts` only on the order==0 hop
    # of a re-rooted plan; the reconciler reads this to wire the new
    # sub-chain's parent edges to each anchor super-node via the
    # current ``member_to_node`` map. Empty tuple for root-mode plans
    # and for hops with order > 0.
    starting_member_keys: tuple[MemberKey, ...] = ()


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
| RECONCILE | Combine / verify multiple competing prior answers to the same sub-question | Only when emitted from a frontier-anchored plan with ≥ 2 KNOWN FACTs that disagree; not used in root-mode planning. |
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
        raise PlanParseError(f"'hops' must be a list, got {type(raw_hops).__name__}")
    if not raw_hops:
        raise PlanParseError("'hops' list is empty — emit at least one hop")
    if len(raw_hops) > max_hops:
        raise PlanParseError(f"too many hops ({len(raw_hops)}); maximum is {max_hops}")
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
            question,
            hint,
            max_hops,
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
        f"decomposer gave up after {max_retries + 1} attempts; last error: {last_error}"
    )


# ── Adaptive hint generation ────────────────────────────────────────────


_HINT_SYSTEM = """\
You generate diverse "angle hints" for a multi-perturbation research \
ensemble. Each hint is one short imperative phrase that frames how a \
research agent should attack the QUESTION.

Maximize diversity across the N_HINTS hints — different entry points, \
different anchor entities, different decomposition shapes. No two \
hints should describe the same strategy.

Constraints:
- Each hint: ONE sentence, imperative voice, ≤ 25 words.
- Question-specific when the question gives you something to anchor \
on (named entity, year, attribute). Generic phrasing is fine when \
the question is too abstract.

OUTPUT (strict JSON, no prose, no fences):
{"hints": ["...", "...", "..."]}
"""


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

        # Plain string-list parsing. Drop empties and dedupe (the
        # prompt asks for distinct strategies; if the LLM repeats a
        # phrase we treat it as one entry and pad from fallback).
        cleaned: list[str] = []
        for h in raw_hints:
            if not isinstance(h, str):
                continue
            s = h.strip()
            if s and s not in cleaned:
                cleaned.append(s)
        if not cleaned:
            raise ValueError("no usable hints in response")
        # Pad with fallback strings if the LLM returned fewer than
        # requested.
        if len(cleaned) < n_hints and fallback:
            for fb in fallback:
                if len(cleaned) >= n_hints:
                    break
                if fb and fb not in cleaned:
                    cleaned.append(fb)
        i = 0
        while len(cleaned) < n_hints:
            cleaned.append(fallback[i % len(fallback)] if fallback else "")
            i += 1
        result = cleaned[:n_hints]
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
    """Flatten a list of :class:`Plan`s into a list of :class:`Job`s.

    For re-rooted plans (``plan.starting_contexts`` non-empty), the
    ``order==0`` hop's job carries the tuple of anchor member keys so
    the reconciler can wire one parent edge per anchor via member-key
    lookup. Length-1 = single-anchor extension; length>1 = fan-in."""
    jobs: list[Job] = []
    for plan in plans:
        for hop in plan.hops:
            keys: tuple[MemberKey, ...] = ()
            if plan.starting_contexts and hop.order == 0:
                keys = tuple(c.member_key for c in plan.starting_contexts)
            jobs.append(
                Job(
                    perturbation_id=plan.perturbation_id,
                    order=hop.order,
                    goal=hop.goal,
                    hint=plan.hint,
                    starting_member_keys=keys,
                )
            )
    return jobs


# ── Frontier-anchored planning ──────────────────────────────────────────

# Sibling decomposer prompt for the "extend from a known fact" mode.
# Differs from `_DECOMPOSER_SYSTEM` only in framing: a KNOWN FACT block
# is given as upstream context and the planner is asked to emit hops
# that BUILD ON it (treat the fact as resolved; close the remaining gap
# to the original QUESTION). Hop op rules and JSON output schema are
# identical so downstream parsing is unchanged.
_DECOMPOSER_FROM_NODE_SYSTEM = """\
You are a planning assistant extending an in-progress research chain. \
One or more prior research steps each resolved a sub-question and \
committed a value — the KNOWN FACTS below. Your job: emit a small \
ordered list of NEW sub-questions ("hops") that BUILD ON the known \
facts and close the remaining gap to the original QUESTION.

== KNOWN FACTS (treat as resolved upstream context; do NOT re-derive) ==
{known_facts_block}

== ORDER SEMANTICS ==
- Hops with the SAME `order` run in PARALLEL — they MUST NOT depend on \
each other's answers.
- Hops with DIFFERENT orders run SEQUENTIALLY: a hop at order N sees \
the resolved answers of every hop with order < N (plus the KNOWN FACTS) \
before it runs.
- Number your new hops starting at order=0. Maximum {max_hops} hops total.
- Use as few hops as possible. If a single PROJECT off a known fact \
answers the original question, emit exactly one hop at order=0.

== HOP OPS (each hop performs ONE op) ==

| Op | Does | When to emit a hop for it |
|---|---|---|
| SELECT | Resolve an entity / set from a description | Yes, separate hop |
| PROJECT | Look up attribute Y of a known entity X | Yes; chains on a KNOWN FACT or a prior hop's answer via upstream context |
| FILTER | Narrow a set by a predicate that needs a lookup | Yes, separate hop |
| GROUP | Per-item lookup over a known list | ONE joint hop if a single index / ranking / leaderboard / official table covers the whole set; per-item fan-out only as a fallback |
| AGGREGATE | Count / sum / min / max / compare / any operation over a set | Yes, single hop. |
| RECONCILE | Combine / verify multiple competing KNOWN FACTS for the same sub-question | Use when ≥ 2 KNOWN FACTS disagree on the same sub-question; emit one hop that re-verifies / picks the canonical value before continuing the chain. |

== EXTEND-FROM-KNOWN-FACTS RULES ==

1. **One op per hop.** Never combine "find X then also find Y" in one goal.
2. **State the return shape in every goal.** Scalar / list of N / format / type.
3. **Reference the relevant KNOWN FACT in your hop goal** when the hop \
chains on it (e.g. "for the band identified above (in KNOWN FACTS), \
return its drummer between 2016 and 2021"). If the hint tells you to \
operate on the KNOWN FACTS, follow it instead of re-deriving them.
4. **Build on, don't replace.** Each KNOWN FACT is a settled answer to \
its sub-question. Take it as given and push the chain toward the \
original QUESTION; do NOT emit a hop that re-derives or contradicts a \
known fact UNLESS the hint asks you to RECONCILE conflicting facts.
5. **Carry constraints verbatim from the original QUESTION** into each \
hop. Proper nouns, years, units, qualifiers — copy, don't paraphrase.
6. **Multiple KNOWN FACTS that disagree on the same sub-question** are \
the trigger for a RECONCILE hop. The RECONCILE goal names the \
sub-question, lists the competing values from KNOWN FACTS, and asks \
the agent to verify / pick the canonical one. Subsequent hops chain on \
the reconciled value.

== PERSPECTIVE ==
{hint}

== OUTPUT ==
Return STRICT JSON in this shape — nothing else, no prose, no fences:
{{"hops": [{{"order": 0, "goal": "..."}}, {{"order": 1, "goal": "..."}}]}}
"""


def _format_known_facts_block(
    starting_contexts: tuple[StartingContext, ...],
) -> str:
    """Render the KNOWN FACTS section. Single context renders as one
    block with sub-question + value; multiple contexts (fan-in) render
    as a numbered list so the prompt can refer to each unambiguously."""
    if not starting_contexts:
        return "(no known facts)"
    if len(starting_contexts) == 1:
        c = starting_contexts[0]
        return (
            f"Sub-question: {c.goal or '(no goal recorded)'}\n"
            f"Resolved value: {c.value or '(no value recorded)'}"
        )
    lines: list[str] = []
    for i, c in enumerate(starting_contexts, start=1):
        lines.append(
            f"FACT {i} (sub-question: {c.goal or '(no goal recorded)'}):"
        )
        lines.append(f"  Resolved value: {c.value or '(no value recorded)'}")
    return "\n".join(lines)


def _build_messages_from_node(
    question: str,
    hint: str,
    max_hops: int,
    *,
    starting_contexts: tuple[StartingContext, ...],
    correction: str | None,
) -> list[dict]:
    """Build the messages for `decompose_from_node`.

    Mirrors `_build_messages` but uses the frontier-anchored system
    prompt and surfaces the KNOWN FACTS (one per anchor) inline in
    the system prompt rather than as anti-context."""
    sys = _DECOMPOSER_FROM_NODE_SYSTEM.format(
        max_hops=max_hops,
        hint=hint or "(no specific lens — use your default)",
        known_facts_block=_format_known_facts_block(starting_contexts),
    )
    user = f"QUESTION:\n{question}"
    if correction:
        user += (
            f"\n\n## CORRECTION\n"
            f"Your previous attempt failed validation: {correction}\n"
            f"Re-emit corrected JSON conforming to the schema above."
        )
    return [
        {"role": "system", "content": sys},
        {"role": "user", "content": user},
    ]


def _from_member_label(
    starting_contexts: tuple[StartingContext, ...],
) -> str:
    """Compact `pN.hM[+pN.hM...]` label of every anchor — used in plan
    log lines so the operator can read which members a frontier-anchored
    plan extended from."""
    return "+".join(
        f"p{c.member_key[0]}.h{c.member_key[1]}" for c in starting_contexts
    )


def decompose_from_node(
    question: str,
    hint: str,
    *,
    starting_contexts: tuple[StartingContext, ...],
    llm: LLMClient,
    max_hops: int,
    tier: str = "mid",
    max_retries: int = 2,
    logger: Logger | None = None,
    perturbation_id: int | None = None,
) -> tuple[Hop, ...]:
    """Decompose the remaining gap between one or more known DAG
    members' resolved values and the original question into ordered
    hops. Length-1 ``starting_contexts`` is single-anchor extension;
    length>1 is fan-in (the new chain combines multiple anchors).

    Same retry/error contract as :func:`decompose`. The emitted hops
    use 0-indexed orders relative to the new sub-chain (the reconciler
    wires the order==0 hop's parent edges back to each anchor's
    super-node via member-key lookup)."""
    log = logger or NullLogger()
    if not starting_contexts:
        raise ValueError("starting_contexts must be non-empty")
    last_error: str | None = None
    for attempt in range(max_retries + 1):
        messages = _build_messages_from_node(
            question,
            hint,
            max_hops,
            starting_contexts=starting_contexts,
            correction=last_error,
        )
        resp = llm.chat(
            messages,
            tier=tier,
            temperature=0.0,
            max_tokens=1024,
            response_format={"type": "json_object"},
            caller="planner_from_node",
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
                    "from_member": _from_member_label(starting_contexts),
                },
                proposer_id=None,
            )
            continue
    raise PlanError(
        f"decompose_from_node gave up after {max_retries + 1} attempts; "
        f"last error: {last_error}"
    )


def build_plans_from_frontiers(
    question: str,
    *,
    frontiers: list,  # list of judge.Frontier — typed via duck-typing to avoid cycle
    starting_contexts: list[tuple[StartingContext, ...]],
    max_hops: int,
    llm: LLMClient,
    tier: str = "mid",
    max_retries: int = 2,
    logger: Logger | None = None,
    max_workers: int | None = None,
    perturbation_id_offset: int = 0,
) -> list[Plan]:
    """Build one :class:`Plan` per frontier-pick, in parallel. Each
    plan is anchored at its frontier's MEMBER set — ``starting_contexts``
    holds one tuple per frontier-pick (length-1 = single-anchor
    extension; length-N = fan-in over N anchors). The order==0 hop's
    job carries every anchor's member key for reconcile-time parent
    wiring.

    ``frontiers`` and ``starting_contexts`` are paired by index; the
    caller (``LeeuwenAgent.answer``) constructs both lists from the
    judge's output before calling this. Decoupling from the judge
    module keeps planning.py free of cross-module imports."""
    log = logger or NullLogger()
    if len(frontiers) != len(starting_contexts):
        raise ValueError(
            f"frontiers ({len(frontiers)}) and starting_contexts "
            f"({len(starting_contexts)}) must be the same length"
        )
    if not frontiers:
        return []

    log.log(
        "plan.start",
        {
            "n_perturbations": len(frontiers),
            "max_hops": max_hops,
            "tier": tier,
            "mode": "from_frontiers",
        },
    )

    def _one(i: int) -> Plan:
        frontier = frontiers[i]
        ctxs = starting_contexts[i]
        pid = perturbation_id_offset + i
        hint = getattr(frontier, "hint", "") or ""
        from_label = _from_member_label(ctxs)
        try:
            hops = decompose_from_node(
                question,
                hint,
                starting_contexts=ctxs,
                llm=llm,
                max_hops=max_hops,
                tier=tier,
                max_retries=max_retries,
                logger=log,
                perturbation_id=pid,
            )
        except PlanError as e:
            log.log(
                "plan.failed",
                {
                    "perturbation_id": pid,
                    "error": str(e),
                    "from_member": from_label,
                },
            )
            raise
        plan = Plan(
            perturbation_id=pid,
            hint=hint,
            hops=hops,
            starting_contexts=ctxs,
        )
        log.log(
            "plan.decomposed",
            {
                "perturbation_id": pid,
                "hint": hint,
                "from_member": from_label,
                "n_anchors": len(ctxs),
                "hops": [{"order": h.order, "goal": h.goal} for h in hops],
            },
        )
        return plan

    if len(frontiers) == 1:
        return [_one(0)]
    workers = max_workers or len(frontiers)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_one, range(len(frontiers))))


__all__ = [
    "Hop",
    "Plan",
    "Job",
    "StartingContext",
    "PlanError",
    "PlanParseError",
    "decompose",
    "decompose_from_node",
    "build_plans",
    "build_plans_from_frontiers",
    "flatten_to_jobs",
    "generate_hints",
]


# `Any` import sentinel — used in type annotations of internal helpers
# we don't currently expose.
_ = Any
