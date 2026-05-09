"""Layer 2.5: end-of-iteration judge.

The judge sees the merged hop DAG accumulated through the current
iteration and emits one of two outcomes:

1. **Confident** — a leaf member's committed value confidently answers
   the original question. The judge returns ``confident=True`` with the
   answer; the agent terminates the iteration loop and returns that
   answer.
2. **Not confident** — the DAG isn't enough to commit. The judge picks
   up to ``n_frontiers`` MEMBERS anywhere in the DAG (root, middle, or
   leaf — whichever look most promising to extend) and authors a hint
   per pick. Each frontier names a specific committed value (one
   ``p<pid>.h<order>`` member, even when its super-node has multiple
   agreeing members), and the hint must BUILD ON that value, not
   replace it. The agent uses these picks to re-root next iteration's
   plans via ``build_plans_from_frontiers``.

The leaf-pick synthesizer (``synthesize.py``) remains as a final
best-effort fallback when the agent runs out of iterations without ever
getting a confident judgment. The two are complementary: the synth is
trusted to pick a value; the judge is trusted to direct exploration.

The judge sees only the current DAG (no prior-frontiers anti-context).
The DAG-format prompt grows monotonically across iterations; we accept
that growth for now."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .llm import LLMClient, message_text
from .logger import Logger, NullLogger
from .reconcile import HopDAG
from .reconcile.format import format_dag
from .reconcile.types import MemberKey, format_member_id, parse_member_id

JUDGE_SYSTEM = """\
You are evaluating a hop DAG produced by a multi-perturbation research \
ensemble. Each NODE in the DAG resolved a sub-question and committed a \
value; nodes are wired by reasoning dependency. LEAF nodes are the \
final answers each perturbation reached. Each node has one or more \
MEMBERS — per-perturbation commits to the same sub-goal — rendered as \
``p<pid>.h<order>`` (e.g. ``p2.h1``).

Your job is one of two outcomes:

CASE A — CONFIDENT
If a leaf member's committed value confidently answers the original \
QUESTION (correct entity / attribute / format; corroborated by lineage \
or member agreement; no critical sub-step missing), return:
  {"confident": true, "answer": "<verbatim leaf committed_value>", \
"reasoning": "<one short sentence>", "frontiers": []}

The answer's VALUE must appear verbatim as some leaf member's \
committed_value. Match formatting, capitalization, list order. Don't \
invent values.

CASE B — NOT CONFIDENT
If no leaf gives a usable final answer, OR a critical reasoning step \
is missing, OR the lineage is too thin to trust, pick up to N_FRONTIERS \
MEMBERS from the DAG (any depth — root, middle, leaf) that are MOST \
WORTH EXTENDING in the next iteration. For each pick, name a SPECIFIC \
member id (e.g. ``p2.h1``) and author a HINT that BUILDS ON that \
member's resolved value (treats it as a known fact and pushes toward \
the original QUESTION) — do NOT author a hint that replaces, \
contradicts, or re-derives the picked member's value. Return:
  {"confident": false, "answer": null, "reasoning": "<one short \
sentence>", "frontiers": [{"member_id": "p<pid>.h<order>", "hint": \
"<imperative, ≤30 words, builds on this member>", "reason": "<one \
short sentence>"}, ...]}

FRONTIER PICKING GUIDANCE:
- Pick by MEMBER, not by node. Even when a node has multiple agreeing \
members, name the single best one (strongest lineage, most on-topic \
fetches). The hint will anchor on THAT member's committed_value \
verbatim.
- Prefer members where extending one more step would close the gap to \
the original QUESTION.
- Prefer members whose committed value is solid (multi-member \
agreement at the same node, or strong lineage on this member alone) \
but whose downstream chain is missing or weak.
- A leaf member can be a frontier when it answers a sub-question but \
not the full question — extending it means follow-up hops.
- A middle-depth member can be a frontier when its downstream chain \
went off-topic — extending it with a different angle re-explores from \
there.
- A root member can be a frontier when re-decomposing from scratch \
with a different lens still seems most useful — but prefer extending \
from deeper members when partial work has already been done.
- Allocate frontier slots like a budget. You have N_FRONTIERS slots; \
each slot becomes one parallel perturbation in the next iteration. \
You CAN spend multiple slots on the same member when that member is \
much more promising than the alternatives — but each slot on the same \
member MUST carry a substantively different hint (a different angle, \
source family, or sub-question; not a paraphrase). When several \
members look equally promising, prefer spreading slots across them. \
Do NOT spend two slots on the same member with near-duplicate hints.

OUTPUT (strict JSON, no prose, no fences):
{"confident": <bool>, "answer": <string|null>, "reasoning": "<short>", \
"frontiers": [{"member_id": "p<pid>.h<order>", "hint": "<short>", \
"reason": "<short>"}]}
"""


@dataclass(frozen=True)
class Frontier:
    """One member the judge picked for next-iteration extension.

    ``member_key`` is the ``(perturbation_id, order)`` of the EXACT
    member whose committed value the next iteration's plan will build
    on. The agent looks the member up in the DAG to populate the
    plan's :class:`StartingContext`. ``hint`` is the per-frontier
    framing for the planner — written by the judge with full DAG
    context so it can name "what to look for next, given this resolved
    value." ``reason`` is for logs and debugging."""

    member_key: MemberKey
    hint: str
    reason: str


@dataclass(frozen=True)
class Judgment:
    confident: bool
    answer: str | None
    reasoning: str
    frontiers: tuple[Frontier, ...]


def _member_keys_in_dag(dag: HopDAG) -> set[MemberKey]:
    """All committed member keys present in the DAG. The agent uses
    this to filter out hallucinated frontier picks."""
    keys: set[MemberKey] = set()
    for node in dag.nodes.values():
        for m in node.members:
            keys.add(m.key)
    return keys


def judge(
    question: str,
    dag: HopDAG,
    *,
    n_frontiers: int,
    llm: LLMClient,
    tier: str = "mid",
    logger: Logger | None = None,
) -> Judgment:
    """One judge call over the current hop DAG.

    Returns a :class:`Judgment` with either a confident answer (CASE A)
    or up to ``n_frontiers`` frontier picks (CASE B). On any LLM /
    parse failure the function returns ``confident=False`` with empty
    frontiers — the agent treats that as "fall back to root-mode
    re-decomposition" so a flaky judge can never block progress."""
    log = logger or NullLogger()

    if not dag.nodes:
        # Empty DAG — nothing for the judge to see. Surface this
        # as a not-confident, no-frontiers verdict; the agent handles
        # the re-decompose fallback.
        log.log(
            "judge.skipped",
            {"reason": "empty_dag", "n_nodes": 0},
        )
        return Judgment(
            confident=False,
            answer=None,
            reasoning="empty DAG",
            frontiers=(),
        )

    log.log(
        "judge.start",
        {
            "n_nodes": len(dag.nodes),
            "n_leaves": len(dag.leaves()),
            "n_frontiers": n_frontiers,
            "tier": tier,
        },
    )

    system = JUDGE_SYSTEM.replace("N_FRONTIERS", str(n_frontiers))
    user = format_dag(question, dag)
    try:
        resp = llm.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            tier=tier,
            temperature=0.0,
            max_tokens=1024,
            response_format={"type": "json_object"},
            caller="judge",
        )
        raw = message_text(resp.choices[0].message).strip()
        parsed = _parse_judge_response(raw, n_frontiers=n_frontiers)
    except Exception as e:  # noqa: BLE001
        log.log(
            "judge.failed",
            {"error": repr(e)},
        )
        return Judgment(
            confident=False,
            answer=None,
            reasoning=f"judge error: {e!r}",
            frontiers=(),
        )

    # Drop frontiers whose member_key isn't in the DAG (hallucinations);
    # the agent's empty-frontiers fallback handles the case where every
    # pick gets dropped.
    valid_keys = _member_keys_in_dag(dag)
    valid_frontiers = tuple(
        f for f in parsed.frontiers if f.member_key in valid_keys
    )
    judgment = Judgment(
        confident=parsed.confident,
        answer=parsed.answer,
        reasoning=parsed.reasoning,
        frontiers=valid_frontiers,
    )
    log.log(
        "judge.end",
        {
            "confident": judgment.confident,
            "answer": judgment.answer,
            "reasoning": judgment.reasoning,
            "n_frontiers": len(judgment.frontiers),
            "n_dropped": len(parsed.frontiers) - len(valid_frontiers),
            "frontiers": [
                {
                    "member_id": format_member_id(*f.member_key),
                    "hint": f.hint,
                    "reason": f.reason,
                }
                for f in judgment.frontiers
            ],
        },
    )
    return judgment


def _parse_judge_response(raw: str, *, n_frontiers: int) -> Judgment:
    """Parse the judge's JSON response into a :class:`Judgment`. Tolerant
    of common cheap-model failure modes (extra prose, missing fields).

    Frontier ``member_id`` strings are parsed via
    :func:`parse_member_id`; entries whose member_id is malformed or
    missing are silently dropped."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as e:
        raise ValueError(f"judge output is not valid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise ValueError(
            f"judge top-level JSON must be an object, got {type(obj).__name__}"
        )
    confident = bool(obj.get("confident", False))
    raw_answer = obj.get("answer")
    answer: str | None
    if raw_answer is None or raw_answer == "":
        answer = None
    elif isinstance(raw_answer, str):
        answer = raw_answer
    else:
        # Non-string answer (number, list) — stringify so AgentResult
        # always carries a string.
        answer = json.dumps(raw_answer, default=str)
    reasoning = str(obj.get("reasoning") or "")

    raw_frontiers: Any = obj.get("frontiers") or []
    if not isinstance(raw_frontiers, list):
        raw_frontiers = []
    frontiers: list[Frontier] = []
    for entry in raw_frontiers:
        if not isinstance(entry, dict):
            continue
        member_id = entry.get("member_id")
        if not isinstance(member_id, str) or not member_id.strip():
            continue
        member_key = parse_member_id(member_id)
        if member_key is None:
            continue
        hint = entry.get("hint")
        if not isinstance(hint, str):
            hint = ""
        reason = entry.get("reason")
        if not isinstance(reason, str):
            reason = ""
        frontiers.append(
            Frontier(
                member_key=member_key,
                hint=hint.strip(),
                reason=reason.strip(),
            )
        )
        if len(frontiers) >= n_frontiers:
            break

    # When confident=True, frontiers are irrelevant — drop them so the
    # agent's "confident → return answer" branch doesn't accidentally
    # carry frontier state.
    if confident:
        frontiers = []
    return Judgment(
        confident=confident,
        answer=answer,
        reasoning=reasoning,
        frontiers=tuple(frontiers),
    )


__all__ = ["Frontier", "Judgment", "judge", "JUDGE_SYSTEM"]
