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

After the DAG, a ``LEAF SOURCES`` block lists, for each leaf, a deduped \
flat list of REAL source URLs cited (transitively) across all members \
of that leaf. Use it as a quick provenance scan: leaves with many \
independent real-URL sources are generally stronger than leaves with \
few or repeated sources, all else equal.

Your job is one of two outcomes:

CASE A — CONFIDENT
If a leaf member's committed value confidently answers the original \
QUESTION (correct entity / attribute / format; corroborated by member \
agreement; no critical sub-step missing), return:
  {"confident": true, "answer": "<verbatim leaf committed_value>", \
"reasoning": "<one short sentence>", "frontiers": []}

The answer's VALUE must appear verbatim as some leaf member's \
committed_value. Match formatting, capitalization, list order. Don't \
invent values.

CASE B — NOT CONFIDENT
If no leaf gives a usable final answer, OR a critical reasoning step \
is missing, OR the evidence is too thin to trust, pick up to \
N_FRONTIERS frontier-picks. N_FRONTIERS is the exact perturbation \
budget for the NEXT iteration — each pick becomes one parallel \
research thread. The schedule decreases by one each iteration (with \
a floor of 2), so this number gets tighter as iterations progress; \
spend the slots on what's most likely to close the gap. Each pick \
names ONE OR MORE member ids that the next iteration will start \
from, plus a HINT for that pick. Return:
  {"confident": false, "answer": null, "reasoning": "<one short \
sentence>", "frontiers": [{"member_ids": ["p<pid>.h<order>", ...], \
"hint": "<imperative, ≤30 words>", "reason": "<one short sentence>"}, \
...]}

EACH FRONTIER PICK CAN BE ONE OF TWO MODES:

1. **SINGLE-ANCHOR EXTENSION** — `member_ids` has length 1.
   The next plan extends from that one member's resolved value as a \
KNOWN FACT. Use this when one member's value is solid and you want \
to push the chain forward (different angle, follow-up sub-question, \
or re-decomposition from a deeper anchor).

2. **FAN-IN** — `member_ids` has length ≥ 2.
   The next plan starts with all named members' values as KNOWN \
FACTS in one prompt. Use this for two cases:
   - **Reconcile competing answers**: members of the same super-node \
disagree on the same sub-question. Author a hint like \
``"reconcile these competing values for <sub-question>; verify which \
is canonical, then proceed"``. The next plan should emit a RECONCILE \
hop first, then chain on the reconciled value.
   - **Compose**: two or more members from different sub-questions \
both need to feed the next step (e.g. one member resolved the band, \
another resolved the year — combine them).

FRONTIER PICKING GUIDANCE:
- Pick by MEMBER, not by node. Even when a node has multiple agreeing \
members, name the single best one for single-anchor mode.
- Use FAN-IN sparingly. Cap K (length of `member_ids`) at 3 per pick. \
Cheap models lose track of many facts at once.
- A leaf member can be a frontier when it answers a sub-question but \
not the full question — extending it means follow-up hops.
- A middle-depth or root member can be a frontier when its downstream \
chain went off-topic — extending re-explores from that depth.
- Allocate frontier-pick slots like a budget. You have EXACTLY \
N_FRONTIERS slots for the next iteration (decreasing each round, \
floor of 2); each slot becomes one parallel perturbation. Spread \
slots across members when several look promising; \
spend multiple slots on the same anchor only with substantively \
different hints.

OUTPUT (strict JSON, no prose, no fences):
{"confident": <bool>, "answer": <string|null>, "reasoning": "<short>", \
"frontiers": [{"member_ids": ["p<pid>.h<order>", ...], "hint": \
"<short>", "reason": "<short>"}]}
"""


@dataclass(frozen=True)
class Frontier:
    """One frontier-pick the judge emitted for next-iteration extension.

    ``member_keys`` is the tuple of ``(perturbation_id, order)`` keys
    the next plan will anchor on. Length 1 = single-anchor extension;
    length ≥ 2 = fan-in (the new plan combines / reconciles multiple
    anchors in one chain). The agent looks each key up in the DAG to
    populate the plan's tuple of :class:`StartingContext`s. ``hint``
    is the per-frontier framing for the planner. ``reason`` is for
    logs and debugging."""

    member_keys: tuple[MemberKey, ...]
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
    evidence_registry: dict[str, list[tuple[str, str]]] | None = None,
) -> Judgment:
    """One judge call over the current hop DAG.

    Returns a :class:`Judgment` with either a confident answer (CASE A)
    or up to ``n_frontiers`` frontier picks (CASE B). On any LLM /
    parse failure the function returns ``confident=False`` with empty
    frontiers — the agent treats that as "fall back to root-mode
    re-decomposition" so a flaky judge can never block progress.

    When ``evidence_registry`` is provided, synthetic
    ``prior-hop-pX.hY:goal`` URLs in member evidence are resolved to
    real source URLs the same way the synth does, and a per-leaf
    ``LEAF SOURCES`` block (deduped real URLs across each leaf's
    members) is appended to the user prompt. Without the registry, the
    judge sees only the raw DAG render (synthetic URLs unresolved, no
    leaf summary)."""
    # Local import to avoid a circular dep (synthesize already imports
    # from reconcile, and reconcile uses primitives.is_synthetic_hop_url).
    from .synthesize import (
        _build_leaf_sources,
        _build_resolved_evidence_map,
        _render_leaf_sources_block,
    )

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
    resolved_evidence = _build_resolved_evidence_map(
        dag, evidence_registry or {}
    )
    leaf_sources = _build_leaf_sources(dag, resolved_evidence)
    leaf_sources_block = _render_leaf_sources_block(leaf_sources)
    # Mirror the LLM-visible per-leaf provenance into the structured
    # log so the operator sees what the judge is reading. Reuses the
    # ``synthesis.leaf_sources`` formatter — same shape, same renderer.
    if leaf_sources:
        log.log("judge.leaf_sources", {"leaves": leaf_sources})
    dag_block = format_dag(question, dag, resolved_evidence=resolved_evidence)
    user = (
        dag_block + "\n\n" + leaf_sources_block
        if leaf_sources_block
        else dag_block
    )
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

    # Drop frontiers whose anchors aren't in the DAG (hallucinations);
    # the agent's empty-frontiers fallback handles the case where every
    # pick gets dropped. For fan-in picks (≥2 keys), drop the pick
    # entirely if ANY anchor is missing — partial fan-in changes the
    # semantic of what the planner is asked to combine.
    valid_keys = _member_keys_in_dag(dag)
    valid_frontiers = tuple(
        f
        for f in parsed.frontiers
        if f.member_keys and all(k in valid_keys for k in f.member_keys)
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
                    "member_ids": [format_member_id(*k) for k in f.member_keys],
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
        # Accept the new `member_ids` (list) or the legacy single
        # `member_id` (string) so older judge outputs / test fixtures
        # parse without a forced rename.
        raw_ids = entry.get("member_ids")
        if raw_ids is None and "member_id" in entry:
            single = entry.get("member_id")
            raw_ids = [single] if isinstance(single, str) else []
        if not isinstance(raw_ids, list) or not raw_ids:
            continue
        member_keys: list[MemberKey] = []
        for raw_id in raw_ids:
            if not isinstance(raw_id, str) or not raw_id.strip():
                continue
            k = parse_member_id(raw_id)
            if k is None:
                continue
            if k not in member_keys:  # dedupe within one pick
                member_keys.append(k)
        if not member_keys:
            continue
        hint = entry.get("hint")
        if not isinstance(hint, str):
            hint = ""
        reason = entry.get("reason")
        if not isinstance(reason, str):
            reason = ""
        frontiers.append(
            Frontier(
                member_keys=tuple(member_keys),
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
