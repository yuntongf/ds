"""Layer 3: a single expensive synthesis pass over the hop DAG.

The reconciler now produces a hop-centric DAG with no analyzer step:
each leaf hop carries one or more committed values from different
perturbations, plus the search/fetch/extract lineage that produced
each value. The synth's job is to read the DAG, pick the single best
final answer from the leaves, and emit it.

**Output is structurally validated**: the synth's answer MUST match a
committed value present in some leaf hop. If it doesn't, we retry once
with a stricter prompt enumerating the allowed values; failing that,
we fall back to the leaf hop value with the highest member_count.
This makes hallucination at synthesis structurally impossible — not
just statistically rare.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .llm import LLMClient, message_text
from .logger import Logger, NullLogger
from .reconcile import HopDAG, HopMember, HopNode

SYNTHESIS_SYSTEM = """\
You receive a per-perturbation reasoning chain (a hop DAG) from a
multi-perturbation research ensemble. Each PATH in the DAG starts at
a root hop (the first sub-question) and walks through ordered hops
to a LEAF hop (the perturbation's final answer). Hops with similar
goals across perturbations are MERGED into one node carrying multiple
member commits.

Your job: pick the single best FINAL answer from the leaf hops'
committed values, OR report "Insufficient evidence:" when no leaf
gives a usable answer.

Each hop node lists:
- goal: the sub-question for that hop
- members: per-perturbation commits, each with its committed_value
  and a search → fetch → extract lineage that produced the value
- parent_ids: which prior hops fed into this one
- is_leaf: True when no downstream hop consumes this one
- (per member) is_surrogate: True when the lineage was inferred from
  trace recency rather than direct derived_from chaining; treat such
  evidence as slightly weaker

DECISION RULES:
1. Your answer's VALUE must be present as some leaf hop's
   committed_value. You cannot invent a value the DAG didn't surface.
2. Prefer leaf hops where multiple perturbations agreed on the same
   committed_value (higher member count on the merged hop).
3. Prefer leaves whose lineage chain reads as on-topic for the root
   question — searches/fetches/extracts that align with the question's
   subject matter.
4. When two leaves give different answers, pick the one whose chain
   has more independent sources (different fetch URLs across members).
5. Answer with the leaf's committed_value verbatim — match formatting,
   capitalization, list order.
6. Output "Insufficient evidence:" + a one-sentence reason when:
   - no leaves exist (no perturbation reached a final commit), or
   - every leaf's lineage is structurally off-topic.

OUTPUT FORMAT (mandatory JSON):
  {"answer": <value>, "reasoning": "<one short sentence>"}
"""


# ── DAG → prompt formatting ─────────────────────────────────────────


def _format_lineage(member: HopMember) -> str:
    if not member.lineage:
        return "      (no lineage recorded)"
    lines: list[str] = []
    for c in member.lineage:
        if c.fn == "search":
            q = str(c.kwargs.get("query") or (c.args[0] if c.args else ""))
            n_urls = len(c.result) if isinstance(c.result, list) else 0
            lines.append(f"      → search q={q!r} ({n_urls} urls)")
        elif c.fn == "fetch":
            urls: list[str] = []
            try:
                urls = [item.get("url", "") for item in c.result.items][:3]
            except AttributeError:
                pass
            url_str = ", ".join(u for u in urls if u) or "(no urls)"
            lines.append(f"      → fetch {url_str}")
        elif c.fn == "extract":
            prompt = str(
                c.kwargs.get("prompt")
                or (c.args[1] if len(c.args) > 1 else (c.args[0] if c.args else ""))
            )
            value = (
                json.dumps(c.result, default=str)
                if not isinstance(c.result, str)
                else c.result
            )
            lines.append(f"      → extract q={prompt[:60]!r} → {value[:80]!r}")
        else:
            lines.append(f"      → {c.fn}")
    return "\n".join(lines)


def _format_node(node: HopNode, dag: HopDAG, depth: int) -> str:
    indent = "  " * depth
    leaf_marker = " ★ LEAF" if not dag.children_of(node.id) else ""
    parent_str = (
        f"  parents: {', '.join(p[:12] for p in node.parent_ids)}"
        if node.parent_ids
        else "  (root)"
    )
    out: list[str] = [
        f"{indent}NODE [{node.id[:12]}]{leaf_marker}{parent_str}",
        f"{indent}  goal: {node.goal[:140]!r}",
    ]
    for m in node.members:
        surrogate = " [SURROGATE LINEAGE]" if m.is_surrogate else ""
        cv = (
            json.dumps(m.committed_value, default=str)
            if not isinstance(m.committed_value, str)
            else m.committed_value
        )
        out.append(
            f"{indent}  member p{m.perturbation_id}.h{m.order}: "
            f"committed={cv[:160]!r}{surrogate}"
        )
        out.append(_format_lineage(m))
    return "\n".join(out)


def _format_dag(question: str, dag: HopDAG) -> str:
    """Render the DAG as one block per chain, walking depth-first
    from each root through its descendants."""
    blocks: list[str] = [f"QUESTION: {question}", ""]
    visited: set[str] = set()
    chain_idx = 0
    for root in sorted(dag.roots(), key=lambda n: n.id):
        if root.id in visited:
            continue
        blocks.append(f"CHAIN {chain_idx}:")
        chain_idx += 1
        _emit_chain(root, dag, blocks, visited, depth=1)
        blocks.append("")
    leaves = dag.leaves()
    blocks.append(f"LEAF NODES ({len(leaves)}):")
    if not leaves:
        blocks.append("  (none — synth must report Insufficient evidence)")
    for leaf in leaves:
        for m in leaf.members:
            cv = (
                json.dumps(m.committed_value, default=str)
                if not isinstance(m.committed_value, str)
                else m.committed_value
            )
            blocks.append(
                f"  [{leaf.id[:12]}] p{m.perturbation_id}.h{m.order} → {cv[:200]!r}"
            )
    return "\n".join(blocks)


def _emit_chain(
    node: HopNode,
    dag: HopDAG,
    out: list[str],
    visited: set[str],
    depth: int,
) -> None:
    if node.id in visited:
        return
    visited.add(node.id)
    out.append(_format_node(node, dag, depth))
    for child in sorted(dag.children_of(node.id), key=lambda c: c.id):
        _emit_chain(child, dag, out, visited, depth + 1)


# ── Output validation ───────────────────────────────────────────────


def _normalize(v: Any) -> str:
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, (dict, list)):
        try:
            return json.dumps(v, sort_keys=True, default=str)
        except Exception:  # noqa: BLE001
            return repr(v)
    return repr(v).lower()


def _leaf_values(dag: HopDAG) -> list[Any]:
    """Every committed value from every member of every leaf hop."""
    out: list[Any] = []
    for leaf in dag.leaves():
        for m in leaf.members:
            out.append(m.committed_value)
    return out


def _validate_output(answer: Any, dag: HopDAG) -> bool:
    """Synth's answer must match a leaf hop's committed value (after
    normalization). Insufficient-evidence text passes when the DAG
    has no leaves at all."""
    if isinstance(answer, str) and answer.lower().startswith("insufficient evidence"):
        return not dag.leaves()
    target = _normalize(answer)
    return any(_normalize(v) == target for v in _leaf_values(dag))


def _allowed_values_clause(dag: HopDAG) -> str:
    enumerations: list[str] = []
    seen: set[str] = set()
    for v in _leaf_values(dag):
        key = _normalize(v)
        if key in seen:
            continue
        seen.add(key)
        enumerations.append(
            f"  - {json.dumps(v, default=str) if not isinstance(v, str) else v}"
        )
    return (
        "Your previous answer didn't match any leaf committed value. "
        "Choose ONE of these EXACT values:\n" + "\n".join(enumerations)
    )


def _collect_sources(dag: HopDAG) -> list[str]:
    """Union of fetch URLs across all members' lineages."""
    out: list[str] = []
    seen: set[str] = set()
    for node in dag.nodes.values():
        for m in node.members:
            for c in m.lineage:
                if c.fn != "fetch":
                    continue
                try:
                    items = c.result.items
                except AttributeError:
                    continue
                for item in items:
                    u = item.get("url", "")
                    if u and u not in seen:
                        seen.add(u)
                        out.append(u)
    return out


# ── Public entry point ──────────────────────────────────────────────


@dataclass
class Synthesis:
    answer: str
    sources: list[str]
    used_validator_retry: bool = False
    used_fallback: bool = False


def synthesize(
    question: str,
    dag: HopDAG,
    *,
    llm: LLMClient,
    tier: str = "expensive",
    logger: Logger | None = None,
) -> Synthesis:
    """One careful pass over the hop DAG. Returns the final answer
    plus the union of fetch URLs across every member's lineage."""
    log = logger or NullLogger()
    sources_union = _collect_sources(dag)
    leaves = dag.leaves()

    # Hard short-circuit: no leaves means no perturbation reached a
    # successful commit. The synth has nothing to pick from.
    if not leaves:
        log.log(
            "warning",
            {"message": "no leaf hops in DAG; reporting insufficient evidence"},
        )
        msg = "Insufficient evidence: no perturbation reached a final commit."
        log.log("synthesis.end", {"answer": msg})
        return Synthesis(answer=msg, sources=sources_union, used_fallback=True)

    log.log(
        "synthesis.start",
        {
            "n_nodes": len(dag.nodes),
            "n_leaves": len(leaves),
            "tier": tier,
        },
    )

    user = _format_dag(question, dag)
    resp = llm.chat(
        [
            {"role": "system", "content": SYNTHESIS_SYSTEM},
            {"role": "user", "content": user},
        ],
        tier=tier,
        temperature=0.0,
        max_tokens=1024,
        response_format={"type": "json_object"},
        caller="synthesize",
    )
    raw = message_text(resp.choices[0].message).strip()
    answer_value = _parse_synth_response(raw)

    used_retry = False
    used_fallback = False
    if not _validate_output(answer_value, dag):
        log.log(
            "synthesis.response.invalid",
            {
                "attempt": 1,
                "raw": raw,
                "parsed_answer": str(answer_value)[:500],
                "leaf_values": [
                    _normalize(v)[:120] for v in _leaf_values(dag)
                ],
            },
        )
        used_retry = True
        retry_resp = llm.chat(
            [
                {"role": "system", "content": SYNTHESIS_SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": raw},
                {"role": "user", "content": _allowed_values_clause(dag)},
            ],
            tier=tier,
            temperature=0.0,
            max_tokens=1024,
            response_format={"type": "json_object"},
            caller="synthesize",
        )
        raw = message_text(retry_resp.choices[0].message).strip()
        answer_value = _parse_synth_response(raw)

        if not _validate_output(answer_value, dag):
            log.log(
                "synthesis.response.invalid",
                {
                    "attempt": 2,
                    "raw": raw,
                    "parsed_answer": str(answer_value)[:500],
                    "leaf_values": [
                        _normalize(v)[:120] for v in _leaf_values(dag)
                    ],
                },
            )
            # Final fallback: most-corroborated leaf member.
            best_member: HopMember | None = None
            best_score = -1
            for leaf in leaves:
                # Score = the leaf's member count (higher = more
                # cross-perturbation agreement on this final answer).
                score = len(leaf.members)
                if score > best_score:
                    best_score = score
                    best_member = leaf.members[0]
            if best_member is not None:
                answer_value = best_member.committed_value
                used_fallback = True
                log.log(
                    "warning",
                    {
                        "message": "validator retry failed; falling back to most-corroborated leaf",
                        "fallback_value": str(best_member.committed_value)[:200],
                    },
                )

    final_answer = (
        answer_value
        if isinstance(answer_value, str)
        else json.dumps(answer_value, default=str)
    )
    log.log("synthesis.end", {"answer": final_answer})
    return Synthesis(
        answer=final_answer,
        sources=sources_union,
        used_validator_retry=used_retry,
        used_fallback=used_fallback,
    )


def _parse_synth_response(raw: str) -> Any:
    """Pull `answer` out of the synth's JSON response. Tolerates
    common cheap-model failure modes (extra prose, missing braces)."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return raw.strip()
    if isinstance(obj, dict) and "answer" in obj:
        return obj["answer"]
    return obj


def to_metadata(dag: HopDAG, synth: Synthesis) -> dict[str, Any]:
    """Compact dict suitable for AgentResult.metadata."""
    return {
        "n_nodes": len(dag.nodes),
        "n_leaves": len(dag.leaves()),
        "n_roots": len(dag.roots()),
        "sources": synth.sources,
        "used_validator_retry": synth.used_validator_retry,
        "used_fallback": synth.used_fallback,
    }
