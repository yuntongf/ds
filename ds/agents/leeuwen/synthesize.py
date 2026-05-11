"""Layer 3: a single expensive synthesis pass over the hop DAG.

The reconciler produces a hop-centric DAG with no analyzer step:
each leaf hop carries one or more committed values from different
perturbations, plus the search/fetch/extract lineage that produced
each value. The synth's job is to read the DAG, pick the single best
final answer from the leaves, and emit it.

The synth's response is passed through verbatim (modulo JSON parsing
of the `answer` field). No validator, no retry, no fallback — the
LLM is trusted to pick a sensible answer from the DAG. Format
mismatches between the synth's restating of a value and the literal
leaf-committed value (capitalisation, whitespace, quoted-list-vs-list)
should not block the answer from surfacing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .llm import LLMClient, message_text
from .logger import Logger, NullLogger
from .primitives import is_synthetic_hop_url
from .reconcile import HopDAG
from .reconcile.format import collect_sources, format_dag
from .reconcile.types import HopMember, MemberKey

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
- members: per-perturbation commits, each with:
    - committed_value: what the agent returned for this hop
    - cited evidence: the (source URL, verbatim excerpt) pairs the
      agent quoted at commit time. These quotes have ALREADY been
      verbatim-checked against the snippets the agent saw.
- parent_ids: which prior hops fed into this one
- is_leaf: True when no downstream hop consumes this one

After the DAG, a `LEAF SOURCES` block lists, for each leaf, a
deduped flat list of REAL source URLs cited (transitively) across all
members of that leaf. Use it as a quick provenance scan: a leaf with
many independent real-URL sources is generally stronger than a leaf
with few or repeated sources.

DECISION RULES:
1. Your answer's VALUE must be present as some leaf hop's
   committed_value. You cannot invent a value the DAG didn't surface.
2. Read each leaf member's cited evidence. Prefer leaves whose cited
   excerpts CLEARLY support the committed_value over leaves whose
   excerpts are off-topic, ambiguous, or about a different entity /
   year / quantity.
3. Prefer leaf hops where multiple perturbations agreed on the same
   committed_value (higher member count on the merged hop) AND cite
   excerpts from independent sources (different URLs across members).
4. When two leaves give different answers, pick the one with the
   stronger excerpt match — the one whose quotes more directly state
   the answer fact. A single direct quote beats many tangential ones.
5. Answer with the leaf's committed_value verbatim — match formatting,
   capitalization, list order.
6. Output "Insufficient evidence:" + a one-sentence reason when:
   - no leaves exist (no perturbation reached a final commit), or
   - every leaf's cited evidence is off-topic for the root question.

OUTPUT FORMAT (mandatory JSON):
  {"answer": <value>, "reasoning": "<one short sentence>"}
"""


# ── Public entry point ──────────────────────────────────────────────


@dataclass
class Synthesis:
    answer: str
    sources: list[str]


def _resolve_synthetic_evidence(
    evidence: tuple[tuple[str, str], ...],
    registry: dict[str, list[tuple[str, str]]],
    *,
    visited: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Walk ``evidence`` and replace every synthetic-hop URL with the
    real (url, excerpt) pairs the upstream hop cited at commit time —
    recursively, so chains of upstream hops collapse to a flat list of
    real-URL sources.

    A `visited` set guards against cycles introduced by re-rooted plans
    (a hop transitively pointing back to itself); on a cycle hit we
    drop the synthetic entry rather than recursing."""
    if visited is None:
        visited = set()
    out: list[tuple[str, str]] = []
    for url, excerpt in evidence:
        if not is_synthetic_hop_url(url):
            out.append((url, excerpt))
            continue
        if url in visited:
            # Cycle — emit a placeholder so the operator sees the dead
            # end rather than dropping silently.
            out.append((url, f"<unresolved cycle: {url}>"))
            continue
        upstream = registry.get(url)
        if not upstream:
            # Synthetic url with no registry entry — keep as-is so the
            # operator can spot the bookkeeping miss.
            out.append((url, excerpt))
            continue
        visited.add(url)
        try:
            out.extend(
                _resolve_synthetic_evidence(
                    tuple(upstream), registry, visited=visited
                )
            )
        finally:
            visited.discard(url)
    # Stable de-dup: same (url, excerpt) pair from two upstream branches
    # collapses to one entry. Order preserves first-occurrence.
    seen: set[tuple[str, str]] = set()
    deduped: list[tuple[str, str]] = []
    for pair in out:
        if pair not in seen:
            seen.add(pair)
            deduped.append(pair)
    return deduped


def _build_leaf_sources(
    dag: HopDAG,
    resolved_evidence: dict[MemberKey, tuple[tuple[str, str], ...]],
) -> list[dict]:
    """Per-leaf structured view of cited REAL source URLs.

    Returns a list of ``{id, members, sources}`` dicts — one per leaf —
    where ``members`` is a list of ``{id, committed}`` previews and
    ``sources`` is a deduped list of real URLs across the leaf's
    members. Synthetic ``prior-hop-...`` URLs are filtered out (they
    were already flattened upstream by the resolution pass).

    This is the structured payload both the synth LLM block (rendered
    via :func:`_render_leaf_sources_block`) and the ``synthesis.leaf_sources``
    log event share, so the operator's terminal output and the model's
    prompt see the same per-leaf provenance."""
    out: list[dict] = []
    for leaf in dag.leaves():
        seen: set[str] = set()
        urls: list[str] = []
        for m in leaf.members:
            pairs = resolved_evidence.get(m.key) or m.evidence
            for url, _ex in pairs:
                if not url or is_synthetic_hop_url(url):
                    continue
                if url in seen:
                    continue
                seen.add(url)
                urls.append(url)
        members: list[dict] = []
        for m in leaf.members:
            cv = m.committed_value
            if not isinstance(cv, str):
                try:
                    cv = json.dumps(cv, default=str)
                except Exception:  # noqa: BLE001
                    cv = str(cv)
            # Full committed value preview in LEAF SOURCES header —
            # no truncation.
            members.append(
                {
                    "id": f"p{m.perturbation_id}.h{m.order}",
                    "committed": cv,
                }
            )
        out.append({"id": leaf.id, "members": members, "sources": urls})
    return out


def _render_leaf_sources_block(leaves: list[dict]) -> str:
    """Render the structured leaf-sources view as the LLM-facing block."""
    if not leaves:
        return ""
    lines: list[str] = ["LEAF SOURCES (real URLs cited transitively per leaf):"]
    for leaf in leaves:
        members_preview = ", ".join(
            f"{m['id']}={m['committed']!r}" for m in leaf["members"]
        )
        lines.append(f"  [{leaf['id'][:12]}] members: {members_preview}")
        urls = leaf["sources"]
        if urls:
            for u in urls:
                lines.append(f"    - {u}")
        else:
            lines.append("    - (no real-URL sources cited)")
    return "\n".join(lines)


def _format_leaf_sources(
    dag: HopDAG,
    resolved_evidence: dict[MemberKey, tuple[tuple[str, str], ...]],
) -> str:
    """Render the per-leaf real-URL sources block for the synth user
    prompt. Compatibility wrapper around the structured builder."""
    return _render_leaf_sources_block(
        _build_leaf_sources(dag, resolved_evidence)
    )


def _build_resolved_evidence_map(
    dag: HopDAG,
    registry: dict[str, list[tuple[str, str]]],
) -> dict[MemberKey, tuple[tuple[str, str], ...]]:
    """Per-member resolved evidence — synthetic-hop URLs flattened to
    real-URL (url, excerpt) pairs. Members without any synthetic
    citations pass through unchanged. Empty registry → identity map."""
    out: dict[MemberKey, tuple[tuple[str, str], ...]] = {}
    for node in dag.nodes.values():
        for m in node.members:
            if not registry:
                out[m.key] = m.evidence
                continue
            resolved = tuple(_resolve_synthetic_evidence(m.evidence, registry))
            out[m.key] = resolved
    return out


def synthesize(
    question: str,
    dag: HopDAG,
    *,
    llm: LLMClient,
    tier: str = "expensive",
    logger: Logger | None = None,
    evidence_registry: dict[str, list[tuple[str, str]]] | None = None,
) -> Synthesis:
    """One careful pass over the hop DAG. Returns the final answer
    plus the union of fetch URLs across every member's lineage.

    When ``evidence_registry`` is provided, member evidence is
    pre-resolved: synthetic ``prior-hop-...`` URLs flatten back to the
    real (url, excerpt) pairs the upstream hop cited. The LLM only
    ever sees real source provenance, never the synthetic IDs the
    proposer used to thread answers across hops.

    Pass-through: the synth's response is parsed (JSON `answer` field
    when present, otherwise raw text) and returned as-is. No
    validator, no retry, no fallback. The LLM is trusted to pick a
    sensible answer from the DAG; format mismatches between the
    LLM's restating and a leaf's literal committed value (whitespace,
    quoting) shouldn't block the answer from surfacing."""
    log = logger or NullLogger()
    resolved_evidence = _build_resolved_evidence_map(
        dag, evidence_registry or {}
    )
    sources_union = collect_sources(dag, resolved_evidence=resolved_evidence)
    leaves = dag.leaves()

    # Hard short-circuit: no leaves means no perturbation reached a
    # successful commit. The synth has nothing to pick from, so we
    # save an LLM call and return the canonical insufficient-evidence
    # message directly.
    if not leaves:
        log.log(
            "warning",
            {"message": "no leaf hops in DAG; reporting insufficient evidence"},
        )
        msg = "Insufficient evidence: no perturbation reached a final commit."
        log.log("synthesis.end", {"answer": msg})
        return Synthesis(answer=msg, sources=sources_union)

    log.log(
        "synthesis.start",
        {
            "n_nodes": len(dag.nodes),
            "n_leaves": len(leaves),
            "tier": tier,
        },
    )

    dag_block = format_dag(question, dag, resolved_evidence=resolved_evidence)
    leaf_sources = _build_leaf_sources(dag, resolved_evidence)
    leaf_sources_block = _render_leaf_sources_block(leaf_sources)
    # Mirror the LLM-visible per-leaf provenance into the structured
    # log so the operator's terminal output shows what the synth saw.
    if leaf_sources:
        log.log("synthesis.leaf_sources", {"leaves": leaf_sources})
    user = (
        dag_block + "\n\n" + leaf_sources_block
        if leaf_sources_block
        else dag_block
    )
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

    final_answer = (
        answer_value
        if isinstance(answer_value, str)
        else json.dumps(answer_value, default=str)
    )
    log.log("synthesis.end", {"answer": final_answer})
    return Synthesis(answer=final_answer, sources=sources_union)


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
    }
