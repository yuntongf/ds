"""DAG → text rendering shared by the synthesizer and the judge.

Both layers consume the same hop DAG and need the same chain-by-chain
rendering for their LLM prompts. Keeping the formatter here (instead of
duplicating it inside each consumer) means the two prompts stay
structurally aligned: a leaf-pick by the synth and a frontier-pick by
the judge see the DAG in the same shape."""

from __future__ import annotations

import json

from .types import HopDAG, HopMember, HopNode, MemberKey


def _format_evidence(
    member: HopMember,
    indent: str,
    *,
    resolved: tuple[tuple[str, str], ...] | None = None,
) -> str:
    """Render the verbatim (url, excerpt) pairs the agent cited at
    commit time. When ``resolved`` is provided (synth has flattened
    synthetic-hop URLs to real ones), render that instead of the raw
    member.evidence."""
    pairs = resolved if resolved is not None else member.evidence
    if not pairs:
        return f"{indent}  (no cited evidence)"
    lines: list[str] = []
    for url, excerpt in pairs:
        src = url or "(unknown source)"
        lines.append(f"{indent}  → {src}")
        # Full excerpt — no truncation. The judge / synth see the
        # complete cited quote.
        lines.append(f"{indent}    {excerpt!r}")
    return "\n".join(lines)


def _format_node(
    node: HopNode,
    dag: HopDAG,
    depth: int,
    *,
    resolved_evidence: dict[MemberKey, tuple[tuple[str, str], ...]] | None = None,
) -> str:
    indent = "  " * depth
    leaf_marker = " ★ LEAF" if not dag.children_of(node.id) else ""
    parent_str = (
        f"  parents: {', '.join(p[:12] for p in node.parent_ids)}"
        if node.parent_ids
        else "  (root)"
    )
    out: list[str] = [
        f"{indent}NODE [{node.id[:12]}]{leaf_marker}{parent_str}",
        # Full goal text — no truncation.
        f"{indent}  goal: {node.goal!r}",
    ]
    for m in node.members:
        # Provenance: when a member came from a re-rooted plan, surface
        # the anchor member(s) so the judge/synth can see which member's
        # value was extended from. Multiple anchors = fan-in.
        if m.starting_member_keys:
            anchors = ", ".join(
                f"p{k[0]}.h{k[1]}" for k in m.starting_member_keys
            )
            origin = f" [from: {anchors}]"
        else:
            origin = ""
        cv = (
            json.dumps(m.committed_value, default=str)
            if not isinstance(m.committed_value, str)
            else m.committed_value
        )
        # Full committed value per member — no truncation.
        out.append(
            f"{indent}  member p{m.perturbation_id}.h{m.order}: "
            f"committed={cv!r}{origin}"
        )
        member_resolved = (
            resolved_evidence.get(m.key) if resolved_evidence else None
        )
        out.append(
            _format_evidence(m, indent + "    ", resolved=member_resolved)
        )
    return "\n".join(out)


def _emit_chain(
    node: HopNode,
    dag: HopDAG,
    out: list[str],
    visited: set[str],
    depth: int,
    *,
    resolved_evidence: dict[MemberKey, tuple[tuple[str, str], ...]] | None = None,
) -> None:
    if node.id in visited:
        return
    visited.add(node.id)
    out.append(_format_node(node, dag, depth, resolved_evidence=resolved_evidence))
    for child in sorted(dag.children_of(node.id), key=lambda c: c.id):
        _emit_chain(
            child, dag, out, visited, depth + 1,
            resolved_evidence=resolved_evidence,
        )


def format_dag(
    question: str,
    dag: HopDAG,
    *,
    resolved_evidence: dict[MemberKey, tuple[tuple[str, str], ...]] | None = None,
) -> str:
    """Render the DAG as one block per chain, walking depth-first from
    each root through its descendants. Trailing block lists every leaf
    node with its committed values for quick reference."""
    blocks: list[str] = [f"QUESTION: {question}", ""]
    visited: set[str] = set()
    chain_idx = 0
    for root in sorted(dag.roots(), key=lambda n: n.id):
        if root.id in visited:
            continue
        blocks.append(f"CHAIN {chain_idx}:")
        chain_idx += 1
        _emit_chain(
            root, dag, blocks, visited, depth=1,
            resolved_evidence=resolved_evidence,
        )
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
            # Full committed value in LEAF NODES trailer — no truncation.
            blocks.append(
                f"  [{leaf.id[:12]}] p{m.perturbation_id}.h{m.order} → {cv!r}"
            )
    return "\n".join(blocks)


def collect_sources(
    dag: HopDAG,
    *,
    resolved_evidence: dict[MemberKey, tuple[tuple[str, str], ...]] | None = None,
) -> list[str]:
    """Union of cited-evidence URLs across all members — used by the
    synthesizer to populate ``Synthesis.sources``. When
    ``resolved_evidence`` is provided, synthetic-hop URLs are already
    flattened to real source URLs, so the sources list reflects real
    provenance only."""
    out: list[str] = []
    seen: set[str] = set()
    for node in dag.nodes.values():
        for m in node.members:
            pairs = (
                resolved_evidence.get(m.key) if resolved_evidence else None
            )
            if pairs is None:
                pairs = m.evidence
            for url, _ex in pairs:
                if url and url not in seen:
                    seen.add(url)
                    out.append(url)
    return out


__all__ = ["format_dag", "collect_sources"]
