"""DAG → text rendering shared by the synthesizer and the judge.

Both layers consume the same hop DAG and need the same chain-by-chain
rendering for their LLM prompts. Keeping the formatter here (instead of
duplicating it inside each consumer) means the two prompts stay
structurally aligned: a leaf-pick by the synth and a frontier-pick by
the judge see the DAG in the same shape."""

from __future__ import annotations

import json

from .types import HopDAG, HopMember, HopNode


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
        # Provenance: when a member came from a re-rooted plan, surface
        # the anchor member so the judge/synth can see which member's
        # value was extended from.
        smk = m.starting_member_key
        origin = (
            f" [from: p{smk[0]}.h{smk[1]}]" if smk is not None else ""
        )
        cv = (
            json.dumps(m.committed_value, default=str)
            if not isinstance(m.committed_value, str)
            else m.committed_value
        )
        out.append(
            f"{indent}  member p{m.perturbation_id}.h{m.order}: "
            f"committed={cv[:160]!r}{surrogate}{origin}"
        )
        out.append(_format_lineage(m))
    return "\n".join(out)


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


def format_dag(question: str, dag: HopDAG) -> str:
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


def collect_sources(dag: HopDAG) -> list[str]:
    """Union of fetch URLs across all members' lineages — used by the
    synthesizer to populate ``Synthesis.sources``."""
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


__all__ = ["format_dag", "collect_sources"]
