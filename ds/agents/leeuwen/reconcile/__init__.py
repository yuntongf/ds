"""Public API for the hop-centric reconciler.

End-to-end: take per-hop ``JobResult``s from the executor, build one
``HopMember`` per successful commit (with its filtered lineage), merge
members across perturbations by goal similarity into ``HopNode``s,
return the resulting ``HopDAG``. The synthesizer consumes the DAG
directly — no analyzer step.

The reconciler emits a single comprehensive log event ``dag.dump``
that the formatter renders as a per-chain ASCII tree, so the operator
can read the full reasoning chain top-to-bottom in one place."""

from __future__ import annotations

from typing import Any, Callable

from ..logger import Logger, NullLogger
from .dag import build_hop_dag, compute_hop_lineage, extract_hop_members, merge_by_goal
from .types import HopDAG, HopMember, HopNode


def reconcile_traces(
    job_results: list,
    *,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    logger: Logger | None = None,
) -> HopDAG:
    """Build the hop DAG from per-hop ``JobResult``s. Emits one
    structured ``dag.dump`` event with the full DAG structure for
    the operator's debug surface."""
    log = logger or NullLogger()
    log.log("reconcile.start", {"n_jobs": len(job_results)})
    dag = build_hop_dag(job_results, embed_fn=embed_fn)
    log.log("dag.dump", _dag_dump_payload(dag))
    log.log(
        "reconcile.done",
        {"n_nodes": len(dag.nodes), "n_leaves": len(dag.leaves())},
    )
    return dag


def _dag_dump_payload(dag: HopDAG) -> dict:
    """Build a structured per-chain snapshot of the DAG. Each chain
    is rooted at a hop with no parent (perturbation order=0). Within
    a chain, nodes are ordered by walking children depth-first.

    Each node payload carries: id, goal, parent_ids, and one entry
    per member with (perturbation_id, order, committed_value as
    string, lineage as list of one-line summaries, is_surrogate)."""
    chains: list[list[dict]] = []
    visited: set[str] = set()
    for root in sorted(dag.roots(), key=lambda n: n.id):
        chain: list[dict] = []
        _walk_chain(root, dag, chain, visited, depth=0)
        if chain:
            chains.append(chain)
    return {
        "n_nodes": len(dag.nodes),
        "n_chains": len(chains),
        "n_leaves": len(dag.leaves()),
        "chains": chains,
    }


def _walk_chain(
    node: HopNode,
    dag: HopDAG,
    out: list[dict],
    visited: set[str],
    depth: int,
) -> None:
    """Depth-first walk from ``node`` through its children. Uses
    ``visited`` to avoid revisiting nodes (a merged hop can be
    reachable through multiple parents in a real DAG)."""
    from .types import HopNode  # local import to silence Pyright noise

    _ = HopNode  # keep mypy happy
    if node.id in visited:
        return
    visited.add(node.id)
    out.append(_node_payload(node, dag, depth))
    children = sorted(dag.children_of(node.id), key=lambda c: c.id)
    for child in children:
        _walk_chain(child, dag, out, visited, depth + 1)


def _node_payload(node: HopNode, dag: HopDAG, depth: int) -> dict:
    is_leaf = not dag.children_of(node.id)
    return {
        "id": node.id,
        "goal": node.goal,
        "parent_ids": list(node.parent_ids),
        "depth": depth,
        "is_leaf": is_leaf,
        "n_members": len(node.members),
        "members": [_member_payload(m) for m in node.members],
    }


def _member_payload(m: HopMember) -> dict:
    smk = m.starting_member_key
    return {
        "perturbation_id": m.perturbation_id,
        "order": m.order,
        "goal": m.goal,
        "committed_value": _stringify(m.committed_value),
        "is_surrogate": m.is_surrogate,
        "starting_member_key": (
            f"p{smk[0]}.h{smk[1]}" if smk is not None else None
        ),
        "lineage": [_call_summary(c) for c in m.lineage],
    }


def _call_summary(c) -> dict:
    """One-line summary of a Call in a member's lineage."""
    if c.fn == "search":
        q = str(c.kwargs.get("query") or (c.args[0] if c.args else ""))
        n_urls = len(c.result) if isinstance(c.result, list) else 0
        return {"fn": "search", "query": q, "n_urls": n_urls}
    if c.fn == "fetch":
        from ..primitives import Sources

        urls: list[str] = []
        if isinstance(c.result, Sources):
            for item in c.result.items:
                u = item.get("url", "")
                if u:
                    urls.append(u)
        return {"fn": "fetch", "urls": urls}
    if c.fn == "extract":
        prompt = str(
            c.kwargs.get("prompt")
            or (c.args[1] if len(c.args) > 1 else (c.args[0] if c.args else ""))
        )
        value = c.result
        return {
            "fn": "extract",
            "prompt": prompt,
            "value": _stringify(value),
        }
    return {"fn": c.fn, "summary": repr(c.result)[:80]}


def _stringify(v: Any) -> str:
    """Coerce to a one-line string for log rendering. JSON-dumps
    non-string structured values; truncates long strings."""
    if isinstance(v, str):
        return v
    try:
        import json

        return json.dumps(v, default=str, sort_keys=True)
    except Exception:  # noqa: BLE001
        return str(v)


__all__ = [
    "reconcile_traces",
    "build_hop_dag",
    "extract_hop_members",
    "compute_hop_lineage",
    "merge_by_goal",
    "HopDAG",
    "HopNode",
    "HopMember",
]
