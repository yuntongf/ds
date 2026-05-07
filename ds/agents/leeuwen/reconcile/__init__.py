"""Public API for the merged-DAG reconciler.

End-to-end: take N proposer traces, build a merged DAG by per-layer
equivalence (URL identity for fetch; query+URL similarity for search;
input-set+prompt for extract), run the deterministic analyzer, return
a structured ``GraphInsights`` report. The synthesizer consumes the
report and picks the final value — no LLM calls inside reconcile."""

from __future__ import annotations

from typing import Callable

from ..logger import Logger, NullLogger
from ..trace import Trace
from .analyzer import analyze
from .dag import build_merged_dag, compute_consensus
from .types import (
    AnswerCandidate,
    ConflictPoint,
    CrossValidation,
    DeadBranch,
    GraphInsights,
    MergedDAG,
    ProvenanceStep,
    SuperNode,
)


def reconcile_traces(
    traces: list[Trace],
    *,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    logger: Logger | None = None,
) -> GraphInsights:
    """Build the merged DAG and analyze it. Emits two comprehensive
    log events for debugging: ``dag.dump`` (full ordered node listing,
    one entry per super-node) and ``analysis.report`` (full insights
    breakdown — every candidate, conflict, dead branch, cross-validation
    in one structured event)."""
    log = logger or NullLogger()
    log.log("reconcile.start", {"n_traces": len(traces)})
    dag = build_merged_dag(traces, embed_fn=embed_fn)
    log.log("dag.dump", _dag_dump_payload(dag))
    insights = analyze(dag)
    log.log("analysis.report", _analysis_report_payload(insights))
    log.log("reconcile.done", {"n_candidates": len(insights.candidates)})
    return insights


def _dag_dump_payload(dag: MergedDAG) -> dict:
    """Build a structured snapshot of every super-node in the DAG,
    grouped by kind (search → fetch → extract). Each entry carries the
    fields the formatter needs to render a one-line summary plus
    per-node detail (members, inputs, disagreement flag)."""
    def _node_payload(s: SuperNode) -> dict:
        m = s.members[0] if s.members else None
        if s.kind == "search":
            queries: list[str] = []
            seen: set[str] = set()
            for member in s.members:
                q = member.kwargs.get("query") or (
                    member.args[0] if member.args else ""
                )
                q = str(q) if q else ""
                if q and q not in seen:
                    seen.add(q)
                    queries.append(q)
            n_urls = (
                len(s.consensus_value) if isinstance(s.consensus_value, tuple) else 0
            )
            detail = {"queries": queries, "n_result_urls": n_urls}
        elif s.kind == "fetch":
            url = s.consensus_value if isinstance(s.consensus_value, str) else ""
            detail = {"url": url, "bodies_disagree": s.has_disagreement}
        else:  # extract
            prompt = ""
            if m is not None:
                prompt = str(
                    m.kwargs.get("prompt") or (m.args[1] if len(m.args) > 1 else "")
                )
            value = s.consensus_value if not s.is_consensus_unknown else "UNKNOWN"
            distinct_values: list[str] = []
            if s.has_disagreement:
                for key, member_ids in s.member_groups:
                    if key == "__unknown__":
                        continue
                    rep = next((mm for mm in s.members if mm.id == member_ids[0]), None)
                    if rep is not None:
                        distinct_values.append(str(rep.result))
            detail = {
                "prompt": prompt,
                "value": value,
                "is_unknown": s.is_consensus_unknown,
                "members_disagree": s.has_disagreement,
                "distinct_values": distinct_values,
            }
        return {
            "id": s.id,
            "kind": s.kind,
            "n_members": len(s.members),
            "inputs": list(s.inputs),
            **detail,
        }

    # Order: search → fetch → extract. Within each kind, order by id
    # for stable output across runs.
    by_kind: dict[str, list[dict]] = {"search": [], "fetch": [], "extract": []}
    for kind in ("search", "fetch", "extract"):
        for s in sorted(dag.by_kind(kind), key=lambda n: n.id):
            by_kind[kind].append(_node_payload(s))
    return {
        "n_search": len(by_kind["search"]),
        "n_fetch": len(by_kind["fetch"]),
        "n_extract": len(by_kind["extract"]),
        "search": by_kind["search"],
        "fetch": by_kind["fetch"],
        "extract": by_kind["extract"],
    }


def _analysis_report_payload(insights: GraphInsights) -> dict:
    """Full structured analysis report. The formatter renders this as
    sections (CANDIDATES / CONFLICTS / DEAD BRANCHES / CROSS-VALS /
    FATAL ISSUES) so the operator can read it as a single coherent
    debug surface."""
    candidates = []
    for c in insights.candidates:
        provenance = [
            {"kind": step.kind, "summary": step.summary, "id": step.super_node_id}
            for step in c.provenance
        ]
        candidates.append(
            {
                "value": c.value,
                "super_node_id": c.super_node_id,
                "member_count": c.member_count,
                "cross_validated": c.cross_validated,
                "sources": list(c.sources),
                "search_queries": list(c.search_queries),
                "provenance": provenance,
            }
        )
    conflicts = []
    for cf in insights.conflicts:
        conflicts.append(
            {
                "super_node_id": cf.super_node_id,
                "layer": cf.layer,
                "intent": cf.intent,
                "values": [
                    {"value": v, "member_count": len(ids), "member_ids": list(ids)}
                    for v, ids in cf.candidate_values
                ],
            }
        )
    dead = [
        {
            "leaf_node_id": d.leaf_node_id,
            "reason": d.reason,
            "n_member_extracts": len(d.member_extracts),
        }
        for d in insights.dead_branches
    ]
    cross_vals = [
        {
            "fetch_super_node_id": cv.fetch_super_node_id,
            "extract_pair": list(cv.extract_pair),
            "agreed_fields": list(cv.agreed_fields),
        }
        for cv in insights.cross_validations
    ]
    return {
        "n_candidates": len(candidates),
        "n_conflicts": len(conflicts),
        "n_dead_branches": len(dead),
        "n_cross_validations": len(cross_vals),
        "fatal_issues": list(insights.fatal_issues),
        "candidates": candidates,
        "conflicts": conflicts,
        "dead_branches": dead,
        "cross_validations": cross_vals,
    }


__all__ = [
    "reconcile_traces",
    "build_merged_dag",
    "analyze",
    "compute_consensus",
    "MergedDAG",
    "SuperNode",
    "GraphInsights",
    "AnswerCandidate",
    "ConflictPoint",
    "CrossValidation",
    "DeadBranch",
    "ProvenanceStep",
]
