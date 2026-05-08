"""Hop DAG construction.

Per-hop traces from the executor → list of ``HopMember``s → grouped
into ``HopNode``s by goal similarity → wired into a ``HopDAG``.

The flow is intentionally short and per-hop:

  build_hop_dag
    ├─ extract_hop_members(job_results)
    │    └─ for each successful job:
    │       ├─ find the supported commit call
    │       ├─ compute_hop_lineage(trace, commit) — derived_from
    │       │    closure filtered to {search, fetch, extract}, with
    │       │    a surrogate fallback when commit's lineage is broken
    │       └─ HopMember(perturbation_id, order, goal, value, lineage, ...)
    ├─ merge_by_goal(members, embed_fn) — semantic clustering
    └─ wire_parents — hop N's parent is hop N-1 in the same perturbation
"""

from __future__ import annotations

import math
import re
import uuid
from collections import Counter
from typing import Any, Callable

from ..trace import Call, Trace, subgraph_for
from .types import HopDAG, HopMember, HopNode

GOAL_SIMILARITY_THRESHOLD = 0.75


# ── Per-job extraction ───────────────────────────────────────────────


def extract_hop_members(
    job_results: list,
) -> list[HopMember]:
    """Build one ``HopMember`` per ok-status job whose hop reached a
    successful commit. Jobs that failed, were cancelled, or never
    committed are dropped — they don't carry an answer to merge on."""
    members: list[HopMember] = []
    for r in job_results:
        if r.status != "ok" or r.trace is None:
            continue
        commit = _find_supported_commit(r.trace)
        if commit is None:
            continue
        committed = _committed_value(commit)
        lineage, is_surrogate = compute_hop_lineage(r.trace, commit)
        members.append(
            HopMember(
                perturbation_id=r.job.perturbation_id,
                order=r.job.order,
                goal=r.job.goal,
                committed_value=committed,
                lineage=lineage,
                is_surrogate=is_surrogate,
            )
        )
    return members


def _find_supported_commit(trace: Trace) -> Call | None:
    """The commit call whose verdict was 'supported' — the one that
    set ``trace.return_value``. There can be many commit calls in one
    hop's trace (the LLM tried, judge rejected, LLM retried), but at
    most one is supported."""
    for c in trace.calls:
        if c.fn != "commit" or c.error:
            continue
        if isinstance(c.result, dict) and c.result.get("verdict") == "supported":
            return c
    return None


def _committed_value(commit: Call) -> Any:
    """The raw committed answer (string, list, dict, …). Resolution
    order mirrors the previous merger but returns the raw value
    rather than stringifying — the synth handles formatting.

    1. ``result['answer']`` — canonical from the real primitive.
    2. ``kwargs['answer']`` — when the LLM dispatched by name.
    3. ``args[1]`` — positional convention is ``commit(question, answer, evidence)``.
    4. ``args[0]`` — only as last resort for bare-arg fixtures."""
    if isinstance(commit.result, dict):
        a = commit.result.get("answer")
        if a not in (None, ""):
            return a
    a = commit.kwargs.get("answer")
    if a not in (None, ""):
        return a
    if len(commit.args) >= 2 and commit.args[1] not in (None, ""):
        return commit.args[1]
    if commit.args and commit.args[0] not in (None, ""):
        return commit.args[0]
    return None


def compute_hop_lineage(trace: Trace, commit: Call) -> tuple[tuple[Call, ...], bool]:
    """Return ``(lineage, is_surrogate)``. The lineage is the ordered
    sequence of search/fetch/extract calls that produced the committed
    value.

    **Primary path**: walk ``derived_from`` transitively from the
    commit and keep successful search/fetch/extract calls. This works
    when the LLM passed extract results into commit (lineage was
    inferred via the @traced ``_origin`` map).

    **Surrogate path**: when the primary chain has no extract (the
    LLM dispatched commit with a literal answer string and the trace
    lost lineage), collect every successful search/fetch/extract call
    between the most recent failed extract and the commit. Failed
    extracts mark dead ends; everything after the last failed extract
    is part of the eventual successful path. ``is_surrogate=True`` so
    the operator can tell which path produced this lineage."""
    primary_ids = {c.id for c in subgraph_for(trace, commit.id)}
    primary = [
        c
        for c in trace.calls
        if c.id in primary_ids
        and c.fn in ("search", "fetch", "extract")
        and not c.error
    ]
    if any(c.fn == "extract" for c in primary):
        return tuple(primary), False

    # Surrogate fallback — find the last failed extract, return all
    # successful search/fetch/extract calls after it (and before the
    # commit).
    commit_idx = next((i for i, c in enumerate(trace.calls) if c.id == commit.id), -1)
    if commit_idx < 0:
        return (), True
    last_failed_idx = -1
    for i in range(commit_idx - 1, -1, -1):
        c = trace.calls[i]
        if c.fn == "extract" and c.error:
            last_failed_idx = i
            break
    surrogate = [
        c
        for c in trace.calls[last_failed_idx + 1 : commit_idx]
        if c.fn in ("search", "fetch", "extract") and not c.error
    ]
    return tuple(surrogate), True


# ── Goal-similarity merging ───────────────────────────────────────────


_STOPWORDS = frozenset(
    "a an the and or but if of on in to for with by as at from is are was "
    "were be been being do does did has have had this that these those "
    "what which who whom whose when where why how it its i you he she we "
    "they them us our your their".split()
)
_TOKEN = re.compile(r"\w+")


def _tokens(text: str) -> list[str]:
    return [
        t.lower() for t in _TOKEN.findall(text or "") if t.lower() not in _STOPWORDS
    ]


def _bow(text: str) -> dict[str, float]:
    counts = Counter(_tokens(text))
    if not counts:
        return {}
    norm = math.sqrt(sum(v * v for v in counts.values()))
    return {k: v / norm for k, v in counts.items()}


def _bow_cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(a[k] * b[k] for k in a if k in b)


def _vec_cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, i: int) -> int:
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, i: int, j: int) -> None:
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[ri] = rj


def merge_by_goal(
    members: list[HopMember],
    *,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    threshold: float = GOAL_SIMILARITY_THRESHOLD,
) -> dict[str, list[HopMember]]:
    """Group members into equivalence classes by goal similarity.

    Uses LLM-embedded cosine when ``embed_fn`` is provided, otherwise
    BoW cosine over tokens (with stopword filtering) as a free
    fallback. Members from the SAME perturbation never merge — each
    perturbation has at most one hop per (perturbation_id, order).
    Returns ``{super_node_id: [members]}``."""
    n = len(members)
    if n == 0:
        return {}

    goals = [m.goal for m in members]
    sim = _build_similarity_fn(goals, embed_fn)

    pairs: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if members[i].perturbation_id == members[j].perturbation_id:
                continue
            score = sim(i, j)
            if score >= threshold:
                pairs.append((score, i, j))
    pairs.sort(reverse=True)

    uf = _UnionFind(n)
    for _score, i, j in pairs:
        uf.union(i, j)

    by_root: dict[int, list[int]] = {}
    for i in range(n):
        by_root.setdefault(uf.find(i), []).append(i)

    out: dict[str, list[HopMember]] = {}
    for idxs in by_root.values():
        sn_id = f"hop:{uuid.uuid4().hex[:8]}"
        out[sn_id] = [members[i] for i in idxs]
    return out


def _build_similarity_fn(
    goals: list[str],
    embed_fn: Callable[[list[str]], list[list[float]]] | None,
):
    """Return a (i, j) → float similarity callable. Tries embeddings
    first, falls back to BoW on any failure (empty embedding response,
    network error, dimension mismatch). The fallback is what makes
    this safe to call without a real LLM in tests."""
    if embed_fn is not None:
        try:
            vecs = embed_fn([g or " " for g in goals])
        except Exception:  # noqa: BLE001
            vecs = []
        if vecs and len(vecs) == len(goals):

            def _sim_emb(i: int, j: int) -> float:
                return _vec_cosine(vecs[i], vecs[j])

            return _sim_emb
    bows = [_bow(g) for g in goals]

    def _sim_bow(i: int, j: int) -> float:
        return _bow_cosine(bows[i], bows[j])

    return _sim_bow


# ── DAG construction ────────────────────────────────────────────────


def build_hop_dag(
    job_results: list,
    *,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    threshold: float = GOAL_SIMILARITY_THRESHOLD,
) -> HopDAG:
    """Build the merged hop DAG from per-hop ``JobResult``s.

    Drops jobs without a successful commit, groups the survivors by
    goal similarity, then wires parent_ids by walking each merged
    node's members back to their (perturbation_id, order-1)
    predecessor. The result is the only structure the synth sees."""
    members = extract_hop_members(job_results)
    if not members:
        return HopDAG(nodes={})

    groups = merge_by_goal(members, embed_fn=embed_fn, threshold=threshold)

    # Map (perturbation_id, order) → super-node id so we can resolve
    # cross-hop parent edges in O(1).
    member_to_node: dict[tuple[int, int], str] = {}
    for sn_id, group in groups.items():
        for m in group:
            member_to_node[(m.perturbation_id, m.order)] = sn_id

    nodes: dict[str, HopNode] = {}
    for sn_id, group in groups.items():
        # Pick a representative goal: the longest member's goal text
        # (longer goals tend to be more specific / informative).
        rep = max(group, key=lambda m: len(m.goal or ""))
        parent_ids: set[str] = set()
        for m in group:
            if m.order == 0:
                continue
            parent_sn = member_to_node.get((m.perturbation_id, m.order - 1))
            if parent_sn is not None and parent_sn != sn_id:
                parent_ids.add(parent_sn)
        nodes[sn_id] = HopNode(
            id=sn_id,
            goal=rep.goal,
            members=tuple(group),
            parent_ids=tuple(sorted(parent_ids)),
        )

    return HopDAG(nodes=nodes)


__all__ = [
    "build_hop_dag",
    "extract_hop_members",
    "compute_hop_lineage",
    "merge_by_goal",
    "GOAL_SIMILARITY_THRESHOLD",
]
