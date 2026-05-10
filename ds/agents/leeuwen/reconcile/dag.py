"""Hop DAG construction.

Per-hop traces from the executor → list of ``HopMember``s → grouped
into ``HopNode``s by goal similarity → wired into a ``HopDAG``.

The flow is intentionally short and per-hop:

  build_hop_dag
    ├─ extract_hop_members(job_results)
    │    └─ for each successful job:
    │       ├─ find the supported commit call
    │       ├─ pull the cited (url, excerpt) evidence from the commit's
    │       │    `Call.extra` — the agent's self-reported provenance
    │       └─ HopMember(perturbation_id, order, goal, value, evidence, ...)
    ├─ merge_by_goal(members, embed_fn) — semantic clustering
    └─ wire_parents — hop N's parent is hop N-1 in the same perturbation
"""

from __future__ import annotations

import math
import re
import uuid
from collections import Counter
from typing import Any, Callable

from ..trace import Call, Trace
from .types import HopDAG, HopMember, HopNode, MemberKey

GOAL_SIMILARITY_THRESHOLD = 0.75


# ── Per-job extraction ───────────────────────────────────────────────


def extract_hop_members(
    job_results: list,
) -> list[HopMember]:
    """Build ``HopMember``s from per-hop ``JobResult``s.

    For each ok-status job whose hop reached a successful commit, emit
    one ``HopMember``. Jobs that failed, were cancelled, or never
    committed contribute nothing.

    When the originating plan was re-rooted at one or more DAG members
    (the judge picked a frontier), the job carries ``starting_member_keys``
    and ``order == 0`` for the new sub-chain's first hop; those keys are
    stamped on the emitted member so the reconciler can wire one parent
    edge per anchor via ``member_to_node`` lookup."""
    members: list[HopMember] = []
    for r in job_results:
        if r.status != "ok" or r.trace is None:
            continue
        member = _member_from_trace(
            r.trace,
            pid=r.job.perturbation_id,
            order=r.job.order,
            goal=r.job.goal,
            starting_member_keys=getattr(
                r.job, "starting_member_keys", ()
            ),
        )
        if member is not None:
            members.append(member)
    return members


def _member_from_trace(
    trace: Trace,
    *,
    pid: int,
    order: int,
    goal: str,
    starting_member_keys: tuple[MemberKey, ...] = (),
) -> HopMember | None:
    """Build one :class:`HopMember` from a trace, or ``None`` when the
    trace doesn't contain a successful commit."""
    commit = _find_supported_commit(trace)
    if commit is None:
        return None
    committed = _committed_value(commit)
    evidence = _commit_evidence(commit)
    return HopMember(
        perturbation_id=pid,
        order=order,
        goal=goal,
        committed_value=committed,
        evidence=evidence,
        starting_member_keys=tuple(starting_member_keys),
    )


def _commit_evidence(commit: Call) -> tuple[tuple[str, str], ...]:
    """Pull the matched (url, excerpt) pairs the dispatcher stamped onto
    the supported commit's ``Call.extra``. Empty tuple when missing
    (e.g. test fixtures that script commits without the evidence
    contract, or older traces that pre-date the field)."""
    raw = commit.extra.get("evidence") if hasattr(commit, "extra") else None
    if not raw:
        return ()
    out: list[tuple[str, str]] = []
    for item in raw:
        if (
            isinstance(item, (list, tuple))
            and len(item) == 2
            and isinstance(item[0], str)
            and isinstance(item[1], str)
        ):
            out.append((item[0], item[1]))
    return tuple(out)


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


def _compute_member_ancestors(
    members: list[HopMember],
) -> dict[MemberKey, set[MemberKey]]:
    """Per-member ancestor closure for the merge-time ancestry guard.

    A member's ancestors are the keys of every member transitively
    reachable through (a) its in-perturbation predecessors and (b) the
    fan-in / single-anchor chain through ``starting_member_keys``. We
    only walk through ``by_key`` (members that committed); a missing
    member breaks the walk, which is fine in practice because the
    cascade prevents committed-without-committed-predecessor patterns.

    Computed once per ``merge_by_goal`` call, memoized via ``cache``."""
    by_key: dict[MemberKey, HopMember] = {m.key: m for m in members}
    cache: dict[MemberKey, set[MemberKey]] = {}

    def ancestors_of(key: MemberKey) -> set[MemberKey]:
        if key in cache:
            return cache[key]
        # Pre-seed to break cycles — a fan-in member that transitively
        # reaches itself shouldn't recurse forever.
        cache[key] = set()
        m = by_key.get(key)
        if m is None:
            return cache[key]
        parent_keys: list[MemberKey] = []
        if m.order > 0:
            parent_keys.append((m.perturbation_id, m.order - 1))
        else:
            # order == 0: parents are ALL fan-in / single-anchor keys.
            parent_keys.extend(m.starting_member_keys)
        ancestors: set[MemberKey] = set()
        for pk in parent_keys:
            ancestors.add(pk)
            ancestors.update(ancestors_of(pk))
        cache[key] = ancestors
        return ancestors

    return {k: ancestors_of(k) for k in by_key}


def merge_by_goal(
    members: list[HopMember],
    *,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    threshold: float = GOAL_SIMILARITY_THRESHOLD,
) -> dict[str, list[HopMember]]:
    """Group members into equivalence classes by goal similarity.

    Uses LLM-embedded cosine when ``embed_fn`` is provided, otherwise
    BoW cosine over tokens (with stopword filtering) as a free fallback.

    A member never co-clusters with any of its ancestors — including
    transitively, through union-find. Before unioning two members, we
    check the cluster-level ancestor closures; if either cluster
    contains a key that's an ancestor of any key in the other cluster,
    the union is refused. This subsumes the same-perturbation guard
    (chain ancestors are a strict subset of full ancestors) and also
    rules out cross-iteration cycles when a re-rooted plan's hop happens
    to share goal similarity with one of its anchors. Returns
    ``{super_node_id: [members]}``."""
    n = len(members)
    if n == 0:
        return {}

    goals = [m.goal for m in members]
    sim = _build_similarity_fn(goals, embed_fn)
    ancestors_by_key = _compute_member_ancestors(members)

    pairs: list[tuple[float, int, int]] = []
    for i in range(n):
        for j in range(i + 1, n):
            score = sim(i, j)
            if score >= threshold:
                pairs.append((score, i, j))
    pairs.sort(reverse=True)

    uf = _UnionFind(n)
    # Per-cluster member-key set + ancestor-key closure, indexed by
    # current UF root. Updated at each accepted union.
    cluster_keys: dict[int, set[MemberKey]] = {
        i: {members[i].key} for i in range(n)
    }
    cluster_ancestors: dict[int, set[MemberKey]] = {
        i: set(ancestors_by_key.get(members[i].key, set())) for i in range(n)
    }

    for _score, i, j in pairs:
        ri, rj = uf.find(i), uf.find(j)
        if ri == rj:
            continue
        # Refuse if cluster ri contains any ancestor of cluster rj
        # (or vice versa). Subsumes the legacy same-perturbation guard
        # because in-perturbation predecessors are already ancestors.
        if cluster_keys[ri] & cluster_ancestors[rj]:
            continue
        if cluster_keys[rj] & cluster_ancestors[ri]:
            continue
        uf.union(i, j)
        new_root = uf.find(i)
        old_root = ri if new_root == rj else rj
        cluster_keys[new_root] = cluster_keys[ri] | cluster_keys[rj]
        cluster_ancestors[new_root] = (
            cluster_ancestors[ri] | cluster_ancestors[rj]
        )
        # Free the absorbed root's bookkeeping to keep the working set
        # bounded — it's never read again.
        cluster_keys.pop(old_root, None)
        cluster_ancestors.pop(old_root, None)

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
    member_to_node: dict[MemberKey, str] = {}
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
                # Re-rooted plans anchor their first hop to one or more
                # frontier MEMBERS the judge picked — single-anchor
                # extension uses one key, fan-in uses multiple. Each
                # anchor key resolves through the current super-node
                # membership map and contributes one parent edge. Root-
                # mode plans (empty starting_member_keys) have no parent
                # at order==0. The ancestry guard in merge_by_goal
                # prevents anchors from co-clustering into this same
                # super-node.
                for anchor_key in m.starting_member_keys:
                    parent_sn = member_to_node.get(anchor_key)
                    if parent_sn is not None and parent_sn != sn_id:
                        parent_ids.add(parent_sn)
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
    "merge_by_goal",
    "GOAL_SIMILARITY_THRESHOLD",
]
