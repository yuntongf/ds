"""Search-layer merging: query similarity AND URL overlap.

Two search calls merge iff both:
  1. Query similarity ≥ ``QUERY_THRESHOLD`` (cosine on embeddings,
     or BoW cosine fallback when no embed_fn is wired).
  2. Result URL Jaccard ≥ ``URL_THRESHOLD``.

The URL-overlap discriminator is the key signal. Embedding similarity
alone produces false positives — superficially similar queries that
hit different parts of the web ("vintage MMORPG rerelease" returning
an OSRS Reddit thread vs. the same query returning a German MMO blog
about Lineage Classic). Requiring URL overlap rejects these false
matches.

Greedy union-find over pairs sorted by composite similarity (highest
first). Equivalence is not transitive in general; we accept the
small fuzz this introduces and let the analyzer's downstream rules
handle residual ambiguity.
"""

from __future__ import annotations

import math
import re
import uuid
from collections import Counter
from typing import Callable

from ...trace import Call, Trace
from ..types import SuperNode

QUERY_THRESHOLD = 0.85
URL_THRESHOLD = 0.5


# Same English stoplist the v1 reconciler used so BoW fallback behaves
# consistently with prior behavior.
_STOPWORDS = frozenset(
    "a an the and or but if of on in to for with by as at from is are was "
    "were be been being do does did has have had this that these those "
    "what which who whom whose when where why how it its i you he she we "
    "they them us our your their".split()
)
_TOKEN = re.compile(r"\w+")


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text or "") if t.lower() not in _STOPWORDS]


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


def _query_of(c: Call) -> str:
    q = c.kwargs.get("query") or (c.args[0] if c.args else "")
    return str(q) if q else ""


def _result_urls(c: Call) -> set[str]:
    if not isinstance(c.result, list):
        return set()
    out: set[str] = set()
    for item in c.result:
        if isinstance(item, dict):
            url = item.get("url", "")
            if url:
                out.add(url)
    return out


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


class _UnionFind:
    """Tiny union-find for merging search calls. Index-based to keep
    it allocation-light for typical N ≤ 30 search calls per run."""

    def __init__(self, n: int):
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


def merge_searches(
    traces: list[Trace],
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> list[SuperNode]:
    """Group equivalent search calls across all traces into super-nodes.

    Equivalence: query similarity AND URL Jaccard both above threshold.
    Two distinct queries hitting the same web region cluster (good);
    two similar queries hitting disjoint regions don't (correct
    rejection of embedding false-positives)."""
    calls: list[Call] = []
    for t in traces:
        for c in t.calls:
            if c.fn == "search" and not c.error:
                calls.append(c)
    if not calls:
        return []

    queries = [_query_of(c) for c in calls]
    urls_per_call = [_result_urls(c) for c in calls]

    # Compute query similarity matrix.
    if embed_fn is not None:
        try:
            vecs = embed_fn([q or " " for q in queries])
        except Exception:  # noqa: BLE001
            vecs = []
        if vecs and len(vecs) == len(calls):
            def qsim(i: int, j: int) -> float:
                return _vec_cosine(vecs[i], vecs[j])
        else:
            bows = [_bow(q) for q in queries]
            def qsim(i: int, j: int) -> float:
                return _bow_cosine(bows[i], bows[j])
    else:
        bows = [_bow(q) for q in queries]
        def qsim(i: int, j: int) -> float:
            return _bow_cosine(bows[i], bows[j])

    # Collect candidate merge pairs (both thresholds satisfied), sorted
    # by composite similarity so highest-confidence merges happen first.
    pairs: list[tuple[float, int, int]] = []
    for i in range(len(calls)):
        for j in range(i + 1, len(calls)):
            qs = qsim(i, j)
            if qs < QUERY_THRESHOLD:
                continue
            js = _jaccard(urls_per_call[i], urls_per_call[j])
            if js < URL_THRESHOLD:
                continue
            pairs.append((qs + js, i, j))
    pairs.sort(reverse=True)

    uf = _UnionFind(len(calls))
    for _score, i, j in pairs:
        uf.union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(len(calls)):
        groups.setdefault(uf.find(i), []).append(i)

    super_nodes: list[SuperNode] = []
    for idxs in groups.values():
        members = tuple(calls[i] for i in idxs)
        # Consensus for a search super-node is the union of result URLs
        # — that's what downstream care about (the body of facts the
        # group surfaced). `has_disagreement` flips on if member queries
        # diverged enough that the URL sets had partial-but-not-full
        # overlap (informational; not a blocker).
        urls_union: set[str] = set()
        for c in members:
            urls_union |= _result_urls(c)
        partial_overlap = (
            len(idxs) > 1
            and any(
                urls_per_call[i] != urls_per_call[j]
                for i in idxs for j in idxs if i != j
            )
        )
        super_nodes.append(
            SuperNode(
                id=f"search:{uuid.uuid4().hex[:8]}",
                kind="search",
                members=members,
                inputs=(),  # search has no upstream layer in this design
                consensus_value=tuple(sorted(urls_union)),
                is_consensus_unknown=False,
                has_disagreement=partial_overlap,
                member_groups=(),
            )
        )
    return super_nodes
