"""Extract-layer merging: shared input AND prompt similarity.

Two extracts merge iff:
  1. Their input fetch super-node sets are identical, AND
  2. Their prompts are sufficiently similar (cosine ≥ ``PROMPT_THRESHOLD``).

The strict input-set match is the safety net: extracts operating on
different evidence are different operations even if their prompts
look superficially similar. Without this guard, an extract on Pluto's
Wikipedia page and an extract on Mars's Wikipedia page (both asking
"what type of object is this?") would merge — a clear over-merge.

Different output schemas never merge — they have different contracts.
The analyzer's cross-validation rule will surface them as siblings on
the shared fetch instead.
"""

from __future__ import annotations

import math
import re
import uuid
from collections import Counter
from typing import Callable

from ...trace import Call, Trace
from ..types import SuperNode

PROMPT_THRESHOLD = 0.82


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


def _prompt_of(c: Call) -> str:
    return str(c.kwargs.get("prompt") or (c.args[1] if len(c.args) > 1 else ""))


def _input_fetch_supers_for_call(
    c: Call,
    trace_idx: int,
    trace_calls_by_id: dict[str, Call],
    fetch_lookup: dict[tuple[int, str], list[str]],
) -> frozenset[str]:
    """The set of fetch super-node ids this extract drew evidence from.

    Walks the extract's `derived_from` to find the immediate fetch
    call(s) it consumed, then maps each fetch call id to its super-
    node ids via the fetch_lookup."""
    out: set[str] = set()
    for dep_id in c.derived_from:
        dep = trace_calls_by_id.get(dep_id)
        if dep is None or dep.fn != "fetch":
            continue
        for sn_id in fetch_lookup.get((trace_idx, dep_id), []):
            out.add(sn_id)
    return frozenset(out)


def _output_schema_signature(c: Call) -> str:
    """Return a stable string signature of an extract's output shape.

    For schema-bearing extracts: the schema's JSON dump. For schema-
    less extracts: a sentinel `"<scalar>"` (everything that didn't ask
    for a schema is treated as homogeneous — they all want a string)."""
    schema = c.kwargs.get("schema")
    if schema is None:
        return "<scalar>"
    try:
        import json
        return json.dumps(schema, sort_keys=True, default=str)
    except Exception:  # noqa: BLE001
        return repr(schema)


class _UnionFind:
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


def merge_extracts(
    traces: list[Trace],
    fetch_lookup: dict[tuple[int, str], list[str]],
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> tuple[list[SuperNode], dict[tuple[int, str], str]]:
    """Group equivalent extract calls across all traces into super-nodes.

    Returns ``(super_nodes, lookup)`` where ``lookup`` maps
    ``(trace_idx, extract_call_id)`` → super-node id. Used by the
    analyzer to find which super-node any original extract call landed
    in (e.g. for terminal-detection)."""
    # Collect every successful extract call, paired with its trace
    # index, prompt, schema signature, and input fetch super-node set.
    items: list[tuple[int, Call, str, str, frozenset[str]]] = []
    for ti, t in enumerate(traces):
        by_id = {c.id: c for c in t.calls}
        for c in t.calls:
            if c.fn != "extract" or c.error:
                continue
            inputs = _input_fetch_supers_for_call(c, ti, by_id, fetch_lookup)
            items.append(
                (
                    ti,
                    c,
                    _prompt_of(c),
                    _output_schema_signature(c),
                    inputs,
                )
            )
    if not items:
        return [], {}

    prompts = [it[2] for it in items]
    if embed_fn is not None:
        try:
            vecs = embed_fn([p or " " for p in prompts])
        except Exception:  # noqa: BLE001
            vecs = []
        if vecs and len(vecs) == len(items):
            def psim(i: int, j: int) -> float:
                return _vec_cosine(vecs[i], vecs[j])
        else:
            bows = [_bow(p) for p in prompts]
            def psim(i: int, j: int) -> float:
                return _bow_cosine(bows[i], bows[j])
    else:
        bows = [_bow(p) for p in prompts]
        def psim(i: int, j: int) -> float:
            return _bow_cosine(bows[i], bows[j])

    pairs: list[tuple[float, int, int]] = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            # Strict input-set match: extracts on different evidence
            # are different operations.
            if items[i][4] != items[j][4]:
                continue
            # Different schemas never merge.
            if items[i][3] != items[j][3]:
                continue
            ps = psim(i, j)
            if ps < PROMPT_THRESHOLD:
                continue
            pairs.append((ps, i, j))
    pairs.sort(reverse=True)

    uf = _UnionFind(len(items))
    for _score, i, j in pairs:
        uf.union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(len(items)):
        groups.setdefault(uf.find(i), []).append(i)

    super_nodes: list[SuperNode] = []
    lookup: dict[tuple[int, str], str] = {}
    for idxs in groups.values():
        members = tuple(items[i][1] for i in idxs)
        # Inputs = the shared fetch super-node set (all members agree
        # by construction; pick any). Empty when extract had no fetch
        # input — defensive; the analyzer's filter rules will drop
        # such candidates as uncorroborated singletons.
        inputs = tuple(sorted(items[idxs[0]][4]))
        from ..dag import compute_consensus
        consensus_value, is_consensus_unknown, has_disagreement, member_groups = (
            compute_consensus(members)
        )
        sn_id = f"extract:{uuid.uuid4().hex[:8]}"
        super_nodes.append(
            SuperNode(
                id=sn_id,
                kind="extract",
                members=members,
                inputs=inputs,
                consensus_value=consensus_value,
                is_consensus_unknown=is_consensus_unknown,
                has_disagreement=has_disagreement,
                member_groups=member_groups,
            )
        )
        for i in idxs:
            ti, c, _p, _s, _ins = items[i]
            lookup[(ti, c.id)] = sn_id
    return super_nodes, lookup
