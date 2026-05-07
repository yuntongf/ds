"""Top-level merged-DAG construction.

Orchestrates the per-layer merging in bottom-up order (fetch → search
→ extract). Each layer's outputs feed the next; extract merging in
particular needs the fetch super-node lookup so it can group extracts
by their input-fetch identity.

Also exposes the per-super-node consensus computation that all three
mergers use to decide ``consensus_value`` / ``is_consensus_unknown`` /
``has_disagreement`` from a group of original ``Call`` instances."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Callable

from ..primitives import UNKNOWN
from ..trace import Call, Trace
from .merging.extract import merge_extracts
from .merging.fetch import merge_fetches
from .merging.search import merge_searches
from .types import MergedDAG, SuperNode


# ── Consensus computation (used by every layer's merger) ─────────────


def _normalize_value(value: Any) -> str:
    """Make heterogeneous values comparable for the consensus check.
    Mirrors the v1 reconciler's `_normalize` so cross-version test
    fixtures behave consistently."""
    if value is UNKNOWN:
        return "__unknown__"
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value).strip().lower()
    if isinstance(value, (dict, list)):
        try:
            return json.dumps(value, sort_keys=True, default=str)
        except Exception:  # noqa: BLE001
            return repr(value)
    return repr(value).lower()


def compute_consensus(
    members: tuple[Call, ...],
) -> tuple[Any, bool, bool, tuple[tuple[str, tuple[str, ...]], ...]]:
    """Group members by normalized result value, return:
    - ``consensus_value``: the modal value (lowest-id tiebreak when modes tie)
    - ``is_consensus_unknown``: True iff every member returned UNKNOWN
    - ``has_disagreement``: True iff ≥2 distinct non-UNKNOWN values exist
    - ``member_groups``: tuple of ``(normalized_key, member_ids)``, sorted
      descending by group size — surfaced as ``ConflictPoint.candidate_values``
      when the analyzer detects a conflict."""
    if not members:
        return UNKNOWN, True, False, ()
    groups: dict[str, list[Call]] = {}
    for m in members:
        key = _normalize_value(m.result)
        groups.setdefault(key, []).append(m)

    non_unknown_groups = {k: v for k, v in groups.items() if k != "__unknown__"}
    is_consensus_unknown = not non_unknown_groups
    has_disagreement = len(non_unknown_groups) >= 2

    if is_consensus_unknown:
        return UNKNOWN, True, False, _to_member_groups(groups)

    # Modal pick: largest group; ties broken by member-id lex order so
    # the consensus is deterministic across runs.
    sorted_keys = sorted(
        non_unknown_groups,
        key=lambda k: (-len(non_unknown_groups[k]), min(m.id for m in non_unknown_groups[k])),
    )
    winner_key = sorted_keys[0]
    winner_value = non_unknown_groups[winner_key][0].result

    return winner_value, False, has_disagreement, _to_member_groups(groups)


def _to_member_groups(
    groups: dict[str, list[Call]],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Stable, descending-by-size representation of value groups."""
    items = sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    return tuple(
        (key, tuple(sorted(m.id for m in members))) for key, members in items
    )


# ── Top-level orchestrator ───────────────────────────────────────────


def build_merged_dag(
    traces: list[Trace],
    *,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
) -> MergedDAG:
    """Bottom-up layered merging. Each merged layer's outputs feed the
    next: fetch URLs anchor extract merging, search URL overlap and
    fetch URL identity together compute the search → fetch edges.

    No LLM calls — the merging is purely structural + embedding-based."""
    fetch_supers, fetch_lookup = merge_fetches(traces)
    search_supers = merge_searches(traces, embed_fn=embed_fn)
    extract_supers, _extract_lookup = merge_extracts(
        traces, fetch_lookup, embed_fn=embed_fn
    )

    # Compute search → fetch edges. A fetch super-node's `inputs` is
    # the set of search super-node ids whose results contained the
    # fetched URL. We use the trace's `derived_from` lineage (which
    # points fetch → search via the depth-1 stamping) plus URL
    # presence in search results as a fallback when lineage is
    # missing (e.g. the model typed a URL by hand).
    fetch_supers = _wire_search_to_fetch_edges(
        fetch_supers, search_supers, traces
    )

    # Re-bundle into a dict keyed by id. Extract super-nodes already
    # carry their fetch inputs from the merger; fetches got their
    # search inputs above; searches have no upstream layer.
    super_nodes: dict[str, SuperNode] = {}
    for s in fetch_supers + search_supers + extract_supers:
        super_nodes[s.id] = s
    return MergedDAG(super_nodes=super_nodes)


def _wire_search_to_fetch_edges(
    fetch_supers: list[SuperNode],
    search_supers: list[SuperNode],
    traces: list[Trace],
) -> list[SuperNode]:
    """Stamp each fetch super-node's `inputs` with the search super-
    node ids that produced its URL. Two paths:

    1. **Lineage**: any of the fetch's member calls has `derived_from`
       containing a search call id. Look up that search call's super-
       node via member identity.
    2. **URL presence fallback**: the URL appears in some search
       super-node's consensus_value (a tuple of result URLs). When
       lineage is missing (LLM typed the URL by hand), this catches
       the search that surfaced it anyway."""
    # search_call_id → search_super_node_id
    search_by_call: dict[str, str] = {}
    for s in search_supers:
        for m in s.members:
            search_by_call[m.id] = s.id

    # url → set of search super-node ids that had it as a result
    search_by_url: dict[str, set[str]] = {}
    for s in search_supers:
        cv = s.consensus_value
        if isinstance(cv, tuple):
            for url in cv:
                search_by_url.setdefault(url, set()).add(s.id)

    out: list[SuperNode] = []
    for f in fetch_supers:
        inputs: set[str] = set()
        for m in f.members:
            for dep_id in m.derived_from:
                sn = search_by_call.get(dep_id)
                if sn is not None:
                    inputs.add(sn)
        # URL fallback: also pull search super-nodes whose results
        # contain THIS fetch's URL even when lineage didn't link them.
        url = f.consensus_value if isinstance(f.consensus_value, str) else ""
        for sn in search_by_url.get(url, set()):
            inputs.add(sn)
        out.append(
            SuperNode(
                id=f.id,
                kind=f.kind,
                members=f.members,
                inputs=tuple(sorted(inputs)),
                consensus_value=f.consensus_value,
                is_consensus_unknown=f.is_consensus_unknown,
                has_disagreement=f.has_disagreement,
                member_groups=f.member_groups,
            )
        )
    return out
