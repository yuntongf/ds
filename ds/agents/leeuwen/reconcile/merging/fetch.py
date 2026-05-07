"""Fetch-layer merging: group by URL identity.

This is the cheapest layer to merge correctly and the source of most
of the merged-DAG architecture's value. URL identity is deterministic
(no embeddings, no LLM, no fuzzy thresholds) and the strongest
content-grounding signal in the system: when 5 traces fetch the same
wiki page, you get one fetch super-node with 5 children, and the
downstream extracts pulling from that super-node become siblings whose
results can be cross-validated against shared evidence.

Multi-URL fetch calls (the model called ``fetch([url1, url2, url3])``)
are decomposed into virtual single-URL ``Call`` instances first, then
grouped by URL. Each virtual call's id is ``"{original_id}::{url}"`` so
the original call id is recoverable for downstream extract merging,
which needs to know which fetch super-node produced the Sources its
extract consumed.
"""

from __future__ import annotations

import uuid

from ...primitives import Sources
from ...trace import Call, Trace
from ..types import SuperNode


def _decompose_fetch(call: Call) -> list[Call]:
    """Split a multi-URL fetch into one virtual ``Call`` per fetched URL.

    Single-URL fetches still return a one-element list (the original
    call). UNKNOWN / error-bearing fetches surface as a single virtual
    member so the analyzer can still see them — the dead-branch
    detector wants to know about failed fetches too."""
    if call.error or not isinstance(call.result, Sources):
        return [call]
    items = call.result.items
    if len(items) <= 1:
        return [call]
    out: list[Call] = []
    for item in items:
        url = item.get("url", "")
        if not url:
            continue
        slice_sources = Sources(items=[dict(item)])
        out.append(
            Call(
                id=f"{call.id}::{url}",
                fn=call.fn,
                args=(url,),
                kwargs={},
                result=slice_sources,
                derived_from=list(call.derived_from),
                elapsed_ms=call.elapsed_ms,
                error=None,
            )
        )
    return out


def merge_fetches(
    traces: list[Trace],
) -> tuple[list[SuperNode], dict[tuple[int, str], list[str]]]:
    """Group every fetched URL across all traces into one super-node
    per distinct URL.

    Returns ``(super_nodes, lookup)`` where ``lookup`` maps
    ``(trace_idx, original_call_id)`` → list of fetch super-node ids
    that original call contributed to. A multi-URL fetch contributes to
    one super-node per URL it requested; extract merging uses this
    list to find every fetch super-node an extract drew evidence from."""
    by_url: dict[str, list[tuple[int, str, Call]]] = {}
    for ti, t in enumerate(traces):
        for c in t.calls:
            if c.fn != "fetch":
                continue
            for vc in _decompose_fetch(c):
                if (
                    vc.error
                    or not isinstance(vc.result, Sources)
                    or not vc.result.items
                ):
                    continue
                url = vc.result.items[0].get("url", "")
                if not url:
                    continue
                by_url.setdefault(url, []).append((ti, c.id, vc))

    super_nodes: list[SuperNode] = []
    lookup: dict[tuple[int, str], list[str]] = {}
    for url, entries in by_url.items():
        sn_id = f"fetch:{uuid.uuid4().hex[:8]}"
        super_nodes.append(
            SuperNode(
                id=sn_id,
                kind="fetch",
                members=tuple(vc for _, _, vc in entries),
                inputs=(),  # search inputs computed in dag.py
                consensus_value=url,
                is_consensus_unknown=False,
                has_disagreement=False,
                member_groups=(),
            )
        )
        for ti, original_id, _vc in entries:
            lookup.setdefault((ti, original_id), []).append(sn_id)
    return super_nodes, lookup
