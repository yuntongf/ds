"""Tests for the URL-identity fetch merger."""
from __future__ import annotations

from ds.agents.leeuwen.primitives import Sources
from ds.agents.leeuwen.reconcile.merging.fetch import merge_fetches
from ds.agents.leeuwen.trace import Call, Trace


def _trace(calls: list[Call]) -> Trace:
    t = Trace()
    t.calls = calls
    return t


def _fetch_call(call_id: str, url_to_body: dict[str, str]) -> Call:
    return Call(
        id=call_id,
        fn="fetch",
        args=(list(url_to_body),),
        kwargs={},
        result=Sources(items=[
            {"url": u, "body": b} for u, b in url_to_body.items()
        ]),
        derived_from=[],
        elapsed_ms=0,
    )


def test_two_traces_fetching_same_url_merge_to_one_super_node():
    t1 = _trace([_fetch_call("c1", {"https://wiki/pluto": "body A"})])
    t2 = _trace([_fetch_call("c2", {"https://wiki/pluto": "body A"})])
    super_nodes, lookup = merge_fetches([t1, t2])
    assert len(super_nodes) == 1
    sn = super_nodes[0]
    assert sn.kind == "fetch"
    assert sn.consensus_value == "https://wiki/pluto"
    assert len(sn.members) == 2
    assert lookup[(0, "c1")] == [sn.id]
    assert lookup[(1, "c2")] == [sn.id]


def test_distinct_urls_produce_distinct_super_nodes():
    t1 = _trace([_fetch_call("c1", {"https://wiki/pluto": "..."})])
    t2 = _trace([_fetch_call("c2", {"https://wiki/charon": "..."})])
    super_nodes, _ = merge_fetches([t1, t2])
    assert len(super_nodes) == 2
    urls = sorted(s.consensus_value for s in super_nodes)
    assert urls == ["https://wiki/charon", "https://wiki/pluto"]


def test_multi_url_fetch_decomposes_to_per_url_super_nodes():
    """A fetch([A, B]) call contributes to TWO super-nodes (one per URL)."""
    t = _trace([
        _fetch_call("c1", {
            "https://wiki/a": "A body",
            "https://wiki/b": "B body",
        }),
    ])
    super_nodes, lookup = merge_fetches([t])
    assert len(super_nodes) == 2
    # Original call id maps to BOTH super-nodes.
    assert len(lookup[(0, "c1")]) == 2


def test_multi_url_fetch_merges_with_other_traces_per_url():
    """A multi-URL fetch in trace 1 sharing one URL with a single-URL
    fetch in trace 2 → both contribute to that shared URL's super-node;
    only trace 1 contributes to the other URL's super-node."""
    t1 = _trace([
        _fetch_call("c1", {
            "https://wiki/a": "...", "https://wiki/b": "...",
        })
    ])
    t2 = _trace([_fetch_call("c2", {"https://wiki/a": "..."})])
    super_nodes, lookup = merge_fetches([t1, t2])
    assert len(super_nodes) == 2
    by_url = {s.consensus_value: s for s in super_nodes}
    assert len(by_url["https://wiki/a"].members) == 2  # both traces
    assert len(by_url["https://wiki/b"].members) == 1  # only trace 1


def test_fetch_with_different_bodies_for_same_url_flags_disagreement():
    """Same URL, different bodies → has_disagreement=True. Captures the
    "page changed mid-run" failure mode for downstream surfacing."""
    t1 = _trace([_fetch_call("c1", {"https://wiki/pluto": "version A"})])
    t2 = _trace([_fetch_call("c2", {"https://wiki/pluto": "version B is very different content"})])
    super_nodes, _ = merge_fetches([t1, t2])
    assert super_nodes[0].has_disagreement


def test_fetch_with_identical_bodies_no_disagreement():
    body = "Pluto is a dwarf planet."
    t1 = _trace([_fetch_call("c1", {"https://wiki/pluto": body})])
    t2 = _trace([_fetch_call("c2", {"https://wiki/pluto": body})])
    super_nodes, _ = merge_fetches([t1, t2])
    assert not super_nodes[0].has_disagreement


def test_fetch_with_error_excluded():
    """An errored fetch (e.g. HTTP failure) shouldn't form a super-node."""
    err_call = Call(
        id="c1", fn="fetch", args=(["https://broken"],), kwargs={},
        result=None, derived_from=[], elapsed_ms=0, error="HTTP 500",
    )
    t = _trace([err_call])
    super_nodes, lookup = merge_fetches([t])
    assert super_nodes == []
    assert lookup == {}
