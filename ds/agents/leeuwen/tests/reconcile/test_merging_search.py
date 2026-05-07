"""Tests for the search-layer merger (query similarity + URL Jaccard)."""
from __future__ import annotations

from ds.agents.leeuwen.reconcile.merging.search import (
    QUERY_THRESHOLD,
    URL_THRESHOLD,
    merge_searches,
)
from ds.agents.leeuwen.trace import Call, Trace


def _trace(calls: list[Call]) -> Trace:
    t = Trace()
    t.calls = calls
    return t


def _search_call(call_id: str, query: str, urls: list[str]) -> Call:
    return Call(
        id=call_id,
        fn="search",
        args=(query,),
        kwargs={},
        result=[{"title": "", "url": u, "snippet": ""} for u in urls],
        derived_from=[],
        elapsed_ms=0,
    )


def test_identical_queries_with_identical_urls_merge():
    t1 = _trace([_search_call("c1", "pluto dwarf planet", ["https://wiki/pluto"])])
    t2 = _trace([_search_call("c2", "pluto dwarf planet", ["https://wiki/pluto"])])
    nodes = merge_searches([t1, t2], embed_fn=None)
    assert len(nodes) == 1
    assert len(nodes[0].members) == 2


def test_similar_queries_with_overlapping_urls_merge():
    """Different phrasings of the same intent + URL overlap → merge."""
    t1 = _trace([_search_call(
        "c1", "pluto dwarf planet kuiper",
        ["https://wiki/pluto", "https://nasa.gov/pluto", "https://blog/pluto"],
    )])
    t2 = _trace([_search_call(
        "c2", "pluto dwarf planet",  # similar prompt
        ["https://wiki/pluto", "https://nasa.gov/pluto"],  # subset of URLs
    )])
    nodes = merge_searches([t1, t2], embed_fn=None)
    assert len(nodes) == 1


def test_similar_queries_with_disjoint_urls_do_not_merge():
    """Embedding similarity false-positive: superficially similar
    queries that hit different parts of the web. URL Jaccard = 0
    rejects the merge."""
    t1 = _trace([_search_call(
        "c1", "vintage MMORPG rerelease",
        ["https://reddit.com/r/oldschoolrunescape/x"],
    )])
    t2 = _trace([_search_call(
        "c2", "vintage MMORPG rerelease",
        ["https://mein-mmo.de/lineage-classic"],
    )])
    nodes = merge_searches([t1, t2], embed_fn=None)
    assert len(nodes) == 2  # unmerged


def test_dissimilar_queries_with_overlapping_urls_do_not_merge():
    """Same URL set returned for very different queries (rare but
    possible). Query similarity below threshold rejects the merge."""
    t1 = _trace([_search_call(
        "c1", "pluto astronomy",
        ["https://example.com/page"],
    )])
    t2 = _trace([_search_call(
        "c2", "totally unrelated random words",
        ["https://example.com/page"],
    )])
    nodes = merge_searches([t1, t2], embed_fn=None)
    assert len(nodes) == 2


def test_consensus_value_is_union_of_result_urls():
    """A merged search super-node's `consensus_value` = sorted tuple
    of every result URL across members."""
    t1 = _trace([_search_call("c1", "pluto", ["https://wiki/pluto"])])
    t2 = _trace([_search_call("c2", "pluto", ["https://wiki/pluto", "https://nasa/pluto"])])
    nodes = merge_searches([t1, t2], embed_fn=None)
    assert len(nodes) == 1
    cv = nodes[0].consensus_value
    assert isinstance(cv, tuple)
    assert "https://wiki/pluto" in cv
    assert "https://nasa/pluto" in cv


def test_thresholds_are_documented_and_present():
    assert QUERY_THRESHOLD == 0.85
    assert URL_THRESHOLD == 0.5


def test_embed_fn_used_when_provided():
    """When an embed_fn is wired, similarity uses vectors instead of
    BoW. We test this by providing an embed_fn that ALWAYS returns
    identical vectors, forcing similarity = 1.0 and verifying merging
    happens even when BoW similarity would be low."""
    t1 = _trace([_search_call("c1", "synonym A", ["https://shared/url"])])
    t2 = _trace([_search_call("c2", "different words", ["https://shared/url"])])

    def embed(texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    nodes = merge_searches([t1, t2], embed_fn=embed)
    assert len(nodes) == 1  # vectors identical → similarity 1.0 ≥ 0.85


def test_embed_fn_failure_falls_back_to_bow():
    """If the embed_fn raises, we silently fall back to BoW cosine."""
    t1 = _trace([_search_call("c1", "pluto", ["https://wiki/pluto"])])
    t2 = _trace([_search_call("c2", "pluto", ["https://wiki/pluto"])])

    def broken_embed(texts: list[str]) -> list[list[float]]:
        raise RuntimeError("embedding service down")

    nodes = merge_searches([t1, t2], embed_fn=broken_embed)
    assert len(nodes) == 1  # BoW fallback found the same identical merge


def test_no_search_calls_returns_empty_list():
    assert merge_searches([], embed_fn=None) == []
    t = _trace([])
    assert merge_searches([t], embed_fn=None) == []
