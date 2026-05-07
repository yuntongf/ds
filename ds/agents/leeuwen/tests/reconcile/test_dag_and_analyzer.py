"""End-to-end tests for the DAG orchestrator + analyzer pipeline.

Builds fixture traces (via the actual primitives where possible) and
asserts the analyzer's GraphInsights output. Pinned: extraction rules,
filter rules, fatal-issues path, the public reconcile_traces API."""
from __future__ import annotations

from ds.agents.leeuwen.primitives import UNKNOWN, Sources
from ds.agents.leeuwen.reconcile import (
    analyze,
    build_merged_dag,
    reconcile_traces,
)
from ds.agents.leeuwen.trace import Call, Trace


# ── Fixture builders ────────────────────────────────────────────────


def _trace(calls: list[Call]) -> Trace:
    t = Trace()
    t.calls = calls
    return t


def _search_call(call_id: str, query: str, urls: list[str]) -> Call:
    return Call(
        id=call_id, fn="search", args=(query,), kwargs={},
        result=[{"url": u, "title": "", "snippet": ""} for u in urls],
        derived_from=[], elapsed_ms=0,
    )


def _fetch_call(call_id: str, url: str, body: str = "...", deps: list[str] = ()) -> Call:
    return Call(
        id=call_id, fn="fetch", args=([url],), kwargs={},
        result=Sources(items=[{"url": url, "body": body}]),
        derived_from=list(deps), elapsed_ms=0,
    )


def _extract_call(call_id: str, prompt: str, value, fetch_id: str, schema=None) -> Call:
    return Call(
        id=call_id, fn="extract", args=(),
        kwargs={"prompt": prompt, "schema": schema},
        result=value, derived_from=[fetch_id], elapsed_ms=0,
    )


# ── DAG construction ────────────────────────────────────────────────


def test_full_chain_search_fetch_extract_produces_expected_supernodes():
    """One proposer's search → fetch → extract chain produces three
    super-nodes (one per call) and the extract's inputs include the
    fetch super-node."""
    s = _search_call("s1", "pluto dwarf planet", ["https://wiki/pluto"])
    f = _fetch_call("f1", "https://wiki/pluto", deps=["s1"])
    e = _extract_call("e1", "kind of object", "dwarf planet", "f1")
    dag = build_merged_dag([_trace([s, f, e])])
    assert len(dag.by_kind("search")) == 1
    assert len(dag.by_kind("fetch")) == 1
    assert len(dag.by_kind("extract")) == 1
    extract_super = dag.by_kind("extract")[0]
    fetch_super = dag.by_kind("fetch")[0]
    assert fetch_super.id in extract_super.inputs


def test_two_traces_with_same_url_share_a_fetch_super_node():
    s1 = _search_call("s1", "pluto", ["https://wiki/pluto"])
    f1 = _fetch_call("f1", "https://wiki/pluto", deps=["s1"])
    e1 = _extract_call("e1", "kind of object", "dwarf planet", "f1")
    s2 = _search_call("s2", "pluto", ["https://wiki/pluto"])
    f2 = _fetch_call("f2", "https://wiki/pluto", deps=["s2"])
    e2 = _extract_call("e2", "kind of object", "dwarf planet", "f2")

    dag = build_merged_dag([_trace([s1, f1, e1]), _trace([s2, f2, e2])])
    fetch_supers = dag.by_kind("fetch")
    assert len(fetch_supers) == 1
    assert len(fetch_supers[0].members) == 2


# ── Analyzer extraction rules ───────────────────────────────────────


def test_terminal_candidate_extracted_with_full_provenance():
    """Two proposers running the same chain → terminal extract has 2
    members → corroborated → candidate surfaces with full provenance."""
    s1 = _search_call("s1", "pluto", ["https://wiki/pluto"])
    f1 = _fetch_call("f1", "https://wiki/pluto", deps=["s1"])
    e1 = _extract_call("e1", "kind of object", "dwarf planet", "f1")
    s2 = _search_call("s2", "pluto", ["https://wiki/pluto"])
    f2 = _fetch_call("f2", "https://wiki/pluto", deps=["s2"])
    e2 = _extract_call("e2", "kind of object", "dwarf planet", "f2")
    dag = build_merged_dag([_trace([s1, f1, e1]), _trace([s2, f2, e2])])
    insights = analyze(dag)
    assert len(insights.candidates) == 1
    c = insights.candidates[0]
    assert c.value == "dwarf planet"
    assert c.member_count == 2
    assert "https://wiki/pluto" in c.sources
    assert "pluto" in c.search_queries
    assert any(step.kind == "search" for step in c.provenance)
    assert any(step.kind == "fetch" for step in c.provenance)
    assert any(step.kind == "extract" for step in c.provenance)


def test_conflict_at_extract_layer_surfaces():
    """Two extracts on the same fetch with different answers → a
    ConflictPoint at the extract layer."""
    s = _search_call("s1", "pluto", ["https://wiki/pluto"])
    f1 = _fetch_call("f1", "https://wiki/pluto", deps=["s1"])
    e1 = _extract_call("e1", "kind of object", "dwarf planet", "f1")
    f2 = _fetch_call("f2", "https://wiki/pluto", deps=["s1"])
    e2 = _extract_call("e2", "kind of object", "icy giant", "f2")
    dag = build_merged_dag([_trace([s, f1, e1]), _trace([s, f2, e2])])
    insights = analyze(dag)
    assert any(cf.layer == "extract" for cf in insights.conflicts)


def test_cross_validation_detected_for_siblings_on_shared_fetch():
    """Two extracts asking different prompts on the same fetch,
    agreeing on overlapping fields → a CrossValidation."""
    f = _fetch_call("f1", "https://wiki/pluto")
    e1 = _extract_call(
        "e1", "name and type",
        {"name": "Pluto", "type": "dwarf planet"},
        "f1", schema={"type": "object"},
    )
    e2 = _extract_call(
        "e2", "name and discovery year",
        {"name": "Pluto", "year": 1930},
        "f1", schema={"type": "object"},
    )
    dag = build_merged_dag([_trace([f, e1, e2])])
    insights = analyze(dag)
    assert any("name" in cv.agreed_fields for cv in insights.cross_validations)


# ── Analyzer filter rules ───────────────────────────────────────────


def test_all_unknown_terminal_dropped_from_candidates():
    """Terminal extract with consensus UNKNOWN → not surfaced as
    candidate; appears in dead_branches with reason `all_unknown_consensus`."""
    f = _fetch_call("f1", "https://wiki/pluto")
    e = _extract_call("e1", "kind of object", UNKNOWN, "f1")
    dag = build_merged_dag([_trace([f, e])])
    insights = analyze(dag)
    assert insights.candidates == ()
    assert any(d.reason == "all_unknown_consensus" for d in insights.dead_branches)


def test_uncorroborated_singleton_dropped():
    """Single proposer fetched a unique URL with no sibling extracts
    on it → uncorroborated_singleton, dropped from candidates."""
    f = _fetch_call("f1", "https://blog/random")
    e = _extract_call("e1", "kind of object", "something", "f1")
    dag = build_merged_dag([_trace([f, e])])
    insights = analyze(dag)
    assert insights.candidates == ()
    assert any(
        d.reason == "uncorroborated_singleton" for d in insights.dead_branches
    )


def test_corroborated_singleton_extract_kept_when_multiple_traces_fetched_same_url():
    """Single proposer's extract IS kept when the fetch URL was
    independently fetched by another proposer (even if no sibling
    extracts exist on this fetch)."""
    f1 = _fetch_call("f1", "https://wiki/pluto")
    e1 = _extract_call("e1", "kind of object", "dwarf planet", "f1")
    f2 = _fetch_call("f2", "https://wiki/pluto")  # second proposer fetches same URL
    dag = build_merged_dag([_trace([f1, e1]), _trace([f2])])
    insights = analyze(dag)
    # The fetch super-node has 2 members (both proposers) so the
    # extract's upstream has corroboration.
    assert insights.candidates


def test_fatal_issues_when_every_candidate_dropped():
    """Every terminal returned UNKNOWN → no candidates survive →
    fatal_issues populated."""
    f = _fetch_call("f1", "https://wiki/pluto")
    e1 = _extract_call("e1", "kind of object", UNKNOWN, "f1")
    f2 = _fetch_call("f2", "https://wiki/pluto")
    e2 = _extract_call("e2", "kind of object", UNKNOWN, "f2")
    dag = build_merged_dag([_trace([f, e1]), _trace([f2, e2])])
    insights = analyze(dag)
    assert insights.candidates == ()
    assert insights.fatal_issues
    assert "every candidate dropped" in insights.fatal_issues[0]


def test_no_traces_yields_fatal_no_terminal_candidates():
    dag = build_merged_dag([])
    insights = analyze(dag)
    assert insights.candidates == ()
    assert insights.fatal_issues
    assert "no terminal" in insights.fatal_issues[0]


# ── Public API ──────────────────────────────────────────────────────


def test_reconcile_traces_returns_graph_insights():
    s = _search_call("s1", "pluto", ["https://wiki/pluto"])
    f1 = _fetch_call("f1", "https://wiki/pluto", deps=["s1"])
    e1 = _extract_call("e1", "kind of object", "dwarf planet", "f1")
    f2 = _fetch_call("f2", "https://wiki/pluto", deps=["s1"])
    e2 = _extract_call("e2", "kind of object", "dwarf planet", "f2")
    insights = reconcile_traces([_trace([s, f1, e1]), _trace([s, f2, e2])])
    assert insights.candidates
    assert insights.candidates[0].value == "dwarf planet"
    assert insights.candidates[0].member_count == 2  # both proposers agreed
