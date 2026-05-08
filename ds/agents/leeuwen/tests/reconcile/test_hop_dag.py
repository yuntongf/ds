"""Tests for the hop-centric reconciler.

Covers:
- ``compute_hop_lineage`` (primary path + surrogate fallback)
- ``extract_hop_members`` (drops jobs without successful commits)
- ``merge_by_goal`` (cross-perturbation grouping by goal similarity)
- ``build_hop_dag`` (parent wiring; leaves; roots)
"""
from __future__ import annotations

from dataclasses import dataclass

from ds.agents.leeuwen.execution import JobResult
from ds.agents.leeuwen.planning import Job
from ds.agents.leeuwen.reconcile import (
    HopDAG,
    HopMember,
    build_hop_dag,
    compute_hop_lineage,
    extract_hop_members,
    merge_by_goal,
)
from ds.agents.leeuwen.trace import Call, Trace


# ── Fixture builders ────────────────────────────────────────────────


def _trace(calls: list[Call], return_value=None) -> Trace:
    t = Trace()
    t.calls = calls
    t.return_value = return_value
    return t


def _search(call_id: str, query: str = "q", n_urls: int = 0, deps: list[str] = ()) -> Call:
    return Call(
        id=call_id, fn="search", args=(), kwargs={"query": query},
        result=[{"url": f"u{i}"} for i in range(n_urls)],
        derived_from=list(deps), elapsed_ms=0,
    )


def _fetch(call_id: str, url: str = "u", deps: list[str] = ()) -> Call:
    return Call(
        id=call_id, fn="fetch", args=(), kwargs={},
        result={"url": url, "items": [{"url": url, "body": "..."}]},
        derived_from=list(deps), elapsed_ms=0,
    )


def _extract(
    call_id: str, prompt: str = "p", value="v", deps: list[str] = (), error: str | None = None
) -> Call:
    return Call(
        id=call_id, fn="extract", args=(), kwargs={"prompt": prompt},
        result=value if not error else None,
        derived_from=list(deps), elapsed_ms=0, error=error,
    )


def _commit(call_id: str, answer="ans", deps: list[str] = (), supported: bool = True) -> Call:
    return Call(
        id=call_id, fn="commit",
        args=("the question", answer, "evidence"), kwargs={},
        result={"verdict": "supported" if supported else "rejected", "answer": answer, "reason": ""},
        derived_from=list(deps), elapsed_ms=0,
    )


def _job_result(
    perturbation_id: int, order: int, goal: str, trace: Trace
) -> JobResult:
    return JobResult(
        job=Job(perturbation_id=perturbation_id, order=order, goal=goal, hint=""),
        trace=trace,
        status="ok",
    )


# ── compute_hop_lineage ──


def test_lineage_primary_path_via_derived_from():
    """When commit's derived_from chains to the extract, lineage is
    the search → fetch → extract subgraph (in trace order)."""
    s = _search("s")
    f = _fetch("f", deps=["s"])
    e = _extract("e", value="V", deps=["f"])
    c = _commit("c", answer="V", deps=["e"])
    trace = _trace([s, f, e, c], return_value="V")
    lineage, surrogate = compute_hop_lineage(trace, c)
    assert not surrogate
    assert [x.id for x in lineage] == ["s", "f", "e"]


def test_lineage_surrogate_when_commit_has_no_extract_dep():
    """When commit's derived_from is empty (LLM passed literal answer
    string), the surrogate path returns calls between the commit and
    the most recent failed extract (or trace start)."""
    s = _search("s")
    f = _fetch("f", deps=["s"])
    e_failed = _extract("e_failed", error="boom")
    e_ok = _extract("e_ok", value="V", deps=["f"])
    c = _commit("c", answer="V", deps=[])  # ← no derived_from
    trace = _trace([s, f, e_failed, e_ok, c], return_value="V")
    lineage, surrogate = compute_hop_lineage(trace, c)
    assert surrogate
    # Surrogate skips the failed extract and everything before it;
    # only the successful e_ok survives because it's after e_failed.
    assert [x.id for x in lineage] == ["e_ok"]


def test_lineage_surrogate_includes_full_trace_when_no_failed_extract():
    """When no failed extract exists, the surrogate covers the whole
    pre-commit trace (every successful search/fetch/extract)."""
    s = _search("s")
    f = _fetch("f", deps=["s"])
    e = _extract("e", value="V", deps=["f"])
    c = _commit("c", answer="V", deps=[])
    trace = _trace([s, f, e, c], return_value="V")
    lineage, surrogate = compute_hop_lineage(trace, c)
    assert surrogate
    assert [x.id for x in lineage] == ["s", "f", "e"]


def test_lineage_filters_out_failed_calls_in_primary_path():
    """Errored calls in the derived_from closure are excluded from
    the lineage."""
    s = _search("s")
    f_bad = Call(
        id="f_bad", fn="fetch", args=(), kwargs={}, result=None,
        derived_from=["s"], elapsed_ms=0, error="boom",
    )
    f = _fetch("f", deps=["s"])
    e = _extract("e", deps=["f", "f_bad"])
    c = _commit("c", deps=["e"])
    trace = _trace([s, f_bad, f, e, c])
    lineage, _ = compute_hop_lineage(trace, c)
    assert "f_bad" not in [x.id for x in lineage]


# ── extract_hop_members ──


def test_extract_hop_members_drops_jobs_without_successful_commits():
    """Jobs that failed, were cancelled, or have no supported commit
    don't produce a HopMember."""
    s = _search("s")
    e = _extract("e", value="V", deps=["s"])
    c = _commit("c", answer="V", deps=["e"])
    ok_trace = _trace([s, e, c], return_value="V")

    no_commit_trace = _trace([_search("s2")])  # never committed

    rejected_commit_trace = _trace(
        [_search("s3"), _commit("c3", supported=False)]
    )

    job_results = [
        _job_result(0, 0, "the goal", ok_trace),
        _job_result(1, 0, "another goal", no_commit_trace),
        _job_result(2, 0, "third goal", rejected_commit_trace),
        # cancelled
        JobResult(
            job=Job(perturbation_id=3, order=0, goal="cancelled", hint=""),
            trace=None, status="cancelled",
        ),
    ]
    members = extract_hop_members(job_results)
    assert len(members) == 1
    assert members[0].perturbation_id == 0
    assert members[0].committed_value == "V"


def test_extract_hop_members_preserves_committed_value_type():
    """Committed values can be lists, dicts, or strings — the member
    keeps the raw type rather than stringifying."""
    e = _extract("e", value=["A", "B", "C"])
    c = _commit("c", answer=["A", "B", "C"], deps=["e"])
    trace = _trace([e, c], return_value=["A", "B", "C"])
    members = extract_hop_members([_job_result(0, 0, "g", trace)])
    assert members[0].committed_value == ["A", "B", "C"]


# ── merge_by_goal ──


def test_merge_by_goal_groups_similar_goals():
    """Members from different perturbations with similar goals end
    up in the same group; semantically distinct goals stay apart."""
    members = [
        HopMember(0, 0, "find the band that won the award", "Beaches", (), False),
        HopMember(1, 0, "find the band that won the award", "Beaches", (), False),
        HopMember(2, 0, "what is the population of France", "67M", (), False),
    ]
    groups = merge_by_goal(members, embed_fn=None, threshold=0.5)
    # The two identical-goal members merge; the unrelated one is alone.
    sizes = sorted(len(g) for g in groups.values())
    assert sizes == [1, 2]


def test_merge_by_goal_never_merges_within_same_perturbation():
    """Even when goals are identical, two members from the same
    perturbation never merge (each perturbation has at most one hop
    per (perturbation_id, order))."""
    members = [
        HopMember(0, 0, "same goal", "v0", (), False),
        HopMember(0, 1, "same goal", "v1", (), False),
    ]
    groups = merge_by_goal(members, embed_fn=None, threshold=0.0)
    assert len(groups) == 2


def test_merge_by_goal_uses_embed_fn_when_provided():
    """The embed_fn path is used when it returns a valid embedding
    matrix (one vector per goal). Verify by passing a stub that maps
    every goal to the same vector — they should all merge."""
    def embed(goals: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in goals]

    members = [
        HopMember(0, 0, "completely different", "a", (), False),
        HopMember(1, 0, "totally unrelated text", "b", (), False),
    ]
    groups = merge_by_goal(members, embed_fn=embed, threshold=0.9)
    # Both goals get the same embedding → cosine = 1.0 → merge.
    assert len(groups) == 1


def test_merge_by_goal_falls_back_to_bow_on_embed_failure():
    """Embed_fn that raises gets transparently bypassed in favor of
    BoW similarity."""
    def broken_embed(_goals):
        raise RuntimeError("API down")

    members = [
        HopMember(0, 0, "find the band", "x", (), False),
        HopMember(1, 0, "find the band", "y", (), False),
    ]
    groups = merge_by_goal(members, embed_fn=broken_embed, threshold=0.5)
    # BoW fallback finds them similar; one group.
    assert len(groups) == 1


# ── build_hop_dag ──


def test_build_hop_dag_wires_per_perturbation_parents():
    """Within a single perturbation, hop N's parent is the merged
    super-node containing hop N-1."""
    s = _search("s")
    e = _extract("e", deps=["s"])
    c = _commit("c", deps=["e"])
    h0 = _trace([s, e, c])
    s2 = _search("s2")
    e2 = _extract("e2", deps=["s2"])
    c2 = _commit("c2", deps=["e2"])
    h1 = _trace([s2, e2, c2])

    job_results = [
        _job_result(0, 0, "find the band", h0),
        _job_result(0, 1, "find the drummer", h1),
    ]
    dag = build_hop_dag(job_results)
    assert len(dag.nodes) == 2
    roots = dag.roots()
    leaves = dag.leaves()
    assert len(roots) == 1 and len(leaves) == 1
    assert roots[0].goal == "find the band"
    assert leaves[0].goal == "find the drummer"
    # Leaf's parent is the root.
    assert roots[0].id in leaves[0].parent_ids


def test_build_hop_dag_merges_aligned_perturbations_into_one_chain():
    """Two perturbations that decomposed into similar goals at each
    order produce ONE chain with merged hop nodes."""
    s = _search("s")
    e = _extract("e", deps=["s"])
    c = _commit("c", deps=["e"])
    s_b = _search("sB")
    e_b = _extract("eB", deps=["sB"])
    c_b = _commit("cB", deps=["eB"])

    job_results = [
        _job_result(0, 0, "find the band that won the award", _trace([s, e, c])),
        _job_result(1, 0, "identify the band that won the award", _trace([s_b, e_b, c_b])),
    ]
    dag = build_hop_dag(job_results, threshold=0.5)
    # Both perturbations' order-0 hops merge by goal similarity.
    assert len(dag.nodes) == 1
    assert len(dag.nodes[next(iter(dag.nodes))].members) == 2


def test_build_hop_dag_keeps_distinct_chains_when_goals_differ():
    """Perturbations whose goals differ semantically stay separate."""
    s = _search("s")
    e = _extract("e", deps=["s"])
    c = _commit("c", deps=["e"])
    s_b = _search("sB")
    e_b = _extract("eB", deps=["sB"])
    c_b = _commit("cB", deps=["eB"])

    job_results = [
        _job_result(0, 0, "what is the population of France", _trace([s, e, c])),
        _job_result(1, 0, "who painted the mona lisa", _trace([s_b, e_b, c_b])),
    ]
    dag = build_hop_dag(job_results, threshold=0.5)
    assert len(dag.nodes) == 2


def test_build_hop_dag_empty_when_no_successful_commits():
    job_results = [
        _job_result(0, 0, "g", _trace([_search("s")])),  # no commit
    ]
    dag = build_hop_dag(job_results)
    assert len(dag.nodes) == 0
    assert dag.leaves() == []


def test_build_hop_dag_multi_perturbation_two_hop_alignment():
    """3 perturbations × 2 hops where all order-0 goals are similar
    and all order-1 goals are similar → 2 merged nodes (one per
    order), with order-1 having order-0 as parent."""
    def chain(pid: int) -> list[JobResult]:
        s0 = _search(f"s_{pid}_0")
        e0 = _extract(f"e_{pid}_0", deps=[s0.id])
        c0 = _commit(f"c_{pid}_0", deps=[e0.id])
        s1 = _search(f"s_{pid}_1")
        e1 = _extract(f"e_{pid}_1", deps=[s1.id])
        c1 = _commit(f"c_{pid}_1", deps=[e1.id])
        return [
            _job_result(pid, 0, "find the band", _trace([s0, e0, c0])),
            _job_result(pid, 1, "find the drummer", _trace([s1, e1, c1])),
        ]
    job_results = chain(0) + chain(1) + chain(2)
    dag = build_hop_dag(job_results, threshold=0.5)
    # Two merged nodes: one per order.
    assert len(dag.nodes) == 2
    # Each node has 3 members (one per perturbation).
    for n in dag.nodes.values():
        assert len(n.members) == 3
