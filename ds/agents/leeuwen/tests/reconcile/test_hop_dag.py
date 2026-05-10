"""Tests for the hop-centric reconciler.

Covers:
- ``extract_hop_members`` (drops jobs without successful commits;
  pulls cited evidence from the supported commit's ``Call.extra``)
- ``merge_by_goal`` (cross-perturbation grouping by goal similarity)
- ``build_hop_dag`` (parent wiring; leaves; roots)
"""
from __future__ import annotations

from ds.agents.leeuwen.execution import JobResult
from ds.agents.leeuwen.planning import Job
from ds.agents.leeuwen.reconcile import (
    HopMember,
    build_hop_dag,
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


def _search(call_id: str, query: str = "q", n_urls: int = 0) -> Call:
    return Call(
        id=call_id, fn="search", args=(), kwargs={"query": query},
        result=[{"url": f"u{i}"} for i in range(n_urls)],
        elapsed_ms=0,
    )


def _commit(
    call_id: str,
    answer: object = "ans",
    supported: bool = True,
    evidence: list[tuple[str, str]] | None = None,
) -> Call:
    c = Call(
        id=call_id, fn="commit",
        args=("the question", answer), kwargs={},
        result={
            "verdict": "supported" if supported else "rejected",
            "answer": answer,
            "reason": "",
        },
        elapsed_ms=0,
    )
    if evidence:
        c.extra["evidence"] = list(evidence)
    return c


def _job_result(
    perturbation_id: int, order: int, goal: str, trace: Trace
) -> JobResult:
    return JobResult(
        job=Job(perturbation_id=perturbation_id, order=order, goal=goal, hint=""),
        trace=trace,
        status="ok",
    )


# ── extract_hop_members ──


def test_extract_hop_members_drops_jobs_without_successful_commits():
    """Jobs that failed, were cancelled, or have no supported commit
    don't produce a HopMember."""
    ok_trace = _trace(
        [_search("s"), _commit("c", answer="V")],
        return_value="V",
    )
    no_commit_trace = _trace([_search("s2")])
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


def test_extract_hop_members_pulls_evidence_from_commit_extra():
    """The cited (url, excerpt) pairs the dispatcher stamped onto
    `commit.extra["evidence"]` flow through onto the HopMember."""
    pairs = [("https://wiki/x", "X is a Y")]
    ok_trace = _trace(
        [_search("s"), _commit("c", answer="V", evidence=pairs)],
        return_value="V",
    )
    members = extract_hop_members([_job_result(0, 0, "g", ok_trace)])
    assert members[0].evidence == tuple(pairs)


def test_extract_hop_members_preserves_committed_value_type():
    """Committed values can be lists, dicts, or strings — the member
    keeps the raw type rather than stringifying."""
    trace = _trace(
        [_commit("c", answer=["A", "B", "C"])],
        return_value=["A", "B", "C"],
    )
    members = extract_hop_members([_job_result(0, 0, "g", trace)])
    assert members[0].committed_value == ["A", "B", "C"]


# ── merge_by_goal ──


def test_merge_by_goal_groups_similar_goals():
    """Members from different perturbations with similar goals end
    up in the same group; semantically distinct goals stay apart."""
    members = [
        HopMember(0, 0, "find the band that won the award", "Beaches"),
        HopMember(1, 0, "find the band that won the award", "Beaches"),
        HopMember(2, 0, "what is the population of France", "67M"),
    ]
    groups = merge_by_goal(members, embed_fn=None, threshold=0.5)
    sizes = sorted(len(g) for g in groups.values())
    assert sizes == [1, 2]


def test_merge_by_goal_never_merges_within_same_perturbation():
    """Even when goals are identical, two members from the same
    perturbation never merge."""
    members = [
        HopMember(0, 0, "same goal", "v0"),
        HopMember(0, 1, "same goal", "v1"),
    ]
    groups = merge_by_goal(members, embed_fn=None, threshold=0.0)
    assert len(groups) == 2


def test_merge_by_goal_uses_embed_fn_when_provided():
    """The embed_fn path is used when it returns a valid embedding
    matrix (one vector per goal)."""
    def embed(goals: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in goals]

    members = [
        HopMember(0, 0, "completely different", "a"),
        HopMember(1, 0, "totally unrelated text", "b"),
    ]
    groups = merge_by_goal(members, embed_fn=embed, threshold=0.9)
    assert len(groups) == 1


def test_merge_by_goal_falls_back_to_bow_on_embed_failure():
    """Embed_fn that raises gets transparently bypassed in favor of
    BoW similarity."""
    def broken_embed(_goals):
        raise RuntimeError("API down")

    members = [
        HopMember(0, 0, "find the band", "x"),
        HopMember(1, 0, "find the band", "y"),
    ]
    groups = merge_by_goal(members, embed_fn=broken_embed, threshold=0.5)
    assert len(groups) == 1


# ── build_hop_dag ──


def test_build_hop_dag_wires_per_perturbation_parents():
    """Within a single perturbation, hop N's parent is the merged
    super-node containing hop N-1."""
    h0 = _trace([_search("s"), _commit("c")])
    h1 = _trace([_search("s2"), _commit("c2")])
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
    assert roots[0].id in leaves[0].parent_ids


def test_build_hop_dag_merges_aligned_perturbations_into_one_chain():
    """Two perturbations that decomposed into similar goals at each
    order produce ONE chain with merged hop nodes."""
    job_results = [
        _job_result(
            0, 0, "find the band that won the award",
            _trace([_search("s"), _commit("c")]),
        ),
        _job_result(
            1, 0, "identify the band that won the award",
            _trace([_search("sB"), _commit("cB")]),
        ),
    ]
    dag = build_hop_dag(job_results, threshold=0.5)
    assert len(dag.nodes) == 1
    assert len(dag.nodes[next(iter(dag.nodes))].members) == 2


def test_build_hop_dag_keeps_distinct_chains_when_goals_differ():
    """Perturbations whose goals differ semantically stay separate."""
    job_results = [
        _job_result(
            0, 0, "what is the population of France",
            _trace([_search("s"), _commit("c")]),
        ),
        _job_result(
            1, 0, "who painted the mona lisa",
            _trace([_search("sB"), _commit("cB")]),
        ),
    ]
    dag = build_hop_dag(job_results, threshold=0.5)
    assert len(dag.nodes) == 2


def test_build_hop_dag_empty_when_no_successful_commits():
    job_results = [
        _job_result(0, 0, "g", _trace([_search("s")])),
    ]
    dag = build_hop_dag(job_results)
    assert len(dag.nodes) == 0
    assert dag.leaves() == []


def test_build_hop_dag_multi_perturbation_two_hop_alignment():
    """3 perturbations × 2 hops where all order-0 goals are similar
    and all order-1 goals are similar → 2 merged nodes."""
    def chain(pid: int) -> list[JobResult]:
        h0 = _trace([_search(f"s_{pid}_0"), _commit(f"c_{pid}_0")])
        h1 = _trace([_search(f"s_{pid}_1"), _commit(f"c_{pid}_1")])
        return [
            _job_result(pid, 0, "find the band", h0),
            _job_result(pid, 1, "find the drummer", h1),
        ]
    job_results = chain(0) + chain(1) + chain(2)
    dag = build_hop_dag(job_results, threshold=0.5)
    assert len(dag.nodes) == 2
    for n in dag.nodes.values():
        assert len(n.members) == 3
