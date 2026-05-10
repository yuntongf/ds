"""Focused tests for the multi-anchor / fan-in extension.

Covers the four touch-points where length>1 ``starting_contexts`` /
``starting_member_keys`` change behavior:
- judge prompt parsing (``member_ids`` list, with legacy fallback)
- judge anchor-validity filter (drops picks if ANY anchor is missing)
- executor upstream rendering (numbered FACTs vs single Known fact)
- reconciler parent wiring (one edge per anchor super-node)
"""
from __future__ import annotations

from ds.agents.leeuwen.execution import (
    JobResult,
    _build_upstream_hops,
    _format_upstream,
)
from ds.agents.leeuwen.judge import Frontier, _parse_judge_response
from ds.agents.leeuwen.planning import Job, StartingContext
from ds.agents.leeuwen.reconcile import (
    HopMember,
    build_hop_dag,
)
from ds.agents.leeuwen.trace import Call, Trace


# ── Judge schema parsing ────────────────────────────────────────────


def test_parse_judge_response_member_ids_list_single():
    raw = (
        '{"confident": false, "answer": null, "reasoning": "ok", '
        '"frontiers": [{"member_ids": ["p2.h1"], "hint": "h", "reason": "r"}]}'
    )
    j = _parse_judge_response(raw, n_frontiers=3)
    assert len(j.frontiers) == 1
    assert j.frontiers[0].member_keys == ((2, 1),)


def test_parse_judge_response_member_ids_list_fan_in():
    raw = (
        '{"confident": false, "answer": null, "reasoning": "ok", '
        '"frontiers": [{"member_ids": ["p0.h0", "p1.h0"], '
        '"hint": "reconcile", "reason": "disagreement"}]}'
    )
    j = _parse_judge_response(raw, n_frontiers=3)
    assert len(j.frontiers) == 1
    assert j.frontiers[0].member_keys == ((0, 0), (1, 0))


def test_parse_judge_response_legacy_member_id_string():
    """Older judge outputs / fixtures used a single ``member_id``
    string. Parser must still accept it as a 1-element list."""
    raw = (
        '{"confident": false, "answer": null, "reasoning": "ok", '
        '"frontiers": [{"member_id": "p3.h0", "hint": "h", "reason": "r"}]}'
    )
    j = _parse_judge_response(raw, n_frontiers=3)
    assert len(j.frontiers) == 1
    assert j.frontiers[0].member_keys == ((3, 0),)


def test_parse_judge_response_dedupes_within_pick():
    """A pick listing the same member twice should collapse to one."""
    raw = (
        '{"confident": false, "answer": null, "reasoning": "ok", '
        '"frontiers": [{"member_ids": ["p0.h0", "p0.h0"], '
        '"hint": "h", "reason": "r"}]}'
    )
    j = _parse_judge_response(raw, n_frontiers=3)
    assert j.frontiers[0].member_keys == ((0, 0),)


# ── Upstream rendering ──────────────────────────────────────────────


def _commit_call(answer: str = "ans") -> Call:
    return Call(
        id="c", fn="commit",
        args=("q", answer), kwargs={},
        result={"verdict": "supported", "answer": answer, "reason": ""},
        elapsed_ms=0,
    )


def test_format_upstream_single_anchor_renders_known_fact_block():
    sc = StartingContext(member_key=(0, 0), goal="find band", value="Beaches")
    out = _format_upstream([], starting_contexts=(sc,))
    # Single anchor → "Known fact" block (singular).
    assert "Known fact" in out
    assert "find band" in out
    assert "Beaches" in out


def test_format_upstream_fanin_renders_numbered_facts():
    sc1 = StartingContext(member_key=(0, 0), goal="find band", value="Beaches")
    sc2 = StartingContext(
        member_key=(1, 0), goal="find band", value="The Beaches Band"
    )
    out = _format_upstream([], starting_contexts=(sc1, sc2))
    # Multi-anchor → "Known facts" plural + numbered FACT 1 / FACT 2.
    assert "Known facts" in out
    assert "FACT 1" in out and "FACT 2" in out
    assert "Beaches" in out
    assert "The Beaches Band" in out


def test_build_upstream_hops_seeds_every_anchor_for_synthetic_pool():
    """Each anchor produces its own synthetic-URL seed so the agent
    can quote any of them verbatim in commit."""
    sc1 = StartingContext(member_key=(0, 0), goal="g0", value="v0")
    sc2 = StartingContext(member_key=(1, 0), goal="g1", value="v1")
    seeds = _build_upstream_hops([], starting_contexts=(sc1, sc2))
    assert (0, 0, "g0", "v0") in seeds
    assert (1, 0, "g1", "v1") in seeds


# ── Reconciler parent wiring ────────────────────────────────────────


def _trace_with_commit(answer: str = "ans") -> Trace:
    t = Trace()
    t.calls = [_commit_call(answer)]
    t.return_value = answer
    return t


def test_build_hop_dag_fanin_hop_has_multiple_parent_super_nodes():
    """A fan-in hop (order==0 with 2 starting_member_keys) must wire
    one parent edge per anchor super-node in the merged DAG."""
    # Two upstream hops in different perturbations, semantically different
    # so they DON'T merge.
    upstream_a = JobResult(
        job=Job(perturbation_id=0, order=0, goal="find the band", hint=""),
        trace=_trace_with_commit("Beaches"), status="ok",
    )
    upstream_b = JobResult(
        job=Job(perturbation_id=1, order=0, goal="find the year", hint=""),
        trace=_trace_with_commit("2006"), status="ok",
    )
    # Fan-in hop: order==0, anchors are p0.h0 and p1.h0.
    fanin_job = Job(
        perturbation_id=2,
        order=0,
        goal="combine band + year into a record",
        hint="",
        starting_member_keys=((0, 0), (1, 0)),
    )
    fanin_result = JobResult(
        job=fanin_job, trace=_trace_with_commit("(combined)"), status="ok",
    )
    dag = build_hop_dag(
        [upstream_a, upstream_b, fanin_result], threshold=0.5,
    )
    # 3 nodes (no goal merging since goals are distinct).
    assert len(dag.nodes) == 3
    # Find the fan-in node — its goal contains "combine".
    fanin_node = next(
        n for n in dag.nodes.values() if "combine" in n.goal
    )
    # Its parent_ids must contain the super-nodes of BOTH anchors.
    assert len(fanin_node.parent_ids) == 2


def test_build_hop_dag_single_anchor_keeps_one_parent():
    """Length-1 starting_member_keys still produces exactly one parent
    edge (i.e. the existing single-anchor behavior is preserved)."""
    upstream = JobResult(
        job=Job(perturbation_id=0, order=0, goal="find band", hint=""),
        trace=_trace_with_commit("Beaches"), status="ok",
    )
    extension_job = Job(
        perturbation_id=1,
        order=0,
        goal="find drummer",
        hint="",
        starting_member_keys=((0, 0),),
    )
    extension_result = JobResult(
        job=extension_job, trace=_trace_with_commit("Eliza"), status="ok",
    )
    dag = build_hop_dag([upstream, extension_result], threshold=0.5)
    assert len(dag.nodes) == 2
    extension_node = next(
        n for n in dag.nodes.values() if "drummer" in n.goal
    )
    assert len(extension_node.parent_ids) == 1


# ── HopMember plural starting_member_keys ───────────────────────────


def test_hop_member_starting_member_keys_default_empty_tuple():
    m = HopMember(0, 0, "g", "v")
    assert m.starting_member_keys == ()


def test_hop_member_starting_member_keys_records_fan_in_anchors():
    keys = ((0, 0), (1, 0))
    m = HopMember(2, 0, "g", "v", starting_member_keys=keys)
    assert m.starting_member_keys == keys


# ── Frontier shape ──────────────────────────────────────────────────


def test_frontier_member_keys_is_tuple():
    f = Frontier(member_keys=((0, 0), (1, 0)), hint="h", reason="r")
    assert f.member_keys == ((0, 0), (1, 0))


# ── Synth leaf-sources block ────────────────────────────────────────


def test_format_leaf_sources_lists_real_urls_per_leaf():
    """Every leaf's members contribute their resolved-evidence URLs to
    a deduped per-leaf list. Synthetic ``prior-hop-...`` URLs must be
    dropped from the rendered block (they were already flattened by
    ``_resolve_synthetic_evidence`` upstream)."""
    from ds.agents.leeuwen.synthesize import _format_leaf_sources

    leaf_a = JobResult(
        job=Job(perturbation_id=0, order=0, goal="find band", hint=""),
        trace=_trace_with_commit("Beaches"), status="ok",
    )
    leaf_b = JobResult(
        job=Job(perturbation_id=1, order=0, goal="find drummer", hint=""),
        trace=_trace_with_commit("Eliza"), status="ok",
    )
    dag = build_hop_dag([leaf_a, leaf_b], threshold=0.5)
    # Manually populate per-member resolved evidence: leaf_a cites two
    # real URLs and one synthetic one (which must be filtered out);
    # leaf_b cites one real URL.
    resolved = {
        (0, 0): (
            ("https://wiki/beaches", "Beaches won X"),
            ("https://news/award", "winner of 2006 award"),
            ("prior-hop-p3.h0:identify band", "Beaches"),  # synthetic — drop
        ),
        (1, 0): (
            ("https://wiki/drummer", "drummer is Eliza"),
        ),
    }
    rendered = _format_leaf_sources(dag, resolved)
    assert "LEAF SOURCES" in rendered
    assert "https://wiki/beaches" in rendered
    assert "https://news/award" in rendered
    assert "https://wiki/drummer" in rendered
    # Synthetic URL must NOT leak through.
    assert "prior-hop-" not in rendered


def test_format_leaf_sources_dedupes_within_a_leaf():
    """Two members of the same leaf citing the same URL produce one
    entry in that leaf's sources list."""
    from ds.agents.leeuwen.synthesize import _format_leaf_sources

    # Two members that merge into ONE leaf node (similar goals).
    leaf_a = JobResult(
        job=Job(perturbation_id=0, order=0, goal="find the band", hint=""),
        trace=_trace_with_commit("Beaches"), status="ok",
    )
    leaf_b = JobResult(
        job=Job(perturbation_id=1, order=0, goal="find the band", hint=""),
        trace=_trace_with_commit("Beaches"), status="ok",
    )
    dag = build_hop_dag([leaf_a, leaf_b], threshold=0.5)
    # Both members cite the SAME URL.
    resolved = {
        (0, 0): (("https://wiki/beaches", "Beaches won X"),),
        (1, 0): (("https://wiki/beaches", "Beaches were the winners"),),
    }
    rendered = _format_leaf_sources(dag, resolved)
    # The URL appears exactly once in the rendered leaf's list.
    assert rendered.count("https://wiki/beaches") == 1


def test_format_leaf_sources_empty_string_when_no_leaves():
    """An empty DAG (no leaves) renders no LEAF SOURCES block — the
    synth's user prompt skips the section entirely."""
    from ds.agents.leeuwen.reconcile import HopDAG
    from ds.agents.leeuwen.synthesize import _format_leaf_sources

    rendered = _format_leaf_sources(HopDAG(nodes={}), {})
    assert rendered == ""


def test_synthesis_leaf_sources_log_event_renders_per_leaf_urls():
    """The ``synthesis.leaf_sources`` event's terminal renderer surfaces
    each leaf's deduped real-URL list (same payload the synth LLM sees)
    so the operator can spot per-leaf provenance in the log."""
    from ds.agents.leeuwen.logger import LogEvent, format_event

    s = format_event(
        LogEvent(
            "synthesis.leaf_sources",
            {
                "leaves": [
                    {
                        "id": "hop:aaaa1111",
                        "members": [
                            {"id": "p0.h0", "committed": "Beaches"},
                            {"id": "p1.h0", "committed": "Beaches"},
                        ],
                        "sources": [
                            "https://wiki/beaches",
                            "https://news/award",
                        ],
                    },
                    {
                        "id": "hop:bbbb2222",
                        "members": [{"id": "p0.h1", "committed": "Eliza"}],
                        "sources": [],
                    },
                ]
            },
        )
    )
    assert "synth-sources" in s
    assert "2 leafs" in s or "2 leaf" in s
    assert "https://wiki/beaches" in s
    assert "https://news/award" in s
    # Empty-source leaf surfaces an explicit marker rather than vanishing.
    assert "no real-url sources cited" in s.lower()
