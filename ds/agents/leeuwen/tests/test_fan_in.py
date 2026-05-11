"""Focused tests for the multi-anchor / fan-in extension.

Covers the four touch-points where length>1 ``starting_contexts`` /
``starting_member_keys`` change behavior:
- judge prompt parsing (``member_ids`` list, with legacy fallback)
- judge anchor-validity filter (drops picks if ANY anchor is missing)
- executor upstream rendering (unified `### <goal>` blocks per anchor)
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


def test_format_upstream_single_anchor_renders_unified_block():
    """Single-anchor frontier extension renders as the same flat
    `### <goal>\\nAnswer: <value>` shape as any other upstream entry —
    no special 'Known fact' / 'Hop N' label."""
    sc = StartingContext(member_key=(0, 0), goal="find band", value="Beaches")
    out = _format_upstream([], starting_contexts=(sc,))
    assert "### find band" in out
    assert "Answer: Beaches" in out
    # No legacy labels.
    assert "Known fact" not in out
    assert "Hop " not in out


def test_format_upstream_renders_cited_sources_after_answer():
    """When an upstream entry carries cited (url, excerpt) evidence,
    the rendered block includes a `Sources:` sub-section listing each
    pair — so the downstream agent can read both the resolved value
    AND the source quotes it can re-cite verbatim."""
    sc = StartingContext(
        member_key=(0, 0),
        goal="find band",
        value="Beaches",
        evidence=(
            ("https://wiki/band", "The Beaches won X"),
            ("https://news/award", "winner of 2006 award"),
        ),
    )
    out = _format_upstream([], starting_contexts=(sc,))
    assert "### find band" in out
    assert "Answer: Beaches" in out
    assert "Sources" in out
    assert "https://wiki/band" in out
    assert "The Beaches won X" in out
    assert "https://news/award" in out
    assert "winner of 2006 award" in out


def test_format_upstream_fanin_renders_one_block_per_anchor():
    """Fan-in (multi-anchor) renders ONE flat block per anchor — same
    shape as a single-anchor block, just repeated. The agent can't
    tell single-anchor from fan-in by inspecting upstream context
    (semantically they're equivalent: a set of resolved sub-answers)."""
    sc1 = StartingContext(member_key=(0, 0), goal="find band", value="Beaches")
    sc2 = StartingContext(
        member_key=(1, 0), goal="find drummer", value="Eliza"
    )
    out = _format_upstream([], starting_contexts=(sc1, sc2))
    # Two `### <goal>` blocks, one per anchor.
    assert out.count("### ") == 2
    assert "### find band" in out
    assert "Answer: Beaches" in out
    assert "### find drummer" in out
    assert "Answer: Eliza" in out
    # No legacy FACT 1 / FACT 2 numbering.
    assert "FACT 1" not in out


def test_build_upstream_hops_seeds_every_anchor_for_synthetic_pool():
    """Each anchor produces its own UpstreamHopRef so the proposer can
    seed the synthetic pool with that anchor's answer."""
    sc1 = StartingContext(member_key=(0, 0), goal="g0", value="v0")
    sc2 = StartingContext(member_key=(1, 0), goal="g1", value="v1")
    refs = _build_upstream_hops([], starting_contexts=(sc1, sc2))
    by_pid = {r.perturbation_id: r for r in refs}
    assert by_pid[0].goal == "g0" and by_pid[0].answer == "v0"
    assert by_pid[1].goal == "g1" and by_pid[1].answer == "v1"


def test_build_upstream_hops_carries_frontier_anchor_evidence():
    """StartingContext.evidence flows through onto the UpstreamHopRef
    so the downstream proposer pool gets the upstream's real-URL
    excerpts seeded under their original URLs."""
    sc = StartingContext(
        member_key=(0, 0),
        goal="find band",
        value="Beaches",
        evidence=(("https://wiki/band", "The Beaches won X"),),
    )
    refs = _build_upstream_hops([], starting_contexts=(sc,))
    assert refs[0].evidence == (("https://wiki/band", "The Beaches won X"),)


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


def test_n_perturbations_decreases_each_iteration_with_floor():
    """The per-iteration perturbation count decreases by 1 each
    iteration after the first, floored at 2 when the configured count
    is ≥ 2. Iteration 1 keeps the configured count; subsequent
    iterations subtract one until the floor."""
    from ds.agents.leeuwen.agent import LeeuwenAgent

    a = LeeuwenAgent(n_perturbations=5, llm=None, primitives=None)
    schedule = [a._n_perturbations_for_iteration(i) for i in range(1, 8)]
    assert schedule == [5, 4, 3, 2, 2, 2, 2]


def test_n_perturbations_respects_low_user_config():
    """When the user explicitly asks for fewer than the default floor
    (e.g. ``n_perturbations=1``), the schedule keeps that value rather
    than clamping up to 2."""
    from ds.agents.leeuwen.agent import LeeuwenAgent

    a = LeeuwenAgent(n_perturbations=1, llm=None, primitives=None)
    schedule = [a._n_perturbations_for_iteration(i) for i in range(1, 5)]
    # n=1 is below the default floor; the schedule clamps the floor to
    # the configured count and stays at 1 forever.
    assert schedule == [1, 1, 1, 1]


def test_n_perturbations_two_already_at_floor():
    """When the configured count equals the floor, every iteration
    returns that count — no decrease, no increase."""
    from ds.agents.leeuwen.agent import LeeuwenAgent

    a = LeeuwenAgent(n_perturbations=2, llm=None, primitives=None)
    schedule = [a._n_perturbations_for_iteration(i) for i in range(1, 5)]
    assert schedule == [2, 2, 2, 2]


def test_judge_emits_leaf_sources_and_appends_to_prompt():
    """The judge now sees the per-leaf real-URL provenance block the
    synth has always seen — both as the LLM-visible ``LEAF SOURCES``
    section in the user prompt AND as a ``judge.leaf_sources``
    structured log event for terminal visibility."""
    from ds.agents.leeuwen.judge import judge
    from ds.agents.leeuwen.llm import LLMClient
    from ds.agents.leeuwen.logger import LogEvent, Logger

    class RecordingLogger(Logger):
        def __init__(self) -> None:
            self.events: list[LogEvent] = []

        def emit(self, event: LogEvent) -> None:
            self.events.append(event)

    class RecordingLLM(LLMClient):
        def __init__(self) -> None:
            self.last_user_message: str = ""

        def chat(self, messages, **kw):  # noqa: ANN001
            del kw
            user = next(
                (m for m in messages if m.get("role") == "user"), None
            )
            self.last_user_message = (user or {}).get("content", "") or ""

            class _M:
                content = (
                    '{"confident": false, "answer": null, '
                    '"reasoning": "ok", "frontiers": []}'
                )

            class _C:
                message = _M()

            class _R:
                choices = [_C()]

            return _R()

        def embed(self, texts, **kw):  # noqa: ANN001
            del kw
            return [[0.0] for _ in texts]

    # DAG with one leaf citing a real source.
    leaf = JobResult(
        job=Job(perturbation_id=0, order=0, goal="find band", hint=""),
        trace=_trace_with_commit("Beaches"),
        status="ok",
    )
    leaf.trace.calls[-1].extra["evidence"] = [
        ("https://wiki/beaches", "Beaches won X"),
    ]
    dag = build_hop_dag([leaf], threshold=0.5)

    llm = RecordingLLM()
    rec = RecordingLogger()
    judge(question="who?", dag=dag, n_frontiers=2, llm=llm, logger=rec)

    # The structured log event is emitted with the per-leaf payload.
    kinds = [e.kind for e in rec.events]
    assert "judge.leaf_sources" in kinds, kinds
    leaves = next(
        e.data for e in rec.events if e.kind == "judge.leaf_sources"
    )["leaves"]
    assert len(leaves) == 1
    assert "https://wiki/beaches" in leaves[0]["sources"]

    # And the LLM's user prompt now ends with the LEAF SOURCES block.
    assert "LEAF SOURCES" in llm.last_user_message
    assert "https://wiki/beaches" in llm.last_user_message


def test_synthesize_emits_leaf_sources_log_event():
    """End-to-end: ``synthesize()`` must emit a ``synthesis.leaf_sources``
    event whenever the DAG has at least one leaf, so the operator's
    terminal log shows the per-leaf real-URL provenance the synth LLM
    is also reading."""
    from ds.agents.leeuwen.logger import LogEvent, Logger
    from ds.agents.leeuwen.synthesize import synthesize
    from ds.agents.leeuwen.tests.test_primitives import ScriptedLLM

    class RecordingLogger(Logger):
        def __init__(self) -> None:
            self.events: list[LogEvent] = []

        def emit(self, event: LogEvent) -> None:
            self.events.append(event)

    # Minimal DAG: one leaf with one member citing a real source.
    leaf = JobResult(
        job=Job(perturbation_id=0, order=0, goal="find band", hint=""),
        trace=_trace_with_commit("Beaches"),
        status="ok",
    )
    # Manually stamp evidence on the commit Call so the leaf has cited
    # sources to surface.
    leaf.trace.calls[-1].extra["evidence"] = [
        ("https://wiki/beaches", "Beaches won X"),
    ]
    dag = build_hop_dag([leaf], threshold=0.5)

    # Scripted LLM that emits a valid synth response.
    llm = ScriptedLLM(replies=['{"answer": "Beaches", "reasoning": "ok"}'])
    rec = RecordingLogger()
    synthesize(question="who?", dag=dag, llm=llm, logger=rec)

    kinds = [e.kind for e in rec.events]
    assert "synthesis.leaf_sources" in kinds, (
        f"expected synthesis.leaf_sources in {kinds}"
    )
    # The payload carries the structured per-leaf list with the real URL.
    payload = next(e.data for e in rec.events if e.kind == "synthesis.leaf_sources")
    leaves = payload["leaves"]
    assert len(leaves) == 1
    assert "https://wiki/beaches" in leaves[0]["sources"]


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
