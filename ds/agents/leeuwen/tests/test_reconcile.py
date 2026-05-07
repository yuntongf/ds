"""Tests for subgraph extraction, clustering, and tiered reconciliation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ds.agents.leeuwen.llm import LLMClient
from ds.agents.leeuwen.primitives import UNKNOWN, Sources
from ds.agents.leeuwen.reconcile import (
    answer_calls,
    cluster_subtasks,
    reconcile_cluster,
    reconcile_traces,
    subgraph_for,
)
from ds.agents.leeuwen.trace import Call, Trace


@dataclass
class _M:
    content: str


@dataclass
class _C:
    message: _M


@dataclass
class _R:
    choices: list


class StubLLM(LLMClient):
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, **kw):
        return _R([_C(_M(self.replies.pop(0) if self.replies else ""))])

    def embed(self, texts, **kw):
        return [[0.0] for _ in texts]


# ── Helpers to build synthetic traces ──


def _trace_with(question_value: Any, sources: list[str]) -> Trace:
    """Build a trace shaped like search → fetch → extract producing `question_value`."""
    tr = Trace()
    s_call = Call(
        id="s1", fn="search", args=("ratio of pluto to charon",), kwargs={},
        result=[{"url": u, "title": "", "snippet": ""} for u in sources],
        derived_from=[], elapsed_ms=0,
    )
    f_call = Call(
        id="f1", fn="fetch", args=(sources,), kwargs={},
        result=Sources(items=[{"url": u, "body": "..."} for u in sources]),
        derived_from=["s1"], elapsed_ms=0,
    )
    e_call = Call(
        id="e1", fn="extract",
        args=(f_call.result,),
        kwargs={"prompt": "What is the diameter ratio of Pluto to Charon?"},
        result=question_value, derived_from=["f1"], elapsed_ms=0,
    )
    tr.calls = [s_call, f_call, e_call]
    return tr


# ── Subgraph extraction ──


def test_subgraph_for_returns_full_chain():
    tr = _trace_with("0.5", ["https://wiki/pluto"])
    sg = subgraph_for(tr, "e1")
    assert sorted(c.id for c in sg) == ["e1", "f1", "s1"]


def test_answer_calls_picks_unconsumed_extracts():
    tr = _trace_with("0.5", ["https://wiki/pluto"])
    leaves = answer_calls(tr)
    assert [c.id for c in leaves] == ["e1"]


# ── Clustering ──


def test_clustering_groups_semantically_similar_extracts():
    t1 = _trace_with("0.5", ["https://wiki/pluto"])
    t2 = _trace_with("0.51", ["https://wiki/charon"])
    t3 = _trace_with("rocky", ["https://wiki/mercury"])
    # Override t3's prompt to be about a different question entirely.
    t3.calls[-1].kwargs["prompt"] = "What is the surface composition of Mercury?"
    t3.calls[0].args = ("mercury surface composition",)

    clusters = cluster_subtasks([t1, t2, t3], threshold=0.3)
    sizes = sorted(len(c) for c in clusters)
    assert sizes == [1, 2]


# ── Reconciliation tiers ──


def test_unanimous_agreement_high_confidence():
    """Same value reached via DISJOINT fetch URL sets — the cross-source
    boost fires, agreement becomes `cross_source` (the strongest tier-1
    label), confidence stays `high`."""
    t1 = _trace_with("0.5", ["https://wikipedia.org/pluto"])
    t2 = _trace_with("0.5", ["https://wikipedia.org/charon"])
    res = reconcile_traces([t1, t2], llm=None)
    verified = res.verified()
    assert len(verified) == 1
    assert verified[0].agreement == "cross_source"
    assert verified[0].confidence == "high"
    assert verified[0].value == "0.5"


def test_unanimous_without_disjoint_sources_stays_unanimous():
    """Same value reached via the SAME source URL — no cross-source
    boost, agreement stays `unanimous`."""
    t1 = _trace_with("0.5", ["https://wikipedia.org/pluto"])
    t2 = _trace_with("0.5", ["https://wikipedia.org/pluto"])
    res = reconcile_traces([t1, t2], llm=None)
    verified = res.verified()
    assert verified[0].agreement == "unanimous"
    assert verified[0].confidence == "high"


def test_majority_with_trusted_source_wins():
    t1 = _trace_with("0.5", ["https://wikipedia.org/pluto"])
    t2 = _trace_with("0.5", ["https://wikipedia.org/charon"])
    t3 = _trace_with("0.7", ["https://random-blog.example.com/post"])
    res = reconcile_traces([t1, t2, t3], llm=None)
    verified = res.verified()
    assert verified[0].value == "0.5"
    assert verified[0].agreement in ("majority", "unanimous")


def test_cluster_member_carries_pipeline_string():
    """Each ClusterAnswer now has a `pipeline` summary built from the
    leaf's subgraph — used by the synthesizer's via: chain. Format:
    `search 'q' → fetch [...] → extract 'prompt' → 'answer'`."""
    t = _trace_with("0.5", ["https://wiki/pluto"])
    res = reconcile_traces([t], llm=None)
    cluster = res.clusters[0]
    member = cluster.members[0]
    assert member.pipeline
    assert "search" in member.pipeline
    assert "fetch" in member.pipeline
    assert "extract" in member.pipeline
    assert "→" in member.pipeline


def test_cluster_member_carries_search_queries():
    """ClusterAnswer.search_queries now lists the queries that produced
    this leaf's evidence — surfaces in the cluster judge's CANDIDATES
    block so it can disambiguate by search context."""
    t = _trace_with("0.5", ["https://wiki/pluto"])
    res = reconcile_traces([t], llm=None)
    member = res.clusters[0].members[0]
    assert "ratio of pluto to charon" in member.search_queries


def test_to_summary_includes_search_queries_and_pipeline():
    t = _trace_with("0.5", ["https://wiki/pluto"])
    res = reconcile_traces([t], llm=None)
    summary = res.clusters[0].members[0].to_summary()
    assert "search_queries" in summary
    assert "pipeline" in summary
    assert summary["search_queries"]
    assert summary["pipeline"]


def test_synthesize_clusters_format_includes_via_chain():
    """The synthesizer's _format_clusters helper should render a `via:`
    block per cluster member with the pipeline summary, so the synth's
    final answer can cite chain-of-evidence."""
    from ds.agents.leeuwen.synthesize import _format_clusters

    t1 = _trace_with("0.5", ["https://wiki/pluto"])
    t2 = _trace_with("0.5", ["https://wiki/charon"])
    res = reconcile_traces([t1, t2], llm=None)
    rendered = _format_clusters(res.verified())
    assert "via:" in rendered
    assert "[member 0]" in rendered and "[member 1]" in rendered
    # Each via-line has a chain.
    assert "search" in rendered and "fetch" in rendered and "extract" in rendered


def test_singleton_cluster_kept_as_evidence():
    t = _trace_with("Pluto", ["https://wiki/pluto"])
    res = reconcile_traces([t], llm=None)
    assert len(res.singletons()) == 1
    assert res.singletons()[0].agreement == "singleton"


def test_judge_emits_cluster_judge_event_with_input_and_verdict():
    """When the reconciler's judge runs, it should emit a `cluster.judge`
    event carrying both the candidates it saw AND the verdict — for
    debugging 'why did it pick that?'."""
    from ds.agents.leeuwen.logger import LogEvent, Logger

    class RecordingLogger(Logger):
        def __init__(self):
            self.events: list[LogEvent] = []

        def emit(self, event: LogEvent) -> None:
            self.events.append(event)

    rec = RecordingLogger()
    # Three different answers, untrusted sources — forces tier-3 judge.
    t1 = _trace_with("alpha", ["https://blog-a.example.com/x"])
    t2 = _trace_with("beta", ["https://blog-b.example.com/y"])
    t3 = _trace_with("gamma", ["https://blog-c.example.com/z"])
    llm = StubLLM(replies=['{"value": "alpha", "confidence": "high", "reason": "best sourced"}'])
    reconcile_traces([t1, t2, t3], llm=llm, logger=rec)
    judge_events = [e for e in rec.events if e.kind == "cluster.judge"]
    assert len(judge_events) == 1
    data = judge_events[0].data
    # Input: the candidates the judge saw.
    assert "candidates" in data
    cands = data["candidates"]
    assert len(cands) == 3
    values = sorted(c["value"] for c in cands)
    assert values == ["alpha", "beta", "gamma"]
    # Each candidate carries its source URLs.
    assert any("blog-a.example.com" in (c.get("sources") or [""])[0] for c in cands)
    # Output: the parsed verdict + the raw response text.
    assert data["verdict"]["value"] == "alpha"
    assert "best sourced" in data["verdict"]["reason"]
    assert "alpha" in data["raw_response"]
    # No parse error on a clean reply.
    assert data["parse_error"] is None


def test_judge_event_records_parse_error_on_bad_response():
    """When the judge returns non-JSON, the event captures the raw
    text + the parse error so the operator can debug the bad reply."""
    from ds.agents.leeuwen.logger import LogEvent, Logger

    class RecordingLogger(Logger):
        def __init__(self):
            self.events: list[LogEvent] = []

        def emit(self, event: LogEvent) -> None:
            self.events.append(event)

    rec = RecordingLogger()
    t1 = _trace_with("alpha", ["https://blog-a.example.com/x"])
    t2 = _trace_with("beta", ["https://blog-b.example.com/y"])
    llm = StubLLM(replies=["not json at all"])
    reconcile_traces([t1, t2], llm=llm, logger=rec)
    judge_events = [e for e in rec.events if e.kind == "cluster.judge"]
    assert judge_events
    data = judge_events[0].data
    assert data["parse_error"] is not None
    assert "not json at all" in data["raw_response"]


def test_judge_invoked_only_when_lower_tiers_fail():
    # Three different answers, untrusted sources — neither tier 1 nor 2
    # converges, so the judge must run.
    t1 = _trace_with("alpha", ["https://blog-a.example.com/x"])
    t2 = _trace_with("beta", ["https://blog-b.example.com/y"])
    t3 = _trace_with("gamma", ["https://blog-c.example.com/z"])
    llm = StubLLM(replies=['{"value": "alpha", "confidence": "high"}'])
    res = reconcile_traces([t1, t2, t3], llm=llm)
    judged = [c for c in res.clusters if c.agreement == "judged"]
    assert judged and judged[0].value == "alpha"


def test_all_unknown_cluster_shortcircuits_without_judge_call():
    """When every member of a cluster returned UNKNOWN, the verdict is
    structurally UNKNOWN. The judge LLM must NOT be invoked — there's
    nothing for it to pick between, and invoking it would waste a
    mid-tier call."""
    t1 = _trace_with(UNKNOWN, ["https://blog-a.example.com/x"])
    t2 = _trace_with(UNKNOWN, ["https://blog-b.example.com/y"])
    t3 = _trace_with(UNKNOWN, ["https://blog-c.example.com/z"])
    # `chat_called` flips True if the judge LLM is invoked. We assert
    # it stays False — the short-circuit must run before the judge.
    chat_called = []

    class JudgeProbe(StubLLM):
        def chat(self, messages, **kw):
            chat_called.append(True)
            return super().chat(messages, **kw)

    res = reconcile_traces([t1, t2, t3], llm=JudgeProbe([]))
    assert chat_called == []  # judge never ran
    # The cluster surfaces as `all_unknown` with value=UNKNOWN.
    gaps = res.gaps()
    assert len(gaps) == 1
    assert gaps[0].value is UNKNOWN
    assert gaps[0].agreement == "all_unknown"
    assert gaps[0].confidence == "low"
    # And it's NOT in verified or singletons (so the synth doesn't
    # accidentally treat it as evidence).
    assert gaps[0] not in res.verified()
    assert gaps[0] not in res.singletons()


def test_all_unknown_cluster_collects_union_of_sources():
    """Even though the answer is UNKNOWN, the cluster still records
    every URL the proposers touched — useful for debugging which
    sources were tried but didn't have the answer."""
    t1 = _trace_with(UNKNOWN, ["https://wiki/a"])
    t2 = _trace_with(UNKNOWN, ["https://wiki/b", "https://wiki/c"])
    res = reconcile_traces([t1, t2], llm=StubLLM([]))
    gaps = res.gaps()
    assert sorted(gaps[0].sources) == ["https://wiki/a", "https://wiki/b", "https://wiki/c"]


def test_unknown_excluded_from_majority():
    t1 = _trace_with("0.5", ["https://wikipedia.org/pluto"])
    t2 = _trace_with(UNKNOWN, ["https://wikipedia.org/charon"])
    res = reconcile_traces([t1, t2], llm=None)
    verified = res.verified()
    assert verified[0].value == "0.5"


def test_reconcile_cluster_singleton_low_when_unknown():
    tr = _trace_with(UNKNOWN, ["https://wiki/x"])
    clusters = cluster_subtasks([tr])
    out = reconcile_cluster(clusters[0], [tr], llm=None)
    assert out.agreement == "singleton" and out.confidence == "low"
