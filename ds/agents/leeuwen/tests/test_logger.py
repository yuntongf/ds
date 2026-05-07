"""Tests for the logger surface — formatting, file sink, multi-sink,
proposer-id propagation, and end-to-end coverage of the events the
agent should emit."""
from __future__ import annotations

import io
import json
from dataclasses import dataclass

from ds.agents.leeuwen.logger import (
    FileLogger,
    LogEvent,
    Logger,
    MultiLogger,
    NullLogger,
    StreamLogger,
    TerminalLogger,
    current_proposer_id,
    format_event,
    proposer_scope,
)


# ── Recording logger for assertions ──


class RecordingLogger(Logger):
    def __init__(self) -> None:
        self.events: list[LogEvent] = []

    def emit(self, event: LogEvent) -> None:
        self.events.append(event)

    def kinds(self) -> list[str]:
        return [e.kind for e in self.events]


# ── Format ──


def test_format_run_start_and_end():
    assert format_event(LogEvent("run.start", {"question": "x?"})) == "[run] x?"
    assert format_event(LogEvent("run.end", {"answer": "x"})) == "[done] x"


def test_format_perturbation_hop_tag_renders():
    """When a LogEvent has both perturbation_id and order, the rendered
    tag is `[pN.hK]` — used by every executor-driven event."""
    s = format_event(
        LogEvent(
            "proposer.tool",
            {"name": "search", "summary": 'q="x" → 3 hits'},
            perturbation_id=2,
            order=1,
        )
    )
    assert "[p2.h1]" in s and "[search]" in s


def test_format_plan_decomposed_renders_hop_list():
    s = format_event(
        LogEvent(
            "plan.decomposed",
            {
                "perturbation_id": 0,
                "hint": "find authoritative source first",
                "hops": [
                    {"order": 0, "goal": "identify the band"},
                    {"order": 1, "goal": "find the drummer"},
                ],
            },
            perturbation_id=0,
        )
    )
    assert "[plan.decomposed]" in s
    assert "hops=2" in s
    # Each hop rendered on its own indented line.
    assert "[0] identify the band" in s
    assert "[1] find the drummer" in s


def test_format_job_end_status_colors_distinguished():
    """Smoke test that the three terminal statuses each render with the
    expected `[job.end <status>]` tag — no color so we just check the
    bracket text."""
    for status in ("ok", "failed", "cancelled"):
        s = format_event(
            LogEvent(
                "job.end",
                {"status": status, "n_calls": 0, "answer": "x", "goal": "g"},
                perturbation_id=0,
                order=0,
            )
        )
        assert f"[job.end {status}]" in s


def test_format_proposer_tag_appears_when_pid_set():
    s = format_event(
        LogEvent("proposer.tool", {"name": "search", "summary": 'q="x" → 3 hits'}, proposer_id=2)
    )
    assert "[p2]" in s and "[search]" in s and 'q="x"' in s


def test_format_proposer_tool_renders_clipped_result_continuation():
    """Tool events that carry the clipped tool_text should show it on a
    continuation line under the summary."""
    s = format_event(
        LogEvent(
            "proposer.tool",
            {
                "name": "search",
                "summary": 'q="x" → 1 hit',
                "result": '[{"title": "T", "url": "https://example.com"}]',
            },
            proposer_id=0,
        )
    )
    # Single render that contains the summary on line 1 and the clipped
    # result on a continuation line indented under the [p0] tag.
    assert "[search]" in s and "→" in s
    assert "https://example.com" in s
    assert "\n" in s  # continuation line was added


def test_extract_event_includes_cropped_input_preview():
    """The proposer.tool event for extract calls must carry the cropped
    `input` (what the LLM saw) so the user can trace UNKNOWNs and
    verbatim-check failures back to the source text."""
    from ds.agents.leeuwen.budget import Budget
    from ds.agents.leeuwen.primitives import PrimitiveSet, Sources
    from ds.agents.leeuwen.proposer import _dispatch
    from ds.agents.leeuwen.trace import Call, Trace

    rec = RecordingLogger()

    class ExtractLLM:
        def chat(self, messages, **kw):
            return _R(
                [
                    _C(
                        _M(
                            content='{"answer": "Pluto", "excerpt": '
                            '"Pluto is a dwarf planet."}'
                        )
                    )
                ]
            )

        def embed(self, texts, **kw):
            return [[0.0] for _ in texts]

    primitives = PrimitiveSet(llm=ExtractLLM())
    bound = primitives.bind(budget=Budget())
    tr = Trace()
    # Pre-populate a fetch result so extract can resolve from_call.
    src = Sources(items=[{"url": "https://wiki/pluto", "body": "Pluto is a dwarf planet."}])
    tr.calls.append(
        Call(id="f1", fn="fetch", args=(), kwargs={}, result=src,
             derived_from=[], elapsed_ms=0)
    )
    _dispatch(
        "extract",
        {"from_call": "f1", "prompt": "What is Pluto?"},
        bound,
        tr,
        logger=rec,
        proposer_id=0,
    )
    extract_events = [
        e for e in rec.events if e.kind == "proposer.tool" and e.data["name"] == "extract"
    ]
    assert extract_events
    payload = extract_events[0].data
    assert "input" in payload
    assert "Pluto is a dwarf planet" in payload["input"]
    assert payload.get("input_chars") and payload["input_chars"] > 0


def test_format_extract_event_renders_input_continuation_line():
    """The terminal formatter must render an `← (input, N chars): ...`
    continuation line under the summary when extract events carry an
    `input` field."""
    rendered = format_event(
        LogEvent(
            "proposer.tool",
            {
                "name": "extract",
                "summary": '"What is Pluto?" → "Pluto"',
                "input": "Pluto is a dwarf planet in the Kuiper belt.",
                "input_chars": 42,
                "result": '{"answer": "Pluto", "excerpt": "..."}',
            },
            proposer_id=0,
        )
    )
    assert "← (input" in rendered
    assert "Kuiper belt" in rendered
    assert "→" in rendered  # output line still there


def test_dispatch_fetch_attaches_search_metadata_from_prior_search():
    """When a fetch URL traces back to a prior search call's results,
    the dispatcher attaches `search_query` / `search_title` /
    `search_snippet` to each fetched Source item — so the downstream
    extract LLM sees the search context in the source header."""
    from ds.agents.leeuwen.budget import Budget
    from ds.agents.leeuwen.primitives import PrimitiveSet
    from ds.agents.leeuwen.proposer import _dispatch
    from ds.agents.leeuwen.trace import trace

    rec = RecordingLogger()

    class FakeSearchWithSnippet:
        def search(self, query, k=8):
            del k
            return [
                {
                    "title": "Pluto - Wikipedia",
                    "url": "https://en.wikipedia.org/wiki/Pluto",
                    "snippet": "Pluto is a dwarf planet in the Kuiper belt.",
                }
            ]

    class FakeFetcher:
        def fetch(self, url, max_chars=20000):
            del url, max_chars
            return "Pluto body content here."

    class StubLLM2:
        def chat(self, messages, **kw):
            return _R([_C(_M(""))])

        def embed(self, texts, **kw):
            return [[0.0] for _ in texts]

    primitives = PrimitiveSet(
        llm=StubLLM2(),
        search_provider=FakeSearchWithSnippet(),
        fetcher=FakeFetcher(),
    )
    bound = primitives.bind(budget=Budget(max_searches=2, max_fetches=2))
    # `@traced` records into the AMBIENT trace context — same shape
    # the production `react_proposer` uses.
    with trace() as tr:
        _dispatch(
            "search", {"query": "pluto"}, bound, tr, logger=rec, proposer_id=0
        )
        sources, _ = _dispatch(
            "fetch",
            {"urls": ["https://en.wikipedia.org/wiki/Pluto"]},
            bound,
            tr,
            logger=rec,
            proposer_id=0,
        )
    assert len(sources.items) == 1
    item = sources.items[0]
    assert item["search_query"] == "pluto"
    assert item["search_title"] == "Pluto - Wikipedia"
    assert "Kuiper belt" in item["search_snippet"]
    # And the joined() text now carries the annotation in the header.
    assert "[search: pluto]" in sources.joined()


def test_dispatch_fetch_omits_search_metadata_when_url_was_not_searched():
    """A URL the model fetches without a prior search (typed by hand,
    or constructed) leaves the metadata fields empty — no spurious
    annotations in the header."""
    from ds.agents.leeuwen.budget import Budget
    from ds.agents.leeuwen.primitives import PrimitiveSet
    from ds.agents.leeuwen.proposer import _dispatch
    from ds.agents.leeuwen.trace import Trace

    class StubSearch:
        def search(self, query, k=8):
            return []

    class FakeFetcher:
        def fetch(self, url, max_chars=20000):
            return "body"

    class StubLLM3:
        def chat(self, messages, **kw):
            return _R([_C(_M(""))])

        def embed(self, texts, **kw):
            return [[0.0] for _ in texts]

    primitives = PrimitiveSet(
        llm=StubLLM3(), search_provider=StubSearch(), fetcher=FakeFetcher()
    )
    bound = primitives.bind(budget=Budget(max_fetches=1))
    tr = Trace()
    sources, _ = _dispatch(
        "fetch",
        {"urls": ["https://example.com/typed-by-hand"]},
        bound,
        tr,
    )
    assert "search_query" not in sources.items[0]
    assert "[search:" not in sources.joined()


def test_search_payload_includes_snippets():
    """Snippets must be in the JSON payload sent to the LLM — the
    proposer prompt's "USE SNIPPETS AS EVIDENCE" guidance is dead
    weight without them. Cap is 250 chars per snippet."""
    import json as _json

    from ds.agents.leeuwen.budget import Budget
    from ds.agents.leeuwen.primitives import PrimitiveSet
    from ds.agents.leeuwen.proposer import _dispatch
    from ds.agents.leeuwen.trace import Trace

    rec = RecordingLogger()

    class FakeSearchWithSnippet:
        def search(self, query, k=8):
            del query, k
            return [
                {
                    "title": "Pluto - Wikipedia",
                    "url": "https://en.wikipedia.org/wiki/Pluto",
                    "snippet": "Pluto is a dwarf planet in the Kuiper belt, "
                    "discovered in 1930 by Clyde Tombaugh.",
                }
            ]

    class StubLLM2:
        def chat(self, messages, **kw):
            return _R([_C(_M(""))])

        def embed(self, texts, **kw):
            return [[0.0] for _ in texts]

    primitives = PrimitiveSet(llm=StubLLM2(), search_provider=FakeSearchWithSnippet())
    bound = primitives.bind(budget=Budget(max_searches=2))
    tr = Trace()
    _result, tool_text = _dispatch(
        "search", {"query": "pluto"}, bound, tr, logger=rec, proposer_id=0
    )
    payload = _json.loads(tool_text)
    assert "snippet" in payload[0]
    assert "Kuiper belt" in payload[0]["snippet"]


def test_proposer_tool_event_carries_result_field():
    """The dispatcher should attach `result` (the clipped tool_text) on
    every proposer.tool event so the user can see what the LLM saw."""
    from ds.agents.leeuwen.budget import Budget
    from ds.agents.leeuwen.primitives import PrimitiveSet
    from ds.agents.leeuwen.proposer import _dispatch
    from ds.agents.leeuwen.trace import Trace

    rec = RecordingLogger()

    class FakeSearch:
        def search(self, query, k=8):
            del k
            return [{"title": "Pluto", "url": f"https://wiki/{query}"}]

    class StubLLM2:
        def chat(self, messages, **kw):
            return _R([_C(_M(""))])

        def embed(self, texts, **kw):
            return [[0.0] for _ in texts]

    primitives = PrimitiveSet(llm=StubLLM2(), search_provider=FakeSearch())
    bound = primitives.bind(budget=Budget(max_searches=2))
    tr = Trace()
    _dispatch(
        "search",
        {"query": "pluto"},
        bound,
        tr,
        logger=rec,
        proposer_id=0,
    )
    tool_events = [e for e in rec.events if e.kind == "proposer.tool"]
    assert tool_events
    payload = tool_events[0].data
    assert "result" in payload
    assert "wiki/pluto" in payload["result"]


def test_format_llm_call_matches_dsql_layout():
    info = {
        "prompt_tokens": 1000,
        "completion_tokens": 200,
        "cost": 0.0123,
        "total_cost": 0.0500,
        "caller": "leeuwen.proposer",
        "model": "openai/gpt-4o-mini",
        "call_num": 7,
    }
    s = format_event(LogEvent("llm_call", info, proposer_id=1))
    assert "[llm]" in s
    assert "in=1,000" in s and "out=200" in s
    assert "$0.0123" in s and "total $0.0500" in s
    assert "call #7" in s
    assert "[p1]" in s


def test_format_dag_dump_renders_all_layers_in_order():
    """The dag.dump event renders SEARCH → FETCH → EXTRACT sections,
    with every super-node listed under its layer header."""
    s = format_event(
        LogEvent(
            "dag.dump",
            {
                "n_search": 1, "n_fetch": 2, "n_extract": 1,
                "search": [
                    {
                        "id": "search:a1b2c3d4",
                        "kind": "search",
                        "n_members": 3,
                        "inputs": [],
                        "queries": ["pluto", "pluto dwarf"],
                        "n_result_urls": 5,
                    },
                ],
                "fetch": [
                    {
                        "id": "fetch:11111111",
                        "kind": "fetch",
                        "n_members": 3,
                        "inputs": ["search:a1b2c3d4"],
                        "url": "https://wiki/pluto",
                        "bodies_disagree": False,
                    },
                    {
                        "id": "fetch:22222222",
                        "kind": "fetch",
                        "n_members": 1,
                        "inputs": [],
                        "url": "https://nasa.gov/pluto",
                        "bodies_disagree": True,
                    },
                ],
                "extract": [
                    {
                        "id": "extract:99999999",
                        "kind": "extract",
                        "n_members": 2,
                        "inputs": ["fetch:11111111"],
                        "prompt": "kind of object",
                        "value": "dwarf planet",
                        "is_unknown": False,
                        "members_disagree": False,
                        "distinct_values": [],
                    },
                ],
            },
        )
    )
    # Header shows counts
    assert "[dag]" in s
    assert "search=1 fetch=2 extract=1" in s
    # Section headers
    assert "SEARCH:" in s and "FETCH:" in s and "EXTRACT:" in s
    # Per-node detail surfaced
    assert "pluto" in s and "https://wiki/pluto" in s
    assert "kind of object" in s and "dwarf planet" in s
    # Disagreement flag rendered for the conflicted fetch
    assert "bodies disagree" in s
    # Inputs are linked (rendered as `← search:[short_id]` / `← fetch:[short_id]`)
    assert "search:[a1b2c3d4]" in s
    assert "fetch:[11111111]" in s


def test_format_dag_dump_surfaces_extract_value_disagreement():
    """When extract members disagreed, distinct_values are listed under
    the consensus line so the operator sees what each trace produced."""
    s = format_event(
        LogEvent(
            "dag.dump",
            {
                "n_search": 0, "n_fetch": 0, "n_extract": 1,
                "search": [], "fetch": [],
                "extract": [
                    {
                        "id": "extract:abc",
                        "kind": "extract",
                        "n_members": 3,
                        "inputs": [],
                        "prompt": "drummer",
                        "value": "Eliza Enman-McDaniel",
                        "is_unknown": False,
                        "members_disagree": True,
                        "distinct_values": [
                            "Eliza Enman-McDaniel",
                            "Kylie Miller",
                        ],
                    },
                ],
            },
        )
    )
    assert "↯" in s  # disagreement marker
    assert "Eliza" in s and "Kylie" in s


def test_format_analysis_report_renders_all_sections():
    """The analysis.report event renders CANDIDATES, CONFLICTS,
    DEAD BRANCHES, CROSS-VALIDATIONS, and FATAL ISSUES sections."""
    s = format_event(
        LogEvent(
            "analysis.report",
            {
                "n_candidates": 2,
                "n_conflicts": 1,
                "n_dead_branches": 1,
                "n_cross_validations": 1,
                "fatal_issues": [],
                "candidates": [
                    {
                        "value": "dwarf planet",
                        "super_node_id": "extract:c1",
                        "member_count": 3,
                        "cross_validated": True,
                        "sources": ["https://wiki/pluto", "https://nasa.gov/pluto"],
                        "search_queries": ["pluto"],
                        "provenance": [
                            {"kind": "search", "summary": "search 'pluto'", "id": "s1"},
                            {"kind": "fetch", "summary": "fetch wiki", "id": "f1"},
                            {"kind": "extract", "summary": "extract type", "id": "c1"},
                        ],
                    },
                    {
                        "value": "1930",
                        "super_node_id": "extract:c2",
                        "member_count": 1,
                        "cross_validated": False,
                        "sources": ["https://wiki/pluto"],
                        "search_queries": [],
                        "provenance": [],
                    },
                ],
                "conflicts": [
                    {
                        "super_node_id": "extract:c3",
                        "layer": "extract",
                        "intent": "drummer",
                        "values": [
                            {"value": "Eliza", "member_count": 2, "member_ids": ["m1", "m2"]},
                            {"value": "Kylie", "member_count": 1, "member_ids": ["m3"]},
                        ],
                    },
                ],
                "dead_branches": [
                    {
                        "leaf_node_id": "extract:dead1",
                        "reason": "all_unknown_consensus",
                        "n_member_extracts": 2,
                    },
                ],
                "cross_validations": [
                    {
                        "fetch_super_node_id": "fetch:f1",
                        "extract_pair": ["extract:c1", "extract:c2"],
                        "agreed_fields": [],
                    },
                ],
            },
        )
    )
    assert "[analysis]" in s
    assert "CANDIDATES (2):" in s
    assert "dwarf planet" in s and "1930" in s
    assert "cross-validated" in s
    assert "https://wiki/pluto" in s
    assert "provenance:" in s
    assert "CONFLICTS (1):" in s
    assert "Eliza" in s and "Kylie" in s
    assert "DEAD BRANCHES (1):" in s
    assert "all_unknown_consensus" in s
    assert "CROSS-VALIDATIONS (1):" in s
    assert "scalar agreement" in s


def test_format_analysis_report_surfaces_fatal_issues():
    """When fatal_issues is non-empty, render a dedicated FATAL ISSUES
    section in red."""
    s = format_event(
        LogEvent(
            "analysis.report",
            {
                "n_candidates": 0,
                "n_conflicts": 0,
                "n_dead_branches": 3,
                "n_cross_validations": 0,
                "fatal_issues": ["every candidate dropped by filters"],
                "candidates": [],
                "conflicts": [],
                "dead_branches": [],
                "cross_validations": [],
            },
        )
    )
    assert "FATAL ISSUES (1):" in s
    assert "every candidate dropped" in s
    assert "Insufficient evidence" in s  # rendered in the no-candidates note


# ── Stream + File loggers ──


def test_stream_logger_writes_to_underlying_stream():
    buf = io.StringIO()
    log = StreamLogger(buf, color=False)
    log.log("run.start", {"question": "where"})
    assert buf.getvalue().strip() == "[run] where"


def test_terminal_logger_respects_no_color_env(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    buf = io.StringIO()
    log = TerminalLogger(stream=buf)
    log.log("run.end", {"answer": "x"})
    # No ANSI escape sequences when NO_COLOR is set.
    assert "\x1b[" not in buf.getvalue()


def test_file_logger_emits_jsonl(tmp_path):
    p = tmp_path / "events.jsonl"
    log = FileLogger(p)
    log.log("run.start", {"question": "q?"})
    log.log("proposer.tool", {"name": "search", "summary": "..."}, proposer_id=3)
    log.close()
    lines = p.read_text().strip().splitlines()
    assert len(lines) == 2
    first = json.loads(lines[0])
    second = json.loads(lines[1])
    assert first["kind"] == "run.start" and first["proposer_id"] is None
    assert second["proposer_id"] == 3


def test_multi_logger_dispatches_to_all_children():
    a = RecordingLogger()
    b = RecordingLogger()
    log = MultiLogger([a, b])
    log.log("run.end", {"answer": "x"})
    assert a.kinds() == ["run.end"] == b.kinds()


def test_null_logger_swallows_events():
    log = NullLogger()
    log.log("anything", {})  # should not raise


# ── proposer_scope contextvar ──


def test_proposer_scope_sets_and_resets_contextvar():
    assert current_proposer_id() is None
    with proposer_scope(2):
        assert current_proposer_id() == 2
    assert current_proposer_id() is None


# ── Agent emits the expected event sequence ──


@dataclass
class _M:
    content: str | None = None
    tool_calls: list | None = None
    role: str = "assistant"


@dataclass
class _C:
    message: _M


@dataclass
class _R:
    choices: list


class StubLLM:
    """LLM that always answers with no tool calls — exercises the proposer
    bail-out path so the test runs fast and deterministically."""

    def chat(self, messages, *, tier="cheap", caller="leeuwen", **kw):
        del messages, kw
        if caller == "synthesize":
            return _R([_C(_M(content="Pluto is a dwarf planet."))])
        return _R([_C(_M(content="Pluto is a dwarf planet."))])

    def embed(self, texts, **kw):
        del kw
        return [[0.0] for _ in texts]


def test_agent_emits_plan_exec_run_events():
    """The new plan→execute pipeline emits these top-level events in
    order: run.start, plan.start, plan.decomposed*, exec.start, job.*,
    reconcile.start, synthesis.end, run.end."""
    import json as _json

    from ds.agents.leeuwen import LeeuwenAgent
    from ds.agents.leeuwen.budget import Budget

    # StubLLM here doesn't know about caller routing; build a richer
    # stub that returns a plan when caller="planner", an answer when
    # caller="proposer", and the synth reply for caller="synthesize".
    plan_json = _json.dumps(
        {"hops": [{"order": 0, "goal": "what kind of object is Pluto"}]}
    )

    @dataclass
    class _Fn:
        name: str
        arguments: str

    @dataclass
    class _TC:
        id: str
        function: _Fn
        type: str = "function"

    class PlanAwareLLM:
        def chat(self, messages, *, caller="leeuwen", **kw):
            del messages, kw
            if caller == "planner":
                return _R([_C(_M(content=plan_json))])
            if caller == "synthesize":
                return _R([_C(_M(content="Pluto is a dwarf planet."))])
            if caller == "commit":
                return _R(
                    [_C(_M(content='{"verdict": "supported", "reason": "ok"}'))]
                )
            # proposer — must call commit (free-text now pushed back).
            return _R(
                [
                    _C(
                        _M(
                            content=None,
                            tool_calls=[
                                _TC(
                                    "tc1",
                                    _Fn(
                                        "commit",
                                        _json.dumps({"answer": "Pluto is a dwarf planet."}),
                                    ),
                                )
                            ],
                        )
                    )
                ]
            )

        def embed(self, texts, **kw):
            del kw
            return [[0.0] for _ in texts]

    rec = RecordingLogger()
    agent = LeeuwenAgent(
        llm=PlanAwareLLM(),
        n_perturbations=2,
        # Single iteration so per-event counts match the per-perturbation
        # assertions below; the iteration-loop tests cover multi-iteration
        # behavior explicitly.
        max_iterations=1,
        proposer_budget=Budget(max_steps=4, max_seconds=10.0),
        logger=rec,
        log_to_terminal=False,
    )
    result = agent.answer("What is Pluto?")
    kinds = rec.kinds()
    # Top-level run frames
    assert "run.start" in kinds and "run.end" in kinds
    # Planning fired once per perturbation (decomposed event) and once
    # at the start.
    assert "plan.start" in kinds
    assert kinds.count("plan.decomposed") == 2
    # Execution fired and completed.
    assert "exec.start" in kinds and "exec.end" in kinds
    # One job per perturbation (each plan has one hop).
    assert kinds.count("job.start") == 2
    assert kinds.count("job.end") == 2
    # Reconcile + synthesis fired.
    assert "reconcile.start" in kinds and "synthesis.end" in kinds
    # Final answer comes from the synth call.
    assert "Pluto" in result.answer


def test_proposer_end_event_tags_specific_budget_cap():
    """When a budget cap trips, the proposer.end event's `reason`
    should be `budget_exhausted:<which_cap>` so the operator can tell
    which knob to turn from the log line alone."""
    from ds.agents.leeuwen.budget import Budget
    from ds.agents.leeuwen.primitives import PrimitiveSet
    from ds.agents.leeuwen.proposer import react_proposer

    rec = RecordingLogger()
    # Force the proposer to terminate immediately on a tripped cap by
    # pre-exhausting one before the loop's first iteration.
    b = Budget(max_steps=10, max_searches=10, max_fetches=10, max_tokens=10)
    b.tokens_used = 1_000_000  # past max_tokens

    react_proposer(
        "What is Pluto?",
        llm=StubLLM(),
        primitives=PrimitiveSet(llm=StubLLM()),
        budget=b,
        logger=rec,
        proposer_id=0,
    )
    end_events = [e for e in rec.events if e.kind == "proposer.end"]
    assert end_events
    assert end_events[0].data["reason"] == "budget_exhausted:max_tokens"


def test_proposer_end_event_tags_max_steps_when_loop_runs_to_completion():
    """The for-else branch fires when the loop exhausts max_steps
    without an answer. Should be tagged consistently — `budget_exhausted:max_steps`."""
    from ds.agents.leeuwen.budget import Budget
    from ds.agents.leeuwen.primitives import PrimitiveSet
    from ds.agents.leeuwen.proposer import react_proposer

    rec = RecordingLogger()

    @dataclass
    class _ToolCallFn:
        name: str
        arguments: str

    @dataclass
    class _ToolCall:
        id: str
        function: _ToolCallFn
        type: str = "function"

    class LoopingLLM:
        """Always asks for another search — never produces a final answer."""

        def chat(self, messages, **kw):
            del messages, kw
            return _R(
                [
                    _C(
                        _M(
                            content=None,
                            tool_calls=[
                                _ToolCall("t", _ToolCallFn("search", '{"query": "x"}'))
                            ],
                        )
                    )
                ]
            )

        def embed(self, texts, **kw):
            del kw
            return [[0.0] for _ in texts]

    class FakeSearch:
        def search(self, query, k=8):
            del query, k
            return [{"title": "t", "url": "https://example.com", "snippet": "s"}]

    react_proposer(
        "anything",
        llm=LoopingLLM(),
        primitives=PrimitiveSet(llm=LoopingLLM(), search_provider=FakeSearch()),
        budget=Budget(max_steps=2, max_searches=10, max_seconds=60),
        logger=rec,
        proposer_id=0,
    )
    end_events = [e for e in rec.events if e.kind == "proposer.end"]
    assert end_events[0].data["reason"] == "budget_exhausted:max_steps"


def test_agent_logger_respects_terminal_disable_via_NullLogger():
    """NullLogger silences output; agent still works end-to-end."""
    import json as _json

    from ds.agents.leeuwen import LeeuwenAgent, NullLogger as _Null
    from ds.agents.leeuwen.budget import Budget

    plan_json = _json.dumps({"hops": [{"order": 0, "goal": "trivial"}]})

    class PlanAwareLLM:
        def chat(self, messages, *, caller="leeuwen", **kw):
            del messages, kw
            if caller == "planner":
                return _R([_C(_M(content=plan_json))])
            return _R([_C(_M(content="answer"))])

        def embed(self, texts, **kw):
            del kw
            return [[0.0] for _ in texts]

    agent = LeeuwenAgent(
        llm=PlanAwareLLM(),
        n_perturbations=1,
        proposer_budget=Budget(max_steps=2, max_seconds=10.0),
        logger=_Null(),
    )
    # Should not raise and should not write anything to stderr — the
    # NullLogger is the explicit silence.
    agent.answer("question?")
