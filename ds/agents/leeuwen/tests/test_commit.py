"""End-to-end test that the proposer's `commit` tool path actually
gates termination on the return-judge verdict (supported → stop;
not supported → keep going)."""
from __future__ import annotations

import json
from dataclasses import dataclass

from ds.agents.leeuwen.budget import Budget
from ds.agents.leeuwen.llm import LLMClient
from ds.agents.leeuwen.primitives import PrimitiveSet
from ds.agents.leeuwen.proposer import react_proposer


# ── Scripted LLM that distinguishes proposer / extract / commit calls
# by the `caller=` kwarg the LLM client receives ──


@dataclass
class _ToolCallFn:
    name: str
    arguments: str


@dataclass
class _ToolCall:
    id: str
    function: _ToolCallFn
    type: str = "function"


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


def _proposer_msg(*tool_calls):
    if not tool_calls:
        return _R([_C(_M(content="(this should never be returned)"))])
    return _R([_C(_M(content=None, tool_calls=list(tool_calls)))])


class ScriptedAgentLLM(LLMClient):
    """Routes by `caller`: proposer turns come from a list, extract +
    commit replies come from queues."""

    def __init__(self, proposer_turns, commit_replies):
        self.proposer_turns = list(proposer_turns)
        self.commit_replies = list(commit_replies)
        # Each entry is (caller, copy_of_messages) — tests inspect the
        # captured messages to verify what was sent to which model role.
        self.calls: list[tuple[str, list]] = []

    def chat(self, messages, *, caller="leeuwen", **kw):
        del kw
        self.calls.append((caller, list(messages)))
        if caller == "commit":
            text = self.commit_replies.pop(0) if self.commit_replies else ""
            return _R([_C(_M(content=text))])
        if caller == "proposer":
            return self.proposer_turns.pop(0)
        return _R([_C(_M(content=""))])

    def embed(self, texts, **kw):
        del kw
        return [[0.0] for _ in texts]


# ── Tests ──


def test_simple_commit_skips_judge_and_terminates_immediately():
    """When ``simple_commit=True`` is passed to ``react_proposer``,
    the commit branch bypasses the LLM return-judge entirely: any
    commit terminates the loop with the agent's answer, no verbatim
    check, no rejection-and-retry. Used by the baseline-react agent
    as the "no orchestration" control."""
    proposer_turns = [
        _proposer_msg(
            _ToolCall(
                "c1", _ToolCallFn("commit", json.dumps({"answer": "Pluto"}))
            )
        ),
        # Should not be reached — simple_commit terminates on the first
        # commit regardless of verdict.
        _proposer_msg(
            _ToolCall("c2", _ToolCallFn("commit", json.dumps({"answer": "??"})))
        ),
    ]
    # Note: commit_replies is empty. If the judge LLM were called the
    # test would fail with an IndexError when popping from the empty
    # queue — proving the judge was NOT invoked.
    llm = ScriptedAgentLLM(proposer_turns, commit_replies=[])

    tr = react_proposer(
        "What is Pluto?",
        llm=llm,
        primitives=PrimitiveSet(llm=llm),
        budget=Budget(max_steps=5, max_seconds=60.0),
        simple_commit=True,
    )
    assert tr.return_value == "Pluto"
    # Only one proposer turn happened.
    assert sum(1 for c, _ in llm.calls if c == "proposer") == 1
    # No `commit` (judge) LLM call was issued.
    assert sum(1 for c, _ in llm.calls if c == "commit") == 0


def test_simple_commit_schema_makes_evidence_excerpt_optional():
    """The `simple` commit schema drops ``evidence_excerpt`` from
    ``required`` so the agent doesn't need to cite anything."""
    from ds.agents.leeuwen.proposer import _commit_schema

    strict = _commit_schema(simple=False)
    simple = _commit_schema(simple=True)
    assert strict["function"]["parameters"]["required"] == [
        "answer",
        "evidence_excerpt",
    ]
    assert simple["function"]["parameters"]["required"] == ["answer"]
    assert "evidence_excerpt" not in simple["function"]["parameters"]["properties"]


def test_supported_commit_terminates_proposer():
    """Proposer calls `commit("Pluto")` and the judge returns supported.
    The proposer should set tr.return_value and stop after that turn."""
    proposer_turns = [
        _proposer_msg(
            _ToolCall("c1", _ToolCallFn("commit", json.dumps({"answer": "Pluto"})))
        ),
        # Should never be reached:
        _proposer_msg(
            _ToolCall("c2", _ToolCallFn("commit", json.dumps({"answer": "??"})))
        ),
    ]
    commit_replies = [
        '{"verdict": "supported", "reason": "matches"}',
    ]
    llm = ScriptedAgentLLM(proposer_turns, commit_replies)

    tr = react_proposer(
        "What is Pluto?",
        llm=llm,
        primitives=PrimitiveSet(llm=llm),
        budget=Budget(max_steps=5, max_seconds=60.0),
    )
    assert tr.return_value == "Pluto"
    # Only one proposer turn happened (the commit short-circuited).
    assert sum(1 for c, _ in llm.calls if c == "proposer") == 1
    assert sum(1 for c, _ in llm.calls if c == "commit") == 1


def test_rejected_commit_keeps_proposer_going():
    """First commit is rejected ⇒ the proposer must keep looping. Second
    commit is supported ⇒ stop. Verifies the rejection-as-feedback path."""
    proposer_turns = [
        _proposer_msg(
            _ToolCall("c1", _ToolCallFn("commit", json.dumps({"answer": "Mars"})))
        ),
        _proposer_msg(
            _ToolCall("c2", _ToolCallFn("commit", json.dumps({"answer": "Pluto"})))
        ),
    ]
    commit_replies = [
        '{"verdict": "not supported", "reason": "wrong entity"}',
        '{"verdict": "supported", "reason": "matches"}',
    ]
    llm = ScriptedAgentLLM(proposer_turns, commit_replies)

    tr = react_proposer(
        "What is Pluto?",
        llm=llm,
        primitives=PrimitiveSet(llm=llm),
        budget=Budget(max_steps=5, max_seconds=60.0),
    )
    assert tr.return_value == "Pluto"
    # Two proposer turns, two commit calls — the rejection caused a
    # second turn (the LLM saw the judge's reason and pivoted).
    assert sum(1 for c, _ in llm.calls if c == "proposer") == 2
    assert sum(1 for c, _ in llm.calls if c == "commit") == 2


def test_empty_no_tool_call_response_is_pushed_back_not_accepted():
    """The model can no longer bail out by emitting an empty assistant
    message with no tool calls. The proposer should reject it, push
    back via a user message, and continue iterating until commit-
    supported or budget-exhausted."""

    class BailingThenCommittingLLM(LLMClient):
        """First proposer turn: bail out (empty content, no tool calls).
        Second proposer turn: actually call commit. Commit reply: ok."""

        def __init__(self):
            self.proposer_turn = 0
            self.calls: list[tuple[str, list]] = []

        def chat(self, messages, *, caller="leeuwen", **kw):
            del kw
            self.calls.append((caller, list(messages)))
            if caller == "commit":
                return _R(
                    [_C(_M(content='{"verdict": "supported", "reason": "ok"}'))]
                )
            # caller == "proposer"
            self.proposer_turn += 1
            if self.proposer_turn == 1:
                # Bail attempt: empty content, no tool calls.
                return _R([_C(_M(content="", tool_calls=None))])
            # Subsequent turns: do the right thing.
            return _R(
                [
                    _C(
                        _M(
                            content=None,
                            tool_calls=[
                                _ToolCall(
                                    "tc",
                                    _ToolCallFn(
                                        "commit",
                                        json.dumps({"answer": "Pluto"}),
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

    llm = BailingThenCommittingLLM()
    tr = react_proposer(
        "What is Pluto?",
        llm=llm,
        primitives=PrimitiveSet(llm=llm),
        budget=Budget(max_steps=5, max_seconds=60.0),
    )
    # The bail was rejected; the second turn's commit succeeded.
    assert tr.return_value == "Pluto"
    # Two proposer turns happened — the bail was pushed back, not
    # accepted as the final answer.
    proposer_calls = [c for c, _ in llm.calls if c == "proposer"]
    assert len(proposer_calls) == 2
    # The pushback message was added to the proposer's context.
    second_turn_msgs = [msgs for c, msgs in llm.calls if c == "proposer"][1]
    pushback_msg = next(
        (m for m in second_turn_msgs if isinstance(m, dict) and "empty message" in (m.get("content") or "")),
        None,
    )
    assert pushback_msg is not None


def test_free_text_without_commit_is_pushed_back_not_accepted():
    """A free-text answer with no `commit` tool call must also be
    pushed back — the model cannot deliver an answer by writing prose."""

    class FreeTextThenCommitLLM(LLMClient):
        def __init__(self):
            self.proposer_turn = 0
            self.calls: list[tuple[str, list]] = []

        def chat(self, messages, *, caller="leeuwen", **kw):
            del kw
            self.calls.append((caller, list(messages)))
            if caller == "commit":
                return _R(
                    [_C(_M(content='{"verdict": "supported", "reason": "ok"}'))]
                )
            self.proposer_turn += 1
            if self.proposer_turn == 1:
                # Free-text completion: model wrote the answer in prose
                # without calling commit. Should be rejected.
                return _R(
                    [_C(_M(content="The answer is Pluto.", tool_calls=None))]
                )
            return _R(
                [
                    _C(
                        _M(
                            content=None,
                            tool_calls=[
                                _ToolCall(
                                    "tc",
                                    _ToolCallFn(
                                        "commit",
                                        json.dumps({"answer": "Pluto"}),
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

    llm = FreeTextThenCommitLLM()
    tr = react_proposer(
        "What is Pluto?",
        llm=llm,
        primitives=PrimitiveSet(llm=llm),
        budget=Budget(max_steps=5, max_seconds=60.0),
    )
    assert tr.return_value == "Pluto"
    # Two proposer turns, second one committed.
    assert sum(1 for c, _ in llm.calls if c == "proposer") == 2
    # Pushback message mentions free-text rejection.
    second_turn_msgs = [msgs for c, msgs in llm.calls if c == "proposer"][1]
    pushback = next(
        m for m in second_turn_msgs
        if isinstance(m, dict)
        and "free-text" in (m.get("content") or "").lower()
    )
    assert "commit" in pushback["content"].lower()


def test_build_evidence_pool_seeds_upstream_hop_synthetic_urls():
    """A downstream hop must be able to quote an upstream hop's
    committed answer verbatim. The pool builder seeds one entry per
    upstream hop under a synthetic ``prior-hop-pX.hY:goal`` URL, with
    the answer string as the only excerpt."""
    from ds.agents.leeuwen.planning import UpstreamHopRef
    from ds.agents.leeuwen.primitives import synthetic_hop_url
    from ds.agents.leeuwen.proposer import _build_evidence_pool
    from ds.agents.leeuwen.trace import Trace

    pool = _build_evidence_pool(
        Trace(),
        upstream_hops=[
            UpstreamHopRef(0, 0, "identify the band that won X", "The Beaches"),
            UpstreamHopRef(0, 1, "find the band's drummer", "Eliza Enman-McDaniel"),
        ],
    )
    band_url = synthetic_hop_url(0, 0, "identify the band that won X")
    drummer_url = synthetic_hop_url(0, 1, "find the band's drummer")
    assert pool[band_url] == ["The Beaches"]
    assert pool[drummer_url] == ["Eliza Enman-McDaniel"]


def test_build_evidence_pool_seeds_upstream_cited_excerpts_under_real_urls():
    """The upstream hop's cited (url, excerpt) pairs flow into the
    pool under their REAL URLs — so the downstream agent can quote
    them directly in its own commit, getting real-source attribution
    without going through the synthetic-hop indirection."""
    from ds.agents.leeuwen.planning import UpstreamHopRef
    from ds.agents.leeuwen.proposer import _build_evidence_pool
    from ds.agents.leeuwen.trace import Trace

    pool = _build_evidence_pool(
        Trace(),
        upstream_hops=[
            UpstreamHopRef(
                perturbation_id=0,
                order=0,
                goal="identify the band",
                answer="The Beaches",
                evidence=(
                    ("https://wiki/band", "The Beaches won X"),
                    ("https://news/award", "winner of 2006 award"),
                ),
            ),
        ],
    )
    # Real URLs land in the pool with their cited excerpts.
    assert "The Beaches won X" in pool["https://wiki/band"]
    assert "winner of 2006 award" in pool["https://news/award"]


def test_resolve_synthetic_evidence_flattens_chain_to_real_sources():
    """When a leaf member cites an upstream hop's synthetic URL, the
    synth's resolution pass walks the registry and produces a flat
    list of real (url, excerpt) pairs — recursively, so a chain of
    upstream hops collapses to one provenance list."""
    from ds.agents.leeuwen.primitives import synthetic_hop_url
    from ds.agents.leeuwen.synthesize import _resolve_synthetic_evidence

    h0 = synthetic_hop_url(0, 0, "identify band")
    h1 = synthetic_hop_url(0, 1, "find drummer")
    registry = {
        h0: [("https://wiki/band", "The Beaches won X")],
        h1: [
            ("https://wiki/drummer", "Eliza Enman-McDaniel is the drummer"),
            (h0, "The Beaches"),  # h1 transitively cites h0
        ],
    }
    # Leaf hop's evidence: cites h1 only.
    leaf_evidence = ((h1, "Eliza Enman-McDaniel"),)
    resolved = _resolve_synthetic_evidence(leaf_evidence, registry)
    # Should flatten to BOTH the drummer URL and the band URL — h1's
    # transitive citation of h0 expands too.
    urls = [u for u, _ in resolved]
    assert "https://wiki/drummer" in urls
    assert "https://wiki/band" in urls
    # No synthetic URLs leak through.
    assert all(not u.startswith("prior-hop-") for u in urls)


def test_resolve_synthetic_evidence_handles_cycles():
    """A pathological registry where two synthetic URLs cite each other
    must not stack-overflow. The resolver drops cycle hits with an
    explicit placeholder."""
    from ds.agents.leeuwen.synthesize import _resolve_synthetic_evidence

    a = "prior-hop-p0.h0:a"
    b = "prior-hop-p0.h1:b"
    registry = {a: [(b, "from b")], b: [(a, "from a")]}
    resolved = _resolve_synthetic_evidence(((a, "start"),), registry)
    # We get something back without crashing; the cycle is flagged.
    assert resolved
    assert any("cycle" in ex for _, ex in resolved)


def test_resolve_synthetic_evidence_passes_real_urls_through():
    """Real URLs in evidence are preserved verbatim — the resolver only
    rewrites synthetic IDs."""
    from ds.agents.leeuwen.synthesize import _resolve_synthetic_evidence

    real_pair = ("https://wiki/x", "real excerpt")
    resolved = _resolve_synthetic_evidence((real_pair,), {})
    assert resolved == [real_pair]


def test_build_evidence_pool_collects_search_snippets_and_extract_excerpts():
    """The evidence pool the return-judge verbatim-checks against is
    derived directly from the trace: search results contribute their
    `snippet`, and extract calls contribute the verbatim excerpt
    stamped onto `Call.extra` by the dispatcher. Both are keyed by URL."""
    from ds.agents.leeuwen.proposer import _build_evidence_pool
    from ds.agents.leeuwen.trace import trace, traced

    @traced
    def search(query):
        return [
            {"url": "https://a", "snippet": "snippet about A"},
            {"url": "https://b", "snippet": "snippet about B"},
        ]

    @traced
    def extract(prompt):
        return "answer"

    with trace() as tr:
        search("q")
        extract("question")
        # Simulate what the dispatcher does post-call: stamp the
        # verbatim excerpt + matched URL onto the just-recorded
        # extract Call.
        tr.calls[-1].extra["excerpt"] = "verbatim quote from B"
        tr.calls[-1].extra["excerpt_source"] = "https://b"

    pool = _build_evidence_pool(tr)
    assert pool["https://a"] == ["snippet about A"]
    # B picks up both the search snippet AND the extract excerpt.
    assert "snippet about B" in pool["https://b"]
    assert "verbatim quote from B" in pool["https://b"]


def test_commit_uses_hop_local_goal_when_set():
    """When react_proposer is called with a `goal` (hop mode), the
    `commit` primitive's judge call should target the hop's goal, not
    the root question — mirrors dsql's per-scope return_judge."""
    proposer_turns = [
        _proposer_msg(
            _ToolCall("c1", _ToolCallFn("commit", json.dumps({"answer": "Pluto"})))
        ),
    ]
    commit_replies = ['{"verdict": "supported", "reason": "ok"}']
    llm = ScriptedAgentLLM(proposer_turns, commit_replies)

    react_proposer(
        "Root: who drummed for the band that won X?",  # root question (context)
        llm=llm,
        primitives=PrimitiveSet(llm=llm),
        budget=Budget(max_steps=5, max_seconds=60.0),
        goal="identify the band",  # hop-local goal
    )
    # The commit call (the only entry in commit_replies routed via
    # caller="commit") was made with the hop's goal as the question, not
    # the root. We assert by sniffing the captured messages — the user
    # content should contain "QUESTION:\nidentify the band" not the root.
    commit_messages = [
        msgs
        for caller, msgs in llm.calls
        if caller == "commit"
    ]
    assert commit_messages, "commit primitive was never invoked"
    user = next(
        m for m in commit_messages[0] if isinstance(m, dict) and m["role"] == "user"
    )
    assert "identify the band" in user["content"]
    assert "Root: who drummed" not in user["content"]


def test_repeated_rejection_falls_through_to_max_steps():
    """If the judge keeps rejecting and the LLM keeps re-trying, the
    proposer falls through to its step budget — not an infinite loop."""
    # Three rejections, three turns.
    proposer_turns = [
        _proposer_msg(
            _ToolCall(f"c{i}", _ToolCallFn("commit", json.dumps({"answer": "x"})))
        )
        for i in range(3)
    ]
    commit_replies = ['{"verdict": "not supported", "reason": "no"}'] * 3
    llm = ScriptedAgentLLM(proposer_turns, commit_replies)

    tr = react_proposer(
        "Q?",
        llm=llm,
        primitives=PrimitiveSet(llm=llm),
        budget=Budget(max_steps=3, max_seconds=60.0),
    )
    # Loop ran to max_steps — no answer committed.
    assert tr.return_value == ""
    assert sum(1 for c, _ in llm.calls if c == "proposer") == 3
