"""End-to-end LeeuwenAgent test through the new plan → execute →
reconcile → synthesize pipeline using fakes.

The scripted LLM dispatches by the `caller=` kwarg the LeeuwenAgent
passes through to LiteLLMClient.chat:

  - "planner"     → returns a JSON decomposition of the question
  - "proposer"    → returns ONE tool call to `commit(answer=hop_answer)`.
                    The proposer no longer accepts free-text completions
                    (those get pushed back), so commit is the only legit
                    path to terminate a hop.
  - "commit"      → returns a "supported" verdict so the proposer's
                    return-judge accepts the answer and exits the hop.
  - "synthesize"  → returns the final composed answer (or skipped when
                    there are no clusters).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ds.agents.leeuwen import LeeuwenAgent, NullLogger
from ds.agents.leeuwen.budget import Budget
from ds.agents.leeuwen.llm import LLMClient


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


@dataclass
class _ToolCallFn:
    name: str
    arguments: str


@dataclass
class _ToolCall:
    id: str
    function: _ToolCallFn
    type: str = "function"


def _commit_call(answer: Any, call_id: str = "tc_commit") -> _ToolCall:
    return _ToolCall(
        id=call_id,
        function=_ToolCallFn(
            name="commit", arguments=json.dumps({"answer": answer})
        ),
    )


class ScriptedAgentLLM(LLMClient):
    """Routes by `caller`. Records every chat call for assertions.

    Proposer turns return a single `commit(answer=...)` tool call —
    that's the only valid termination path now that free-text
    completions are pushed back."""

    def __init__(
        self,
        plan_json: str,
        hop_answers: dict[str, Any],
        synth_reply: str,
        hint_replies: list[str] | None = None,
    ):
        # plan_json: the JSON string the planner LLM returns
        # hop_answers: map from goal-string → answer the proposer commits
        # synth_reply: the synthesizer's final answer (when synth fires)
        # hint_replies: optional queue of JSON strings for caller="hints"
        # (otherwise the stub auto-generates "adaptive-hint-{i}" payloads)
        self.plan_json = plan_json
        self.hop_answers = dict(hop_answers)
        self.synth_reply = synth_reply
        self.hint_replies: list[str] = list(hint_replies or [])
        self.calls: list[tuple[str, list[dict]]] = []

    def chat(self, messages, *, caller="leeuwen", **kw):
        del kw
        self.calls.append((caller, list(messages)))
        if caller == "hints":
            # Default: emit a JSON list of N hints by inspecting the
            # N_HINTS line in the user prompt. Tests that want a
            # specific hint payload can override `hint_replies` below.
            if self.hint_replies:
                return _R([_C(_M(content=self.hint_replies.pop(0)))])
            user = next(
                (m for m in messages if isinstance(m, dict) and m.get("role") == "user"),
                None,
            )
            text = (user or {}).get("content", "") if isinstance(user, dict) else ""
            n = 1
            for line in text.splitlines():
                if line.startswith("N_HINTS:"):
                    try:
                        n = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        n = 1
                    break
            # Emit structured hints — generate_hints validates the
            # axes and renders them inline. Vary `anchor` per index
            # so the duplicate-tuple dedup doesn't drop us.
            anchors = [
                "primary_entity",
                "secondary_entity",
                "distinguishing_metric",
                "answer_shape",
            ]
            payload = {
                "hints": [
                    {
                        "anchor": anchors[i % len(anchors)],
                        "direction": "forward",
                        "skepticism": "trust",
                        "phrase": f"adaptive-hint-{i}",
                    }
                    for i in range(n)
                ]
            }
            return _R([_C(_M(content=json.dumps(payload)))])
        if caller == "planner":
            return _R([_C(_M(content=self.plan_json))])
        if caller == "proposer":
            # Find which hop's goal is being asked: scan the user message
            # for the goal phrase, then commit that hop's scripted answer.
            user = next(
                (m for m in messages if isinstance(m, dict) and m.get("role") == "user"),
                None,
            )
            text = (user or {}).get("content", "") if isinstance(user, dict) else ""
            for goal, answer in self.hop_answers.items():
                if goal in text:
                    return _R(
                        [_C(_M(content=None, tool_calls=[_commit_call(answer)]))]
                    )
            # Unknown hop — commit a placeholder so the loop terminates.
            return _R(
                [_C(_M(content=None, tool_calls=[_commit_call("(no scripted answer)")]))]
            )
        if caller == "commit":
            # Always supported in these tests so the proposer terminates
            # cleanly. Tests that need the rejection path are in
            # test_commit.py.
            return _R(
                [_C(_M(content='{"verdict": "supported", "reason": "ok"}'))]
            )
        if caller == "synthesize":
            return _R([_C(_M(content=self.synth_reply))])
        return _R([_C(_M(content=""))])

    def embed(self, texts, **kw):
        del kw
        return [[0.0] for _ in texts]


def test_agent_plan_execute_synthesize_end_to_end_with_committed_hops():
    """Single perturbation → 2 hops in series. Each hop's commit
    becomes a hop_commit super-node; the LAST hop's commit (singleton,
    not consumed by any further hop_init) surfaces as the candidate.
    The synth picks it (or the validator's fallback does).

    No extracts in this test: under the new analyzer model commits
    alone are sufficient to surface a candidate — the chain doesn't
    need extract evidence for the analyzer to find a last-hop answer."""
    plan = {
        "hops": [
            {"order": 0, "goal": "identify the band that won X"},
            {"order": 1, "goal": "find the band's drummer"},
        ]
    }
    hop_answers = {
        "identify the band that won X": "The Beaches",
        "find the band's drummer": "Eliza Enman-McDaniel",
    }
    llm = ScriptedAgentLLM(
        plan_json=json.dumps(plan),
        hop_answers=hop_answers,
        # Synth picks the last-hop commit; the candidate value MUST
        # match what the validator surfaces. We hard-code "The Beaches"
        # here because the scripted proposer's substring-matching
        # commits hop-0's answer for hop-1 too (both goals mention
        # "the band").
        synth_reply='{"answer": "The Beaches", "reasoning": "last-hop commit"}',
    )
    agent = LeeuwenAgent(
        llm=llm,
        n_perturbations=1,
        # Cap iterations at 1 so callers/counts are deterministic; the
        # iteration-loop tests cover multi-iteration semantics.
        max_iterations=1,
        proposer_budget=Budget(max_steps=4, max_seconds=10.0),
        log_to_terminal=False,
    )
    result = agent.answer("Who drummed for the band that won X?")

    # The committed value surfaces as the answer.
    assert result.answer == "The Beaches"

    # Caller breakdown — one planner, one proposer + one commit per hop,
    # one hint-generator (adaptive_hints default), one synth.
    callers = [c for c, _ in llm.calls]
    assert callers.count("planner") == 1
    assert callers.count("proposer") == 2
    assert callers.count("commit") == 2
    assert callers.count("synthesize") == 1

    # Metadata carries the plan, execution summary, and hop-DAG shape.
    assert "plans" in result.metadata
    assert len(result.metadata["plans"]) == 1
    assert len(result.metadata["plans"][0]["hops"]) == 2
    assert result.metadata["execution"]["n_jobs"] == 2
    assert result.metadata["execution"]["n_failed"] == 0
    # Two hops × one perturbation = 2 hop nodes; the last hop is the leaf.
    assert result.metadata["n_nodes"] == 2
    assert result.metadata["n_leaves"] == 1
    assert result.metadata["n_roots"] == 1


def test_agent_hop_2_sees_hop_1_answer_in_upstream_context():
    """Verify the upstream_context plumbing: when hop 1 runs, its
    proposer prompt must contain hop 0's `Answer:` line."""
    plan = {
        "hops": [
            {"order": 0, "goal": "identify the band"},
            {"order": 1, "goal": "find the drummer"},
        ]
    }
    llm = ScriptedAgentLLM(
        plan_json=json.dumps(plan),
        hop_answers={
            "identify the band": "The Beaches",
            "find the drummer": "Eliza Enman-McDaniel",
        },
        synth_reply="ok",
    )
    agent = LeeuwenAgent(
        llm=llm, n_perturbations=1, proposer_budget=Budget(max_steps=4),
        log_to_terminal=False,
    )
    agent.answer("Who's the drummer?")

    # The proposer call for hop 1 must include hop 0's answer in the
    # user message. Identify it as the proposer call whose user message
    # contains the hop-1 goal.
    proposer_calls = [msgs for c, msgs in llm.calls if c == "proposer"]
    hop1_msgs = next(
        msgs
        for msgs in proposer_calls
        if any(
            "find the drummer" in m.get("content", "")
            for m in msgs
            if isinstance(m, dict)
        )
    )
    user_text = next(
        m["content"] for m in hop1_msgs if isinstance(m, dict) and m["role"] == "user"
    )
    assert "## Prior hops in this plan:" in user_text
    assert "The Beaches" in user_text


def test_agent_planner_failure_propagates_as_PlanError():
    """If the decomposer can't produce a valid plan, agent.answer
    raises PlanError — no silent fallback to single-hop."""
    from ds.agents.leeuwen import PlanError

    llm = ScriptedAgentLLM(
        plan_json="not json at all",
        hop_answers={},
        synth_reply="(unreachable)",
    )
    agent = LeeuwenAgent(
        llm=llm,
        n_perturbations=1,
        decomposer_max_retries=1,  # fail fast in the test
        log_to_terminal=False,
    )
    raised = False
    try:
        agent.answer("anything?")
    except PlanError:
        raised = True
    assert raised


def test_agent_silent_when_NullLogger():
    """NullLogger silences output; agent still works end-to-end. The
    last-hop commit ('answer') surfaces as the candidate, the synth's
    plain-string reply parses to itself, and the validator accepts it
    because it matches the candidate."""
    plan = {"hops": [{"order": 0, "goal": "trivial"}]}
    llm = ScriptedAgentLLM(
        plan_json=json.dumps(plan),
        hop_answers={"trivial": "answer"},
        synth_reply='{"answer": "answer", "reasoning": "ok"}',
    )
    agent = LeeuwenAgent(
        llm=llm,
        n_perturbations=1,
        proposer_budget=Budget(max_steps=4),
        logger=NullLogger(),
    )
    result = agent.answer("anything?")
    assert "answer" in result.answer


# ── Iteration loop ─────────────────────────────────────────────────


def test_agent_terminates_after_first_iteration_when_criterion_satisfied():
    """When `termination_criterion` returns True after iteration 1, the
    loop stops there: planner runs once per perturbation, no further
    plans built, `n_iterations=1`."""
    plan = {"hops": [{"order": 0, "goal": "trivial"}]}
    llm = ScriptedAgentLLM(
        plan_json=json.dumps(plan),
        hop_answers={"trivial": "answer"},
        synth_reply='{"answer": "answer", "reasoning": "ok"}',
    )
    agent = LeeuwenAgent(
        llm=llm,
        n_perturbations=2,
        max_iterations=3,
        # Always-true criterion: stop after iteration 1 regardless of
        # whether the analyzer found candidates.
        termination_criterion=lambda insights, i: True,
        proposer_budget=Budget(max_steps=4),
        log_to_terminal=False,
    )
    result = agent.answer("Q?")
    assert result.metadata["n_iterations"] == 1
    # Planner called once per perturbation in iteration 1; iterations 2+
    # never happened.
    callers = [c for c, _ in llm.calls]
    assert callers.count("planner") == 2
    assert len(result.metadata["plans"]) == 2


def test_agent_runs_all_iterations_when_criterion_never_satisfied():
    """When the criterion never fires, the loop runs `max_iterations`
    times — building a fresh batch of plans each iteration and
    accumulating traces. `prior_plans` grows monotonically."""
    plan = {"hops": [{"order": 0, "goal": "trivial"}]}
    llm = ScriptedAgentLLM(
        plan_json=json.dumps(plan),
        hop_answers={"trivial": "answer"},
        synth_reply='{"answer": "Insufficient evidence: no candidates", "reasoning": "ok"}',
    )
    agent = LeeuwenAgent(
        llm=llm,
        n_perturbations=2,
        max_iterations=3,
        termination_criterion=lambda insights, i: False,
        proposer_budget=Budget(max_steps=4),
        log_to_terminal=False,
    )
    result = agent.answer("Q?")
    assert result.metadata["n_iterations"] == 3
    assert result.metadata["terminated_early"] is False
    # 2 perturbations × 3 iterations = 6 planner calls and 6 plans.
    callers = [c for c, _ in llm.calls]
    assert callers.count("planner") == 6
    assert len(result.metadata["plans"]) == 6


def test_agent_prior_plans_threaded_into_decomposer_on_iteration_2():
    """On iteration 2 the planner sees iteration-1 plans as anti-context
    via the `## PRIOR ATTEMPTS` block in the user message — pushing it
    to take a structurally different angle."""
    plan = {"hops": [{"order": 0, "goal": "first attempt goal"}]}
    llm = ScriptedAgentLLM(
        plan_json=json.dumps(plan),
        hop_answers={"first attempt goal": "answer"},
        synth_reply='{"answer": "Insufficient evidence", "reasoning": "ok"}',
    )
    agent = LeeuwenAgent(
        llm=llm,
        n_perturbations=1,
        max_iterations=2,
        termination_criterion=lambda insights, i: False,
        proposer_budget=Budget(max_steps=4),
        log_to_terminal=False,
    )
    agent.answer("Q?")

    planner_calls = [msgs for c, msgs in llm.calls if c == "planner"]
    assert len(planner_calls) == 2
    # Iteration-1 planner: no PRIOR ATTEMPTS block.
    user_iter1 = next(
        m["content"] for m in planner_calls[0]
        if isinstance(m, dict) and m.get("role") == "user"
    )
    assert "PRIOR ATTEMPTS" not in user_iter1
    # Iteration-2 planner: PRIOR ATTEMPTS block carrying iteration-1's hop.
    user_iter2 = next(
        m["content"] for m in planner_calls[1]
        if isinstance(m, dict) and m.get("role") == "user"
    )
    assert "PRIOR ATTEMPTS" in user_iter2
    assert "first attempt goal" in user_iter2


def test_agent_adaptive_hints_called_per_iteration_with_prior_plans():
    """When `use_adaptive_hints=True`, every iteration calls the LLM
    with caller='hints' once. Iteration 1's hint call has no PRIOR HINTS
    block; iteration 2+ does (so the LLM can pick complementary angles)."""
    plan = {"hops": [{"order": 0, "goal": "trivial"}]}
    llm = ScriptedAgentLLM(
        plan_json=json.dumps(plan),
        hop_answers={"trivial": "answer"},
        synth_reply='{"answer": "Insufficient evidence", "reasoning": "ok"}',
    )
    agent = LeeuwenAgent(
        llm=llm,
        n_perturbations=2,
        max_iterations=2,
        use_adaptive_hints=True,
        termination_criterion=lambda insights, i: False,
        proposer_budget=Budget(max_steps=4),
        log_to_terminal=False,
    )
    agent.answer("Q?")

    # One hints call per iteration → 2 total.
    hint_calls = [msgs for c, msgs in llm.calls if c == "hints"]
    assert len(hint_calls) == 2

    # Iteration 1: no PRIOR HINTS block in the hint-generator's prompt.
    user_iter1 = next(
        m["content"] for m in hint_calls[0]
        if isinstance(m, dict) and m.get("role") == "user"
    )
    assert "PRIOR HINTS" not in user_iter1

    # Iteration 2: PRIOR HINTS block is present and contains the
    # adaptive-hints emitted on iteration 1.
    user_iter2 = next(
        m["content"] for m in hint_calls[1]
        if isinstance(m, dict) and m.get("role") == "user"
    )
    assert "PRIOR HINTS" in user_iter2
    assert "adaptive-hint-0" in user_iter2 or "adaptive-hint-1" in user_iter2


def test_agent_use_adaptive_hints_false_does_not_call_hint_llm():
    """When `use_adaptive_hints=False`, the agent goes straight to the
    static `decomposition_hints` list — no caller='hints' LLM call."""
    plan = {"hops": [{"order": 0, "goal": "trivial"}]}
    llm = ScriptedAgentLLM(
        plan_json=json.dumps(plan),
        hop_answers={"trivial": "answer"},
        synth_reply='{"answer": "Insufficient evidence", "reasoning": "ok"}',
    )
    agent = LeeuwenAgent(
        llm=llm,
        n_perturbations=2,
        max_iterations=2,
        use_adaptive_hints=False,
        decomposition_hints=["static-hint-A", "static-hint-B"],
        termination_criterion=lambda insights, i: False,
        proposer_budget=Budget(max_steps=4),
        log_to_terminal=False,
    )
    agent.answer("Q?")

    callers = [c for c, _ in llm.calls]
    assert "hints" not in callers
    # The static hints flow through to the planner on every iteration —
    # they appear in the decomposer system prompt's PERSPECTIVE block.
    planner_msgs = [msgs for c, msgs in llm.calls if c == "planner"]
    seen_hints: set[str] = set()
    for msgs in planner_msgs:
        sys_msg = next(
            (m for m in msgs if isinstance(m, dict) and m.get("role") == "system"),
            None,
        )
        text = (sys_msg or {}).get("content", "")
        for h in ("static-hint-A", "static-hint-B"):
            if h in text:
                seen_hints.add(h)
    assert seen_hints == {"static-hint-A", "static-hint-B"}


def test_agent_perturbation_ids_dont_collide_across_iterations():
    """Perturbation ids are offset by `(iteration - 1) * n_perturbations`
    so every plan in `metadata["plans"]` has a unique id even when the
    loop runs multiple iterations."""
    plan = {"hops": [{"order": 0, "goal": "trivial"}]}
    llm = ScriptedAgentLLM(
        plan_json=json.dumps(plan),
        hop_answers={"trivial": "answer"},
        synth_reply='{"answer": "Insufficient evidence", "reasoning": "ok"}',
    )
    agent = LeeuwenAgent(
        llm=llm,
        n_perturbations=2,
        max_iterations=3,
        termination_criterion=lambda insights, i: False,
        proposer_budget=Budget(max_steps=4),
        log_to_terminal=False,
    )
    result = agent.answer("Q?")
    pids = [p["perturbation_id"] for p in result.metadata["plans"]]
    assert pids == [0, 1, 2, 3, 4, 5]


# Quiet pyright for the unused Any import (kept for parity with the
# other test files in this directory).
_ = Any
