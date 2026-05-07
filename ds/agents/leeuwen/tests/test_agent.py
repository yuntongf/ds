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

    def __init__(self, plan_json: str, hop_answers: dict[str, Any], synth_reply: str):
        # plan_json: the JSON string the planner LLM returns
        # hop_answers: map from goal-string → answer the proposer commits
        # synth_reply: the synthesizer's final answer (when synth fires)
        self.plan_json = plan_json
        self.hop_answers = dict(hop_answers)
        self.synth_reply = synth_reply
        self.calls: list[tuple[str, list[dict]]] = []

    def chat(self, messages, *, caller="leeuwen", **kw):
        del kw
        self.calls.append((caller, list(messages)))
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


def test_agent_plan_execute_synthesize_end_to_end():
    """Single perturbation → 2 hops in series → execution + reconcile
    + synthesize all run. Each hop terminates via a `commit(answer=)`
    tool call (the only legit termination now that free-text bail-outs
    are pushed back)."""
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
        synth_reply="The drummer is Eliza Enman-McDaniel.",
    )
    agent = LeeuwenAgent(
        llm=llm,
        n_perturbations=1,
        proposer_budget=Budget(max_steps=4, max_seconds=10.0),
        log_to_terminal=False,
    )
    result = agent.answer("Who drummed for the band that won X?")

    # Each hop's commit creates a singleton cluster (the commit call is
    # treated as the leaf when no extract calls exist). With singletons
    # present, the synth LLM IS called and its answer flows through.
    assert "Eliza" in result.answer

    # Caller breakdown — one planner, one proposer + one commit per hop,
    # one synth.
    callers = [c for c, _ in llm.calls]
    assert callers.count("planner") == 1
    assert callers.count("proposer") == 2
    assert callers.count("commit") == 2
    assert callers.count("synthesize") == 1

    # Metadata carries the plan and execution summary.
    assert "plans" in result.metadata
    assert len(result.metadata["plans"]) == 1
    assert len(result.metadata["plans"][0]["hops"]) == 2
    assert result.metadata["execution"]["n_jobs"] == 2
    assert result.metadata["execution"]["n_failed"] == 0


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
    """NullLogger silences output; agent still works end-to-end."""
    plan = {"hops": [{"order": 0, "goal": "trivial"}]}
    llm = ScriptedAgentLLM(
        plan_json=json.dumps(plan),
        hop_answers={"trivial": "answer"},
        synth_reply="answer",
    )
    agent = LeeuwenAgent(
        llm=llm,
        n_perturbations=1,
        proposer_budget=Budget(max_steps=4),
        logger=NullLogger(),
    )
    result = agent.answer("anything?")
    assert "answer" in result.answer


# Quiet pyright for the unused Any import (kept for parity with the
# other test files in this directory).
_ = Any
