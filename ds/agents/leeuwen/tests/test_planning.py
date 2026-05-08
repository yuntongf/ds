"""Tests for the decomposer + perturbation fan-out (`build_plans`)."""
from __future__ import annotations

import json
from dataclasses import dataclass

from ds.agents.leeuwen.llm import LLMClient
from ds.agents.leeuwen.logger import LogEvent, Logger
from ds.agents.leeuwen.planning import (
    Hop,
    Plan,
    PlanError,
    PlanParseError,
    _parse_hops,
    build_plans,
    decompose,
    generate_hints,
)


@dataclass
class _M:
    content: str
    tool_calls: list | None = None
    role: str = "assistant"


@dataclass
class _C:
    message: _M


@dataclass
class _R:
    choices: list


class ScriptedLLM(LLMClient):
    """LLM that returns scripted replies in order. Captures every chat
    call's messages so tests can assert on the prompt content."""

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def chat(self, messages, **kw):
        del kw
        self.calls.append(list(messages))
        text = self.replies.pop(0) if self.replies else ""
        return _R([_C(_M(content=text))])

    def embed(self, texts, **kw):
        del kw
        return [[0.0] for _ in texts]


class RecordingLogger(Logger):
    def __init__(self) -> None:
        self.events: list[LogEvent] = []

    def emit(self, event: LogEvent) -> None:
        self.events.append(event)

    def kinds(self) -> list[str]:
        return [e.kind for e in self.events]


# ── _parse_hops validation ─────────────────────────────────────────────


def test_parse_hops_happy_path():
    raw = json.dumps({"hops": [{"order": 0, "goal": "find X"}]})
    hops = _parse_hops(raw, max_hops=3)
    assert hops == (Hop(order=0, goal="find X"),)


def test_parse_hops_rejects_non_json():
    try:
        _parse_hops("not json", max_hops=3)
    except PlanParseError as e:
        assert "JSON" in str(e)
    else:
        assert False, "expected PlanParseError"


def test_parse_hops_requires_hops_key():
    try:
        _parse_hops(json.dumps({"plan": []}), max_hops=3)
    except PlanParseError as e:
        assert "hops" in str(e)
    else:
        assert False, "expected PlanParseError"


def test_parse_hops_rejects_empty_list():
    try:
        _parse_hops(json.dumps({"hops": []}), max_hops=3)
    except PlanParseError as e:
        assert "empty" in str(e)
    else:
        assert False, "expected PlanParseError"


def test_parse_hops_enforces_max_hops():
    raw = json.dumps({"hops": [{"order": i, "goal": "x"} for i in range(5)]})
    try:
        _parse_hops(raw, max_hops=3)
    except PlanParseError as e:
        assert "too many" in str(e) and "3" in str(e)
    else:
        assert False, "expected PlanParseError"


def test_parse_hops_validates_order_type():
    raw = json.dumps({"hops": [{"order": "zero", "goal": "x"}]})
    try:
        _parse_hops(raw, max_hops=3)
    except PlanParseError as e:
        assert "order" in str(e) and "integer" in str(e)
    else:
        assert False, "expected PlanParseError"


def test_parse_hops_rejects_negative_order():
    raw = json.dumps({"hops": [{"order": -1, "goal": "x"}]})
    try:
        _parse_hops(raw, max_hops=3)
    except PlanParseError as e:
        assert "order" in str(e)
    else:
        assert False, "expected PlanParseError"


def test_parse_hops_requires_non_empty_goal():
    raw = json.dumps({"hops": [{"order": 0, "goal": ""}]})
    try:
        _parse_hops(raw, max_hops=3)
    except PlanParseError as e:
        assert "goal" in str(e)
    else:
        assert False, "expected PlanParseError"


# ── decompose retry behavior ───────────────────────────────────────────


def test_decompose_happy_path_no_retry():
    plan = json.dumps({"hops": [{"order": 0, "goal": "a"}, {"order": 1, "goal": "b"}]})
    rec = RecordingLogger()
    llm = ScriptedLLM([plan])
    hops = decompose(
        "What is X?", "(no hint)", llm=llm, max_hops=3,
        max_retries=2, logger=rec, perturbation_id=0,
    )
    assert len(hops) == 2
    assert "plan.retry" not in rec.kinds()
    assert len(llm.calls) == 1


def test_decompose_retries_on_malformed_then_succeeds():
    plan = json.dumps({"hops": [{"order": 0, "goal": "a"}]})
    llm = ScriptedLLM(["not json", plan])
    rec = RecordingLogger()
    hops = decompose(
        "Q", "(no hint)", llm=llm, max_hops=3, max_retries=2, logger=rec,
        perturbation_id=0,
    )
    assert len(hops) == 1
    retries = [e for e in rec.events if e.kind == "plan.retry"]
    assert len(retries) == 1
    assert retries[0].data["attempt"] == 0


def test_decompose_correction_includes_prior_error():
    """The second-attempt user message must include the prior error
    string so the model can see what went wrong."""
    plan = json.dumps({"hops": [{"order": 0, "goal": "a"}]})
    llm = ScriptedLLM(["{}", plan])  # first attempt: missing 'hops' key
    decompose(
        "Q", "lens", llm=llm, max_hops=3, max_retries=2, logger=RecordingLogger(),
    )
    second_attempt_user = next(
        m for m in llm.calls[1] if isinstance(m, dict) and m["role"] == "user"
    )
    assert "CORRECTION" in second_attempt_user["content"]
    assert "hops" in second_attempt_user["content"]


def test_decompose_max_retries_raises_PlanError():
    llm = ScriptedLLM(["bad", "still bad", "still still bad"])
    rec = RecordingLogger()
    raised = False
    try:
        decompose(
            "Q", "(no hint)", llm=llm, max_hops=3, max_retries=2, logger=rec,
            perturbation_id=0,
        )
    except PlanError as e:
        raised = True
        assert "gave up" in str(e)
        assert "last error" in str(e)
    assert raised
    # Three attempts (0, 1, 2) → three retry events captured.
    assert sum(1 for e in rec.events if e.kind == "plan.retry") == 3


def test_decompose_recovers_from_max_hops_overrun():
    """If the first reply exceeds max_hops, retry is fed the error and
    the second can succeed."""
    too_many = json.dumps({"hops": [{"order": i, "goal": "x"} for i in range(5)]})
    valid = json.dumps({"hops": [{"order": 0, "goal": "x"}]})
    llm = ScriptedLLM([too_many, valid])
    rec = RecordingLogger()
    hops = decompose(
        "Q", "", llm=llm, max_hops=3, max_retries=2, logger=rec,
    )
    assert len(hops) == 1


# ── build_plans fan-out ────────────────────────────────────────────────


def test_build_plans_one_per_perturbation_with_matching_hints():
    plan = json.dumps({"hops": [{"order": 0, "goal": "g"}]})
    # Need 3 plans worth of replies; ScriptedLLM is called once per
    # perturbation in this happy path.
    llm = ScriptedLLM([plan, plan, plan])
    rec = RecordingLogger()
    hints = ["hint A", "hint B", "hint C"]
    plans = build_plans(
        "What is X?",
        hints=hints,
        n_perturbations=3,
        max_hops=3,
        llm=llm,
        logger=rec,
    )
    assert len(plans) == 3
    assert {p.perturbation_id for p in plans} == {0, 1, 2}
    assert {p.hint for p in plans} == set(hints)


def test_build_plans_emits_plan_start_and_decomposed_events():
    plan = json.dumps({"hops": [{"order": 0, "goal": "g"}]})
    llm = ScriptedLLM([plan])
    rec = RecordingLogger()
    build_plans(
        "Q", hints=["h"], n_perturbations=1, max_hops=3, llm=llm, logger=rec,
    )
    kinds = rec.kinds()
    assert "plan.start" in kinds
    assert kinds.count("plan.decomposed") == 1


def test_build_plans_propagates_PlanError():
    llm = ScriptedLLM(["bad", "bad"])
    rec = RecordingLogger()
    raised = False
    try:
        build_plans(
            "Q", hints=["h"], n_perturbations=1, max_hops=3, llm=llm,
            max_retries=1, logger=rec,
        )
    except PlanError:
        raised = True
    assert raised
    assert any(e.kind == "plan.failed" for e in rec.events)


def test_build_plans_cycles_hints_when_fewer_than_n_perturbations():
    plan = json.dumps({"hops": [{"order": 0, "goal": "g"}]})
    llm = ScriptedLLM([plan, plan, plan, plan])
    plans = build_plans(
        "Q", hints=["A", "B"], n_perturbations=4, max_hops=3, llm=llm,
        logger=RecordingLogger(),
    )
    # 4 perturbations cycle through 2 hints: A, B, A, B.
    assert [p.hint for p in plans] == ["A", "B", "A", "B"]


def test_plan_dataclass_is_frozen_and_hashable():
    p = Plan(perturbation_id=0, hint="x", hops=(Hop(order=0, goal="g"),))
    # frozen=True ⇒ hash works
    assert hash(p) == hash(p)


# ── generate_hints ─────────────────────────────────────────────────────


_FALLBACK = ["fb-0", "fb-1", "fb-2"]


def _hint(
    anchor: str = "primary_entity",
    direction: str = "forward",
    skepticism: str = "trust",
    phrase: str = "Identify the entity first.",
) -> dict:
    """Build a structured hint object the LLM is asked to emit."""
    return {
        "anchor": anchor,
        "direction": direction,
        "skepticism": skepticism,
        "phrase": phrase,
    }


def test_generate_hints_happy_path_renders_axes_inline():
    """LLM returns structured hints; generate_hints renders each as
    `[anchor=..., direction=..., skepticism=...]\\n<phrase>`."""
    payload = {
        "hints": [
            _hint(phrase="Anchor on the primary entity."),
            _hint(
                anchor="distinguishing_metric",
                direction="backward",
                skepticism="interrogate",
                phrase="Work backward from the answer's native shape.",
            ),
        ]
    }
    llm = ScriptedLLM([json.dumps(payload)])
    rec = RecordingLogger()
    out = generate_hints(
        "Q?", n_hints=2, llm=llm, fallback=_FALLBACK, logger=rec,
    )
    assert len(out) == 2
    # First hint renders all three axes inline followed by the phrase.
    assert "anchor=primary_entity" in out[0]
    assert "direction=forward" in out[0]
    assert "skepticism=trust" in out[0]
    assert "Anchor on the primary entity." in out[0]
    # source_family is intentionally NOT an axis any more.
    assert "source_family" not in out[0]
    # Second hint preserves its distinct axes.
    assert "anchor=distinguishing_metric" in out[1]
    assert "direction=backward" in out[1]
    assert "Work backward" in out[1]
    ev = next(e for e in rec.events if e.kind == "hints.generated")
    assert ev.data["source"] == "llm"


def test_generate_hints_dedupes_by_axis_tuple():
    """Two hints with the same (anchor, direction, skepticism) tuple
    are duplicates regardless of phrase wording — keep the first,
    drop the second, pad from fallback."""
    payload = {
        "hints": [
            _hint(phrase="phrase A"),
            _hint(phrase="phrase B (different wording, same strategy)"),
            _hint(
                anchor="answer_shape",
                direction="backward",
                skepticism="interrogate",
                phrase="Distinct strategy.",
            ),
        ]
    }
    llm = ScriptedLLM([json.dumps(payload)])
    out = generate_hints(
        "Q?", n_hints=3, llm=llm, fallback=_FALLBACK,
    )
    # Exactly 3 hints back. The duplicate-tuple second entry was dropped;
    # one fallback was pulled in to fill the slot.
    assert len(out) == 3
    rendered = "\n---\n".join(out)
    assert "phrase A" in rendered
    assert "Distinct strategy." in rendered
    # Padded from fallback list (one of fb-0/1/2 appears).
    assert any(fb in out for fb in _FALLBACK)


def test_generate_hints_drops_hints_with_invalid_axis_values():
    """A hint with an out-of-domain anchor / direction / skepticism
    is dropped silently; valid hints survive; padding fills the rest."""
    payload = {
        "hints": [
            _hint(anchor="primary_entity"),  # valid
            _hint(anchor="bogus"),             # invalid — dropped
            _hint(direction="sideways"),       # invalid — dropped
            _hint(skepticism="paranoid"),      # invalid — dropped
        ]
    }
    llm = ScriptedLLM([json.dumps(payload)])
    out = generate_hints(
        "Q?", n_hints=3, llm=llm, fallback=_FALLBACK,
    )
    assert len(out) == 3
    # Exactly one valid LLM hint; remaining two come from fallback.
    llm_hints = [h for h in out if "anchor=primary_entity" in h]
    assert len(llm_hints) == 1


def test_generate_hints_drops_hints_missing_required_fields():
    """A hint missing `phrase` or any axis is dropped."""
    payload = {
        "hints": [
            _hint(),
            {"anchor": "primary_entity"},   # missing direction/skepticism/etc.
            {                                 # missing phrase
                "anchor": "secondary_entity",
                "direction": "forward",
                "skepticism": "trust",
            },
        ]
    }
    llm = ScriptedLLM([json.dumps(payload)])
    out = generate_hints(
        "Q?", n_hints=3, llm=llm, fallback=_FALLBACK,
    )
    # Only the well-formed hint survives; the rest come from fallback.
    valid_hints = [h for h in out if "anchor=" in h]
    assert len(valid_hints) == 1


def test_generate_hints_falls_back_on_invalid_json():
    """Malformed LLM output → cycled fallback list, source='fallback'
    in the log event with an `error` field."""
    llm = ScriptedLLM(["not json at all"])
    rec = RecordingLogger()
    out = generate_hints(
        "Q?", n_hints=3, llm=llm, fallback=_FALLBACK, logger=rec,
    )
    assert out == ["fb-0", "fb-1", "fb-2"]
    ev = next(e for e in rec.events if e.kind == "hints.generated")
    assert ev.data["source"] == "fallback"
    assert ev.data.get("error")


def test_generate_hints_falls_back_on_empty_list():
    """LLM returned a valid JSON object but with an empty `hints` list
    — treated as failure, fall back."""
    llm = ScriptedLLM([json.dumps({"hints": []})])
    out = generate_hints(
        "Q?", n_hints=2, llm=llm, fallback=_FALLBACK,
    )
    assert out == ["fb-0", "fb-1"]


def test_generate_hints_falls_back_on_missing_key():
    llm = ScriptedLLM([json.dumps({"other": ["a"]})])
    out = generate_hints(
        "Q?", n_hints=2, llm=llm, fallback=_FALLBACK,
    )
    assert out == ["fb-0", "fb-1"]


def test_generate_hints_falls_back_when_every_hint_is_invalid():
    """All hints have invalid axis values → no validated hints → full
    fallback (and `source='fallback'` in the log event)."""
    payload = {
        "hints": [
            _hint(anchor="bogus"),
            _hint(direction="sideways"),
        ]
    }
    llm = ScriptedLLM([json.dumps(payload)])
    rec = RecordingLogger()
    out = generate_hints(
        "Q?", n_hints=2, llm=llm, fallback=_FALLBACK, logger=rec,
    )
    assert out == ["fb-0", "fb-1"]
    ev = next(e for e in rec.events if e.kind == "hints.generated")
    assert ev.data["source"] == "fallback"


def test_generate_hints_user_message_includes_prior_plans_block():
    """When prior_plans is non-empty, the user message has a PRIOR HINTS
    block listing each prior plan's hint and a PRIOR PLANS block listing
    the hops they generated."""
    llm = ScriptedLLM([json.dumps({"hints": [_hint()]})])
    prior = [
        Plan(
            perturbation_id=0,
            hint="prior-hint-X",
            hops=(Hop(order=0, goal="prior-goal-1"),),
        ),
        Plan(
            perturbation_id=1,
            hint="prior-hint-Y",
            hops=(Hop(order=0, goal="prior-goal-2"),),
        ),
    ]
    generate_hints(
        "Q?", n_hints=2, llm=llm, fallback=_FALLBACK, prior_plans=prior,
    )
    user_msg = next(
        m["content"] for m in llm.calls[0]
        if isinstance(m, dict) and m["role"] == "user"
    )
    assert "PRIOR HINTS" in user_msg
    assert "prior-hint-X" in user_msg and "prior-hint-Y" in user_msg
    assert "PRIOR PLANS" in user_msg
    assert "prior-goal-1" in user_msg


def test_generate_hints_no_prior_plans_means_no_prior_block():
    """First-iteration call: user message has no PRIOR HINTS block."""
    llm = ScriptedLLM([json.dumps({"hints": [_hint()]})])
    generate_hints("Q?", n_hints=1, llm=llm, fallback=_FALLBACK)
    user_msg = next(
        m["content"] for m in llm.calls[0]
        if isinstance(m, dict) and m["role"] == "user"
    )
    assert "PRIOR HINTS" not in user_msg
    assert "PRIOR PLANS" not in user_msg
