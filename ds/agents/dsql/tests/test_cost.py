from types import SimpleNamespace

from ds.agents.dsql.cost import CostTracker, extract_cost
from ds.agents.dsql.sinks import LogEvent, format_event


def _usage(prompt_tokens=100, completion_tokens=40, cost=None):
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    if cost is not None:
        setattr(usage, "cost", cost)
    return usage


def _resp(usage=None, hidden_params=None):
    return SimpleNamespace(usage=usage, _hidden_params=hidden_params or {})


def test_records_from_usage_cost_field():
    resp = _resp(usage=_usage(cost=0.0042))
    tracker = CostTracker()
    info = tracker.record(resp, model="openrouter/x/y", caller="sem_extract")
    assert info["cost"] == 0.0042


def test_records_from_hidden_response_cost():
    resp = _resp(
        usage=_usage(),
        hidden_params={"response_cost": 0.0019},
    )
    tracker = CostTracker()
    info = tracker.record(resp, model="openrouter/x/y")
    assert info["cost"] == 0.0019


def test_records_from_openrouter_header():
    resp = _resp(
        usage=_usage(),
        hidden_params={"additional_headers": {"x-openrouter-cost": "0.0021"}},
    )
    tracker = CostTracker()
    info = tracker.record(resp, model="openrouter/x/y")
    assert info["cost"] == 0.0021


def test_cost_priority_prefers_usage_field():
    resp = _resp(
        usage=_usage(cost=0.005),
        hidden_params={
            "response_cost": 0.001,
            "additional_headers": {"x-openrouter-cost": "0.002"},
        },
    )
    assert extract_cost(resp, "openrouter/x/y") == 0.005


def test_summary_accumulates():
    tracker = CostTracker()
    tracker.record(_resp(_usage(100, 40, cost=0.001)), model="m")
    tracker.record(_resp(_usage(200, 50, cost=0.002)), model="m")
    s = tracker.summary()
    assert s["calls"] == 2
    assert s["prompt_tokens"] == 300
    assert s["completion_tokens"] == 90
    assert s["total_tokens"] == 390
    assert round(s["total_cost"], 4) == 0.003


def test_formats_llm_call_event():
    text = format_event(
        LogEvent(
            kind="llm_call",
            data={
                "call_num": 3,
                "caller": "code_gen",
                "model": "openrouter/openai/gpt-4o-mini",
                "prompt_tokens": 2647,
                "completion_tokens": 83,
                "cost": 0.0093,
            },
        )
    )
    assert "[llm]" in text
    assert "in=2,647" in text
    assert "out=83" in text
    assert "$0.0093" in text
    assert "[call #3 code_gen]" in text


def test_formats_cost_summary_event():
    text = format_event(
        LogEvent(
            kind="cost_summary",
            data={"calls": 5, "total_tokens": 4126, "total_cost": 0.0124},
        )
    )
    assert text == "[cost] 5 calls · 4,126 tokens · $0.0124"
