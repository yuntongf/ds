"""Unit tests for the reconciliation module — pure data + prompt builder."""
from __future__ import annotations

from ds.agents.dsql.interfaces.llm import CallableLLM
from ds.agents.dsql.reconciliation import (
    BranchRecord,
    ReconciliationContext,
    SourceEntry,
    TraceEvent,
    build_reconciliation_prompt,
    reconcile,
)
from ds.agents.dsql.types import Source


def test_register_source_assigns_stable_sids():
    ctx = ReconciliationContext()
    sid_a = ctx.register_source("https://a.test", chars=100)
    sid_b = ctx.register_source("https://b.test", chars=200)
    sid_a_again = ctx.register_source("https://a.test", chars=300)
    assert sid_a == "S1"
    assert sid_b == "S2"
    assert sid_a_again == "S1"
    # chars updates upward on revisit
    assert ctx.sources["https://a.test"].chars == 300


def test_register_source_does_not_shrink_chars():
    ctx = ReconciliationContext()
    ctx.register_source("https://a.test", chars=500)
    ctx.register_source("https://a.test", chars=10)
    assert ctx.sources["https://a.test"].chars == 500


def test_add_branch_registers_sources_from_events_and_branch_sources():
    ctx = ReconciliationContext()
    branch = BranchRecord(
        goal="g",
        status="ok",
        value="Austria",
        events=[
            TraceEvent(
                primitive="fetch",
                args_repr='page = fetch(urls[0])',
                result_repr="fetched 28000 chars",
                source_urls=["https://example.test/a"],
            ),
        ],
        sources=[Source.from_url("https://example.test/a", "snippet")],
    )
    ctx.add_branch(branch)
    # Two registrations of the same URL → one entry, sid = S1.
    assert list(ctx.sources.keys()) == ["https://example.test/a"]
    assert ctx.sources["https://example.test/a"].sid == "S1"
    assert ctx.branches == [branch]


def test_prompt_renders_source_index_and_branches():
    ctx = ReconciliationContext()
    ctx.add_branch(BranchRecord(
        goal="check on source A",
        status="ok",
        value="Austria",
        events=[
            TraceEvent(
                primitive="fetch",
                args_repr='page = fetch(urls[0])',
                result_repr="fetched 28000 chars",
                source_urls=["https://a.test"],
            ),
            TraceEvent(
                primitive="sem_extract",
                args_repr='ans = sem_extract("Q?", page)',
                result_repr='→ "Austria"',
                source_urls=["https://a.test"],
            ),
        ],
        sources=[Source.from_url("https://a.test", "snippet")],
    ))
    ctx.add_branch(BranchRecord(
        goal="check on source B",
        status="ok",
        value="Austria, Switzerland",
        events=[
            TraceEvent(
                primitive="fetch",
                args_repr='page = fetch(urls[0])',
                result_repr="fetched 42000 chars",
                source_urls=["https://b.test"],
            ),
        ],
        sources=[Source.from_url("https://b.test", "snippet")],
    ))
    prompt = build_reconciliation_prompt(ctx, parent_goal="parent goal")

    # Source index appears with stable sids.
    assert "[S1] https://a.test" in prompt
    assert "[S2] https://b.test" in prompt
    # Each branch is rendered with its events tagged by source sid.
    assert 'PATH 1: "check on source A"' in prompt
    assert "[S1]" in prompt
    assert 'PATH 2: "check on source B"' in prompt
    assert "[S2]" in prompt
    assert "→ RETURNED: Austria" in prompt
    assert "→ RETURNED: Austria, Switzerland" in prompt
    # Reconciliation rules section.
    assert "DIFFERENT S-tags" in prompt
    assert "SAME S-tag" in prompt


def test_prompt_marks_failed_branch():
    ctx = ReconciliationContext()
    ctx.add_branch(BranchRecord(
        goal="bad path",
        status="failed",
        error="timed out",
    ))
    prompt = build_reconciliation_prompt(ctx, parent_goal="x")
    assert 'PATH 1: "bad path"' in prompt
    assert "scope failed: timed out" in prompt


def test_prompt_handles_empty_context():
    ctx = ReconciliationContext()
    prompt = build_reconciliation_prompt(ctx, parent_goal="anything")
    assert "(none — no source-bearing primitives ran)" in prompt
    assert "RECONCILIATION RULES" in prompt


def test_reconcile_calls_llm_with_built_prompt_and_strips():
    seen: dict[str, str] = {}

    def gen(prompt: str) -> str:
        seen["prompt"] = prompt
        return '  ["Austria", "Singapore"]\n'

    llm = CallableLLM(
        ask_fn=lambda q, d: "",
        generate_fn=gen,
        judge_fn=lambda c, e: "",
    )
    ctx = ReconciliationContext()
    ctx.add_branch(BranchRecord(goal="g", status="ok", value="Austria"))
    out = reconcile(ctx, parent_goal="parent", llm=llm)
    assert out == '["Austria", "Singapore"]'
    assert "PARENT GOAL" in seen["prompt"]


def test_source_entry_dataclass_has_expected_fields():
    e = SourceEntry(sid="S1", url="https://x.test", chars=42)
    assert e.sid == "S1"
    assert e.url == "https://x.test"
    assert e.chars == 42
