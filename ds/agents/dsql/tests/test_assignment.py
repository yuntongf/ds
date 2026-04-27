from __future__ import annotations

from ds.agents.dsql.assignment import AssignmentChecker
from ds.agents.dsql.ast_nodes import (
    AliasLine,
    Arg,
    PrimitiveLine,
    SubLine,
)
from ds.agents.dsql.interfaces.llm import CallableLLM
from ds.agents.dsql.reconciliation import (
    BranchRecord,
    ReconciliationContext,
    TraceEvent,
)
from ds.agents.dsql.types import Entity, Source


def _llm(judge_fn=None, gen_fn=None, ask_fn=None):
    return CallableLLM(
        ask_fn=ask_fn or (lambda q, d: "ANS"),
        generate_fn=gen_fn or (lambda p: "gen"),
        judge_fn=judge_fn or (lambda c, e: "supported"),
    )


def _src(url: str, passage: str = "") -> Source:
    return Source.from_url(url, passage)


# ---- check() pipeline ----------------------------------------------------


def test_none_binding_fails_existence_stage():
    chk = AssignmentChecker(_llm())
    line = PrimitiveLine(variable="x", function_name="fetch", args=[])
    out = chk.check(line, None)
    assert not out.passed
    assert "no value" in out.error


def test_list_typed_lhs_with_scalar_rhs_fails_with_clear_message():
    chk = AssignmentChecker(_llm())
    line = PrimitiveLine(
        variable="years",
        function_name="sem_extract",
        args=[Arg(kind="string", value="years?"), Arg(kind="ref", value="page")],
        is_list_typed=True,
    )
    out = chk.check(line, Entity(value="2021", sources=[_src("https://a", "2021")]))
    assert not out.passed
    assert "declared as a list" in out.error
    assert "drop the `[]`" in out.error


def test_scalar_lhs_with_list_rhs_fails_with_clear_message():
    chk = AssignmentChecker(_llm())
    line = PrimitiveLine(
        variable="year",
        function_name="sem_extract",
        args=[Arg(kind="string", value="years?"), Arg(kind="ref", value="page")],
        is_list_typed=False,
    )
    binding = [
        Entity(value="2021", sources=[_src("https://a", "2021")]),
        Entity(value="2022", sources=[_src("https://a", "2022")]),
    ]
    out = chk.check(line, binding)
    assert not out.passed
    assert "declared as a scalar" in out.error
    assert "year[] = ..." in out.error


def test_empty_list_fails():
    chk = AssignmentChecker(_llm())
    line = PrimitiveLine(
        variable="urls",
        function_name="web_search",
        args=[Arg(kind="string", value="q")],
        is_list_typed=True,
    )
    out = chk.check(line, [])
    assert not out.passed
    assert "empty list" in out.error


def test_blank_scalar_fails():
    chk = AssignmentChecker(_llm())
    line = PrimitiveLine(
        variable="ans",
        function_name="sem_summarize",
        args=[],
    )
    out = chk.check(line, Entity(value="   ", sources=[]))
    assert not out.passed
    assert "blank value" in out.error


def test_unknown_scalar_fails():
    chk = AssignmentChecker(_llm())
    line = PrimitiveLine(
        variable="ans",
        function_name="sem_extract",
        args=[
            Arg(kind="string", value="q?"),
            Arg(kind="ref", value="page"),
        ],
    )
    out = chk.check(
        line, Entity(value="UNKNOWN", sources=[_src("https://a", "doc")])
    )
    assert not out.passed
    assert "UNKNOWN" in out.error


def test_unknown_in_a_list_item_fails():
    chk = AssignmentChecker(_llm())
    line = PrimitiveLine(
        variable="items",
        function_name="sem_extract",
        args=[
            Arg(kind="string", value="all?"),
            Arg(kind="ref", value="page"),
        ],
        is_list_typed=True,
    )
    binding = [
        Entity(value="A", sources=[_src("https://a", "doc")]),
        Entity(value="UNKNOWN", sources=[_src("https://a", "doc")]),
    ]
    out = chk.check(line, binding)
    assert not out.passed
    assert "UNKNOWN" in out.error
    assert "[1]" in out.error


def test_check_does_not_call_llm():
    """Plain `check()` is purely structural — no LLM ever fires."""
    judge_calls = {"n": 0}
    gen_calls = {"n": 0}

    def judge(c, e):
        judge_calls["n"] += 1
        return "supported"

    def gen(p):
        gen_calls["n"] += 1
        return "x"

    chk = AssignmentChecker(_llm(judge_fn=judge, gen_fn=gen))
    line = PrimitiveLine(
        variable="band",
        function_name="sem_extract",
        args=[Arg(kind="string", value="q?"), Arg(kind="ref", value="page")],
    )
    out = chk.check(
        line,
        Entity(value="AJJ", sources=[_src("https://a", "AJJ is the band")]),
    )
    assert out.passed
    assert judge_calls["n"] == 0
    assert gen_calls["n"] == 0


def test_alias_passes_through():
    chk = AssignmentChecker(_llm())
    line = AliasLine(variable="b", source_name="a")
    out = chk.check(line, Entity(value="hello", sources=[_src("https://x", "hello")]))
    assert out.passed


# ---- merge_branches() — diversified sub reconciliation -------------------


def _ok_branch(goal: str, value: str, urls: list[str]) -> BranchRecord:
    return BranchRecord(
        goal=goal,
        status="ok",
        value=value,
        events=[
            TraceEvent(
                primitive="web_search",
                args_repr=f'web_search("{goal}")',
                result_repr=f"→ {value}",
                source_urls=urls,
            )
        ],
        sources=[_src(u, value) for u in urls],
    )


def test_merge_branches_invokes_one_reconciler_call_and_binds_result():
    captured: list[str] = []

    def gen(prompt: str) -> str:
        captured.append(prompt)
        return "REASONING:\n  S1 and S2 agree.\n\nANSWER:\nAustria"

    chk = AssignmentChecker(_llm(gen_fn=gen))
    ctx = ReconciliationContext()
    ctx.add_branch(_ok_branch("via wiki", "Austria, Switzerland", ["https://wiki/x"]))
    ctx.add_branch(_ok_branch("via news", "Singapore, Austria", ["https://news/x"]))
    line = SubLine(variable="q", goals=["via wiki", "via news"])

    merged = chk.merge_branches(line, ctx, parent_goal="low firearm rate")

    assert merged.passed
    assert len(captured) == 1, "exactly one reconciler call"
    assert isinstance(merged.binding, Entity)
    assert merged.binding.value == "Austria"
    # Sources from BOTH branches flowed into the binding.
    urls = {s.url for s in merged.binding.sources}
    assert urls == {"https://wiki/x", "https://news/x"}
    assert merged.ok_count == 2
    assert merged.total == 2
    # Reasoning is preserved for the trace.
    assert "S1 and S2 agree" in merged.reasoning
    assert "reconciliation reasoning" in merged.summary


def test_merge_branches_runs_check_pipeline_on_reconciled_binding():
    """A reconciled list value must satisfy the LHS type — `q` (scalar)
    should reject a list-binding from reconciliation."""

    def gen(_p: str) -> str:
        # Reconciler returns a JSON list → bind_auto produces a list.
        return 'REASONING:\n  s.\n\nANSWER:\n["Austria", "Singapore"]'

    chk = AssignmentChecker(_llm(gen_fn=gen))
    ctx = ReconciliationContext()
    ctx.add_branch(_ok_branch("via a", "Austria", ["https://a"]))
    ctx.add_branch(_ok_branch("via b", "Singapore", ["https://b"]))
    line = SubLine(variable="q", goals=["via a", "via b"], is_list_typed=False)

    merged = chk.merge_branches(line, ctx, parent_goal="goal")
    assert not merged.passed
    assert "declared as a scalar" in merged.error


def test_merge_branches_unknown_reconciliation_short_circuits():
    """If the reconciler emits UNKNOWN, the merge fails before binding."""

    def gen(_p: str) -> str:
        return "REASONING:\n  no consensus.\n\nANSWER:\nUNKNOWN"

    chk = AssignmentChecker(_llm(gen_fn=gen))
    ctx = ReconciliationContext()
    ctx.add_branch(_ok_branch("via a", "X", ["https://a"]))
    line = SubLine(variable="q", goals=["via a", "via b"])

    merged = chk.merge_branches(line, ctx, parent_goal="goal")
    assert not merged.passed
    assert "UNKNOWN" in merged.error


def test_merge_branches_list_typed_lhs_accepts_reconciled_list():
    def gen(_p: str) -> str:
        return 'REASONING:\n  both agree.\n\nANSWER:\n["Austria", "Singapore"]'

    chk = AssignmentChecker(_llm(gen_fn=gen))
    ctx = ReconciliationContext()
    ctx.add_branch(_ok_branch("via a", "Austria", ["https://a"]))
    ctx.add_branch(_ok_branch("via b", "Singapore", ["https://b"]))
    line = SubLine(variable="q", goals=["via a", "via b"], is_list_typed=True)

    merged = chk.merge_branches(line, ctx, parent_goal="goal")
    assert merged.passed
    assert isinstance(merged.binding, list)
    assert [e.value for e in merged.binding] == ["Austria", "Singapore"]
