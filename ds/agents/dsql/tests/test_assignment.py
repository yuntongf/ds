from __future__ import annotations

from ds.agents.dsql.assignment import AssignmentChecker
from ds.agents.dsql.ast_nodes import (
    AliasLine,
    Arg,
    PrimitiveLine,
    SubLine,
)
from ds.agents.dsql.interfaces.llm import CallableLLM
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


def test_scalar_binding_passes_through():
    """Without an LHS marker the runtime accepts whatever shape the
    RHS produced — a scalar binding is a scalar binding."""
    chk = AssignmentChecker(_llm())
    line = PrimitiveLine(
        variable="band",
        function_name="sem_extract",
        args=[Arg(kind="string", value="q?"), Arg(kind="ref", value="page")],
    )
    binding = Entity(value="AJJ", sources=[_src("https://a", "AJJ is the band")])
    out = chk.check(line, binding)
    assert out.passed
    assert out.binding is binding


def test_list_binding_passes_through():
    """A list-valued binding is also accepted — type tracking is implicit."""
    chk = AssignmentChecker(_llm())
    line = PrimitiveLine(
        variable="years",
        function_name="sem_extract",
        args=[Arg(kind="string", value="years?"), Arg(kind="ref", value="page")],
    )
    binding = [
        Entity(value="2021", sources=[_src("https://a", "2021")]),
        Entity(value="2022", sources=[_src("https://a", "2022")]),
    ]
    out = chk.check(line, binding)
    assert out.passed
    assert out.binding == binding


def test_empty_list_fails():
    chk = AssignmentChecker(_llm())
    line = PrimitiveLine(
        variable="urls",
        function_name="web_search",
        args=[Arg(kind="string", value="q")],
    )
    out = chk.check(line, [])
    assert not out.passed
    assert "empty list" in out.error


def test_blank_scalar_fails():
    chk = AssignmentChecker(_llm())
    line = PrimitiveLine(
        variable="ans",
        function_name="python",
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


def test_partial_unknown_in_list_passes_but_all_unknown_fails():
    """Per-item UNKNOWN is allowed in list bindings — failed for-loop
    iterations leave UNKNOWN sentinels in their slot to keep the
    output positionally aligned with the input. The check only fails
    when EVERY item is UNKNOWN (the list carries no usable values)."""
    chk = AssignmentChecker(_llm())
    line = PrimitiveLine(
        variable="items",
        function_name="sem_extract",
        args=[
            Arg(kind="string", value="all?"),
            Arg(kind="ref", value="page"),
        ],
    )
    # Mixed: one UNKNOWN slot, at least one usable item — passes.
    mixed = [
        Entity(value="A", sources=[_src("https://a", "doc")]),
        Entity(value="UNKNOWN", sources=[_src("https://a", "doc")]),
    ]
    out_mixed = chk.check(line, mixed)
    assert out_mixed.passed

    # All-UNKNOWN: no usable values — fails.
    all_unknown = [
        Entity(value="UNKNOWN", sources=[_src("https://a", "doc")]),
        Entity(value="UNKNOWN", sources=[_src("https://b", "doc")]),
    ]
    out_all = chk.check(line, all_unknown)
    assert not out_all.passed
    assert "UNKNOWN" in out_all.error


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
