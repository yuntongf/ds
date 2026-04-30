from ds.agents.dsql.code_generator import (
    CodeGenerationError,
    GenerationContext,
    LLMCodeGenerator,
)
from ds.agents.dsql.interfaces.llm import CallableLLM


def _ctx(
    depth: int = 0,
    ancestor_goals=None,
    ancestor_turn_budgets=None,
    turn_count: int = 0,
    turn_cap: int = 0,
    root="root question",
    previous_failure=None,
    history_text="",
    goal=None,
    static_pool=None,
    max_depth: int = 5,
):
    return GenerationContext(
        goal=goal or f"goal at depth {depth}",
        variables={},
        depth=depth,
        history_text=history_text,
        root_question=root,
        ancestor_goals=ancestor_goals or [],
        ancestor_turn_budgets=ancestor_turn_budgets or [],
        turn_count=turn_count,
        turn_cap=turn_cap,
        max_depth=max_depth,
        previous_failure=previous_failure,
        static_pool=static_pool or {},
    )


def _gen_from_responses(responses: list[str]) -> LLMCodeGenerator:
    state = {"i": 0}

    def gen_fn(prompt: str) -> str:
        del prompt
        idx = min(state["i"], len(responses) - 1)
        state["i"] += 1
        return responses[idx]

    llm = CallableLLM(
        ask_fn=lambda q, d: "",
        generate_fn=gen_fn,
        judge_fn=lambda c, e: "supported",
    )
    return LLMCodeGenerator(llm=llm, max_retries=2)


def test_parses_dsql_block_with_inline_comments():
    response = (
        "```dsql\n"
        "# The snippet already contains the answer; search.\n"
        'urls = web_search("phoenix best", 5)  # tighter query targeting Phoenix New Times\n'
        "```"
    )
    gen = _gen_from_responses([response])
    out = gen.generate(_ctx())
    # Leading comments survive verbatim in out.code (no separate think field).
    assert "snippet already contains" in out.code
    assert "web_search" in out.code
    assert len(out.lines) == 1


def test_multi_statement_response_is_accepted():
    """A turn may contain multiple non-return statements; the interpreter
    runs them top-to-bottom."""
    response = (
        "```dsql\n"
        'urls = web_search("q")  # confident in this query\n'
        "page = fetch(urls[0])  # urls[0] looks authoritative\n"
        "```"
    )
    gen = _gen_from_responses([response])
    out = gen.generate(_ctx())
    assert len(out.lines) == 2
    assert "web_search" in out.code and "fetch" in out.code


def test_return_can_share_a_turn_with_prior_statements():
    """`return` may be bundled with the calls that produced its value.
    The interpreter runs the preceding lines, then evaluates the return
    (and the implicit return-judge) at the boundary."""
    response = (
        '```dsql\nurls = web_search("q")  # search\n'
        'return urls  # done\n```'
    )
    gen = _gen_from_responses([response])
    out = gen.generate(_ctx())
    assert len(out.lines) == 2
    assert "web_search" in out.code
    assert "return" in out.code


def test_bare_code_without_fence_also_works():
    # Single statement, no fence — should still parse.
    response = 'x = web_search("q")  # bare-form turn'
    gen = _gen_from_responses([response])
    out = gen.generate(_ctx())
    assert len(out.lines) == 1


def test_comments_do_not_count_toward_one_statement_cap():
    response = (
        "```dsql\n"
        "# reasoning line one\n"
        "# reasoning line two\n"
        "# reasoning line three\n"
        'urls = web_search("q")  # trailing comment also fine\n'
        "# trailing comment after the statement\n"
        "```"
    )
    gen = _gen_from_responses([response])
    out = gen.generate(_ctx())
    assert len(out.lines) == 1


def test_return_alone_is_a_valid_one_statement_turn():
    response = "```dsql\nreturn x  # final answer is grounded\n```"
    gen = _gen_from_responses([response])
    out = gen.generate(_ctx())
    assert len(out.lines) == 1


def test_retries_on_bad_output_then_succeeds():
    bad = "I cannot help with that"
    good = '```dsql\n# fine\nx = web_search("q")  # initial probe\n```'
    gen = _gen_from_responses([bad, good])
    out = gen.generate(_ctx())
    assert len(out.lines) == 1


def test_response_without_trailing_comments_is_accepted():
    """Trailing `# ...` comments are OPTIONAL — descriptive variable
    names carry the documentation. The code generator must accept a
    plain statement with no comment."""
    response = '```dsql\nsearch_results = web_search("the question")\n```'
    gen = _gen_from_responses([response])
    out = gen.generate(_ctx())
    assert len(out.lines) == 1


def test_response_with_bare_return_is_accepted():
    """A bare `return ans` (no comment) is a valid one-statement turn."""
    response = "```dsql\nreturn band_name\n```"
    gen = _gen_from_responses([response])
    out = gen.generate(_ctx())
    assert len(out.lines) == 1


def test_trailing_comments_still_pass_through_when_provided():
    """The LLM may still annotate with `# ...` when a choice isn't
    obvious from the code; the parser preserves it for history."""
    response = (
        '```dsql\nresults = web_search("q")  # tight query, snippets carry the answer\n```'
    )
    gen = _gen_from_responses([response])
    out = gen.generate(_ctx())
    assert len(out.lines) == 1
    assert "tight query" in out.code


def test_parse_failure_emits_sink_event_with_full_error_and_full_code():
    """When the LLM emits DSQL the parser can't read, a `parse_fail` event
    fires with BOTH the full error message AND the full offending code,
    untruncated. Surfacing both is invaluable when the LLM repeatedly
    produces the same broken pattern across retries."""
    from ds.agents.dsql.sinks import LogEvent, LogSink

    class _RecordingSink(LogSink):
        def __init__(self) -> None:
            self.events: list[LogEvent] = []

        def emit(self, event: LogEvent) -> None:
            self.events.append(event)

    # First response is unparseable; the second is a valid recovery.
    bad_code = (
        '```dsql\n'
        'x = "raw string literal assignment"\n'
        'y = web_search("ok")\n'
        '```'
    )
    good_code = '```dsql\ny = web_search("ok")\n```'
    gen = _gen_from_responses([bad_code, good_code])
    sink = _RecordingSink()
    gen.set_sink(sink)
    gen.generate(_ctx())

    parse_fails = [e for e in sink.events if e.kind == "parse_fail"]
    assert len(parse_fails) == 1
    pf = parse_fails[0]
    # FULL error message is present (truthy, non-empty).
    assert pf.data["error"]
    # FULL code, including every offending line, present untruncated.
    code = pf.data["code"]
    assert 'x = "raw string literal assignment"' in code
    assert 'y = web_search("ok")' in code


def test_code_gen_reject_event_fires_for_each_silent_failure_branch():
    """The four non-parse rejection paths each emit a structured
    `code_gen_reject` event so a user reading logs can see WHAT the LLM
    emitted and WHY it was rejected — not just an opaque retry."""
    from ds.agents.dsql.sinks import LogEvent, LogSink

    class _RecordingSink(LogSink):
        def __init__(self) -> None:
            self.events: list[LogEvent] = []

        def emit(self, event: LogEvent) -> None:
            self.events.append(event)

    # 1. no dsql block (empty / whitespace-only LLM output — there's
    # literally no code to parse). Non-empty prose without a fence
    # falls through to the parser instead and surfaces as `parse_fail`.
    sink_a = _RecordingSink()
    gen_a = _gen_from_responses(["   \n  ", '```dsql\nx = web_search("ok")\n```'])
    gen_a.set_sink(sink_a)
    gen_a.generate(_ctx())
    rejects_a = [e for e in sink_a.events if e.kind == "code_gen_reject"]
    assert len(rejects_a) == 1
    assert rejects_a[0].data["kind"] == "no_dsql_block"

    # 2. comments-only is now ALLOWED — the codegen no longer rejects
    # it. The interpreter classifies the resulting empty-lines output
    # as an unproductive (uncounted) turn. So `code_gen_reject` should
    # NOT fire here, and the codegen returns the empty-lines output on
    # the very first call (no retry needed).
    sink_b = _RecordingSink()
    gen_b = _gen_from_responses(
        ["```dsql\n# only a comment, no statement\n```"]
    )
    gen_b.set_sink(sink_b)
    output_b = gen_b.generate(_ctx())
    rejects_b = [e for e in sink_b.events if e.kind == "code_gen_reject"]
    assert rejects_b == [], "comments-only must not fire a reject any more"
    assert output_b.lines == []

    # 3. too many lines (cap=1, emit 2)
    sink_c = _RecordingSink()
    too_many = (
        '```dsql\n'
        'x = web_search("a")\n'
        'y = web_search("b")\n'
        '```'
    )
    good = '```dsql\ny = web_search("ok")\n```'
    gen_c = _gen_from_responses([too_many, good])
    gen_c.set_sink(sink_c)
    ctx_c = _ctx()
    ctx_c.max_lines_per_turn = 1
    gen_c.generate(ctx_c)
    rejects_c = [e for e in sink_c.events if e.kind == "code_gen_reject"]
    assert len(rejects_c) == 1
    assert rejects_c[0].data["kind"] == "too_many_lines"
    assert 'x = web_search("a")' in rejects_c[0].data["code"]
    assert 'y = web_search("b")' in rejects_c[0].data["code"]

    # 4. bundling `return` with other statements is now allowed — no
    # rejection fires. The codegen returns the program intact and the
    # interpreter handles the bundled return at the scope boundary.
    sink_d = _RecordingSink()
    bundled = (
        '```dsql\n'
        'x = web_search("a")\n'
        'return x\n'
        '```'
    )
    gen_d = _gen_from_responses([bundled])
    gen_d.set_sink(sink_d)
    out_d = gen_d.generate(_ctx())
    assert len(out_d.lines) == 2
    rejects_d = [e for e in sink_d.events if e.kind == "code_gen_reject"]
    assert rejects_d == []


def test_gives_up_after_max_retries():
    bad = "no code here"
    gen = _gen_from_responses([bad, bad, bad, bad])
    try:
        gen.generate(_ctx())
    except CodeGenerationError:
        return
    raise AssertionError("expected CodeGenerationError")
