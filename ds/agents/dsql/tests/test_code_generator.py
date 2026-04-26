from ds.agents.dsql.code_generator import (
    CodeGenerationError,
    GenerationContext,
    LLMCodeGenerator,
)
from ds.agents.dsql.interfaces.llm import CallableLLM


def _ctx(
    depth: int = 0,
    ancestor_goals=None,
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


def test_return_bundled_with_other_statements_is_rejected():
    """`return` must be on its own turn — bundling it with earlier
    statements is rejected so the LLM has a chance to read the result
    before deciding to return."""
    bad = (
        '```dsql\nurls = web_search("q")  # search\n'
        'return urls  # done\n```'
    )
    good = '```dsql\nurls = web_search("q")  # search\n```'
    gen = _gen_from_responses([bad, good])
    out = gen.generate(_ctx())
    assert len(out.lines) == 1
    assert "web_search" in out.code


def test_return_bundled_with_other_statements_exhausts_retries():
    bad = (
        '```dsql\nurls = web_search("q")  # search\n'
        'return urls  # done\n```'
    )
    gen = _gen_from_responses([bad, bad, bad, bad])
    try:
        gen.generate(_ctx())
    except CodeGenerationError as e:
        assert "return" in str(e).lower()
        return
    raise AssertionError("expected CodeGenerationError")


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


def test_response_missing_trailing_comment_is_rejected():
    """Every DSQL statement must carry a trailing `# ...` comment. The
    code generator rejects responses that omit it on any line."""
    bad = '```dsql\nurls = web_search("q")\n```'  # no trailing comment
    good = '```dsql\nurls = web_search("q")  # tight query, snippets carry the answer\n```'
    gen = _gen_from_responses([bad, good])
    out = gen.generate(_ctx())
    assert len(out.lines) == 1
    assert "tight query" in out.code


def test_response_missing_trailing_comment_on_return_is_rejected():
    """The rule applies to `return` lines too — comment justifies the
    decision to stop / what backs the returned value."""
    bad = "```dsql\nreturn ans\n```"
    good = "```dsql\nreturn ans  # confirmed by both sources\n```"
    gen = _gen_from_responses([bad, good])
    out = gen.generate(_ctx())
    assert len(out.lines) == 1
    assert "confirmed by both sources" in out.code


def test_gives_up_after_max_retries():
    bad = "no code here"
    gen = _gen_from_responses([bad, bad, bad, bad])
    try:
        gen.generate(_ctx())
    except CodeGenerationError:
        return
    raise AssertionError("expected CodeGenerationError")


def test_prompt_includes_call_stack_and_history_and_static_pool():
    seen: list[str] = []

    def capture(prompt: str) -> str:
        seen.append(prompt)
        return '```dsql\n# reason\nx = web_search("q")  # initial probe\n```'

    llm = CallableLLM(ask_fn=lambda q, d: "", generate_fn=capture, judge_fn=lambda c, e: "")
    gen = LLMCodeGenerator(llm=llm)
    gen.generate(
        _ctx(
            depth=2,
            root="Who won the X award?",
            ancestor_goals=["find the award", "find the winner"],
            history_text="[1] (OK) urls = web_search(\"q\")\n    2 results:\n    [0] https://a\n        snippet",
            static_pool={"ajj_wiki": ("https://wiki.test/ajj", "AJJ Wikipedia URL")},
        )
    )
    prompt = seen[0]
    assert "root question: Who won the X award?" in prompt
    assert "depth 1: find the award" in prompt
    assert "CURRENT GOAL (depth=2/5)" in prompt
    assert "EXECUTION SO FAR" in prompt
    assert "[1] (OK)" in prompt
    assert "STATIC POOL" in prompt
    assert "ajj_wiki" in prompt
    assert "AJJ Wikipedia URL" in prompt
    # Response format should advertise the pure-DSQL-with-comments shape
    assert "```dsql" in prompt


def test_prompt_surfaces_previous_failure():
    seen: list[str] = []

    def capture(prompt: str) -> str:
        seen.append(prompt)
        return '```dsql\nx = web_search("q")  # initial probe\n```'

    llm = CallableLLM(ask_fn=lambda q, d: "", generate_fn=capture, judge_fn=lambda c, e: "")
    gen = LLMCodeGenerator(llm=llm)
    gen.generate(_ctx(previous_failure="the last program was invalid"))
    assert "the last program was invalid" in seen[0]
