import pytest

from ds.agents.dsql.ast_nodes import (
    PrimitiveLine,
    ReturnLine,
    SubLine,
)
from ds.agents.dsql.parser import ParseError, Parser


def test_parses_sub_and_return():
    source = """
    band = sub "the band that won Best Holy Local Band 2006"
    return band
    """
    program = Parser().parse(source)
    assert len(program.lines) == 2
    assert isinstance(program.lines[0], SubLine)
    assert program.lines[0].variable == "band"
    assert program.lines[0].goal == "the band that won Best Holy Local Band 2006"
    # `instruction` property mirrors `goal`.
    assert "won Best" in program.lines[0].instruction
    assert isinstance(program.lines[1], ReturnLine)
    assert program.lines[1].variable == "band"


def test_multi_goal_sub_is_rejected_with_redirect_to_merge():
    """The old `sub "a", "b"` diversified syntax was replaced with explicit
    `merge(r1, r2)`. Parsing the legacy form must surface a clear redirect
    so the LLM rewrites instead of silently dropping branches."""
    source = (
        'qual = sub "find via wiki", "find via UNODC", "find via news"'
    )
    with pytest.raises(ParseError, match="multi-goal `sub` is no longer"):
        Parser().parse(source)


def test_primitive_args_can_wrap_across_lines():
    # web_search("q",\n   5) should parse as one statement.
    source = (
        'urls = web_search("query",\n'
        '                  5)'
    )
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.function_name == "web_search"
    assert len(line.args) == 2


def test_blank_line_terminates_continuation():
    # A blank line between continued segments stops the fold; the second
    # segment then fails as its own statement (with the new clearer error).
    source = (
        'urls = web_search("a",\n'
        '\n'
        '5)'
    )
    with pytest.raises(ParseError):
        Parser().parse(source)


def test_orphan_string_line_gives_actionable_error():
    with pytest.raises(ParseError, match="starts with a string literal"):
        Parser().parse('"orphan string"')


def test_orphan_comma_line_gives_actionable_error():
    with pytest.raises(ParseError, match="starts with `,`"):
        Parser().parse(", 5)")


def test_assert_suffix_syntax_is_rejected():
    """The trailing `@assert(...)` form was removed. The parser must
    redirect the LLM to the standalone `assert(...)` line form so
    failed asserts no longer discard the line's variable binding."""
    with pytest.raises(ParseError, match="suffix syntax has been removed"):
        Parser().parse('q = sub "goal A" @assert(q.is_nonempty)')


def test_return_rejects_multi_word_literal():
    with pytest.raises(ParseError, match="Trailing content"):
        Parser().parse("return New Zealand")


def test_return_rejects_string_literal():
    with pytest.raises(ParseError, match="expects a single bound"):
        Parser().parse('return "Iceland"')


def test_return_rejects_call_expression():
    with pytest.raises(ParseError, match="Trailing content"):
        Parser().parse("return foo(bar)")


def test_parses_primitive_with_args():
    source = 'r = web_search("AJJ drummer")'
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.function_name == "web_search"
    assert line.args[0].kind == "string"
    assert line.args[0].value == "AJJ drummer"


def test_parses_index_arg():
    source = "page = fetch(r[0])"
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.args[0].kind == "index"
    assert line.args[0].value == "r"
    assert line.args[0].index == 0


def test_parses_int_literal_arg():
    program = Parser().parse('r = web_search("q", 5)')
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert [a.kind for a in line.args] == ["string", "int"]
    assert line.args[1].value == "5"


def test_identifier_starting_with_keyword_is_not_misparsed_as_keyword():
    """Regression: variables like `returning_classic_game_title` or
    `static_pool_url` were being matched against the `return` / `static`
    keyword prefixes, sending the parser down the wrong branch and
    surfacing as confusing `return expects ONLY a single variable name`
    errors. Word-boundary check now distinguishes keywords from
    identifiers that happen to share their prefix."""
    source = (
        'returning_classic = sem_extract("Q?", page)\n'
        "return returning_classic"
    )
    program = Parser().parse(source)
    assert len(program.lines) == 2
    line0 = program.lines[0]
    assert isinstance(line0, PrimitiveLine)
    assert line0.variable == "returning_classic"
    assert line0.function_name == "sem_extract"
    line1 = program.lines[1]
    assert isinstance(line1, ReturnLine)
    assert line1.variable == "returning_classic"


def test_bare_return_parses_as_forfeit():
    """`return` with no variable name signals that the scope is giving up
    the task. Parser stores it as a `ReturnLine` with empty `variable`;
    the interpreter turns this into a forfeited trace."""
    program = Parser().parse("return")
    assert len(program.lines) == 1
    line = program.lines[0]
    assert isinstance(line, ReturnLine)
    assert line.variable == ""


def test_bare_return_with_trailing_comment_parses():
    program = Parser().parse("return  # task is unsolvable from what we have")
    assert len(program.lines) == 1
    line = program.lines[0]
    assert isinstance(line, ReturnLine)
    assert line.variable == ""
    assert line.comment is not None
    assert "unsolvable" in line.comment


def test_return_rejects_literal_value():
    """`return "fabricated"` must still fail loudly — only bare `return`
    or `return <bound_var>` are legal."""
    with pytest.raises(ParseError, match="single bound variable name"):
        Parser().parse('return "fabricated answer"')


def test_inline_array_arg_is_rejected():
    """Inline `fetch([a, b])` syntax has been removed. The parser
    surfaces a redirect pointing at `list(a, b)`."""
    with pytest.raises(ParseError, match="inline array"):
        Parser().parse("pages = fetch([results[0], results[1]])")


def test_inline_array_with_bare_refs_is_rejected():
    with pytest.raises(ParseError, match="inline array"):
        Parser().parse("pages = fetch([a, b, c])")


def test_inline_list_call_arg_parses_with_indexed_refs():
    """`fetch(list(a[0], b[1]))` parses as a PrimitiveLine whose first
    arg is a `list_call` with the two indexed refs as `nested_args`.
    Lets the LLM splice individual URLs into a primitive's arg list
    without a throwaway binding."""
    program = Parser().parse(
        "pages = fetch(list(award_search_results[0], award_search_results[3]))"
    )
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.function_name == "fetch"
    assert len(line.args) == 1
    arg = line.args[0]
    assert arg.kind == "list_call"
    assert arg.value == "list"
    assert arg.nested_args is not None
    assert [(e.kind, e.value, e.index) for e in arg.nested_args] == [
        ("index", "award_search_results", 0),
        ("index", "award_search_results", 3),
    ]


def test_inline_list_call_arg_with_bare_refs_parses():
    program = Parser().parse("pages = fetch(list(a, b, c))")
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    arg = line.args[0]
    assert arg.kind == "list_call"
    assert [(e.kind, e.value) for e in (arg.nested_args or [])] == [
        ("ref", "a"),
        ("ref", "b"),
        ("ref", "c"),
    ]


def test_inline_list_call_arg_rejects_string_literal_element():
    with pytest.raises(ParseError, match="inline `list"):
        Parser().parse('pages = fetch(list(a, "literal"))')


def test_inline_list_call_arg_rejects_nested_list():
    with pytest.raises(ParseError, match="nested calls inside an"):
        Parser().parse("pages = fetch(list(a, list(b, c)))")


def test_parses_negative_int_literal():
    program = Parser().parse("n = f(-3)")
    assert program.lines[0].args[0].kind == "int"
    assert program.lines[0].args[0].value == "-3"


def test_rejects_string_literal_assignment():
    with pytest.raises(ParseError, match="literal string assignment"):
        Parser().parse('band = "Andrew Jackson Jihad"')


def test_rejects_numeric_literal_assignment():
    with pytest.raises(ParseError, match="literal numeric assignment"):
        Parser().parse("n = 42")


def test_string_escapes_converted_to_actual_characters():
    source = r'''code = python("line1\nline2\tcol")'''
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.args[0].kind == "string"
    assert line.args[0].value == "line1\nline2\tcol"


def test_string_preserves_literal_backslash_via_double_escape():
    program = Parser().parse(r'x = python("a\\b")')
    assert program.lines[0].args[0].value == r"a\b"


def test_escaped_quote_is_literal_quote():
    program = Parser().parse(r'x = python("say \"hi\"")')
    assert program.lines[0].args[0].value == 'say "hi"'


def test_python_code_with_newlines_parses_as_one_string():
    source = (
        r'x = python("vals = {1:2}\n'
        r'for k,v in vals.items():\n'
        r'    print(k,v)")'
    )
    program = Parser().parse(source)
    code = program.lines[0].args[0].value
    assert "\n" in code
    assert code.count("\n") == 2
    assert "for k,v in vals.items():" in code


def test_unclosed_string_raises_clear_error():
    with pytest.raises(ParseError, match="unterminated string"):
        Parser().parse('x = python("print(\n# never closes')


def test_triple_quoted_string_allows_embedded_double_quotes():
    # Triple-double-quoted DSQL strings are the convenient form for
    # queries / phrases that contain literal " — no need to escape
    # every embedded quote. This is the LLM-emitted form for
    # search queries with quoted sub-phrases.
    source = (
        'confirmation_results = '
        'web_search("""find "term A" with "term B" inside""")'
    )
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.function_name == "web_search"
    assert len(line.args) == 1
    arg = line.args[0]
    assert arg.kind == "string"
    assert arg.value == 'find "term A" with "term B" inside'


def test_triple_quoted_string_handles_user_reported_search_query():
    # Mirrors the exact LLM-emitted form that previously failed with
    # `unterminated string starting at line 2`. The opener is """ then
    # the FIRST char of content is a literal " (so the source has 4
    # consecutive " at the start of the call). Greedy close at the
    # trailing """ — the literal `"` after `RuneScape` is part of
    # content, not a closer.
    source = (
        'confirmation_results =web_search('
        '""""50k concurrent online players" "within four hours" '
        'classic rerelease MMORPG RuneScape OR "Old School RuneScape""" )'
    )
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.function_name == "web_search"
    arg = line.args[0]
    assert arg.kind == "string"
    # First character of content is a literal `"` from the 4-quote
    # opening cluster.
    assert arg.value.startswith('"50k')
    assert '"within four hours"' in arg.value
    assert "Old School RuneScape" in arg.value


def test_triple_quoted_string_can_span_lines():
    source = (
        'q = web_search("""line one\n'
        'line two with "embedded quotes"\n'
        'line three""")'
    )
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    arg = line.args[0]
    assert arg.kind == "string"
    assert "line one\nline two with " in arg.value
    assert '"embedded quotes"' in arg.value
    assert "line three" in arg.value


def test_triple_single_quoted_string_still_rejected():
    # `'''...'''` is Python-only — DSQL uses double quotes
    # (triple-double or single-double). The redirect points the LLM
    # at the right form.
    with pytest.raises(ParseError, match="triple-single-quoted"):
        Parser().parse("x = python('''import re''')")


def test_prefixed_triple_quoted_python_string_still_rejected():
    # r-prefixed / f-prefixed triple-quoted strings are Python-shaped
    # — the prefix is meaningless in DSQL, so the redirect fires.
    with pytest.raises(ParseError, match="'r'-prefixed"):
        Parser().parse('x = python(r"""import re""")')


def test_prefixed_single_quoted_python_string_still_rejected():
    # `r'''...'''` — the original case the redirect was added for.
    with pytest.raises(ParseError, match="'r'-prefixed"):
        Parser().parse("x = python(r'''import re''')")


def test_literal_newline_inside_string_is_preserved_across_raw_lines():
    source = 'x = python("line one\nline two")'
    program = Parser().parse(source)
    assert program.lines[0].args[0].value == "line one\nline two"


def test_hex_escape_decoded():
    program = Parser().parse(r'x = python("\x41\x42")')
    assert program.lines[0].args[0].value == "AB"


def test_unicode_escape_decoded():
    program = Parser().parse(r'x = python("\u00e9clair")')
    assert program.lines[0].args[0].value == "éclair"


def test_unknown_escape_passes_through_char():
    program = Parser().parse(r'x = python("\q")')
    assert program.lines[0].args[0].value == "q"


def test_parses_static_with_comment():
    source = 'static ajj_wiki = web_search("AJJ wiki")  # canonical AJJ Wikipedia URL'
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.variable == "ajj_wiki"
    assert line.static is True
    assert "canonical AJJ Wikipedia URL" == line.comment


def test_parses_static_sub_with_comment():
    source = 'static band = sub "find the band"  # band name + details'
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, SubLine)
    assert line.static is True
    assert line.comment == "band name + details"


def test_static_without_comment_raises():
    with pytest.raises(ParseError, match="requires a trailing"):
        Parser().parse('static x = web_search("q")')


def test_regular_assignment_accepts_inline_comment():
    source = 'urls = web_search("q")  # search for thing'
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.static is False
    assert line.comment == "search for thing"


def test_standalone_comment_lines_are_dropped():
    source = """
    # this is a thinking comment
    # more thinking
    urls = web_search("q")
    # another thinking line
    return urls
    """
    program = Parser().parse(source)
    assert len(program.lines) == 2
    assert isinstance(program.lines[0], PrimitiveLine)
    assert program.lines[0].comment is None


def test_hash_inside_string_is_not_a_comment():
    source = r'x = web_search("query with #hash in it")'
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.args[0].value == "query with #hash in it"
    assert line.comment is None


def test_lhs_brackets_are_rejected():
    """The `var[] = ...` LHS marker has been removed — list-vs-scalar is
    tracked implicitly by the runtime. The parser surfaces a redirect."""
    with pytest.raises(ParseError, match=r"LHS syntax has been removed"):
        Parser().parse('urls[] = web_search("q")')


def test_lhs_brackets_with_index_also_rejected():
    """`urls[5] = ...` was always invalid; under the new parser it hits
    the same redirect because the `[` after `var` is rejected."""
    with pytest.raises(ParseError, match=r"LHS syntax has been removed"):
        Parser().parse('urls[5] = web_search("q")')


def test_array_literal_rhs_is_rejected():
    """The `[a, b, c]` literal syntax has been removed. The parser
    surfaces a redirect pointing at the `list(...)` primitive."""
    with pytest.raises(ParseError, match="array literal.*has been removed"):
        Parser().parse("bundle = [a, b, c]")


def test_list_primitive_parses_as_regular_call():
    """`var = list(a, b, xs[0])` parses as a normal PrimitiveLine. The
    runtime check on element kinds (no string / int literals) lives in
    the interpreter, not the parser."""
    program = Parser().parse('paired = list(au[0], nz[0], au[1])')
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.function_name == "list"
    assert line.variable == "paired"
    assert [(e.kind, e.value, e.index) for e in line.args] == [
        ("index", "au", 0),
        ("index", "nz", 0),
        ("index", "au", 1),
    ]


def test_static_assignment_still_parses():
    program = Parser().parse(
        'static both_urls = web_search("q")  # shared two-URL list'
    )
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.static is True
    assert line.comment == "shared two-URL list"


def test_sub_returns_whatever_shape_no_lhs_marker():
    """`hits = sub "list every X"` parses cleanly — the sub will return
    whatever shape its child scope produces; the runtime tracks it."""
    program = Parser().parse('hits = sub "list every X"')
    line = program.lines[0]
    assert isinstance(line, SubLine)
    assert line.variable == "hits"


def test_parses_standalone_assert_lines():
    """Asserts are now standalone `assert(<predicate>)` lines, parsed
    into AssertLine AST nodes. Both deterministic and semantic
    predicates are supported. Variables can be passed into semantic
    claims via `${var}` template substitution."""
    from ds.agents.dsql.ast_nodes import AssertLine

    source = """
    drummer = sub "${band}'s drummer"
    assert(drummer.sources.mention(band))
    assert("${drummer} is a person not a band name")
    """
    program = Parser().parse(source)
    assert len(program.lines) == 3
    assert isinstance(program.lines[0], SubLine)
    a1 = program.lines[1]
    a2 = program.lines[2]
    assert isinstance(a1, AssertLine)
    assert a1.kind == "deterministic"
    assert a1.expression == "drummer.sources.mention(band)"
    assert isinstance(a2, AssertLine)
    assert a2.kind == "semantic"
    assert "${drummer}" in a2.expression
    assert "is a person" in a2.expression
