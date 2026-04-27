import pytest

from ds.agents.dsql.ast_nodes import PrimitiveLine, ReturnLine, SubLine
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
    assert program.lines[0].goals == [
        "the band that won Best Holy Local Band 2006"
    ]
    # Single-goal sub: instruction property still works for legacy callers.
    assert "won Best" in program.lines[0].instruction
    assert program.lines[0].is_diversified is False
    assert isinstance(program.lines[1], ReturnLine)
    assert program.lines[1].variable == "band"


def test_parses_diversified_sub_with_multiple_goals():
    source = (
        'qual = sub "find via wiki", "find via UNODC", "find via news"'
    )
    program = Parser().parse(source)
    assert len(program.lines) == 1
    line = program.lines[0]
    assert isinstance(line, SubLine)
    assert line.goals == [
        "find via wiki",
        "find via UNODC",
        "find via news",
    ]
    assert line.is_diversified is True


def test_diversified_sub_folds_across_multiple_lines():
    # The LLM commonly wraps comma-separated goals across raw lines. The
    # parser folds them via the trailing-comma continuation rule.
    source = (
        'qual = sub "find via wiki",\n'
        '            "find via UNODC",\n'
        '            "find via news"'
    )
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, SubLine)
    assert line.goals == ["find via wiki", "find via UNODC", "find via news"]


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
        'q = sub "goal A",\n'
        '\n'
        '"goal B"'
    )
    with pytest.raises(ParseError, match="starts with a string literal"):
        Parser().parse(source)


def test_orphan_string_line_gives_actionable_error():
    with pytest.raises(ParseError, match="starts with a string literal"):
        Parser().parse('"orphan string"')


def test_orphan_comma_line_gives_actionable_error():
    with pytest.raises(ParseError, match="starts with `,`"):
        Parser().parse(", 5)")


def test_diversified_sub_preserves_asserts():
    source = (
        'q = sub "goal A", "goal B" @assert(q.is_nonempty)'
    )
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, SubLine)
    assert line.goals == ["goal A", "goal B"]
    assert len(line.asserts) == 1


def test_for_body_sub_remains_single_goal():
    # `for x in xs: sub "..."` — only the FIRST string after `sub` is
    # picked up here; diversification is a top-level affordance.
    source = 'qs = for u in urls: sub "find for ${u}"'
    program = Parser().parse(source)
    line = program.lines[0]
    body = line.body
    assert isinstance(body, SubLine)
    assert body.goals == ["find for ${u}"]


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
    source = r'''code = exec("line1\nline2\tcol")'''
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.args[0].kind == "string"
    assert line.args[0].value == "line1\nline2\tcol"


def test_string_preserves_literal_backslash_via_double_escape():
    program = Parser().parse(r'x = exec("a\\b")')
    assert program.lines[0].args[0].value == r"a\b"


def test_escaped_quote_is_literal_quote():
    program = Parser().parse(r'x = exec("say \"hi\"")')
    assert program.lines[0].args[0].value == 'say "hi"'


def test_python_code_with_newlines_parses_as_one_string():
    source = (
        r'x = exec("vals = {1:2}\n'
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
        Parser().parse('x = exec("print(\n# never closes')


def test_literal_newline_inside_string_is_preserved_across_raw_lines():
    source = 'x = exec("line one\nline two")'
    program = Parser().parse(source)
    assert program.lines[0].args[0].value == "line one\nline two"


def test_hex_escape_decoded():
    program = Parser().parse(r'x = exec("\x41\x42")')
    assert program.lines[0].args[0].value == "AB"


def test_unicode_escape_decoded():
    program = Parser().parse(r'x = exec("\u00e9clair")')
    assert program.lines[0].args[0].value == "éclair"


def test_unknown_escape_passes_through_char():
    program = Parser().parse(r'x = exec("\q")')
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


def test_parses_for_over_primitive():
    from ds.agents.dsql.ast_nodes import ForLine, PrimitiveLine
    source = "pages = for u in urls: fetch(u)"
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, ForLine)
    assert line.variable == "pages"
    assert line.item_name == "u"
    assert line.list_name == "urls"
    assert isinstance(line.body, PrimitiveLine)
    assert line.body.function_name == "fetch"
    assert line.body.args[0].value == "u"


def test_parses_for_over_sub():
    from ds.agents.dsql.ast_nodes import ForLine, SubLine
    source = 'scores = for c in countries: sub "find ${c} crime index"'
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, ForLine)
    assert isinstance(line.body, SubLine)
    assert "${c}" in line.body.instruction


def test_for_rejects_missing_in():
    with pytest.raises(ParseError, match="expected 'in'"):
        Parser().parse("x = for u urls: fetch(u)")


def test_parses_list_typed_assignment():
    program = Parser().parse('urls[] = web_search("q")')
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.is_list_typed is True
    assert line.variable == "urls"


def test_scalar_assignment_is_not_list_typed():
    program = Parser().parse("page = fetch(urls[0])")
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.is_list_typed is False


def test_parses_static_list_typed_assignment():
    program = Parser().parse(
        'static both_urls[] = web_search("q")  # shared two-URL list'
    )
    line = program.lines[0]
    assert isinstance(line, PrimitiveLine)
    assert line.static is True
    assert line.is_list_typed is True
    assert line.comment == "shared two-URL list"


def test_parses_list_typed_sub():
    program = Parser().parse('hits[] = sub "list every X"')
    line = program.lines[0]
    assert isinstance(line, SubLine)
    assert line.is_list_typed is True


def test_brackets_must_be_empty_on_lhs():
    with pytest.raises(ParseError, match=r"bare `\[\]`"):
        Parser().parse('urls[5] = web_search("q")')


def test_parses_asserts():
    source = """
    drummer = sub "${band}'s drummer"
        @assert(drummer.sources.mention(band))
        @assert("${drummer} is a person not a band name")
    """
    program = Parser().parse(source)
    line = program.lines[0]
    assert isinstance(line, SubLine)
    assert len(line.asserts) == 2
    assert line.asserts[0].kind == "deterministic"
    assert line.asserts[0].expression == "drummer.sources.mention(band)"
    assert line.asserts[1].kind == "semantic"
    assert "is a person" in line.asserts[1].expression
