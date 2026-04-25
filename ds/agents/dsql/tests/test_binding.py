import pytest

from ds.agents.dsql.binding import (
    Binder,
    BindingError,
    bind_auto,
    bind_list,
    bind_scalar,
    bind_value,
)
from ds.agents.dsql.types import Entity, Source


def test_scalar_value_binds_to_single_entity():
    result = bind_value("Andrew Jackson Jihad")
    assert isinstance(result, Entity)
    assert result.value == "Andrew Jackson Jihad"


def test_empty_string_binds_to_scalar():
    result = bind_value("")
    assert isinstance(result, Entity)
    assert result.value == ""


def test_scalar_sources_are_attached():
    src = Source.from_url("https://a.test", "passage")
    result = bind_value("answer", sources=[src])
    assert isinstance(result, Entity)
    assert result.sources[0].url == "https://a.test"


def test_json_list_binds_to_list_of_entities():
    result = bind_value('["Song A", "Song B", "Song C"]')
    assert isinstance(result, list)
    assert [e.value for e in result] == ["Song A", "Song B", "Song C"]


def test_empty_json_list_binds_to_empty_list():
    result = bind_value("[]")
    assert isinstance(result, list)
    assert len(result) == 0


def test_list_with_shared_sources_defaults():
    src = Source.from_url("https://a", "s")
    result = bind_value('["one", "two"]', sources=[src])
    assert isinstance(result, list)
    for e in result:
        assert e.sources[0].url == "https://a"


def test_list_with_per_item_sources_preserves_lineage():
    src_a = Source.from_url("https://a", "a-snippet")
    src_b = Source.from_url("https://b", "b-snippet")
    src_c = Source.from_url("https://c", "c-snippet")
    result = bind_value(
        '["item A", "item B", "item C"]',
        per_item_sources=[[src_a], [src_b], [src_c]],
    )
    assert isinstance(result, list)
    assert result[0].sources[0].url == "https://a"
    assert result[1].sources[0].url == "https://b"
    assert result[2].sources[0].url == "https://c"


def test_bind_list_strict_unclosed_raises():
    with pytest.raises(BindingError, match="no matching"):
        bind_list('["a", "b"')


def test_bind_list_strict_not_json_raises():
    with pytest.raises(BindingError, match="not a valid JSON or Python list"):
        bind_list("[item one, item two]")


def test_bind_list_accepts_python_repr_list():
    # `print(['a', 'b'])` from exec emits Python repr (single quotes) — not
    # valid JSON, but bind_list should accept it via ast.literal_eval.
    result = bind_list("['Iceland', 'New Zealand', 'Ireland']")
    assert [e.value for e in result] == ["Iceland", "New Zealand", "Ireland"]


def test_bind_auto_promotes_python_repr_list_to_list_binding():
    result = bind_auto("['a', 'b', 'c']")
    assert isinstance(result, list)
    assert [e.value for e in result] == ["a", "b", "c"]


def test_bind_auto_falls_back_to_scalar_for_content_starting_with_bracket():
    # A markdown page often begins with `[link](url)` — must NOT error.
    md = "[Best Of Phoenix](https://example.test) — 2006 awards…"
    result = bind_auto(md)
    assert isinstance(result, Entity)
    assert result.value == md


def test_bind_auto_falls_back_for_malformed_json_array():
    result = bind_auto('["unclosed')
    assert isinstance(result, Entity)
    assert result.value == '["unclosed'


def test_json_numbers_inside_list_are_stringified():
    result = bind_list("[1, 2, 3]")
    assert isinstance(result, list)
    assert [e.value for e in result] == ["1", "2", "3"]


def test_bind_scalar_always_returns_entity():
    # Even when the text looks like a list.
    result = bind_scalar('["a", "b"]')
    assert isinstance(result, Entity)
    assert result.value == '["a", "b"]'


def test_scalar_strips_surrounding_double_quotes():
    result = bind_value('"Andrew Jackson Jihad"')
    assert isinstance(result, Entity)
    assert result.value == "Andrew Jackson Jihad"


def test_scalar_strips_surrounding_single_quotes():
    result = bind_value("'Owen Evans'")
    assert isinstance(result, Entity)
    assert result.value == "Owen Evans"


def test_scalar_without_surrounding_quotes_unchanged():
    result = bind_value('He said "hello" loudly')
    assert isinstance(result, Entity)
    assert result.value == 'He said "hello" loudly'


def test_scalar_mismatched_quotes_unchanged():
    result = bind_value('"partial')
    assert isinstance(result, Entity)
    assert result.value == '"partial'


def test_list_items_have_quotes_stripped():
    # If the LLM produced literal-with-quotes items, they should come back clean
    result = bind_value('["\\"Song A\\"", "\\"Song B\\""]')
    assert isinstance(result, list)
    assert [e.value for e in result] == ["Song A", "Song B"]


def test_binder_handlers_are_modular():
    from ds.agents.dsql.binding import BindingContext, BindingHandler

    class _UpperScalar(BindingHandler):
        def matches(self, ctx: BindingContext) -> bool:
            return ctx.raw.startswith("!")

        def parse(self, ctx: BindingContext):
            return Entity(value=ctx.raw[1:].upper(), sources=list(ctx.sources))

    custom = Binder(handlers=[_UpperScalar(), *Binder().handlers])
    result = custom.bind("!hello")
    assert isinstance(result, Entity)
    assert result.value == "HELLO"
    # Regular scalars still work
    result = custom.bind("hello")
    assert isinstance(result, Entity)
    assert result.value == "hello"
