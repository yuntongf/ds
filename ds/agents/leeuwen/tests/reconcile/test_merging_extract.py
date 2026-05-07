"""Tests for the extract-layer merger (shared inputs + prompt similarity)."""
from __future__ import annotations

from ds.agents.leeuwen.reconcile.merging.extract import (
    PROMPT_THRESHOLD,
    merge_extracts,
)
from ds.agents.leeuwen.reconcile.merging.fetch import merge_fetches
from ds.agents.leeuwen.primitives import Sources
from ds.agents.leeuwen.trace import Call, Trace


def _trace(calls: list[Call]) -> Trace:
    t = Trace()
    t.calls = calls
    return t


def _fetch(call_id: str, url: str, body: str = "...") -> Call:
    return Call(
        id=call_id, fn="fetch", args=([url],), kwargs={},
        result=Sources(items=[{"url": url, "body": body}]),
        derived_from=[], elapsed_ms=0,
    )


def _extract(call_id: str, prompt: str, value, fetch_id: str, schema=None) -> Call:
    return Call(
        id=call_id, fn="extract", args=(),
        kwargs={"prompt": prompt, "schema": schema},
        result=value, derived_from=[fetch_id], elapsed_ms=0,
    )


def test_extracts_with_same_input_and_similar_prompt_merge():
    """Two extracts on the SAME fetch with identical prompts → merge
    into one super-node with consensus value = the agreed answer."""
    f1 = _fetch("f1", "https://wiki/pluto")
    e1 = _extract("e1", "kind of object is Pluto", "dwarf planet", "f1")
    f2 = _fetch("f2", "https://wiki/pluto")  # same URL → merges to one fetch super-node
    e2 = _extract("e2", "kind of object is Pluto", "dwarf planet", "f2")

    fetch_supers, fetch_lookup = merge_fetches([_trace([f1, e1]), _trace([f2, e2])])
    extract_supers, _ = merge_extracts(
        [_trace([f1, e1]), _trace([f2, e2])], fetch_lookup, embed_fn=None,
    )
    assert len(fetch_supers) == 1
    assert len(extract_supers) == 1
    assert extract_supers[0].consensus_value == "dwarf planet"
    assert len(extract_supers[0].members) == 2


def test_extracts_with_different_inputs_do_not_merge_even_when_prompts_match():
    """Strict input-set match: extracts on different evidence are
    different operations even with identical prompts."""
    f1 = _fetch("f1", "https://wiki/pluto")
    e1 = _extract("e1", "kind of object", "dwarf planet", "f1")
    f2 = _fetch("f2", "https://wiki/mars")  # different URL → different fetch super-node
    e2 = _extract("e2", "kind of object", "rocky planet", "f2")

    _fetch_supers, fetch_lookup = merge_fetches([_trace([f1, e1]), _trace([f2, e2])])
    extract_supers, _ = merge_extracts(
        [_trace([f1, e1]), _trace([f2, e2])], fetch_lookup, embed_fn=None,
    )
    assert len(extract_supers) == 2  # didn't merge


def test_extracts_with_different_schemas_do_not_merge():
    """Different output schemas = different contracts. Never merge."""
    f1 = _fetch("f1", "https://wiki/pluto")
    e1 = _extract("e1", "tell me about Pluto", "dwarf planet", "f1", schema=None)
    f2 = _fetch("f2", "https://wiki/pluto")
    e2 = _extract(
        "e2", "tell me about Pluto", {"name": "Pluto"}, "f2",
        schema={"type": "object"},
    )

    _fetch_supers, fetch_lookup = merge_fetches([_trace([f1, e1]), _trace([f2, e2])])
    extract_supers, _ = merge_extracts(
        [_trace([f1, e1]), _trace([f2, e2])], fetch_lookup, embed_fn=None,
    )
    assert len(extract_supers) == 2


def test_extracts_with_dissimilar_prompts_do_not_merge():
    """Same fetch, different prompts → siblings, not merged."""
    f1 = _fetch("f1", "https://wiki/pluto")
    e1 = _extract("e1", "kind of object", "dwarf planet", "f1")
    f2 = _fetch("f2", "https://wiki/pluto")
    e2 = _extract("e2", "discovery year", "1930", "f2")

    _fetch_supers, fetch_lookup = merge_fetches([_trace([f1, e1]), _trace([f2, e2])])
    extract_supers, _ = merge_extracts(
        [_trace([f1, e1]), _trace([f2, e2])], fetch_lookup, embed_fn=None,
    )
    assert len(extract_supers) == 2


def test_extracts_inherit_input_super_node_ids_from_fetch_lookup():
    f1 = _fetch("f1", "https://wiki/pluto")
    e1 = _extract("e1", "kind of object", "dwarf planet", "f1")
    fetch_supers, fetch_lookup = merge_fetches([_trace([f1, e1])])
    extract_supers, _ = merge_extracts(
        [_trace([f1, e1])], fetch_lookup, embed_fn=None,
    )
    assert len(extract_supers) == 1
    # The extract's `inputs` is the fetch super-node's id.
    assert set(extract_supers[0].inputs) == {fetch_supers[0].id}


def test_extracts_with_disagreement_flagged():
    """Same fetch, similar prompts, different ANSWERS → merged super-
    node with `has_disagreement=True`."""
    f1 = _fetch("f1", "https://wiki/pluto")
    e1 = _extract("e1", "kind of object is Pluto", "dwarf planet", "f1")
    f2 = _fetch("f2", "https://wiki/pluto")
    e2 = _extract("e2", "kind of object is Pluto", "icy giant", "f2")

    _fetch_supers, fetch_lookup = merge_fetches([_trace([f1, e1]), _trace([f2, e2])])
    extract_supers, _ = merge_extracts(
        [_trace([f1, e1]), _trace([f2, e2])], fetch_lookup, embed_fn=None,
    )
    assert len(extract_supers) == 1
    assert extract_supers[0].has_disagreement


def test_threshold_constant_is_documented():
    assert PROMPT_THRESHOLD == 0.82
