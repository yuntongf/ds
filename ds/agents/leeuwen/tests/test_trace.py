from ds.agents.leeuwen.trace import current_trace, derived, trace, traced


def test_traced_records_calls_in_active_trace():
    @traced
    def foo(x):
        return x + 1

    with trace() as tr:
        assert foo(1) == 2
        assert foo(2) == 3
    assert [c.fn for c in tr.calls] == ["foo", "foo"]
    assert [c.result for c in tr.calls] == [2, 3]


def test_traced_outside_context_is_a_no_op():
    @traced
    def foo(x):
        return x * 2

    # Should NOT raise even without an active trace.
    assert foo(3) == 6
    assert current_trace() is None


def test_lineage_propagates_through_args():
    @traced
    def make():
        return [1, 2, 3]

    @traced
    def consume(xs):
        return sum(xs)

    with trace() as tr:
        xs = make()
        consume(xs)
    assert tr.calls[1].derived_from == [tr.calls[0].id]


def test_derived_helper_inherits_lineage():
    @traced
    def make():
        return {"key": "value"}

    @traced
    def consume(x):
        return x

    with trace() as tr:
        d = make()
        # Construct a fresh value derived from d; must be tagged manually.
        new = derived(("derived",), from_=d)
        consume(new)
    # Two recorded calls: make (idx 0), consume (idx 1). The `derived`
    # helper itself doesn't record — it just propagates lineage so the
    # next traced call's derived_from picks up the original origin.
    assert tr.calls[1].derived_from == [tr.calls[0].id]


def test_lineage_descends_one_level_into_list_args():
    """When a primitive takes a freshly-constructed list whose ELEMENTS
    are previous-call results, the new call's `derived_from` includes
    the call that produced those elements. Mirrors the search →
    `_lookup_search_result` → fetch path in the dispatcher."""

    @traced
    def search():
        return [{"url": "a"}, {"url": "b"}]

    @traced
    def fetch(items):
        return "bodies"

    with trace() as tr:
        results = search()
        # Build a fresh list out of the search results — the list itself
        # has a new id, but each dict element is from `results`.
        items = [results[0], results[1]]
        fetch(items)

    assert [c.fn for c in tr.calls] == ["search", "fetch"]
    # Fetch's derived_from must include the search call id.
    assert tr.calls[0].id in tr.calls[1].derived_from


def test_lineage_includes_multiple_origins_when_args_mix_sources():
    """A list arg whose elements come from two different prior calls
    should produce a derived_from listing BOTH source call ids."""

    @traced
    def search_a():
        return [{"url": "a"}]

    @traced
    def search_b():
        return [{"url": "b"}]

    @traced
    def fetch(items):
        return "bodies"

    with trace() as tr:
        ra = search_a()
        rb = search_b()
        fetch([ra[0], rb[0]])

    fetch_call = tr.calls[2]
    assert tr.calls[0].id in fetch_call.derived_from
    assert tr.calls[1].id in fetch_call.derived_from
    assert len(fetch_call.derived_from) == 2  # no duplicates


def test_lineage_does_not_descend_beyond_one_level():
    """Recursion is intentionally bounded at depth 1 — a list of lists
    of dicts shouldn't surface origins from the inner dicts. Keeps
    behavior predictable and avoids spurious lineage from deeply nested
    coincidental id matches."""

    @traced
    def make_dict():
        return {"k": "v"}

    @traced
    def consume(arg):
        return None

    with trace() as tr:
        d = make_dict()
        # Wrap the dict TWO levels deep: list → list → dict.
        nested = [[d]]
        consume(nested)

    # The consume call sees a list of lists; we descend ONE level (into
    # the outer list) and find an inner list whose id isn't in _origin.
    # We do NOT descend further into the inner list to find the dict.
    assert tr.calls[1].derived_from == []


def test_lineage_works_when_arg_is_an_element_passed_directly():
    """Passing a single element (not the whole result list) of a prior
    call's result should still get linked — the element's id was stamped
    in _origin when the producing call recorded its result."""

    @traced
    def search():
        return [{"url": "a"}, {"url": "b"}]

    @traced
    def fetch_one(item):
        return "body"

    with trace() as tr:
        results = search()
        fetch_one(results[0])  # single dict, not a list

    assert tr.calls[0].id in tr.calls[1].derived_from


def test_traced_records_errors_without_clobbering_lineage():
    @traced
    def boom():
        raise ValueError("nope")

    with trace() as tr:
        try:
            boom()
        except ValueError:
            pass
    assert tr.calls[0].error is not None
    assert tr.calls[0].result is None
