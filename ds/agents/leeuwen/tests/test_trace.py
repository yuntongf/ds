from ds.agents.leeuwen.trace import current_trace, trace, traced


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


def test_traced_records_errors():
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


def test_traced_records_args_and_kwargs():
    @traced
    def fn(x, y, *, z=0):
        return x + y + z

    with trace() as tr:
        assert fn(1, 2, z=3) == 6
    assert tr.calls[0].args == (1, 2)
    assert tr.calls[0].kwargs == {"z": 3}
