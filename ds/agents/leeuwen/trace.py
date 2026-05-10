"""Trace mechanism: a `@traced` decorator + ambient context records every
primitive call into a `Trace`, including coarse value lineage.

Plain Python values flow through user code; the `Trace` records what
happened on the side. There are no `Sourced[T]` wrappers and no `.value`
unwrapping anywhere in callers.

Lineage is at call granularity by default. When a caller transforms
values in pure Python (e.g. ``[r["url"] for r in results[:3]]``), the
new object's identity isn't tracked — use :func:`derived` to opt in
when value-level lineage matters. The call sequence alone is enough
for most reconciliation work.
"""

from __future__ import annotations

import contextvars
import functools
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Call:
    id: str
    fn: str
    args: tuple
    kwargs: dict
    result: Any
    derived_from: list[str]  # call_ids whose results flowed in
    elapsed_ms: float
    error: str | None = None
    # Side-channel for primitive-specific metadata that doesn't fit args /
    # result. Currently used by extract to record the verbatim excerpt
    # and matched source URL, so the return-judge can verify commit
    # `evidence_excerpt` strings against the pool of search snippets +
    # extract excerpts collected over the hop.
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    calls: list[Call] = field(default_factory=list)
    return_value: Any = None
    # id(obj) -> call_id that produced it. Identity-keyed, not equality-
    # keyed, so two distinct dicts that compare equal don't collide.
    _origin: dict[int, str] = field(default_factory=dict)
    # Value-keyed origin map: maps a stringified result back to the
    # `extract` call that produced it. Populated ONLY for extract
    # results (other primitives' values — search snippets, fetched page
    # text — would pollute the map with strings the LLM never literally
    # commits). This is the fallback that fires when a primitive's
    # output round-trips through JSON in an LLM tool call: the new
    # string object has a different `id()`, so the identity-keyed map
    # misses, but the value-keyed map still resolves the lineage. Last-
    # write-wins on hash collisions; in practice extract results are
    # distinctive enough that collisions are rare.
    _origin_by_value: dict[str, str] = field(default_factory=dict)
    # Strong refs to result objects so id() in `_origin` stays valid for
    # the lifetime of the trace — without this, GC could recycle ids and
    # corrupt downstream lineage lookups.
    _refs: list[Any] = field(default_factory=list)

    def record(
        self,
        fn_name: str,
        args: tuple,
        kwargs: dict,
        result: Any,
        elapsed_ms: float,
        error: str | None = None,
    ) -> Call:
        # Look for origins on each arg AND one level deep into list /
        # tuple / dict args. The one-level descent lets a primitive that
        # takes a freshly-constructed list of previous-call results
        # (e.g. `fetch([search_result_dict_a, search_result_dict_b])`)
        # still get lineage to the call that produced those elements.
        derived: list[str] = []
        seen: set[str] = set()
        for v in (*args, *kwargs.values()):
            for origin in self._origins_in(v):
                if origin not in seen:
                    seen.add(origin)
                    derived.append(origin)
        call = Call(
            id=uuid.uuid4().hex[:8],
            fn=fn_name,
            args=args,
            kwargs=kwargs,
            result=result,
            derived_from=derived,
            elapsed_ms=elapsed_ms,
            error=error,
        )
        self.calls.append(call)
        if result is not None and error is None:
            # Stamp the result AND its top-level container elements as
            # derived from this call. The element-level stamping is what
            # makes downstream `_origins_in` find lineage when a future
            # call passes individual elements (or a slice / fresh list
            # rebuilt from elements) as args.
            self._stamp_origins(result, call.id, fn_name=fn_name)
        return call

    def _origins_in(self, value: Any, depth: int = 1):
        """Yield call_ids whose results produced ``value`` or any of its
        direct container elements. Bounded recursion (one level only) —
        list[dict] / list[str] / dict[str, X] all work; deeper nesting
        intentionally doesn't, to avoid surprise lineage from coincidental
        shared identities deep inside data structures.

        Also consults the value-keyed map for non-empty strings — this
        is what catches "LLM committed a string verbatim from a prior
        extract" when the string round-tripped through JSON and lost
        its original `id()` identity."""
        origin = self._origin.get(id(value))
        if origin is not None:
            yield origin
        if isinstance(value, str) and value:
            v_origin = self._origin_by_value.get(value)
            if v_origin is not None and v_origin != origin:
                yield v_origin
        if depth > 0:
            if isinstance(value, (list, tuple)):
                for v in value:
                    yield from self._origins_in(v, depth=depth - 1)
            elif isinstance(value, dict):
                for v in value.values():
                    yield from self._origins_in(v, depth=depth - 1)

    def _stamp_origins(
        self,
        value: Any,
        call_id: str,
        depth: int = 1,
        *,
        fn_name: str = "",
    ) -> None:
        """Record ``id(value)`` AND its direct container elements in
        ``_origin`` so subsequent calls that pass any of them (whole
        result, individual element, or slice) can find this call as
        their lineage origin. Mirrors `_origins_in`'s one-level depth.

        For ``fn_name == "extract"`` results, ALSO stamp string values
        into the value-keyed map so a literal-string commit from the
        LLM (whose object identity was lost across JSON round-trip)
        still resolves to the extract that produced it. Restricted to
        extracts so search snippets and fetched page text don't claim
        lineage for unrelated commits that happen to share text."""
        self._origin[id(value)] = call_id
        self._refs.append(value)
        if (
            fn_name == "extract"
            and isinstance(value, str)
            and value.strip()
        ):
            # Last-write-wins: the most recent extract claims any tied
            # string. Reasonable since later extracts represent more
            # current work; older extracts whose result happens to match
            # are still reachable via id() if the original object made
            # it into the args.
            self._origin_by_value[value] = call_id
        if depth > 0:
            if isinstance(value, (list, tuple)):
                for v in value:
                    self._stamp_origins(
                        v, call_id, depth=depth - 1, fn_name=fn_name
                    )
            elif isinstance(value, dict):
                for v in value.values():
                    self._stamp_origins(
                        v, call_id, depth=depth - 1, fn_name=fn_name
                    )


_ctx: contextvars.ContextVar[Trace | None] = contextvars.ContextVar(
    "leeuwen_trace", default=None
)


def traced(fn: Callable) -> Callable:
    """Wrap a primitive so every call is recorded into the ambient trace.

    Outside an active :func:`trace` block the wrapped function behaves
    identically to the unwrapped one — handy for unit tests that exercise
    primitives in isolation."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        t0 = time.time()
        err: str | None = None
        result: Any = None
        try:
            result = fn(*args, **kwargs)
            return result
        except Exception as e:  # noqa: BLE001
            err = repr(e)
            raise
        finally:
            tr = _ctx.get()
            if tr is not None:
                # Read the wrapper's current __name__ rather than the
                # captured fn's, so callers can rebind the public name
                # of an instance-bound wrapper after the fact (used by
                # the bound primitive set to expose `search` on top of
                # an internal `_search`).
                tr.record(
                    wrapper.__name__,
                    args,
                    kwargs,
                    result,
                    (time.time() - t0) * 1000,
                    err,
                )

    return wrapper


@contextmanager
def trace():
    """Open a fresh :class:`Trace` and bind it as the ambient context."""
    t = Trace()
    token = _ctx.set(t)
    try:
        yield t
    finally:
        _ctx.reset(token)


def current_trace() -> Trace | None:
    """Return the currently-active trace (or ``None``)."""
    return _ctx.get()


def derived(value: Any, *, from_: Any) -> Any:
    """Tag a freshly-constructed value as derived from another tracked value.

    Use sparingly: the call sequence is enough for most reconciliation
    work. This is the escape hatch for the cases where a transformed
    Python value needs to inherit lineage from its source."""
    tr = _ctx.get()
    if tr is not None:
        origin = tr._origin.get(id(from_))
        if origin is not None:
            tr._origin[id(value)] = origin
            tr._refs.append(value)
    return value


# ── Synthetic call construction ──────────────────────────────────────


def make_synthetic_call(
    fn: str,
    *,
    args: tuple = (),
    kwargs: dict | None = None,
    result: Any = None,
    derived_from: list[str] | None = None,
) -> Call:
    """Build a `Call` with caller-supplied fields and a fresh id.

    Used by the executor to synthesize hop_init markers at hop
    boundaries so the merged DAG can express cross-hop lineage
    (`hop_init.derived_from` points at the prior hop's commit call).
    Synthetic calls have `elapsed_ms=0.0` and `error=None`."""
    return Call(
        id=uuid.uuid4().hex[:8],
        fn=fn,
        args=args,
        kwargs=dict(kwargs) if kwargs else {},
        result=result,
        derived_from=list(derived_from) if derived_from else [],
        elapsed_ms=0.0,
        error=None,
    )


# ── Trace walking utilities (used by the proposer's commit-evidence
# formatter and by the reconciler's analyzer) ────────────────────────


def subgraph_for(trace: Trace, call_id: str) -> list[Call]:
    """Transitive closure under ``derived_from`` of a leaf call.

    Returns every call that fed (transitively) into ``call_id``,
    including itself. Order is whatever the depth-first walk produced;
    callers that need chronological order should re-sort by the
    call's index in ``trace.calls``."""
    by_id = {c.id: c for c in trace.calls}
    seen: set[str] = set()
    stack = [call_id]
    while stack:
        cid = stack.pop()
        if cid in seen or cid not in by_id:
            continue
        seen.add(cid)
        stack.extend(by_id[cid].derived_from)
    return [by_id[c] for c in seen]


def answer_calls(trace: Trace) -> list[Call]:
    """Leaf-level extracts whose outputs aren't consumed downstream.

    These are the "answer-producing" calls — the points where the
    proposer committed to a sub-answer. Returns the list of leaf
    extracts in the order they appear in the trace. Falls back to the
    last successful call when no extract exists (proposer terminated
    via commit/budget without ever extracting), so the consumer still
    has a representative leaf to work with."""
    consumed: set[str] = set()
    for c in trace.calls:
        for dep in c.derived_from:
            consumed.add(dep)
    leaves = [
        c
        for c in trace.calls
        if c.id not in consumed
        and c.fn in ("extract", "fetch_extract")
        and c.error is None
    ]
    if leaves:
        return leaves
    return [c for c in trace.calls if c.error is None][-1:]
