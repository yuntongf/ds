"""Trace mechanism: a `@traced` decorator + ambient context records every
primitive call into a `Trace`.

Plain Python values flow through user code; the `Trace` records what
happened on the side. Each primitive call becomes a :class:`Call` with
its name, args, kwargs, result, and elapsed time. Primitive-specific
metadata (verbatim excerpts, cited evidence pairs) is stamped onto
``Call.extra`` by the dispatcher post-call.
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
    elapsed_ms: float
    error: str | None = None
    # Side-channel for primitive-specific metadata that doesn't fit args /
    # result. Used by extract / fetch_extract to record the verbatim
    # excerpt + matched source URL, and by commit to record the matched
    # (url, excerpt) pairs the agent self-reported.
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trace:
    calls: list[Call] = field(default_factory=list)
    return_value: Any = None

    def record(
        self,
        fn_name: str,
        args: tuple,
        kwargs: dict,
        result: Any,
        elapsed_ms: float,
        error: str | None = None,
    ) -> Call:
        call = Call(
            id=uuid.uuid4().hex[:8],
            fn=fn_name,
            args=args,
            kwargs=kwargs,
            result=result,
            elapsed_ms=elapsed_ms,
            error=error,
        )
        self.calls.append(call)
        return call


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
