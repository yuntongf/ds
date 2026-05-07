"""Benchmark protocol: bundles a loader and an evaluator."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ds.evaluator import Evaluator
from ds.question import BenchmarkQuestion


@runtime_checkable
class Benchmark(Protocol):
    name: str

    def load(
        self,
        *,
        limit: int | None = None,
        qids: list[str] | None = None,
        data_path: str | None = None,
    ) -> list[BenchmarkQuestion]: ...

    def evaluator(self) -> Evaluator: ...


def benchmark_agent_kwargs(b: Benchmark) -> dict[str, Any]:
    """Per-benchmark kwargs to merge into the agent factory call.

    Optional hook — benchmarks expose `agent_kwargs()` (or an
    `agent_kwargs` attribute) when they need the agent built
    differently from its defaults. Example: MoNaCo opts the dsql
    agent into a local Wikipedia FTS5 backend so retrieval stays
    inside the snapshot the benchmark grades against.

    The contract is loose on purpose: returns a plain dict; each
    agent factory is expected to accept-or-ignore the keys it
    recognizes. Default empty dict means "use the agent's defaults"
    — the behavior every benchmark gets when it doesn't override.
    """
    hook = getattr(b, "agent_kwargs", None)
    if hook is None:
        return {}
    raw: Any = hook() if callable(hook) else hook
    if not isinstance(raw, dict):
        return {}
    return {str(k): v for k, v in raw.items()}
