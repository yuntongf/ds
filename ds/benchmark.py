"""Benchmark protocol: bundles a loader and an evaluator."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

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
