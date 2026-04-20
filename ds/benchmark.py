"""Benchmark protocol: bundles a loader and an evaluator."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ds.evaluator import Evaluator
from ds.question import BenchmarkQuestion


@runtime_checkable
class Benchmark(Protocol):
    name: str
    # URL patterns the agent must not fetch or surface via search during
    # this benchmark — typically the dataset's answer-key sources (HF,
    # Kaggle, GitHub mirrors, papers that list per-question answers).
    # Empty/absent means no blocking. See :mod:`ds.url_blocklist` for
    # pattern semantics.
    blocked_url_patterns: list[str]

    def load(
        self,
        *,
        limit: int | None = None,
        qids: list[str] | None = None,
        data_path: str | None = None,
    ) -> list[BenchmarkQuestion]: ...

    def evaluator(self) -> Evaluator: ...
