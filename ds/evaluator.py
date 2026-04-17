"""Evaluator protocol — each benchmark ships its own."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ds.question import BenchmarkQuestion


@dataclass
class EvalResult:
    qid: str
    correct: bool
    precision: float
    recall: float
    f1: float
    details: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class Evaluator(Protocol):
    name: str

    def evaluate(self, q: BenchmarkQuestion, agent_answer: str) -> EvalResult: ...


class SequentialEvaluator:
    """Mixin: default evaluate_batch that calls evaluate() sequentially.

    Benchmarks with LLM graders should override evaluate_batch() for parallelism.
    """

    def evaluate_batch(
        self, pairs: list[tuple[BenchmarkQuestion, str]]
    ) -> list[EvalResult]:
        return [self.evaluate(q, a) for q, a in pairs]  # type: ignore[attr-defined]
