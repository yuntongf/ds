"""Dataset-agnostic benchmark question schema."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class BenchmarkQuestion:
    """A single benchmark question.

    qid: Stable dataset-local identifier.
    question: Natural-language question text.
    gold_answers: Reference answers in whatever shape the dataset uses.
    context: Runtime state the agent may need (e.g. table ids, db paths).
    extras: Dataset-specific metadata for the evaluator/runner.
    """

    qid: str
    question: str
    gold_answers: list[Any]
    context: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)
