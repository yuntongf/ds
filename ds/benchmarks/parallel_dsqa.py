"""Parallel-DSQA benchmark — a curated 100-question subset of DeepSearchQA.

These are the specific DeepSearchQA rows selected for parallel-ensemble
evaluation. Questions are loaded from the same ``DSQA-full.csv`` that
backs the ``deepsearchqa`` benchmark (one source of truth); this module
just filters to the selected row indices and re-keys with ``dsqa_N``
qids.

The evaluator and leak-URL blocklist are reused verbatim from
:mod:`ds.benchmarks.deepsearchqa` — same answer style, same grader,
same integrity concerns.

Run via::

    ds-bench run --agent sundae-ensemble --benchmark parallel-dsqa
"""

from __future__ import annotations

from ds.benchmarks.deepsearchqa import (
    DeepSearchQABenchmark,
    DeepSearchQAEvaluator,
)
from ds.config import get_dsqa_csv
from ds.question import BenchmarkQuestion
from ds.registry import register_benchmark


# Row indices in DSQA-full.csv that make up the parallel-dsqa subset.
# ``dsqa_N`` qids are simply ``dsqa_<row-index>``. Keep this list
# deterministic and sorted so subset membership is obvious.
_PARALLEL_DSQA_ROW_INDICES: tuple[int, ...] = (
    6, 25, 27, 30, 32, 44, 46, 71, 73, 80,
    81, 89, 94, 95, 99, 103, 104, 114, 127, 142,
    159, 163, 166, 175, 196, 203, 214, 220, 223, 225,
    228, 233, 238, 250, 270, 273, 281, 284, 296, 300,
    344, 348, 352, 363, 367, 370, 373, 379, 387, 389,
    429, 432, 459, 464, 470, 517, 546, 549, 558, 565,
    574, 591, 603, 604, 616, 618, 623, 633, 643, 650,
    654, 663, 665, 677, 686, 692, 699, 714, 718, 721,
    733, 747, 754, 758, 759, 777, 781, 791, 815, 825,
    826, 828, 849, 856, 865, 871, 879, 884, 887, 890,
)


def _qid_for_row(idx: int) -> str:
    """Map a DSQA row index to the parallel-dsqa qid (``dsqa_<idx>``)."""
    return f"dsqa_{idx}"


class ParallelDSQABenchmark:
    """100-question curated subset of DeepSearchQA for ensemble evaluation."""

    name = "parallel-dsqa"

    # Same leak sources as the parent deepsearchqa benchmark — these
    # questions are published there, so the agent must not pull answers
    # from the dataset's own hosted pages.
    blocked_url_patterns = DeepSearchQABenchmark.blocked_url_patterns

    def load(
        self,
        *,
        limit: int | None = None,
        qids: list[str] | None = None,
        data_path: str | None = None,
    ) -> list[BenchmarkQuestion]:
        """Load the 100-question subset from the DSQA CSV.

        ``qids`` supports both the ``dsqa_N`` form (the canonical
        parallel-dsqa qid) and the bare ``N`` form (matches the
        underlying DSQA row index) so callers can use either.
        """
        import pandas as pd

        csv_path = get_dsqa_csv(data_path)
        df = pd.read_csv(csv_path)

        selected = set(_PARALLEL_DSQA_ROW_INDICES)

        # Build the allow-set of row indices from the user's qid filter,
        # accepting both ``dsqa_123`` and bare ``123``. Unknown qids are
        # silently dropped; we don't want the runner to refuse to start
        # because the user typo'd one qid in a comma list.
        if qids is not None:
            allow: set[int] = set()
            for raw in qids:
                s = str(raw).strip().lower()
                if s.startswith("dsqa_"):
                    s = s[len("dsqa_"):]
                try:
                    allow.add(int(s))
                except ValueError:
                    continue
            selected = selected & allow

        out: list[BenchmarkQuestion] = []
        for idx in sorted(selected):
            # Defensive bounds check — CSV shouldn't shrink, but if it
            # did we'd rather skip than raise and kill the whole run.
            if idx < 0 or idx >= len(df):
                continue
            row = df.iloc[idx]
            out.append(
                BenchmarkQuestion(
                    qid=_qid_for_row(idx),
                    question=str(row["problem"]),
                    gold_answers=[str(row["answer"])],
                    extras={
                        "problem_category": str(row.get("problem_category", "")),
                        "answer_type": str(row.get("answer_type", "Single Answer")),
                        "dsqa_row_index": int(idx),
                    },
                )
            )
            if limit is not None and len(out) >= limit:
                break
        return out

    def evaluator(self) -> DeepSearchQAEvaluator:
        """Same grader as deepsearchqa — identical answer shape + rubric."""
        return DeepSearchQAEvaluator()


register_benchmark(ParallelDSQABenchmark())
