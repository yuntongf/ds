"""Tests for the BrowseComp benchmark loader and grader."""
from __future__ import annotations

import base64
import os
from pathlib import Path
from unittest.mock import patch

import pytest

import ds.benchmarks  # noqa: F401  — triggers registration side-effects
from ds.benchmarks.browsecomp import (
    BrowseCompBenchmark,
    BrowseCompEvaluator,
    _decrypt,
    _derive_key,
    _resolve_csv_path,
)
from ds.question import BenchmarkQuestion
from ds.registry import available_benchmarks, get_benchmark


def _encrypt(plaintext: str, password: str) -> str:
    """Inverse of `_decrypt` — generate test fixtures with the same scheme."""
    raw = plaintext.encode()
    key = _derive_key(password, len(raw))
    return base64.b64encode(bytes(a ^ b for a, b in zip(raw, key))).decode()


# ── Registration ─────────────────────────────────────────────────────


def test_browsecomp_is_registered():
    assert "browsecomp" in available_benchmarks()
    bench = get_benchmark("browsecomp")
    assert bench.name == "browsecomp"
    assert isinstance(bench, BrowseCompBenchmark)


# ── Crypto round-trip ────────────────────────────────────────────────


def test_decrypt_round_trips_known_plaintext():
    """Round-trip an arbitrary string through encrypt/decrypt with the
    same canary; result must equal the original."""
    plaintext = "Where was the WWDC 2024 keynote held?"
    canary = "test-canary-abcd"
    ct = _encrypt(plaintext, canary)
    assert _decrypt(ct, canary) == plaintext


def test_decrypt_with_wrong_canary_does_not_match():
    """Wrong canary must yield non-equal output OR fail to decode —
    the decrypt path is deterministic on the password, so a mismatch
    almost always produces garbage bytes."""
    ct = _encrypt("secret answer", "right")
    try:
        decoded = _decrypt(ct, "wrong")
    except UnicodeDecodeError:
        return  # garbage bytes that aren't valid utf-8 → also a "doesn't match"
    assert decoded != "secret answer"


# ── CSV resolution ───────────────────────────────────────────────────


def test_resolve_csv_path_explicit_arg_wins(tmp_path: Path):
    csv = tmp_path / "browse.csv"
    csv.write_text("canary,problem,answer\n")
    with patch.dict(os.environ, {"BROWSECOMP_CSV": "/should/not/be/used"}, clear=False):
        assert _resolve_csv_path(str(csv)) == str(csv)


def test_resolve_csv_path_explicit_missing_raises(tmp_path: Path):
    bogus = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError, match="BrowseComp CSV not found"):
        _resolve_csv_path(str(bogus))


def test_resolve_csv_path_env_var_used_when_no_explicit(tmp_path: Path):
    csv = tmp_path / "from-env.csv"
    csv.write_text("canary,problem,answer\n")
    with patch.dict(os.environ, {"BROWSECOMP_CSV": str(csv)}, clear=False):
        assert _resolve_csv_path(None) == str(csv)


def test_resolve_csv_path_env_var_missing_raises(tmp_path: Path):
    bogus = tmp_path / "no-such.csv"
    with patch.dict(os.environ, {"BROWSECOMP_CSV": str(bogus)}, clear=False):
        with pytest.raises(FileNotFoundError):
            _resolve_csv_path(None)


# ── Loader ───────────────────────────────────────────────────────────


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    """Write a tiny BrowseComp-shaped CSV (canary, problem, answer)."""
    import csv

    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["canary", "problem", "answer"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _make_csv(tmp_path: Path) -> Path:
    """Build a 3-row encrypted fixture and return its path."""
    rows = []
    for i, (problem, answer) in enumerate(
        [
            ("Q-zero plain", "A-zero plain"),
            ("Q-one plain", "A-one plain"),
            ("Q-two plain", "A-two plain"),
        ]
    ):
        canary = f"canary-{i}"
        rows.append(
            {
                "canary": canary,
                "problem": _encrypt(problem, canary),
                "answer": _encrypt(answer, canary),
            }
        )
    csv = tmp_path / "browse.csv"
    _write_csv(csv, rows)
    return csv


def test_load_decrypts_problem_and_answer(tmp_path: Path):
    csv = _make_csv(tmp_path)
    bench = BrowseCompBenchmark()
    questions = bench.load(data_path=str(csv))
    assert len(questions) == 3
    assert questions[0].qid == "bc_0"
    assert questions[0].question == "Q-zero plain"
    assert questions[0].gold_answers == ["A-zero plain"]
    # Canary + row index travel along on `extras` for downstream tools.
    assert questions[0].extras["canary"] == "canary-0"
    assert questions[0].extras["bc_row_index"] == 0


def test_load_respects_limit(tmp_path: Path):
    csv = _make_csv(tmp_path)
    bench = BrowseCompBenchmark()
    questions = bench.load(data_path=str(csv), limit=2)
    assert len(questions) == 2
    assert [q.qid for q in questions] == ["bc_0", "bc_1"]


def test_load_filters_by_qids_in_both_forms(tmp_path: Path):
    """`qids=` accepts both `bc_<i>` and bare `<i>`, like deepsearchqa."""
    csv = _make_csv(tmp_path)
    bench = BrowseCompBenchmark()
    # Mix the prefixed form with the bare integer form.
    questions = bench.load(data_path=str(csv), qids=["bc_0", "2"])
    qids = {q.qid for q in questions}
    assert qids == {"bc_0", "bc_2"}


def test_load_skips_rows_with_unrecoverable_canary(tmp_path: Path):
    """A row missing its canary (or with a corrupt one) is dropped, not
    fatal — one bad row in 1,266 shouldn't kill the whole load."""
    rows = [
        # Good row.
        {
            "canary": "good",
            "problem": _encrypt("ok question", "good"),
            "answer": _encrypt("ok answer", "good"),
        },
        # Missing canary → skipped.
        {"canary": "", "problem": "abc", "answer": "abc"},
        # Bad base64 in problem → skipped via decrypt-failure catch.
        {"canary": "good", "problem": "@@@not-base64@@@", "answer": "abc"},
    ]
    csv = tmp_path / "mixed.csv"
    _write_csv(csv, rows)
    bench = BrowseCompBenchmark()
    questions = bench.load(data_path=str(csv))
    assert len(questions) == 1
    assert questions[0].question == "ok question"


# ── Blocked URLs ─────────────────────────────────────────────────────


def test_blocked_url_patterns_cover_dataset_sources():
    """The leak-block list must include the public dataset URL and its
    obvious mirrors — otherwise an agent could fetch + decrypt the
    answers mid-run."""
    bench = BrowseCompBenchmark()
    patterns = bench.blocked_url_patterns
    assert any("openaipublic.blob.core.windows.net" in p for p in patterns)
    assert any("github.com/openai/simple-evals" in p for p in patterns)
    assert any("huggingface.co/datasets" in p and "browse" in p.lower() for p in patterns)
    assert any("web.archive.org" in p for p in patterns)


# ── Evaluator ────────────────────────────────────────────────────────


class _StubGrader:
    """Drop-in for the GraderClient interface; returns canned text."""

    name = "stub-grader"

    def __init__(self, response: str) -> None:
        self.response = response
        self.calls = 0
        self.last_prompt: str | None = None

    def generate(self, prompt: str) -> str:
        self.calls += 1
        self.last_prompt = prompt
        return self.response


def _make_eval(grader: _StubGrader) -> BrowseCompEvaluator:
    ev = BrowseCompEvaluator(provider="openai", model="gpt-x", api_key="k")
    ev._client = grader  # short-circuit the grader-client factory
    return ev


def _q(question: str = "Q?", answer: str = "A") -> BenchmarkQuestion:
    return BenchmarkQuestion(qid="bc_0", question=question, gold_answers=[answer])


def test_evaluator_correct_yes_maps_to_f1_one():
    grader = _StubGrader(
        "extracted_final_answer: A\nreasoning: matches\ncorrect: yes\nconfidence: 99"
    )
    ev = _make_eval(grader)
    result = ev.evaluate(_q(), "A")
    assert result.correct is True
    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.f1 == 1.0
    # Grader was prompted with the simple-evals template (contains the marker).
    assert "extracted_final_answer" in (grader.last_prompt or "")


def test_evaluator_correct_no_maps_to_f1_zero():
    grader = _StubGrader(
        "extracted_final_answer: B\nreasoning: differs\ncorrect: no\nconfidence: 80"
    )
    ev = _make_eval(grader)
    result = ev.evaluate(_q(answer="A"), "B")
    assert result.correct is False
    assert result.f1 == 0.0


def test_evaluator_empty_agent_answer_is_immediately_incorrect():
    """Don't burn a grader call on an empty response — it's automatically
    wrong, with the reason recorded in `details`."""
    grader = _StubGrader("should not be called")
    ev = _make_eval(grader)
    result = ev.evaluate(_q(), "")
    assert result.correct is False
    assert result.f1 == 0.0
    assert grader.calls == 0
    assert "empty agent response" in result.details["error"]


def test_evaluator_off_format_grader_response_defaults_to_incorrect():
    """If the grader doesn't include `correct: yes|no`, treat as wrong
    rather than crashing — at least we still get a result."""
    grader = _StubGrader("the model rambled and forgot the format")
    ev = _make_eval(grader)
    result = ev.evaluate(_q(), "anything")
    assert result.correct is False
    assert result.f1 == 0.0


def test_evaluator_batch_runs_each_pair_through_grader():
    grader = _StubGrader(
        "extracted_final_answer: ok\nreasoning: match\ncorrect: yes\nconfidence: 100"
    )
    ev = _make_eval(grader)
    pairs = [
        (_q(question="Q1", answer="A1"), "A1"),
        (_q(question="Q2", answer="A2"), "A2"),
    ]
    results = ev.evaluate_batch(pairs)
    assert len(results) == 2
    assert all(r.correct and r.f1 == 1.0 for r in results)
    assert grader.calls == 2
