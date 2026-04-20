"""Runner: agent → benchmark evaluator → aggregate."""

from __future__ import annotations

import json
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ds.agent import Agent, AgentResult
from ds.benchmark import Benchmark
from ds.evaluator import EvalResult
from ds.question import BenchmarkQuestion


# Use the same ANSI palette sundae does when stderr is a tty, but print
# these to stdout so they interleave naturally with the "[i/total]" lines.
def _ansi_supported() -> bool:
    import sys as _sys
    return _sys.stdout.isatty()


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if _ansi_supported() else s


def _indent(text: str, prefix: str = "    ") -> str:
    return "\n".join(prefix + line for line in str(text).splitlines()) if text else ""


def _print_qa_block(model_answer: str, gold_answers: list[Any]) -> None:
    """Print the model's answer and the reference answer side by side."""
    model = (model_answer or "").strip() or "(empty)"
    if not gold_answers:
        gold_text = "(none)"
    elif len(gold_answers) == 1:
        gold_text = str(gold_answers[0]).strip() or "(empty)"
    else:
        # Multiple acceptable gold answers — list them.
        gold_text = "\n".join(f"- {g}" for g in gold_answers)

    print(_c("1;34", "    ── Model answer ─────────────"))
    print(_indent(model))
    print(_c("1;33", "    ── Gold answer ──────────────"))
    print(_indent(gold_text))
    print()


def _fmt_correctness_item(item: Any) -> str:
    """Turn a grader correctness entry into a compact one-liner.

    The deepsearchqa grader returns entries like
    ``{"item": "Luxembourg", "rating": True}`` — render as
    ``✓ Luxembourg`` / ``✗ Luxembourg`` when possible, fall back to
    the raw repr otherwise.
    """
    if isinstance(item, dict):
        rating = item.get("rating")
        # Grab whichever field identifies the item.
        label = (
            item.get("item")
            or item.get("gold")
            or item.get("answer")
            or item.get("name")
            or ""
        )
        if label:
            mark = "✓" if rating is True else ("✗" if rating is False else "?")
            rest = {k: v for k, v in item.items() if k not in ("item", "gold", "answer", "name", "rating")}
            extra = f" — {rest}" if rest else ""
            return f"{mark} {label}{extra}"
    return str(item)


def _load_prior_results(q_path: Path) -> list[QuestionResult]:
    """Read an existing ``questions.jsonl`` back into ``QuestionResult``s
    for resume-after-interrupt. Bad/incomplete lines are dropped.
    """
    out: list[QuestionResult] = []
    try:
        with q_path.open() as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ev_raw = rec.get("eval") or {}
                ev = EvalResult(
                    qid=rec.get("qid", ""),
                    correct=bool(ev_raw.get("correct", False)),
                    precision=float(ev_raw.get("precision", 0.0) or 0.0),
                    recall=float(ev_raw.get("recall", 0.0) or 0.0),
                    f1=float(ev_raw.get("f1", 0.0) or 0.0),
                    details=ev_raw.get("details") or {},
                )
                out.append(
                    QuestionResult(
                        qid=rec.get("qid", ""),
                        question=rec.get("question", ""),
                        agent_answer=rec.get("agent_answer", ""),
                        gold_answers=rec.get("gold_answers") or [],
                        eval=ev,
                        latency_seconds=float(rec.get("latency_seconds", 0.0) or 0.0),
                        error=rec.get("error"),
                        metadata=rec.get("metadata") or {},
                    )
                )
    except OSError:
        return []
    return out


def _print_grader_explanation(qid: str, ev: EvalResult) -> None:
    """Print the grader's rationale after grading a question."""
    details = ev.details or {}
    explanation = str(details.get("explanation") or "").strip()
    excessive = details.get("excessive_answers") or []
    correctness = details.get("correctness_details") or []

    if not (explanation or excessive or correctness):
        return

    status = "CORRECT" if ev.correct else "WRONG"
    color = "32" if ev.correct else "31"  # green / red
    score_line = _c(
        color,
        f"    ── Grader {status} (qid={qid})  "
        f"P={ev.precision:.2f}  R={ev.recall:.2f}  F1={ev.f1:.2f} ──",
    )
    print(score_line)
    if explanation:
        print(_indent(explanation))
    if correctness:
        print(_indent(_c("1", "Per-item correctness:")))
        items = (
            correctness.items()
            if isinstance(correctness, dict)
            else [(_fmt_correctness_item(x), None) for x in correctness]
        )
        for k, v in items:
            if v is None:
                # Already-formatted string from a list-of-items grader.
                print(_indent(f"  {k}"))
            else:
                mark = _c("32", "✓") if bool(v) else _c("31", "✗")
                print(_indent(f"  {mark} {k}"))
    if excessive:
        items = ", ".join(str(x) for x in excessive)
        print(
            _indent(
                _c("31", f"Excessive answers (penalized): {items}")
            )
        )
    print()


@dataclass
class QuestionResult:
    qid: str
    question: str
    agent_answer: str
    gold_answers: list[Any]
    eval: EvalResult
    latency_seconds: float = 0.0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkRun:
    agent_name: str
    benchmark_name: str
    timestamp: str
    questions_total: int
    questions_answered: int
    questions_errored: int
    mean_precision: float
    mean_recall: float
    mean_f1: float
    mean_correct: float
    mean_latency: float
    results: list[QuestionResult]

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    @staticmethod
    def load(path: str | Path) -> "BenchmarkRun":
        with open(path) as f:
            data = json.load(f)
        results = []
        for r in data.pop("results", []):
            eval_data = r.pop("eval")
            results.append(
                QuestionResult(eval=EvalResult(**eval_data), **r)
            )
        return BenchmarkRun(results=results, **data)


class Runner:
    """Orchestrate one agent over one benchmark.

    1. agent.setup()
    2. For each question: agent.answer(), record latency & errors.
    3. benchmark.evaluator().evaluate_batch([(q, agent_answer)...]) — allows
       benchmarks with LLM graders to parallelize grading.
    4. agent.teardown()
    5. Aggregate P/R/F1.
    """

    def __init__(
        self,
        agent: Agent,
        benchmark: Benchmark,
        questions: list[BenchmarkQuestion],
        *,
        verbose: bool = True,
        log_dir: str | Path | None = None,
        restart: bool = False,
    ) -> None:
        self.agent = agent
        self.benchmark = benchmark
        self.questions = questions
        self.verbose = verbose
        self.log_dir = Path(log_dir) if log_dir else None
        self.restart = bool(restart)
        # If the agent has a log_dir slot (sundae does), point it at our
        # dir so its FileSink lands in the same directory.
        if self.log_dir and hasattr(self.agent, "log_dir"):
            try:
                setattr(self.agent, "log_dir", self.log_dir)
            except Exception:  # noqa: BLE001
                pass
        # Forward the benchmark's URL blocklist to the agent if it
        # exposes a matching slot. Agents read this in ``setup()`` and
        # push it into their tool layer.
        patterns = list(getattr(self.benchmark, "blocked_url_patterns", None) or [])
        if patterns and hasattr(self.agent, "blocked_url_patterns"):
            try:
                setattr(self.agent, "blocked_url_patterns", patterns)
            except Exception:  # noqa: BLE001
                pass

    def run(self) -> BenchmarkRun:
        self.agent.setup()
        evaluator = self.benchmark.evaluator()

        results: list[QuestionResult] = []
        done_qids: set[str] = set()

        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            q_path = self.log_dir / "questions.jsonl"
            if self.restart or not q_path.exists():
                q_path.write_text("")
            elif q_path.exists() and q_path.stat().st_size > 0:
                # Resume: load prior records into `results` so the summary
                # covers the whole run. Skip any qid already in the file.
                results = _load_prior_results(q_path)
                done_qids = {r.qid for r in results}
                if self.verbose and done_qids:
                    print(
                        f"  Resuming from {q_path} — {len(done_qids)} "
                        f"question(s) already graded, will skip."
                    )

        total = len(self.questions)
        running_tokens = sum(
            int(((r.metadata or {}).get("cost") or {}).get("total_tokens", 0) or 0)
            for r in results
        )
        running_cost = sum(
            float(((r.metadata or {}).get("cost") or {}).get("total_cost", 0.0) or 0.0)
            for r in results
        )
        for i, q in enumerate(self.questions, 1):
            if q.qid in done_qids:
                if self.verbose:
                    print(f"  [{i}/{total}] {q.qid}: [resumed — skipping]")
                continue
            if self.verbose:
                print(f"  [{i}/{total}] {q.qid}: {q.question[:80]}...")

            # ── Answer ────────────────────────────────────────────────
            t0 = time.time()
            try:
                ar: AgentResult = self.agent.answer(q.question, qid=q.qid)
                answer_text = ar.answer
                metadata = ar.metadata
                error = None
            except Exception as exc:
                answer_text = ""
                metadata = {}
                error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
            latency = time.time() - t0

            # Aggregate this question's cost into the running totals and
            # surface a one-line summary per question.
            q_cost = (metadata or {}).get("cost") or {}
            q_tokens = int(q_cost.get("total_tokens", 0) or 0)
            q_dollars = float(q_cost.get("total_cost", 0.0) or 0.0)
            running_tokens += q_tokens
            running_cost += q_dollars

            if self.verbose:
                status = "OK" if error is None else f"ERR: {error.splitlines()[0][:60]}"
                cost_line = ""
                if q_tokens or q_dollars:
                    cost_line = (
                        f"  tokens={q_tokens:,}  cost=${q_dollars:.4f}  "
                        f"(run total: {running_tokens:,} tok / ${running_cost:.4f})"
                    )
                print(f"    ({latency:.1f}s) [{status}]{cost_line}")
                _print_qa_block(answer_text, q.gold_answers)

            # ── Grade immediately ─────────────────────────────────────
            try:
                ev = evaluator.evaluate(q, answer_text)
            except Exception as exc:  # noqa: BLE001
                ev = EvalResult(
                    qid=q.qid, correct=False, precision=0.0, recall=0.0, f1=0.0,
                    details={"error": f"{type(exc).__name__}: {exc}"},
                )

            if self.verbose:
                _print_grader_explanation(q.qid, ev)

            results.append(
                QuestionResult(
                    qid=q.qid,
                    question=q.question,
                    agent_answer=answer_text,
                    gold_answers=q.gold_answers,
                    eval=ev,
                    latency_seconds=latency,
                    error=error,
                    metadata=metadata,
                )
            )

            # Append the full record — including eval — so questions.jsonl
            # is usable mid-run without needing a post-hoc merge step.
            if self.log_dir:
                self._append_answered_record(
                    qid=q.qid,
                    question=q.question,
                    agent_answer=answer_text,
                    gold_answers=q.gold_answers,
                    latency_seconds=latency,
                    error=error,
                    metadata=metadata,
                    eval_result=ev,
                )

        self.agent.teardown()

        ok = [r for r in results if r.error is None]
        err = [r for r in results if r.error is not None]
        n_ok = max(len(ok), 1)
        run = BenchmarkRun(
            agent_name=self.agent.name,
            benchmark_name=self.benchmark.name,
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
            questions_total=total,
            questions_answered=len(ok),
            questions_errored=len(err),
            mean_precision=sum(r.eval.precision for r in ok) / n_ok,
            mean_recall=sum(r.eval.recall for r in ok) / n_ok,
            mean_f1=sum(r.eval.f1 for r in ok) / n_ok,
            mean_correct=sum(1.0 for r in ok if r.eval.correct) / n_ok,
            mean_latency=sum(r.latency_seconds for r in ok) / n_ok,
            results=results,
        )
        if self.verbose:
            self._print_summary(run)

        if self.log_dir:
            self._write_disk_logs(run, results)

        return run

    def _append_answered_record(
        self,
        *,
        qid: str,
        question: str,
        agent_answer: str,
        gold_answers: list[Any],
        latency_seconds: float,
        error: str | None,
        metadata: dict,
        eval_result: EvalResult | None = None,
    ) -> None:
        """Append one question's record to ``questions.jsonl`` immediately.

        Since grading is now per-question, ``eval_result`` is populated
        right at write time — no post-hoc merge step needed. A mid-run
        ``cat questions.jsonl`` shows full results for every completed
        question.
        """
        assert self.log_dir is not None
        eval_payload: Any = None
        if eval_result is not None:
            eval_payload = {
                "correct": eval_result.correct,
                "precision": eval_result.precision,
                "recall": eval_result.recall,
                "f1": eval_result.f1,
                "details": eval_result.details or {},
            }
        record = {
            "qid": qid,
            "question": question,
            "agent_answer": agent_answer,
            "gold_answers": gold_answers,
            "latency_seconds": latency_seconds,
            "error": error,
            "metadata": metadata,
            "eval": eval_payload,
        }
        try:
            with (self.log_dir / "questions.jsonl").open("a") as f:
                f.write(json.dumps(record, default=str) + "\n")
        except Exception:  # noqa: BLE001
            pass  # logging must never break the run

    def _write_disk_logs(
        self, run: BenchmarkRun, results: list[QuestionResult]
    ) -> None:
        """Write summary.json at end of run.

        ``questions.jsonl`` is already complete — each line was written
        with its eval data at the moment the question was graded.
        """
        assert self.log_dir is not None

        # Top-level summary — run + aggregates.
        summary_path = self.log_dir / "summary.json"
        summary = {
            "agent_name": run.agent_name,
            "benchmark_name": run.benchmark_name,
            "timestamp": run.timestamp,
            "questions_total": run.questions_total,
            "questions_answered": run.questions_answered,
            "questions_errored": run.questions_errored,
            "mean_correct": run.mean_correct,
            "mean_precision": run.mean_precision,
            "mean_recall": run.mean_recall,
            "mean_f1": run.mean_f1,
            "mean_latency_seconds": run.mean_latency,
            "total_cost": sum(
                ((r.metadata or {}).get("cost") or {}).get("total_cost", 0.0)
                for r in results
            ),
            "total_tokens": sum(
                ((r.metadata or {}).get("cost") or {}).get("total_tokens", 0)
                for r in results
            ),
            "log_dir": str(self.log_dir),
        }
        with summary_path.open("w") as f:
            json.dump(summary, f, indent=2, default=str)

        if self.verbose:
            print(f"\n  Logs written to: {self.log_dir}")
            print(f"    events.jsonl     — every bus event, full fidelity")
            print(f"    events.log       — same, human-readable plain text")
            print(f"    questions.jsonl  — per-question: answer, gold, eval, metadata")
            print(f"    summary.json     — run aggregates")

    @staticmethod
    def _print_summary(run: BenchmarkRun) -> None:
        print("\n" + "=" * 70)
        print(f"  {run.benchmark_name} | {run.agent_name}")
        print("=" * 70)
        print(
            f"  Answered:  {run.questions_answered}/{run.questions_total} "
            f"({run.questions_errored} errored)"
        )
        print(f"  Correct:   {run.mean_correct:.2%}")
        print(f"  Precision: {run.mean_precision:.4f}")
        print(f"  Recall:    {run.mean_recall:.4f}")
        print(f"  F1:        {run.mean_f1:.4f}")
        print(f"  Avg latency: {run.mean_latency:.2f}s")
        print("=" * 70 + "\n")
