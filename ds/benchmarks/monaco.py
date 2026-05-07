"""MoNaCo benchmark: JSONL loader + local string/numeric evaluator.

Evaluator logic ported from monaco/bench/monaco_bench/evaluate.py.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ds.config import get_monaco_jsonl, get_monaco_wiki_index_db
from ds.evaluator import EvalResult, SequentialEvaluator
from ds.question import BenchmarkQuestion
from ds.registry import register_benchmark


# ── Normalization ─────────────────────────────────────────────────────────

def _normalize(text: str) -> str:
    text = str(text).lower().strip()
    text = re.sub(r"[^\w\s.\-']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _try_parse_number(text: str) -> float | None:
    text = text.strip().rstrip("%").strip()
    try:
        return float(text)
    except ValueError:
        try:
            return float(text.replace(",", ""))
        except ValueError:
            return None


def _numbers_match(a: str, b: str, tolerance: float = 0.055) -> bool:
    na, nb = _try_parse_number(a), _try_parse_number(b)
    if na is None or nb is None:
        return False
    if na == nb:
        return True
    if abs(na - nb) <= 5.5:
        return True
    if nb != 0 and abs(na - nb) / abs(nb) <= tolerance:
        return True
    return False


def _strings_match(gold: str, predicted: str) -> bool:
    g, p = _normalize(gold), _normalize(predicted)
    if not g or not p:
        return False
    if g == p or g in p or p in g:
        return True
    if _numbers_match(gold, predicted):
        return True
    if _try_parse_number(gold) is not None:
        for num_str in re.findall(r"-?[\d,]+\.?\d*", predicted):
            if _numbers_match(gold, num_str):
                return True
    return False


def _get_gold_items(gold_answers: list[Any]) -> list[str]:
    items: list[str] = []
    if not isinstance(gold_answers, list):
        return [str(gold_answers)]
    for item in gold_answers:
        if isinstance(item, list):
            items.append(", ".join(str(x) for x in item))
            for x in item:
                items.append(str(x))
        else:
            items.append(str(item))
    return items


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        n = _normalize(item)
        if n and n not in seen:
            seen.add(n)
            out.append(item)
    return out


def _extract_answer_items(answer_text: str) -> list[str]:
    items: list[str] = []
    for line in answer_text.split("\n"):
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^[\d]+[.)]\s*", "", line)
        line = re.sub(r"^[-*•]\s*", "", line)
        if any(line.lower().startswith(s) for s in (
            "answer:", "answers:", "the answer", "based on", "according to",
            "here is", "here are", "let me", "i found", "note:",
        )):
            parts = line.split(":", 1)
            line = parts[1].strip() if len(parts) > 1 else ""
        if not line:
            continue
        if "|" in line:
            items.extend(p.strip() for p in line.split("|") if p.strip())
        elif "," in line and line.count("(") == line.count(")"):
            items.extend(p.strip() for p in line.split(",") if p.strip())
        else:
            items.append(line.strip())
    return items


# ── Evaluator ──────────────────────────────────────────────────────────────

class MonacoEvaluator(SequentialEvaluator):
    name = "monaco-local"

    def evaluate(self, q: BenchmarkQuestion, agent_answer: str) -> EvalResult:
        gold = _dedupe(_get_gold_items(q.gold_answers))
        pred = _dedupe(_extract_answer_items(agent_answer))

        correct_golds: list[str] = []
        for g in gold:
            if any(_strings_match(g, p) for p in pred) or _strings_match(g, agent_answer):
                correct_golds.append(g)

        correct_preds: list[str] = []
        for p in pred:
            if any(_strings_match(g, p) for g in gold):
                correct_preds.append(p)

        num_gold = max(len(gold), 1)
        num_pred = max(len(pred), 1)
        recall = len(correct_golds) / num_gold
        precision = len(correct_preds) / num_pred

        # Single-number partial credit (paper's normalized similarity).
        if num_gold == 1 and num_pred == 1:
            gold_num = _try_parse_number(gold[0])
            if gold_num is not None:
                best = 0.0
                candidates = list(pred) + re.findall(r"-?[\d,]+\.?\d*", agent_answer)
                for c in candidates:
                    pn = _try_parse_number(c)
                    if pn is not None:
                        denom = max(abs(gold_num), abs(pn))
                        sim = 1.0 - (abs(gold_num - pn) / denom) if denom > 0 else 1.0
                        best = max(best, sim)
                if best > 0:
                    precision = max(best, 0.0)
                    recall = precision

        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return EvalResult(
            qid=q.qid,
            correct=precision >= 0.5 and recall >= 0.5,
            precision=precision,
            recall=recall,
            f1=f1,
            details={
                "num_gold": len(gold),
                "num_predicted": len(pred),
                "num_correct": len(correct_golds),
                "correct_predictions": correct_preds,
            },
        )


# ── Benchmark ──────────────────────────────────────────────────────────────

class MonacoBenchmark:
    name = "monaco"

    def load(
        self,
        *,
        limit: int | None = None,
        qids: list[str] | None = None,
        data_path: str | None = None,
    ) -> list[BenchmarkQuestion]:
        path = get_monaco_jsonl(data_path)
        qid_set = set(qids) if qids is not None else None
        out: list[BenchmarkQuestion] = []
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                qid = str(row["ex_num"])
                if qid_set is not None and qid not in qid_set:
                    continue
                out.append(
                    BenchmarkQuestion(
                        qid=qid,
                        question=row["question"],
                        gold_answers=row["validated_answer"],
                        extras={
                            "ex_num": row["ex_num"],
                            "decomposition": row.get("decomposition", []),
                        },
                    )
                )
                if limit is not None and len(out) >= limit:
                    break
        return out

    def evaluator(self) -> MonacoEvaluator:
        return MonacoEvaluator()

    def agent_kwargs(self) -> dict[str, Any]:
        """Point retrieval-aware agents at the local Wikipedia FTS5
        index when one is configured/present. MoNaCo grades against
        a fixed snapshot, so live web search would mix in non-snapshot
        sources and confound the eval. When no index is found we
        return an empty dict — the agent falls back to its default
        backend (Firecrawl, for dsql) and the eval still runs, just
        with the usual caveat about retrieval drift."""
        db = get_monaco_wiki_index_db()
        if db is None:
            return {}
        return {"wiki_index_db": str(db)}


register_benchmark(MonacoBenchmark())
