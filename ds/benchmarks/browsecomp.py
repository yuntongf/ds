"""BrowseComp benchmark — OpenAI's adversarial browsing eval.

Ported from simple-evals_ (MIT-licensed). Paper / announcement:
https://openai.com/index/browsecomp/.

.. _simple-evals: https://github.com/openai/simple-evals/

Dataset: a CSV hosted on OpenAI's public blob, where each row's
``problem`` and ``answer`` fields are base64-XOR-encrypted with the
per-row ``canary`` string. The encryption is obfuscation only (the
canary is shipped alongside the ciphertext), intended to stop raw
text searches from leaking answers into training-data scrapers — not
a security measure. We decrypt on load and store the plaintext
problem + answer on the ``BenchmarkQuestion``.

Grading: LLM judge, using simple-evals' GRADER_TEMPLATE. Binary
correct / incorrect per question. The ``EvalResult`` maps a correct
answer to ``precision = recall = f1 = 1.0`` and incorrect to ``0.0``
so aggregate metrics across the bench still compose cleanly.

Environment:

- ``BROWSECOMP_CSV`` — path to a local CSV copy; else the dataset is
  pulled from the public URL at load time.
- ``DS_GRADER_PROVIDER`` / ``DS_GRADER_MODEL`` — shared grader
  settings with the DeepSearchQA benchmark. ``gemini`` if
  ``GOOGLE_AIS_API_KEY`` is set, else ``openai``.
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import logging
import os
import random
import re
import time
from pathlib import Path

from ds.evaluator import EvalResult
from ds.question import BenchmarkQuestion
from ds.registry import register_benchmark

# Reuse deepsearchqa's grader-client factory + defaults so we have one
# place to configure the judge model for both benchmarks.
from ds.benchmarks.deepsearchqa import (
    _DEFAULT_RETRIES,
    _DEFAULT_THREADS,
    _default_model,
    _default_provider,
    _make_grader_client,
)


log = logging.getLogger(__name__)


_DATASET_URL = (
    "https://openaipublic.blob.core.windows.net/simple-evals/browse_comp_test_set.csv"
)


# ── Decryption (XOR + SHA256-derived key) ─────────────────────────────


def _derive_key(password: str, length: int) -> bytes:
    """Derive a ``length``-byte key from ``password`` by tiling SHA256(password)."""
    h = hashlib.sha256()
    h.update(password.encode())
    key = h.digest()
    return key * (length // len(key)) + key[: length % len(key)]


def _decrypt(ciphertext_b64: str, password: str) -> str:
    """Inverse of simple-evals' encryption. ``canary`` is the password."""
    encrypted = base64.b64decode(ciphertext_b64)
    key = _derive_key(password, len(encrypted))
    return bytes(a ^ b for a, b in zip(encrypted, key)).decode()


# ── Grader prompt (lifted verbatim from simple-evals) ─────────────────


_GRADER_TEMPLATE = """\
Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.

confidence: The extracted confidence score between 0% and 100% from [response]. Put 100 if there is no confidence score available.
"""


# Match the ``correct: yes|no`` line anywhere in the grader's response.
# Case-insensitive so a slightly off-format grader reply still parses.
_CORRECT_PATTERN = re.compile(r"correct:\s*(yes|no)\b", re.IGNORECASE)


_LOCAL_CSV_NAME = "browse_comp_test_set.csv"


def _project_root_csv() -> Path | None:
    """Look for the BrowseComp CSV shipped at the project root.

    Walks up from this module's file until we hit a directory that
    contains the expected CSV. Returns the path if found, ``None``
    otherwise. Cheap convenience so users who ``curl`` the file into
    the repo root don't also need to set ``BROWSECOMP_CSV``.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / _LOCAL_CSV_NAME
        if candidate.is_file():
            return candidate
    return None


def _resolve_csv_path(explicit: str | None) -> str:
    """Return a path or URL for the BrowseComp CSV.

    Priority:

    1. Explicit arg (from ``--data``).
    2. ``BROWSECOMP_CSV`` env var.
    3. ``browse_comp_test_set.csv`` at the repo root (auto-discovered).
    4. The public URL — pandas will HTTPS-fetch it on ``read_csv``.

    If a path is supplied via (1) or (2), missing files raise. The
    auto-discovered and URL paths are opportunistic — never raise here.
    """
    p = explicit or os.environ.get("BROWSECOMP_CSV")
    if p:
        path = Path(p)
        if not path.exists():
            raise FileNotFoundError(f"BrowseComp CSV not found at {path}")
        return str(path)
    local = _project_root_csv()
    if local is not None:
        return str(local)
    return _DATASET_URL


# ── Evaluator ─────────────────────────────────────────────────────────


class BrowseCompEvaluator:
    """LLM-judge evaluator for BrowseComp.

    Binary per-question: either the grader returned ``correct: yes``
    (mapped to F1=1) or ``correct: no`` (F1=0). The
    ``precision``/``recall`` fields mirror the binary outcome so the
    aggregation layer (which treats benchmarks uniformly) behaves
    sensibly even for a benchmark that doesn't have a natural
    per-item grade.
    """

    name = "browsecomp-llm-judge"

    def __init__(
        self,
        *,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        max_workers: int = _DEFAULT_THREADS,
        max_retries: int = _DEFAULT_RETRIES,
    ) -> None:
        self.provider = (provider or _default_provider()).lower()
        self.model = model or _default_model(self.provider)
        self.api_key = api_key
        self.max_workers = max_workers
        self.max_retries = max_retries
        self._client = None

    def _get_client(self):
        if self._client is None:
            self._client = _make_grader_client(self.provider, self.model, self.api_key)
            log.info("BrowseComp grader using %s/%s", self.provider, self.model)
        return self._client

    def _grade_one(
        self, q: BenchmarkQuestion, agent_answer: str
    ) -> EvalResult:
        if not agent_answer or not agent_answer.strip():
            return EvalResult(
                qid=q.qid, correct=False, precision=0.0, recall=0.0, f1=0.0,
                details={"error": "empty agent response"},
            )

        gold = q.gold_answers[0] if q.gold_answers else ""
        prompt = _GRADER_TEMPLATE.format(
            question=q.question.strip(),
            response=agent_answer.strip(),
            correct_answer=str(gold).strip(),
        )

        client = self._get_client()
        response_text = ""
        last_err: str | None = None
        for attempt in range(self.max_retries):
            try:
                response_text = client.generate(prompt)
                break
            except Exception as e:  # noqa: BLE001
                last_err = f"{type(e).__name__}: {e}"
                log.warning(
                    "grader attempt %d failed for qid=%s: %s",
                    attempt + 1, q.qid, last_err,
                )
                if attempt == self.max_retries - 1:
                    return EvalResult(
                        qid=q.qid, correct=False,
                        precision=0.0, recall=0.0, f1=0.0,
                        details={"error": f"grader failed: {last_err}"},
                    )
                # Exponential backoff with jitter, matches DSQA.
                time.sleep(1 + (2 ** (attempt + random.random())))

        match = _CORRECT_PATTERN.search(response_text or "")
        correct = bool(match and match.group(1).lower() == "yes")
        score = 1.0 if correct else 0.0
        return EvalResult(
            qid=q.qid,
            correct=correct,
            precision=score,
            recall=score,
            f1=score,
            details={"grader_response": (response_text or "")[:1000]},
        )

    def evaluate(self, q: BenchmarkQuestion, agent_answer: str) -> EvalResult:
        return self._grade_one(q, agent_answer)

    def evaluate_batch(
        self, pairs: list[tuple[BenchmarkQuestion, str]]
    ) -> list[EvalResult]:
        if not pairs:
            return []
        # Warm the client on the main thread so all workers share it.
        client = self._get_client()
        log.info(
            "BrowseComp batch grading: %d pairs via %s", len(pairs), client.name
        )
        results: list[EvalResult | None] = [None] * len(pairs)
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futs = {
                ex.submit(self._grade_one, q, a): i
                for i, (q, a) in enumerate(pairs)
            }
            for fut in concurrent.futures.as_completed(futs):
                i = futs[fut]
                results[i] = fut.result()
        return [r for r in results if r is not None]  # type: ignore[return-value]


# ── Benchmark ─────────────────────────────────────────────────────────


class BrowseCompBenchmark:
    """1,266-question browsing evaluation from OpenAI."""

    name = "browsecomp"

    # Leak-URL blocklist — the benchmark publishes the encrypted
    # dataset publicly, and the plaintexts are derivable with the
    # shipped canary strings. Block the source URLs + their mirrors
    # + likely repost locations, so an agent can't cheat by fetching
    # the dataset during a run.
    blocked_url_patterns = [
        "openaipublic.blob.core.windows.net/simple-evals/browse_comp*",
        "openaipublic.blob.core.windows.net/simple-evals*",
        "github.com/openai/simple-evals*",
        "huggingface.co/datasets/*browsecomp*",
        "huggingface.co/datasets/*browse_comp*",
        "huggingface.co/datasets/*browse-comp*",
        "openai.com/index/browsecomp*",
        # Archive mirrors.
        "web.archive.org/*browse_comp*",
        "web.archive.org/*openaipublic*simple-evals*",
        "web.archive.org/*openai.com/index/browsecomp*",
    ]

    def load(
        self,
        *,
        limit: int | None = None,
        qids: list[str] | None = None,
        data_path: str | None = None,
    ) -> list[BenchmarkQuestion]:
        """Load and decrypt rows from the BrowseComp CSV.

        ``qids`` accepts both the canonical ``bc_<idx>`` form and the
        bare ``<idx>`` integer form, like parallel-dsqa. Rows that
        fail to decrypt (malformed canary, bad base64) are silently
        dropped rather than failing the whole load — one bad row in
        1,266 shouldn't kill the benchmark run.
        """
        import pandas as pd

        csv_path = _resolve_csv_path(data_path)
        df = pd.read_csv(csv_path)

        allow: set[str] | None = None
        if qids is not None:
            allow = set()
            for raw in qids:
                s = str(raw).strip().lower()
                if s.startswith("bc_"):
                    allow.add(s)
                else:
                    allow.add(f"bc_{s}")

        out: list[BenchmarkQuestion] = []
        for idx, row in df.iterrows():
            qid = f"bc_{idx}"
            if allow is not None and qid not in allow:
                continue

            canary = str(row.get("canary", "") or "").strip()
            if not canary:
                continue
            try:
                problem = _decrypt(str(row["problem"]), canary)
                answer = _decrypt(str(row["answer"]), canary)
            except Exception as e:  # noqa: BLE001
                log.warning("skipping row %s: decrypt failed (%s)", idx, e)
                continue

            out.append(
                BenchmarkQuestion(
                    qid=qid,
                    question=problem,
                    gold_answers=[answer],
                    extras={
                        "canary": canary,
                        "bc_row_index": int(idx),
                    },
                )
            )
            if limit is not None and len(out) >= limit:
                break
        return out

    def evaluator(self) -> BrowseCompEvaluator:
        return BrowseCompEvaluator()


register_benchmark(BrowseCompBenchmark())
