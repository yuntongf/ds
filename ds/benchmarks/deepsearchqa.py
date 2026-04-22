"""DeepSearchQA benchmark: CSV loader + LLM-judge evaluator.

Ported from the Kaggle starter notebook. The grader prompts an LLM to return a
structured JSON with per-answer booleans and excessive answers, then derives
precision/recall/F1 from that.

Two grader providers are supported (auto-selected, override via env):
  - DS_GRADER_PROVIDER=gemini  (default if GOOGLE_AIS_API_KEY is set and
                                google-genai is importable)
  - DS_GRADER_PROVIDER=openai  (default otherwise, if OPENAI_API_KEY is set)

DS_GRADER_MODEL overrides the model name; default depends on provider.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import random
import textwrap
import threading
import time
from abc import ABC, abstractmethod
from typing import Any

from ds.config import get_dsqa_csv
from ds.evaluator import EvalResult
from ds.question import BenchmarkQuestion
from ds.registry import register_benchmark


log = logging.getLogger(__name__)


_DEFAULT_THREADS = int(os.environ.get("DS_GRADER_THREADS", "5"))
_DEFAULT_RETRIES = int(os.environ.get("DS_GRADER_RETRIES", "5"))


def _default_provider() -> str:
    explicit = os.environ.get("DS_GRADER_PROVIDER", "").strip().lower()
    if explicit in {"gemini", "openai", "openrouter"}:
        return explicit
    # Auto-pick priority: OpenRouter (when its key is set) → Gemini
    # (when its key is set AND the SDK is importable) → OpenAI → fall
    # back to Gemini (surfaces the original error if NO key is set).
    # OpenRouter wins over direct providers by default so users who
    # have OPENROUTER_API_KEY set get unified routing across agents
    # and graders without an extra knob.
    if os.environ.get("OPENROUTER_API_KEY"):
        return "openrouter"
    if os.environ.get("GOOGLE_AIS_API_KEY"):
        try:
            import google.genai  # noqa: F401
            return "gemini"
        except ImportError:
            pass
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return "gemini"


def _default_model(provider: str) -> str:
    explicit = os.environ.get("DS_GRADER_MODEL")
    if explicit:
        return explicit
    return {
        "gemini": "gemini-2.5-flash",
        "openai": "gpt-4o-mini",
        # OpenRouter spec form: ``<vendor>/<model>``. Default to the
        # cheap OpenAI grader — it routes fine through OR and is a
        # known-consistent judge for this benchmark.
        "openrouter": "openai/gpt-4o-mini",
    }.get(provider, "gpt-4o-mini")


DEEPSEARCH_QA_PROMPT = textwrap.dedent("""\
Your task is to evaluate whether a given "AI Response" for a specific "User Prompt" arrived at the correct answer.

**Answer Correctness Task**

*   **Purpose:** Assess whether the AI response provides the correct answer(s) based on the provided "Correct Answer" and "Prompt Type".
*   **Process:**
    *   Identify the "Prompt Type": "<prompt_type>".
    *   Refer to the "Correct Answer": "<answer>".
    *   Based on the "Prompt Type", determine if the "AI Response" contains the expected answer(s).
        *   **'Single Answer'**: Check if the response provides the answer that addresses the user's question. It does not have to match the exact wording of the provided answer.
        *   **'Set Answer'**: Check if the response includes *each* item from the provided ground truth answers. The order might not matter unless specified otherwise. The response might include more answers than the list. Determine the correctness *only* based on the list first and then check if the response includes answers not in the list.

    *   **Matching rules — be semantically tolerant, not a pedant.** Your job is to judge whether the response communicates the correct answer, not whether the strings match character-for-character. Treat all of the following as MATCHES (for both Single and Set answers, and for any per-item match within a Set answer):
        *   **Word order differences.** ``Cataracta Gocta`` == ``Gocta Cataracta`` == ``Gocta, Cataracta``. ``Salto Yutajé`` == ``Yutajé, Salto``. ``Saint John the Baptist Parish`` == ``John the Baptist Parish (Saint)``. If the response lists the parts of a multi-word name in a different order (with or without an internal comma), that is still a match to the gold item.
        *   **Minor spelling variants.** ``Catarata`` vs ``Cataracta``, accented vs unaccented vowels (``Yutaje`` vs ``Yutajé``), British vs American English, common transliterations. If a reasonable reader would agree both refer to the same entity, match it.
        *   **Equivalent qualifiers.** ``Saint X`` == ``St. X`` == ``X``; ``Mount Y`` == ``Mt. Y`` == ``Y``; ``Lake Z`` == ``Z`` when the core name is unambiguous in context.
        *   **Translated / equivalent names.** Accept equivalent names across languages or conventions when they refer to the same entity (e.g. ``United States`` == ``USA`` == ``US`` when the context is a country; ``Gocta Falls`` == ``Cataracta Gocta``).
        *   **Case, punctuation, extra whitespace, trailing periods.** Insignificant — ignore.
        *   **Comma-separated multi-word responses.** If one ``Set Answer`` line in the response contains commas (e.g. ``Gocta, Cataracta``), first try to match the WHOLE line as a single semantically-equivalent item against each gold entry before deciding it's two separate items. Only split it into "Gocta" + "Cataracta" as separate items if that interpretation is unambiguous and neither whole-line match nor part-of-name interpretation works.
        *   **Numbers with different formats.** ``$3.2 billion`` == ``$3,200,000,000`` == ``3.2B``; ``2 km`` == ``2000 m``; ``50%`` == ``0.5`` (in context); a year stated as ``2023`` matches ``FY2023`` when the question is about a calendar year.

        When in doubt about whether something matches, err on the side of YES — the primary failure mode of this grader is over-strict rejection of right-but-awkwardly-worded answers.

    *   **Explanation:** Provide a brief explanation justifying your assessment of answer correctness, referencing specific parts of the AI response and the correct answer.
    *   **Correctness Details:** Provide a dictionary, one key for each expected answer part, and value is a boolean indicating whether each expected answer part was found.
        *   For 'Set Answer', this will be a list of attributes, one for each item/part in the "Correct Answer". Each key will be a string indicating the expected answer part, and the value will be a boolean indicating whether that part was found in the response.
    *   **Excessive Answers:** Provide a list of strings, each indicating an excessive answer part — items in the response that do NOT semantically match any entry in the "Correct Answer" list. Apply the same semantic-tolerance rules from the matching section above: word-order flips, spelling variants, equivalent qualifiers, comma-split-as-single-item etc. are ALL considered matches to the corresponding gold entry and are NOT excessive. Only list an item as excessive if, after applying semantic tolerance, it truly does not correspond to any gold entry. Do NOT double-count: if a comma-separated fragment in the response was interpreted as a single gold-matching item under the matching rules, it contributes zero excessive entries (not one per comma-split). Return an empty list when there are no truly-excessive answers.


**Output Format:**

Your evaluation *must* be structured as a nested JSON dictionary with the following top-level keys: `"Answer Correctness"`. Please return NULL if any of "Prompt", "AI Response" or "Correct Answer" is empty.
The value for `"Answer Correctness"` should be a dictionary containing `"Explanation"` (a string), `"Correctness Details"` (a dictionary where each key is the expected correct answer, and the value is a boolean indicating whether the response contains the correct answer), and `"Excessive Answers"` (a list of strings indicating the excessive answers).

Make sure you return a valid JSON string. Pay special attention to quotes, commas and special characters in the JSON string. Make sure to escape all special characters and quotes in the JSON string.


""")


GRADER_RATING_OUTPUT_EXAMPLE = r"""**Example (Partial):**

"```json
{{
  "Answer Correctness": {{
    "Explanation": "The response correctly identified Belgium and France but also includes an excessive answer, Italy.",
    "Correctness Details": {{
      "Belgium": true,
      "France": true,
    }},
    "Excessive Answers": [ "Italy" ]
  }}
}}
```"

**Now, proceed with the evaluation using the provided User Prompt, AI Response, and Correct Answer.**

User Prompt (Wrapped in <prompt> and </prompt>):
<prompt>
{prompt}
</prompt>
--------------------
**  Correct Answer (Wrapped in <answer> and </answer>):
Prompt Type: {prompt_type}
<answer>
{answer}
</answer>
--------------------
AI assistant response (Wrapped in <response> and </response>):
<response>
{response}
</response>

--------------------
Rating:"""


def _parse_json_response(text: str) -> Any:
    try:
        s = text.strip()
        start = s.find("```json")
        if start != -1:
            s = s[start + len("```json"):].strip()
            end = s.rfind("```")
            if end != -1:
                s = s[:end].strip()
        return json.loads(s)
    except json.JSONDecodeError:
        return None


def _get_correctness_details(parsed: Any) -> dict[str, bool] | None:
    try:
        d = parsed["Answer Correctness"]["Correctness Details"]
        if isinstance(d, dict) and all(isinstance(k, str) for k in d.keys()) and all(
            isinstance(v, bool) for v in d.values()
        ):
            return d
        return None
    except (KeyError, TypeError):
        return None


def _get_excessive(parsed: Any) -> list[str] | None:
    try:
        ea = parsed["Answer Correctness"]["Excessive Answers"]
        if isinstance(ea, list) and all(isinstance(x, str) for x in ea):
            return ea
        return None
    except (KeyError, TypeError):
        return []


def _build_grader_prompt(q: BenchmarkQuestion, agent_answer: str) -> str:
    prompt_type = str(q.extras.get("answer_type", "Single Answer")).strip()
    gold = q.gold_answers[0] if len(q.gold_answers) == 1 else q.gold_answers
    return DEEPSEARCH_QA_PROMPT + GRADER_RATING_OUTPUT_EXAMPLE.format(
        prompt=q.question.strip(),
        prompt_type=prompt_type,
        answer=str(gold).strip(),
        response=str(agent_answer).strip(),
    )


class GraderClient(ABC):
    """Pluggable LLM client for the grader. Override `generate` to add providers."""

    name: str

    @abstractmethod
    def generate(self, prompt: str) -> str: ...


class _GeminiGraderClient(GraderClient):
    name = "gemini"

    def __init__(self, model: str, api_key: str | None = None) -> None:
        from ds.config import get_google_ais_key
        from google import genai
        self.model = model
        self._client = genai.Client(api_key=get_google_ais_key(api_key))

    def generate(self, prompt: str) -> str:
        resp = self._client.models.generate_content(model=self.model, contents=prompt)
        return resp.text or ""


class _OpenAIGraderClient(GraderClient):
    name = "openai"

    def __init__(self, model: str, api_key: str | None = None) -> None:
        from ds.config import get_openai_key
        from openai import OpenAI
        self.model = model
        self._client = OpenAI(api_key=get_openai_key(api_key))

    def generate(self, prompt: str) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            response_format={"type": "json_object"},
            temperature=0.0,
            messages=[
                {"role": "system", "content": "You are a strict grader. Reply with valid JSON only."},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content or ""


class _OpenRouterGraderClient(GraderClient):
    """Grader that routes through OpenRouter via litellm.

    Uses ``litellm.completion`` directly (not the Router in
    ``ds.agents.sundae.core.llm``) — the grader has its own retry
    loop around failures, so we don't need litellm's deployment
    cooldowns. Keeps grader latency predictable and independent of
    whatever shape the agent router is in.

    ``response_format={"type": "json_object"}`` is requested
    unconditionally — every grader call in this module expects
    structured JSON back. Passes it via ``extra_body`` too so
    providers that don't honor it on the top-level kwarg still get
    the signal.
    """

    name = "openrouter"

    def __init__(self, model: str, api_key: str | None = None) -> None:
        import litellm

        self._litellm = litellm
        # Normalize the model to OpenRouter's ``openrouter/<vendor>/
        # <model>`` form litellm needs for routing. Accept bare
        # ``<vendor>/<model>`` (the usual OR spec) and also bare
        # ``<model>`` (we prefix with ``openai/`` as the default
        # vendor when none is given).
        if not model.startswith("openrouter/"):
            if "/" in model:
                model = f"openrouter/{model}"
            else:
                model = f"openrouter/openai/{model}"
        self.model = model
        # If an explicit key was provided, route it via env so
        # litellm picks it up consistently; otherwise rely on
        # ``OPENROUTER_API_KEY`` already being set (ds.config loads it
        # from .env at import time).
        import os
        if api_key:
            os.environ["OPENROUTER_API_KEY"] = api_key
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise RuntimeError(
                "OpenRouter grader requires OPENROUTER_API_KEY in the env."
            )

    def generate(self, prompt: str) -> str:
        resp = self._litellm.completion(
            model=self.model,
            temperature=0.0,
            response_format={"type": "json_object"},
            extra_body={"response_format": {"type": "json_object"}},
            messages=[
                {"role": "system", "content": "You are a strict grader. Reply with valid JSON only."},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content or ""


def _make_grader_client(provider: str, model: str, api_key: str | None) -> GraderClient:
    if provider == "openai":
        return _OpenAIGraderClient(model=model, api_key=api_key)
    if provider == "gemini":
        return _GeminiGraderClient(model=model, api_key=api_key)
    if provider == "openrouter":
        return _OpenRouterGraderClient(model=model, api_key=api_key)
    raise ValueError(
        f"unknown grader provider {provider!r} (use 'openai', 'gemini', or 'openrouter')"
    )


class DeepSearchQAEvaluator:
    name = "deepsearchqa-llm-judge"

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
        self._client: GraderClient | None = None
        self._counter_lock = threading.Lock()
        self._completed = 0
        self._total = 0

    def _get_client(self) -> GraderClient:
        if self._client is None:
            self._client = _make_grader_client(self.provider, self.model, self.api_key)
            log.info("DSQA grader using %s/%s", self.provider, self.model)
        return self._client

    def _grade_one(self, q: BenchmarkQuestion, agent_answer: str) -> EvalResult:
        if not agent_answer.strip():
            self._tick(q.qid, "skipped (empty answer)")
            return EvalResult(
                qid=q.qid, correct=False, precision=0.0, recall=0.0, f1=0.0,
                details={"error": "empty agent response"},
            )

        prompt = _build_grader_prompt(q, agent_answer)
        client = self._get_client()
        response_text = ""
        last_err: str | None = None
        for attempt in range(self.max_retries):
            try:
                response_text = client.generate(prompt)
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                log.warning("grader attempt %d failed for qid=%s: %s", attempt + 1, q.qid, last_err)
                if attempt == self.max_retries - 1:
                    self._tick(q.qid, f"failed after {self.max_retries} retries")
                    return EvalResult(
                        qid=q.qid, correct=False, precision=0.0, recall=0.0, f1=0.0,
                        details={"error": f"grader failed: {last_err}"},
                    )
                time.sleep(1 + (2 ** (attempt + random.random())))

        parsed = _parse_json_response(response_text)
        if not parsed:
            self._tick(q.qid, "invalid JSON")
            return EvalResult(
                qid=q.qid, correct=False, precision=0.0, recall=0.0, f1=0.0,
                details={"error": "invalid grader JSON", "raw": response_text[:500]},
            )

        node = parsed.get("Answer Correctness") if isinstance(parsed, dict) else None
        if not isinstance(node, dict):
            self._tick(q.qid, "missing Answer Correctness")
            return EvalResult(
                qid=q.qid, correct=False, precision=0.0, recall=0.0, f1=0.0,
                details={"error": "missing Answer Correctness", "raw": response_text[:500]},
            )

        details = _get_correctness_details(parsed)
        excessive = _get_excessive(parsed)
        if details is None or excessive is None:
            self._tick(q.qid, "malformed grader output")
            return EvalResult(
                qid=q.qid, correct=False, precision=0.0, recall=0.0, f1=0.0,
                details={"error": "malformed grader output", "raw": response_text[:500]},
            )

        ratings = list(details.values())
        tp = sum(1 for r in ratings if r)
        fn = len(ratings) - tp
        fp = len(excessive)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        has_expected = bool(ratings)
        all_expected_correct = (tp == len(ratings)) if has_expected else True
        correct = all_expected_correct and fp == 0
        self._tick(
            q.qid,
            f"{'CORRECT' if correct else 'WRONG'}  P={precision:.2f} R={recall:.2f} F1={f1:.2f}",
        )

        return EvalResult(
            qid=q.qid,
            correct=correct,
            precision=precision,
            recall=recall,
            f1=f1,
            details={
                "explanation": node.get("Explanation", ""),
                "correctness_details": details,
                "excessive_answers": excessive,
                "num_gold": len(ratings),
                "num_correct": tp,
                "num_excessive": fp,
            },
        )

    def _tick(self, qid: str, status: str) -> None:
        with self._counter_lock:
            self._completed += 1
            n = self._completed
            total = self._total
        log.info("  graded [%d/%d] qid=%s %s", n, total, qid, status)

    def evaluate(self, q: BenchmarkQuestion, agent_answer: str) -> EvalResult:
        with self._counter_lock:
            self._total = 1
            self._completed = 0
        return self._grade_one(q, agent_answer)

    def evaluate_batch(
        self, pairs: list[tuple[BenchmarkQuestion, str]]
    ) -> list[EvalResult]:
        if not pairs:
            return []
        with self._counter_lock:
            self._total = len(pairs)
            self._completed = 0
        # Warm up the client on the main thread so all workers share it.
        client = self._get_client()
        log.info("DSQA batch grading: %d pairs via %s", len(pairs), client.name)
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


class DeepSearchQABenchmark:
    name = "deepsearchqa"

    # Sources that publish the benchmark's question/answer pairs. The
    # agent would score artificially high by retrieving these directly,
    # so `search`, `fetch`, and `download` refuse matching URLs during
    # a run. See :mod:`ds.url_blocklist` for pattern semantics.
    blocked_url_patterns = [
        "huggingface.co/datasets/google/deepsearchqa",
        "huggingface.co/datasets/*/deepsearchqa*",
        "huggingface.co/datasets/*/deep-search-qa*",
        "kaggle.com/*deepsearchqa*",
        "kaggle.com/*deep-search-qa*",
        "kaggle.com/competitions/google-deepsearch*",
        "paperswithcode.com/*deepsearchqa*",
        "paperswithcode.com/*deep-search-qa*",
        "github.com/google*/deepsearchqa*",
        "github.com/google*/deep-search-qa*",
        # Web-archive mirrors that could stash any of the above.
        "web.archive.org/*huggingface.co/datasets/google/deepsearchqa*",
        "web.archive.org/*kaggle.com/*deepsearchqa*",
    ]

    def load(
        self,
        *,
        limit: int | None = None,
        qids: list[str] | None = None,
        data_path: str | None = None,
    ) -> list[BenchmarkQuestion]:
        import pandas as pd

        csv_path = get_dsqa_csv(data_path)
        df = pd.read_csv(csv_path)
        qid_set = set(qids) if qids is not None else None
        out: list[BenchmarkQuestion] = []
        for idx, row in df.iterrows():
            qid = str(idx)
            if qid_set is not None and qid not in qid_set:
                continue
            out.append(
                BenchmarkQuestion(
                    qid=qid,
                    question=str(row["problem"]),
                    gold_answers=[str(row["answer"])],
                    extras={
                        "problem_category": str(row.get("problem_category", "")),
                        "answer_type": str(row.get("answer_type", "Single Answer")),
                    },
                )
            )
            if limit is not None and len(out) >= limit:
                break
        return out

    def evaluator(self) -> DeepSearchQAEvaluator:
        return DeepSearchQAEvaluator()


register_benchmark(DeepSearchQABenchmark())
