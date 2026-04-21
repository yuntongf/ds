"""Query rewriter — generate N equivalent phrasings of a question.

Single LLM call returns a JSON list of rewrites. The original question
is always the first entry so actor #0 runs on the exact input,
guaranteeing at least one faithful run even if the rewriter
paraphrases poorly.
"""

from __future__ import annotations

import json
import re
from typing import Any

SYSTEM_PROMPT = """\
You paraphrase research questions for an ensemble of retrieval agents.

Given one question, produce N semantically-equivalent rewrites. Each
rewrite must:
- Preserve every entity, number, date, constraint, and exclusion.
- Require the exact same factual answer as the original.
- Differ only in phrasing, word order, or decomposition into sub-asks.
- Not add or drop conditions; not relax comparisons; not change units.

Return ONLY a JSON array of strings. No preamble, no commentary.
"""


def _extract_json_array(text: str) -> list[str]:
    """Best-effort pull of a JSON array of strings from ``text``.

    The model is asked for a raw array, but some providers wrap it in
    ```json fences``` or add stray prose. Strip the fences and locate
    the first top-level ``[ ... ]`` block before parsing.
    """
    if not text:
        return []
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end < start:
        return []
    try:
        arr = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return []
    return [str(x).strip() for x in arr if str(x).strip()]


def rewrite_query(
    *,
    question: str,
    n: int,
    router: Any,
    model: str,
    cost_tracker: Any = None,
    emit_event: Any = None,
) -> list[str]:
    """Return a list of ``n`` queries: the original plus ``n-1`` rewrites.

    The original is always first; if the rewriter produces fewer than
    ``n-1`` new entries (bad JSON, dupes, etc.), the original is
    repeated to fill — better than failing the run over a paraphrase
    glitch.
    """
    n = max(1, int(n))
    if n == 1:
        return [question]

    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Produce exactly {n - 1} rewrites as a JSON array of strings."
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    rewrites: list[str] = []
    try:
        resp = router.completion(
            model=model,
            messages=messages,
            timeout=60,
            stream=False,
        )
        if cost_tracker is not None:
            info = cost_tracker.record(resp, model)
            if emit_event is not None:
                emit_event("rewriter", info)
        text = resp.choices[0].message.content or ""
        rewrites = _extract_json_array(text)
    except Exception:  # noqa: BLE001
        rewrites = []

    seen = {question.strip().lower()}
    unique: list[str] = [question]
    for r in rewrites:
        key = r.strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(r)
        if len(unique) >= n:
            break
    while len(unique) < n:
        unique.append(question)
    return unique[:n]
