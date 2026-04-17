"""``batch_ask`` — ask the same question about N candidates, enforce completion.

Parallel ``ask_url`` fan-outs silently drop candidates whose pages
returned "not found" — the parent agent sees 5 good answers and 1
empty and moves on, treating "unverified" as "failed". That's the
single biggest failure mode on list-of-entities questions.

``batch_ask`` closes that gap by making the completion picture
structured and explicit. It:

1. Expands ``url_template`` for each candidate (supports ``{c}``
   placeholder).
2. Expands ``question`` the same way if it contains ``{c}``.
3. Runs each (url, question) pair through the same code path as
   ``ask_url`` — in parallel, with cost tracking.
4. Bucketizes results into ``answered`` / ``not_found`` / ``errors``.
5. Returns a compact JSON summary listing exactly which candidates
   still need work. The parent agent must retry the ``not_found``
   and ``errors`` lists before using the ``answered`` results.

The parent's fan-out discipline becomes a mechanical step, not an
act of memory.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.core.tool import tool
from ds.agents.sundae.tools.ask_url import ask_url as _ask_url_cls


_NOT_FOUND_MARKERS = (
    "not found",
    "does not contain",
    "no data",
    "no answer",
    "cannot determine",
    "could not find",
    "couldn't find",
    "unable to find",
    "the document does not",
    "the document text",
)


@tool(
    "For each candidate, fetch a templated URL and ask the same question. "
    "Returns {answered, not_found, errors} — a structured completion report "
    "so you can see exactly which candidates still need work. Use this for "
    "list-of-entities questions instead of hand-rolled parallel ask_url "
    "batches — it enforces the 'retry not_found before proceeding' rule at "
    "the tool layer. URL template and question may both contain the `{c}` "
    "placeholder; it will be substituted with each candidate."
)
def batch_ask(
    candidates: list,
    url_template: str,
    question: str,
    render_js: bool = False,
    max_fetch_chars: int = 60000,
    max_parallel: int = 6,
    _router: Any = None,
    _model: str = "",
    _cost_tracker: Any = None,
) -> str:
    """candidates: List of candidate identifiers (e.g. ['usa', 'gbr', 'jpn'])
    url_template: URL with {c} placeholder, e.g. 'https://ocindex.net/country/{c}'
    question: Question for each candidate; may contain {c}, which gets substituted
    render_js: Render with headless browser before reading (default false)
    max_fetch_chars: Chars fed to sub-LLM per candidate (default 60000)
    max_parallel: Max concurrent requests (default 6)
    """
    if _router is None:
        return "Error: router not wired."
    if not candidates:
        return "Error: 'candidates' must be a non-empty list."
    if not url_template or "{c}" not in url_template:
        return "Error: 'url_template' must contain the '{c}' placeholder."
    if not question:
        return "Error: 'question' is required."
    try:
        max_parallel = max(1, min(int(max_parallel), 12))
    except (TypeError, ValueError):
        max_parallel = 6

    clean_candidates = [str(c) for c in candidates if str(c).strip()]
    if not clean_candidates:
        return "Error: candidates list is empty after cleaning."

    # Pre-instantiate the ask_url tool class to reuse its executor.
    ask_tool = _ask_url_cls()

    def _one(c: str) -> dict:
        url = url_template.format(c=c)
        q = question.format(c=c) if "{c}" in question else question
        try:
            raw = ask_tool.execute(
                url=url,
                question=q,
                render_js=bool(render_js),
                max_fetch_chars=int(max_fetch_chars),
                _router=_router,
                _model=_model,
                _cost_tracker=_cost_tracker,
            )
        except Exception as e:  # noqa: BLE001
            return {"candidate": c, "url": url, "status": "error",
                    "detail": f"{type(e).__name__}: {e}"}
        text = (raw or "").strip()
        low = text.lower()
        if text.startswith("[fetch_error]") or text.startswith("[ask_url_error]"):
            return {"candidate": c, "url": url, "status": "error", "detail": text[:400]}
        if not text or any(m in low[:400] for m in _NOT_FOUND_MARKERS):
            return {"candidate": c, "url": url, "status": "not_found", "detail": text[:400]}
        return {"candidate": c, "url": url, "status": "answered", "answer": text}

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max_parallel) as pool:
        futures = {pool.submit(_one, c): c for c in clean_candidates}
        for fut in as_completed(futures):
            results.append(fut.result())

    # Preserve input order for readability
    order = {c: i for i, c in enumerate(clean_candidates)}
    results.sort(key=lambda r: order.get(r["candidate"], 1_000_000))

    answered = [r for r in results if r["status"] == "answered"]
    not_found = [r for r in results if r["status"] == "not_found"]
    errors = [r for r in results if r["status"] == "error"]

    bus.emit(
        Event(
            "batch_ask.summary",
            {
                "total": len(results),
                "answered": len(answered),
                "not_found": len(not_found),
                "errors": len(errors),
            },
        )
    )

    summary = {
        "total": len(results),
        "answered_count": len(answered),
        "not_found_count": len(not_found),
        "errors_count": len(errors),
        "answered": [
            {"candidate": r["candidate"], "url": r["url"], "answer": r["answer"]}
            for r in answered
        ],
        "not_found": [
            {"candidate": r["candidate"], "url": r["url"], "detail": r["detail"]}
            for r in not_found
        ],
        "errors": [
            {"candidate": r["candidate"], "url": r["url"], "detail": r["detail"]}
            for r in errors
        ],
    }

    hint_parts = []
    if not_found:
        names = ", ".join(r["candidate"] for r in not_found[:10])
        hint_parts.append(
            f"{len(not_found)} not_found candidate(s) — retry these with a "
            f"different URL shape or render_js=true: {names}"
        )
    if errors:
        names = ", ".join(r["candidate"] for r in errors[:10])
        hint_parts.append(
            f"{len(errors)} error(s) — check the 'errors' list below: {names}"
        )
    if hint_parts:
        summary["retry_hint"] = " | ".join(hint_parts)

    return json.dumps(summary, indent=1, default=str)
