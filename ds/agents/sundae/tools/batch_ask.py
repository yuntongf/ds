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

# Minimum batch size before probe-first kicks in. For 1-2 candidates,
# probe-first is pure overhead (the whole batch finishes in one round
# anyway, and the probe's latency can't be amortized).
_PROBE_MIN_BATCH = 3


def _diagnose_systemic_failure(probe_result: dict) -> str | None:
    """Classify a probe result — return a reason string if the failure
    is systemic (would fail for ALL candidates), else None.

    Systemic: URL template wrong, site auth-walled, skeleton/SPA on
    a template that doesn't include render_js. These recur identically
    for every candidate, so running the rest is wasted work.

    NOT systemic: per-candidate "not found" (legitimate data variation),
    transient timeouts (may work on retry), one-off LLM errors.
    """
    status = probe_result.get("status")
    detail = str(probe_result.get("detail", "") or "")
    low = detail.lower()

    if status == "error":
        # URL-template-level failures surface as [fetch_error] with HTTP codes.
        if "http 404" in low or "http 410" in low:
            return "url_template_wrong — the first candidate's URL 404'd; the template probably doesn't match the site's actual path structure"
        if "http 403" in low or "http 401" in low:
            return "access_blocked — the site rejected the request (403/401); try render_js=true or a different domain"
        if "http 429" in low:
            return "rate_limited — the site is throttling requests; pause or switch source"
        if "skeleton_page" in low or "skeleton_page" in low.replace(" ", "_"):
            return "skeleton_page — the URL returns a JS shell, not data; re-run with render_js=true"
        # Everything else (timeouts, ask_url_error, transient) is NOT systemic
        return None

    # "not found" on a single candidate is PER-CANDIDATE data, not a
    # template issue. Don't abort — other candidates may have data.
    return None


@tool(
    "For each candidate, fetch a templated URL and ask the same question. "
    "Returns {answered, not_found, errors} — a structured completion report "
    "so you can see exactly which candidates still need work. Use this for "
    "list-of-entities questions instead of hand-rolled parallel ask_url "
    "batches — it enforces the 'retry not_found before proceeding' rule at "
    "the tool layer. URL template and question may both contain the `{c}` "
    "placeholder; it will be substituted with each candidate. "
    "For batches of 3+ candidates, probes the first candidate first; "
    "aborts the batch if the probe reveals a SYSTEMIC failure (404, 403, "
    "skeleton page) that would affect all candidates — saving N-1 wasted "
    "fetches. Pass `skip_probe=true` to bypass this when you already "
    "know the template works.",
    scope="retrieval",
)
def batch_ask(
    candidates: list,
    url_template: str,
    question: str,
    render_js: bool = False,
    max_fetch_chars: int = 60000,
    max_parallel: int = 6,
    skip_probe: bool = False,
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
    skip_probe: Skip the first-candidate probe (default false — probe for batches >=3)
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

    # Probe-first optimization: for batches of 3+ candidates, run the
    # first one alone and inspect its failure type. A 404, 403, or
    # skeleton-page result means the URL template is wrong for EVERY
    # candidate — abort rather than burning N-1 redundant fetches and
    # N-1 slots of context. Per-candidate "not found" or transient
    # errors do NOT abort; those are legitimate batch variance.
    probe_enabled = (not skip_probe) and len(clean_candidates) >= _PROBE_MIN_BATCH
    if probe_enabled:
        probe_candidate = clean_candidates[0]
        remaining = clean_candidates[1:]

        bus.emit(Event(
            "batch_ask.probe",
            {"candidate": probe_candidate, "remaining": len(remaining)},
        ))
        probe_result = _one(probe_candidate)
        results.append(probe_result)

        abort_reason = _diagnose_systemic_failure(probe_result)
        if abort_reason:
            bus.emit(Event(
                "batch_ask.aborted",
                {
                    "probe_candidate": probe_candidate,
                    "reason": abort_reason,
                    "remaining": len(remaining),
                },
            ))
            return json.dumps({
                "aborted": True,
                "reason": abort_reason,
                "probed_candidate": probe_candidate,
                "probe_result": probe_result,
                "remaining_candidates": remaining,
                "total": len(clean_candidates),
                "hint": (
                    "The first candidate's fetch failed with a systemic "
                    "error that would likely affect every other candidate. "
                    "Skipped the remaining " + str(len(remaining)) + " fetch(es). "
                    "Fix the URL template, enable render_js=true, or try "
                    "a different source, then re-run batch_ask."
                ),
            }, indent=1, default=str)

        # Probe OK — run the rest in parallel.
        if remaining:
            with ThreadPoolExecutor(max_workers=max_parallel) as pool:
                futures = {pool.submit(_one, c): c for c in remaining}
                for fut in as_completed(futures):
                    results.append(fut.result())
    else:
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
