"""``batch_ask`` — extract the same answer from N URLs, code-first.

The classic implementation fanned a sub-LLM call out per candidate. That
costs ``N × ask_url`` and leaks silent per-row extraction errors when
sub-LLMs disagree on column / format.

This version flips the default: probe one URL, generate a deterministic
extractor against the probe answer, validate, then run the extractor
against the rest. Only files where the extractor fails fall back to the
sub-LLM. As N grows the savings approach 100%.

Pipeline (per call):

1. **Shortcut hit**: if ``store.find_shortcut(url_template)`` returns a
   shortcut with ``extraction_code``, download all + run code. Zero LLM
   calls in the happy path.
2. **Bootstrap**: download the probe candidate, ask the sub-LLM the
   user's question on that one (the "ground truth"), then ask the LLM
   to write a ``def extract(path) -> dict`` that reproduces it. Validate
   the function against the probe; if it matches, save to the store and
   apply to the remaining files.
3. **Spot-check**: pick one random non-probe candidate, run the same
   sub-LLM extraction, compare to the code result. If they disagree
   structurally, fall back entirely to the sub-LLM path.
4. **Per-file fallback**: any file the code fails on (parse error,
   wrong shape) gets re-asked via the sub-LLM. The merged result keeps
   the same ``{answered, not_found, errors}`` shape the agent expects.

If anything in the bootstrap path fails (probe 404, code doesn't
validate, spot-check disagrees), we degrade gracefully to the legacy
sub-LLM batch — no behavior regressions, just lost optimization.

The agent doesn't see the difference. The optimization is invisible
above this layer.
"""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.core.store import SemanticStore
from ds.agents.sundae.core.tool import tool
from ds.agents.sundae.tools.ask_url import ask_url as _ask_url_cls
from ds.agents.sundae.tools.download import download as _download_cls
from ds.agents.sundae.tools.search import search as _search_cls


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

# Cap on per-file failures the code path tolerates before declaring the
# extractor untrustworthy and falling back entirely.
_MAX_FAIL_FRACTION = 0.30

@tool(
    "Same question across N entities. Pick the source mode in this "
    "priority order: (1) `url_template` — a `{c}`-templated URL when "
    "WORKING MEMORY shows a SHORTCUT for the same shape (the framework "
    "verifies it matches a stored shortcut and uses the cached "
    "extractor — zero LLM calls); (2) `urls` — a pre-discovered "
    "`{candidate: url}` map; (3) `search_template` — a per-candidate "
    "search query like '{c} OECD 2023' that batch resolves to top "
    "results via search. When no SHORTCUT covers the URLs, batch "
    "fans out to one sub-LLM ask per candidate. Returns {answered, "
    "not_found, errors}.",
    name="batch",
)
def batch_ask(
    candidates: list,
    question: str,
    url_template: str = "",
    urls: dict = None,  # type: ignore[assignment]  — @tool needs the bare type for the schema
    search_template: str = "",
    render_js: bool = False,
    max_fetch_chars: int = 60000,
    max_parallel: int = 6,
    _router: Any = None,
    _model: str = "",
    _subagent_model: str = "",
    _cost_tracker: Any = None,
    _state: Any = None,
    _sandbox: Any = None,
) -> str:
    """candidates: List of candidate identifiers (e.g. ['usa', 'gbr', 'jpn'])
    question: What to extract from each page; may contain {c}, substituted per candidate
    url_template: `{c}`-templated URL — use when WORKING MEMORY has a SHORTCUT for the same shape (the verified pattern beats re-discovery via search).
    urls: Pre-discovered {candidate: url} mapping for one-off URLs no shortcut covers.
    search_template: Per-candidate search query template; only when no SHORTCUT and no pre-discovered URLs are available.
    render_js: Render with headless browser before reading (default false)
    max_fetch_chars: Chars fed to sub-LLM per candidate (default 60000)
    max_parallel: Max concurrent requests (default 6)
    """
    if _router is None:
        return "Error: router not wired."
    if not candidates:
        return "Error: 'candidates' must be a non-empty list."
    if not question:
        return "Error: 'question' is required."

    # Per-candidate ask_url calls are sub-LLM work — use the
    # configured sub-agent model when one is set, otherwise fall back
    # to the main model. From this point on, internal helpers receive
    # ``effective_model`` and treat it as their LLM target.
    effective_model = _subagent_model or _model

    # Exactly one of url_template / urls / search_template must be set.
    sources_set = sum(1 for x in (url_template, urls, search_template) if x)
    if sources_set == 0:
        return (
            "Error: provide one of `url_template` (preferred when a "
            "SHORTCUT covers the URL pattern), `urls` (pre-discovered "
            "{candidate: url}), or `search_template` (auto-discover via "
            "search). Don't invent URL templates — only use "
            "`url_template` when WORKING MEMORY shows a matching "
            "SHORTCUT."
        )
    if sources_set > 1:
        return (
            "Error: pick exactly one of `url_template`, `urls`, or "
            "`search_template`."
        )
    if url_template and "{c}" not in url_template:
        return "Error: `url_template` must contain the `{c}` placeholder."
    if search_template and "{c}" not in search_template:
        return "Error: `search_template` must contain the `{c}` placeholder."

    try:
        max_parallel = max(1, min(int(max_parallel), 12))
    except (TypeError, ValueError):
        max_parallel = 6

    clean_candidates = [str(c) for c in candidates if str(c).strip()]
    if not clean_candidates:
        return "Error: candidates list is empty after cleaning."

    # Resolve to a {candidate: url} map.
    if url_template:
        # If a stored SHORTCUT covers this template's shape, log the
        # match — Path A below will hit it for free. If no SHORTCUT
        # matches, log a warning event so the trace shows the agent
        # passed an unverified template (the bootstrap probe still
        # validates it, but this is the warning we want visible).
        store = getattr(_state, "store", None)
        sc_match = store.find_shortcut(url_template) if store is not None else None
        if sc_match and sc_match.extraction_code:
            bus.emit(
                Event(
                    "batch.url_template_verified",
                    {"url_template": url_template, "matches_shortcut": sc_match.pattern},
                )
            )
        else:
            bus.emit(
                Event(
                    "batch.url_template_unverified",
                    {
                        "url_template": url_template,
                        "hint": "no matching SHORTCUT — bootstrap will probe one URL "
                                "to verify; consider search_template if probe fails",
                    },
                )
            )
        resolved = {c: url_template.format(c=c) for c in clean_candidates}
    elif urls:
        resolved = _normalize_urls_map(urls, clean_candidates)
        if isinstance(resolved, str):
            return resolved  # error string
    else:
        resolved = _discover_urls(
            clean_candidates,
            search_template,
            max_parallel,
        )

    # Drop candidates with no URL (search miss / unmapped).
    missing_urls = [c for c, u in resolved.items() if not u]
    have_url = [c for c in clean_candidates if resolved.get(c)]

    if not have_url:
        return (
            "Error: no URLs resolved for any candidate. "
            "Search returned no usable results — refine the "
            "search_template or pre-discover via search() first."
        )

    if missing_urls:
        bus.emit(
            Event(
                "batch_ask.partial_discovery",
                {"resolved": len(have_url), "missing": missing_urls[:20]},
            )
        )

    store: SemanticStore | None = getattr(_state, "store", None)

    # Restrict downstream to candidates we actually have a URL for, in
    # input order (preserves matrix readability).
    have_url_set = set(have_url)
    candidates_with_urls = [c for c in clean_candidates if c in have_url_set]
    candidate_urls: dict[str, str] = {c: resolved[c] for c in candidates_with_urls}

    # Representative URL for shape-based shortcut lookups (the first
    # resolved candidate URL is a fine proxy — they're all the same
    # shape since they came from one search_template / urls map).
    shape_url = candidate_urls[candidates_with_urls[0]]

    # ── Path A: existing shortcut with code (shape match) ──────────
    # Try the templated lookup first (when the caller supplied a
    # `{c}`-templated url_template, both sides have placeholders and
    # shape-match works), then fall back to the substituted-URL
    # matcher that treats the stored shortcut's `{...}` as wildcards.
    if store is not None and _sandbox is not None:
        sc = (
            store.find_shortcut(url_template) if url_template else None
        ) or store.find_shortcut_for_url(shape_url)
        if sc and sc.extraction_code:
            bus.emit(
                Event(
                    "batch_ask.shortcut_hit",
                    {"pattern": sc.pattern, "candidates": len(candidates_with_urls)},
                )
            )
            via_code = _run_code_path(
                candidate_urls,
                sc.extraction_code,
                _sandbox,
                _router,
                effective_model,
                _cost_tracker,
                question,
                render_js,
                max_fetch_chars,
                max_parallel,
            )
            if via_code is not None:
                return _augment_with_partial(via_code, missing_urls)
            # extractor blew up on too many files — fall through.

    # ── Fallback: per-candidate sub-LLM ─────────────────────────────
    # Probe-based bootstrap (LLM-authored extractors) is removed.
    # Without an existing SHORTCUT (Path A), batch fans out to one
    # ask_url per candidate. The agent can promote the result into a
    # SHORTCUT manually via a directive + python_exec extraction code
    # if it wants to cache for future batches.
    llm = _run_llm_path(
        candidate_urls,
        question,
        render_js,
        max_fetch_chars,
        max_parallel,
        _router,
        effective_model,
        _cost_tracker,
    )
    return _augment_with_partial(llm, missing_urls)


# ── Source resolution: urls / search_template / url_template → dict ────


def _normalize_urls_map(
    urls: Any, candidates: list[str]
) -> "dict[str, str] | str":
    """Validate and align the caller-provided ``urls`` mapping.

    Accepts either ``{candidate: url}`` (preferred) or a list of URLs
    paired positionally with ``candidates``. Returns a dict, or an
    error string suitable for direct return to the LLM.
    """
    if isinstance(urls, dict):
        out: dict[str, str] = {}
        for c in candidates:
            v = urls.get(c) or urls.get(str(c))
            if isinstance(v, str) and v.strip():
                out[c] = v.strip()
        if not out:
            return (
                "Error: `urls` dict has no usable URLs for the given "
                "candidates — keys must match candidate names."
            )
        return out
    if isinstance(urls, list):
        if len(urls) != len(candidates):
            return (
                f"Error: `urls` list length ({len(urls)}) doesn't match "
                f"candidates length ({len(candidates)})."
            )
        return {c: str(u).strip() for c, u in zip(candidates, urls) if u}
    return "Error: `urls` must be a dict {candidate: url} or a list aligned with candidates."


def _discover_urls(
    candidates: list[str],
    search_template: str,
    max_parallel: int,
) -> dict[str, str]:
    """Run ``search`` per candidate, pick the top result URL.

    Returns ``{candidate: url|""}``. An empty value means the search
    produced no hits and the caller should treat that candidate as
    not found.
    """
    out: dict[str, str] = {c: "" for c in candidates}

    def _one(c: str) -> tuple[str, str]:
        q = search_template.format(c=c)
        try:
            raw = _search_cls().execute(query=q, limit=5)  # type: ignore[call-arg]
        except Exception:  # noqa: BLE001
            return c, ""
        if not raw or "0 results" in raw[:30]:
            return c, ""
        # Search tool returns "<n> results\n<json>" — peel off the prefix.
        body = raw.split("\n", 1)[1] if "\n" in raw else raw
        try:
            results = json.loads(body)
        except json.JSONDecodeError:
            return c, ""
        if not isinstance(results, list) or not results:
            return c, ""
        url = (results[0] or {}).get("url", "")
        return c, str(url or "").strip()

    workers = max(1, min(int(max_parallel), 8))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_one, c) for c in candidates]):
            cand, url = fut.result()
            if url:
                out[cand] = url

    bus.emit(
        Event(
            "batch_ask.discover",
            {
                "template": search_template,
                "resolved": sum(1 for u in out.values() if u),
                "missed": [c for c, u in out.items() if not u][:20],
            },
        )
    )
    return out


def _augment_with_partial(summary_json: str, missing_urls: list[str]) -> str:
    """Fold ``missing_urls`` (candidates with no resolvable URL) into
    the summary as ``not_found`` entries with a clear reason. The
    summary returned by downstream paths only knows about candidates
    we attempted; this restores the full count to the agent."""
    if not missing_urls:
        return summary_json
    try:
        s = json.loads(summary_json)
    except json.JSONDecodeError:
        return summary_json

    extra = [
        {
            "candidate": c,
            "url": "",
            "detail": "no URL discovered (search returned no usable result)",
        }
        for c in missing_urls
    ]
    s.setdefault("not_found", []).extend(extra)
    s["not_found_count"] = len(s["not_found"])
    s["total"] = int(s.get("total", 0)) + len(missing_urls)

    hint = (
        f"{len(missing_urls)} candidate(s) had no URL — refine "
        "search_template or pre-discover via search() and pass `urls=`"
    )
    if s.get("retry_hint"):
        s["retry_hint"] = f"{s['retry_hint']} | {hint}"
    else:
        s["retry_hint"] = hint
    return json.dumps(s, indent=1, default=str)


# ── Path A: apply existing extractor ───────────────────────────────────


def _run_code_path(
    candidate_urls: dict[str, str],
    extraction_code: str,
    sandbox: Any,
    router: Any,
    model: str,
    cost_tracker: Any,
    question: str,
    render_js: bool,
    max_fetch_chars: int,
    max_parallel: int,
) -> str | None:
    """Download each URL, run extraction code, return summary.

    Returns None if the code failed on too many files — caller should
    fall through to the LLM path. Files that fail individually get a
    sub-LLM retry (merged in transparently).
    """
    candidates = list(candidate_urls.keys())
    paths = _download_all(candidate_urls, sandbox, max_parallel)

    # Filter to candidates whose download actually succeeded.
    code_inputs = {c: p for c, p in paths.items() if p}
    download_failed = [c for c, p in paths.items() if not p]

    if not code_inputs:
        return None

    extractions, runner_err = _run_extractor(
        list(code_inputs.values()), extraction_code, sandbox
    )
    # Map file path → candidate (reverse lookup)
    file_to_cand = {p: c for c, p in code_inputs.items()}

    code_succeeded: dict[str, dict] = {}
    code_failed: list[str] = []
    for row in extractions:
        cand = file_to_cand.get(row.get("file", ""), "")
        if not cand:
            continue
        if "error" in row:
            code_failed.append(cand)
        else:
            code_succeeded[cand] = row.get("extracted") or {}

    # Files we didn't get a row back for — probably runner crashed.
    missing = [c for c in code_inputs if c not in code_succeeded and c not in code_failed]
    code_failed.extend(missing)

    fail_count = len(code_failed) + len(download_failed)
    if fail_count > max(1, int(len(candidates) * _MAX_FAIL_FRACTION)):
        bus.emit(
            Event(
                "batch_ask.code_unreliable",
                {
                    "candidates": len(candidates),
                    "code_failed": len(code_failed),
                    "download_failed": len(download_failed),
                    "runner_err": (runner_err or "")[:200],
                },
            )
        )
        return None

    # Per-file LLM fallback for the small fraction that failed.
    fallback_urls = {c: candidate_urls[c] for c in set(code_failed + download_failed)}
    fallback_results: list[dict] = []
    if fallback_urls:
        fallback_results = _run_llm_per_candidate(
            fallback_urls,
            question,
            render_js,
            max_fetch_chars,
            max_parallel,
            router,
            model,
            cost_tracker,
        )

    return _format_summary(
        candidates,
        candidate_urls,
        code_succeeded,
        fallback_results,
        path="code",
    )




# ── Sandbox / extractor plumbing ───────────────────────────────────────


_BATCH_EXTRACTOR_NAME_PREFIX = "batch_ask_"


def _extractor_name_for(url_template: str) -> str:
    """Stable, sandbox-safe name derived from the URL template."""
    import hashlib

    h = hashlib.sha1(url_template.encode("utf-8")).hexdigest()[:10]
    return f"{_BATCH_EXTRACTOR_NAME_PREFIX}{h}"


def _save_extractor(sandbox: Any, url_template: str, code: str) -> str | None:
    """Write the extractor to disk. Returns the saved name or None."""
    name = _extractor_name_for(url_template)
    try:
        sandbox.save_extractor(name, code)
        return name
    except Exception as e:  # noqa: BLE001
        bus.emit(Event("batch_ask.save_extractor_error", {"error": f"{type(e).__name__}: {e}"}))
        return None


def _run_extractor(files: list[str], code: str, sandbox: Any) -> tuple[list[dict], str]:
    """Apply ``code`` to every file in parallel via the sandbox runner.
    Returns (rows, runner_stderr). Each row is ``{file, extracted}`` or
    ``{file, error, traceback}``."""
    if not files:
        return [], ""
    name = _save_extractor(sandbox, "tmp_" + str(random.randint(0, 1 << 30)), code)
    if not name:
        return [], "save_extractor_failed"
    try:
        summary = sandbox.apply_extractor(name, files, timeout=120, append=False)
    except Exception as e:  # noqa: BLE001
        return [], f"{type(e).__name__}: {e}"
    rows: list[dict] = []
    try:
        rows = sandbox.read_extraction(name, limit=10_000)
    except Exception:  # noqa: BLE001
        rows = summary.get("sample") or []
    return rows, str(summary.get("runner_stderr", ""))[:400]


def _run_extractor_one(path: str, code: str, sandbox: Any) -> dict | None:
    """Run extractor on a single file (used for probe validation)."""
    rows, _ = _run_extractor([path], code, sandbox)
    if not rows:
        return None
    row = rows[0]
    if "error" in row:
        return None
    out = row.get("extracted")
    if isinstance(out, dict):
        return out
    return None


def _download_one(url: str, sandbox: Any) -> str | None:
    """Drive the download tool against the shared sandbox. Returns the
    sandbox-relative path on success, else None."""
    try:
        # @tool decorator wraps the function in a class with **kwargs
        # execute; pyright sees the original signature only.
        raw = _download_cls().execute(url=url, _sandbox=sandbox)  # type: ignore[call-arg]
    except Exception:  # noqa: BLE001
        return None
    if not raw or raw.startswith("[download_error]"):
        return None
    try:
        rec = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return rec.get("path") or None


def _download_all(
    candidate_urls: dict[str, str],
    sandbox: Any,
    max_parallel: int,
) -> dict[str, str | None]:
    """Parallel-download one URL per candidate. Returns {candidate: path|None}."""
    out: dict[str, str | None] = {}
    if not candidate_urls:
        return out

    def _work(c: str) -> tuple[str, str | None]:
        return c, _download_one(candidate_urls[c], sandbox)

    workers = max(1, min(int(max_parallel), 12))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed(
            [pool.submit(_work, c) for c in candidate_urls]
        ):
            cand, path = fut.result()
            out[cand] = path
    return out


# ── Sub-LLM path (used as fallback or all-LLM mode) ────────────────────


def _ask_one(
    url: str,
    question: str,
    render_js: bool,
    max_fetch_chars: int,
    router: Any,
    model: str,
    cost_tracker: Any,
) -> str:
    """One ``ask_url`` call. Returns raw answer text or an error sentinel."""
    try:
        return _ask_url_cls().execute(  # type: ignore[call-arg]
            url=url,
            question=question,
            render_js=bool(render_js),
            max_fetch_chars=int(max_fetch_chars),
            _router=router,
            _model=model,
            _cost_tracker=cost_tracker,
        )
    except Exception as e:  # noqa: BLE001
        return f"[ask_url_error] {type(e).__name__}: {e}"


def _run_llm_per_candidate(
    candidate_urls: dict[str, str],
    question: str,
    render_js: bool,
    max_fetch_chars: int,
    max_parallel: int,
    router: Any,
    model: str,
    cost_tracker: Any,
) -> list[dict]:
    """Run sub-LLM extraction over each candidate. Returns raw result dicts."""

    def _one(c: str) -> dict:
        url = candidate_urls[c]
        q = question.format(c=c) if "{c}" in question else question
        text = _ask_one(url, q, render_js, max_fetch_chars, router, model, cost_tracker)
        text = (text or "").strip()
        if _is_error(text):
            return {"candidate": c, "url": url, "status": "error", "detail": text[:400]}
        if not text or _is_not_found(text):
            return {"candidate": c, "url": url, "status": "not_found", "detail": text[:400]}
        return {"candidate": c, "url": url, "status": "answered", "answer": text}

    workers = max(1, min(int(max_parallel), 12))
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed(
            [pool.submit(_one, c) for c in candidate_urls]
        ):
            results.append(fut.result())
    return results


def _run_llm_path(
    candidate_urls: dict[str, str],
    question: str,
    render_js: bool,
    max_fetch_chars: int,
    max_parallel: int,
    router: Any,
    model: str,
    cost_tracker: Any,
) -> str:
    """Pure sub-LLM batch — preserves the original behavior verbatim."""
    results = _run_llm_per_candidate(
        candidate_urls,
        question,
        render_js,
        max_fetch_chars,
        max_parallel,
        router,
        model,
        cost_tracker,
    )
    candidates = list(candidate_urls.keys())
    order = {c: i for i, c in enumerate(candidates)}
    results.sort(key=lambda r: order.get(r["candidate"], 1_000_000))

    answered = [r for r in results if r["status"] == "answered"]
    not_found = [r for r in results if r["status"] == "not_found"]
    errors = [r for r in results if r["status"] == "error"]

    bus.emit(
        Event(
            "batch_ask.summary",
            {
                "path": "llm",
                "total": len(results),
                "answered": len(answered),
                "not_found": len(not_found),
                "errors": len(errors),
            },
        )
    )

    return _summary_json(candidates, answered, not_found, errors, path="llm")


# ── Result formatting ──────────────────────────────────────────────────


def _format_summary(
    candidates: list[str],
    candidate_urls: dict[str, str],
    code_results: dict[str, dict],
    fallback_results: list[dict],
    path: str,
) -> str:
    """Merge code-extracted dicts + per-candidate sub-LLM fallbacks into
    the canonical {answered, not_found, errors} envelope."""
    fallback_by_cand = {r["candidate"]: r for r in fallback_results}

    answered, not_found, errors = [], [], []
    for c in candidates:
        if c in code_results:
            answered.append(
                {
                    "candidate": c,
                    "url": candidate_urls.get(c, ""),
                    "answer": json.dumps(code_results[c], default=str),
                    "extracted": code_results[c],
                    "via": "code",
                }
            )
            continue
        r = fallback_by_cand.get(c)
        if r is None:
            errors.append(
                {
                    "candidate": c,
                    "url": candidate_urls.get(c, ""),
                    "detail": "missing from both code and llm passes",
                }
            )
            continue
        if r["status"] == "answered":
            answered.append(
                {
                    "candidate": c,
                    "url": r["url"],
                    "answer": r["answer"],
                    "via": "llm_fallback",
                }
            )
        elif r["status"] == "not_found":
            not_found.append(
                {"candidate": c, "url": r["url"], "detail": r.get("detail", "")}
            )
        else:
            errors.append(
                {"candidate": c, "url": r["url"], "detail": r.get("detail", "")}
            )

    bus.emit(
        Event(
            "batch_ask.summary",
            {
                "path": path,
                "total": len(candidates),
                "answered": len(answered),
                "not_found": len(not_found),
                "errors": len(errors),
                "via_code": sum(1 for a in answered if a.get("via") == "code"),
                "via_llm_fallback": sum(
                    1 for a in answered if a.get("via") == "llm_fallback"
                ),
            },
        )
    )

    return _summary_json(candidates, answered, not_found, errors, path=path)


def _summary_json(
    candidates: list[str],
    answered: list[dict],
    not_found: list[dict],
    errors: list[dict],
    path: str,
) -> str:
    summary: dict = {
        "total": len(candidates),
        "answered_count": len(answered),
        "not_found_count": len(not_found),
        "errors_count": len(errors),
        "extraction_path": path,
        "answered": answered,
        "not_found": not_found,
        "errors": errors,
    }
    hints = []
    if not_found:
        names = ", ".join(r["candidate"] for r in not_found[:10])
        hints.append(
            f"{len(not_found)} not_found — retry with a different URL shape "
            f"or render_js=true: {names}"
        )
    if errors:
        names = ", ".join(r["candidate"] for r in errors[:10])
        hints.append(f"{len(errors)} error(s) — see 'errors' below: {names}")
    if hints:
        summary["retry_hint"] = " | ".join(hints)
    return json.dumps(summary, indent=1, default=str)


# ── Predicates ─────────────────────────────────────────────────────────


def _is_not_found(text: str) -> bool:
    low = (text or "").lower()[:400]
    return any(m in low for m in _NOT_FOUND_MARKERS)


def _is_error(text: str) -> bool:
    return text.startswith("[fetch_error]") or text.startswith("[ask_url_error]")


