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
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.core.store import SemanticStore, Shortcut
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

# Fall through to all-LLM below this — bootstrap (probe + code-gen +
# spot-check ≈ 3 LLM calls) only pays off once the per-candidate cost
# would have been higher.
_MIN_BOOTSTRAP_N = 4

# Cap on per-file failures the code path tolerates before declaring the
# extractor untrustworthy and falling back entirely.
_MAX_FAIL_FRACTION = 0.30

@tool(
    "Same question across N entities. Pick ONE source mode: `urls` — "
    "pre-discovered {candidate: url} map (preferred); or "
    "`search_template` — a per-candidate search query like "
    "'{c} OECD foreign-born 2023' that batch resolves to top results "
    "via search. Never invent URL templates — discover them. Probes "
    "one file via fetch (so PDFs, SPAs, JSON are auto-routed), has "
    "the LLM author a Python extractor that reproduces the probe "
    "answer, validates, applies to the rest, spot-checks. Caches the "
    "extractor as a SHORTCUT so future batches on the same shape "
    "cost zero LLM calls. Returns {answered, not_found, errors}.",
    name="batch",
)
def batch_ask(
    candidates: list,
    question: str,
    urls: dict = None,  # type: ignore[assignment]  — @tool needs the bare type for the schema
    search_template: str = "",
    render_js: bool = False,
    max_fetch_chars: int = 60000,
    max_parallel: int = 6,
    _router: Any = None,
    _model: str = "",
    _cost_tracker: Any = None,
    _state: Any = None,
    _sandbox: Any = None,
) -> str:
    """candidates: List of candidate identifiers (e.g. ['usa', 'gbr', 'jpn'])
    question: What to extract from each page; may contain {c}, substituted per candidate
    urls: Pre-discovered {candidate: url} mapping. Preferred — discover URLs via search first.
    search_template: Per-candidate search query template (e.g. '{c} OECD foreign-born 2023'); batch runs search per candidate and uses the top result.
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

    # Exactly one of urls / search_template must be set.
    sources_set = sum(1 for x in (urls, search_template) if x)
    if sources_set == 0:
        return (
            "Error: provide one of `urls` (pre-discovered "
            "{candidate: url}) or `search_template` (auto-discover via "
            "search). Don't guess URL templates."
        )
    if sources_set > 1:
        return "Error: pick exactly one of `urls` or `search_template`."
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
    if urls:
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
    if store is not None and _sandbox is not None:
        sc = store.find_shortcut(shape_url)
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
                _model,
                _cost_tracker,
                question,
                render_js,
                max_fetch_chars,
                max_parallel,
            )
            if via_code is not None:
                return _augment_with_partial(via_code, missing_urls)
            # extractor blew up on too many files — fall through.

    # ── Path B/C: bootstrap if it's worth it ───────────────────────
    if (
        store is not None
        and _sandbox is not None
        and len(candidates_with_urls) >= _MIN_BOOTSTRAP_N
    ):
        bootstrapped = _bootstrap_and_apply(
            candidate_urls,
            question,
            render_js,
            max_fetch_chars,
            max_parallel,
            store,
            _sandbox,
            _router,
            _model,
            _cost_tracker,
        )
        if bootstrapped is not None:
            return _augment_with_partial(bootstrapped, missing_urls)

    # ── Fallback: legacy per-candidate sub-LLM ─────────────────────
    llm = _run_llm_path(
        candidate_urls,
        question,
        render_js,
        max_fetch_chars,
        max_parallel,
        _router,
        _model,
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


def _derive_template_from_urls(candidate_urls: dict[str, str]) -> str:
    """Best-effort: synthesize a ``{c}``-templated URL from the map.

    For each pair, replace the candidate name (case-insensitive) in
    the URL with ``{c}``. If every URL collapses to the same template,
    return it — that's a callable shortcut pattern. Otherwise return
    the first URL as a non-callable shape proxy (still useful for
    domain-based matching)."""
    if not candidate_urls:
        return ""
    templates: list[str] = []
    for c, u in candidate_urls.items():
        if not c or not u:
            continue
        if c.lower() in u.lower():
            t = re.sub(re.escape(c), "{c}", u, flags=re.IGNORECASE)
            templates.append(t)
    if templates and all(t == templates[0] for t in templates):
        return templates[0]
    return next(iter(candidate_urls.values()))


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


# ── Path B/C: bootstrap + apply ────────────────────────────────────────


def _bootstrap_and_apply(
    candidate_urls: dict[str, str],
    question: str,
    render_js: bool,
    max_fetch_chars: int,
    max_parallel: int,
    store: SemanticStore,
    sandbox: Any,
    router: Any,
    model: str,
    cost_tracker: Any,
) -> str | None:
    """Probe one candidate, write an extractor against its sub-LLM
    answer, validate, apply to the rest. Returns None on failure to let
    caller fall back to the all-LLM path."""
    candidates = list(candidate_urls.keys())
    probe = candidates[0]
    remaining_urls = {c: candidate_urls[c] for c in candidates[1:]}

    # 1. Download + sub-LLM-extract the probe (the ground truth)
    probe_url = candidate_urls[probe]
    probe_path = _download_one(probe_url, sandbox)
    if not probe_path:
        bus.emit(Event("batch_ask.bootstrap_skip", {"reason": "probe_download_failed"}))
        return None

    probe_q = question.format(c=probe) if "{c}" in question else question
    probe_answer = _ask_one(
        probe_url, probe_q, render_js, max_fetch_chars, router, model, cost_tracker
    )
    if not probe_answer or _is_not_found(probe_answer) or _is_error(probe_answer):
        bus.emit(
            Event(
                "batch_ask.bootstrap_skip",
                {"reason": "probe_ask_failed", "candidate": probe},
            )
        )
        return None

    # 2. Read raw text from the probe file (caps to 3K chars for prompt)
    sample_text = _read_sample_text(probe_path, sandbox)
    if not sample_text:
        return None

    # 3. Have the LLM author an extractor that reproduces probe_answer
    extraction_code = _generate_extractor(
        sample_text=sample_text,
        known_answer=probe_answer,
        question=probe_q,
        file_suffix=Path(probe_path).suffix,
        router=router,
        model=model,
        cost_tracker=cost_tracker,
    )
    if not extraction_code:
        bus.emit(Event("batch_ask.bootstrap_skip", {"reason": "code_gen_failed"}))
        return None

    # 4. Validate: extractor on probe must look structurally compatible
    probe_extracted = _run_extractor_one(probe_path, extraction_code, sandbox)
    if probe_extracted is None or not _looks_compatible(probe_extracted, probe_answer):
        bus.emit(
            Event(
                "batch_ask.bootstrap_skip",
                {
                    "reason": "code_validation_failed",
                    "extracted": str(probe_extracted)[:200],
                },
            )
        )
        return None

    # Derive a `{c}`-templated pattern from the resolved URLs so the
    # saved shortcut is callable on future batches.
    shortcut_pattern = _derive_template_from_urls(candidate_urls)

    bus.emit(
        Event(
            "batch_ask.bootstrap_ok",
            {
                "pattern": shortcut_pattern,
                "yields": list(probe_extracted.keys()),
                "candidates": len(candidates),
            },
        )
    )

    # 5. Apply code to remaining candidates
    paths_for_remaining = _download_all(remaining_urls, sandbox, max_parallel)
    code_inputs = {c: p for c, p in paths_for_remaining.items() if p}
    download_failed = [c for c, p in paths_for_remaining.items() if not p]

    extractions, _ = _run_extractor(
        list(code_inputs.values()), extraction_code, sandbox
    )
    file_to_cand = {p: c for c, p in code_inputs.items()}

    code_succeeded: dict[str, dict] = {probe: probe_extracted}
    code_failed: list[str] = []
    for row in extractions:
        cand = file_to_cand.get(row.get("file", ""), "")
        if not cand:
            continue
        if "error" in row:
            code_failed.append(cand)
        else:
            code_succeeded[cand] = row.get("extracted") or {}
    missing = [c for c in code_inputs if c not in code_succeeded and c not in code_failed]
    code_failed.extend(missing)

    # 6. Spot-check: re-ask one random non-probe via sub-LLM
    spot_targets = [c for c in remaining_urls if c in code_succeeded]
    if spot_targets:
        spot = random.choice(spot_targets)
        spot_url = candidate_urls[spot]
        spot_q = question.format(c=spot) if "{c}" in question else question
        spot_answer = _ask_one(
            spot_url, spot_q, render_js, max_fetch_chars, router, model, cost_tracker
        )
        if (
            spot_answer
            and not _is_not_found(spot_answer)
            and not _is_error(spot_answer)
            and not _looks_compatible(code_succeeded[spot], spot_answer)
        ):
            bus.emit(
                Event(
                    "batch_ask.spot_check_failed",
                    {
                        "candidate": spot,
                        "code": json.dumps(code_succeeded[spot])[:200],
                        "llm": (spot_answer or "")[:200],
                    },
                )
            )
            return None

    # 7. Save shortcut for future batches on this pattern
    if shortcut_pattern:
        _persist_shortcut(store, shortcut_pattern, probe_extracted, extraction_code, probe)

    # 8. Per-file LLM fallback for the small fraction code missed
    fallback_urls = {
        c: candidate_urls[c] for c in set(code_failed + download_failed)
    }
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
        path="bootstrap",
    )


def _persist_shortcut(
    store: SemanticStore,
    url_template: str,
    probe_extracted: dict,
    extraction_code: str,
    probe: str,
) -> None:
    """Update or insert the shortcut so the next batch on this pattern
    skips the bootstrap step entirely."""
    sc = store.find_shortcut(url_template)
    if sc is None:
        sc = Shortcut(
            pattern=url_template,
            yields=[str(k) for k in probe_extracted.keys()],
            extraction_code=extraction_code,
            verified_on=[probe],
        )
        store.shortcuts.append(sc)
    else:
        sc.extraction_code = extraction_code
        for k in probe_extracted.keys():
            if str(k) not in sc.yields:
                sc.yields.append(str(k))
        if probe not in sc.verified_on:
            sc.verified_on.append(probe)


# ── Code generation ────────────────────────────────────────────────────


_EXTRACTION_SYSTEM = (
    "You write deterministic Python extractors that reproduce a known "
    "answer from raw file text. Output ONLY a single Python function — "
    "no prose, no test calls, no markdown fences. The function must be "
    "called `extract`, take one positional argument `path: str`, and "
    "return a dict with the same keys as the known answer."
)


def _generate_extractor(
    *,
    sample_text: str,
    known_answer: str,
    question: str,
    file_suffix: str,
    router: Any,
    model: str,
    cost_tracker: Any,
) -> str | None:
    """Ask the LLM to author a ``def extract(path) -> dict`` that
    reproduces ``known_answer`` against the sample text. Returns
    cleaned source on success, else None."""
    suffix = (file_suffix or "").lower()
    reader_hint = {
        ".pdf": "Use pypdf.PdfReader to read the PDF, then concatenate page text.",
        ".html": "Use bs4.BeautifulSoup(open(path).read(), 'html.parser').",
        ".htm": "Use bs4.BeautifulSoup(open(path).read(), 'html.parser').",
        ".json": "Use json.load(open(path)).",
        ".csv": "Use csv.DictReader on open(path).",
    }.get(suffix, "Open with open(path, 'rb').read() and decode as needed.")

    user_prompt = f"""Write a Python function `def extract(path: str) -> dict`.

It extracts the answer to this question from a {suffix or "(unknown type)"} file:
"{question}"

Sample text from one such file (first chars):
---
{sample_text[:3000]}
---

The CORRECT answer for this file is:
{known_answer.strip()[:600]}

Requirements:
- Function signature: def extract(path: str) -> dict
- Return a dict whose keys describe the extracted fields and whose
  values reproduce the answer above.
- Be robust to small format variations across sibling files (extra
  whitespace, spaced decimals like "7. 3 8" → 7.38, optional
  thousands separators, line breaks within a value).
- Put any imports at the TOP of the function body (so the function is
  self-contained when loaded by importlib).
- Reading hint: {reader_hint}
- Do NOT include test code, prints, or example calls.
- Do NOT wrap output in markdown fences."""

    try:
        resp = router.completion(
            model=model or "auto",
            messages=[
                {"role": "system", "content": _EXTRACTION_SYSTEM},
                {"role": "user", "content": user_prompt},
            ],
            stream=False,
            max_tokens=900,
            temperature=0.0,
            timeout=120,
        )
        raw = (resp.choices[0].message.content or "").strip()
    except Exception as e:  # noqa: BLE001
        bus.emit(Event("batch_ask.codegen_error", {"error": f"{type(e).__name__}: {e}"}))
        return None

    if cost_tracker is not None:
        try:
            info = cost_tracker.record(resp, model or "auto")
            info["caller"] = "batch_ask.codegen"
            bus.emit(Event("llm.call", info))
        except Exception:  # noqa: BLE001
            pass

    code = _strip_code_fences(raw)
    if "def extract" not in code:
        return None
    return code


def _strip_code_fences(text: str) -> str:
    """Pull a Python code block out of fenced markdown if present."""
    m = re.search(r"```(?:python|py)?\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    return text.strip()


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


def _read_sample_text(path: str, sandbox: Any, max_chars: int = 3000) -> str:
    """Pull plain text out of a sandbox file for the codegen prompt."""
    suffix = Path(path).suffix.lower()
    code = ""
    if suffix == ".pdf":
        code = (
            "from pypdf import PdfReader\n"
            f"r = PdfReader({path!r})\n"
            "out = []\n"
            "for p in r.pages[:6]:\n"
            "    try: out.append(p.extract_text() or '')\n"
            "    except Exception: pass\n"
            f"print('\\n'.join(out)[:{max_chars}])\n"
        )
    elif suffix in (".html", ".htm"):
        code = (
            "from bs4 import BeautifulSoup\n"
            f"raw = open({path!r}, 'rb').read().decode('utf-8', 'replace')\n"
            "txt = BeautifulSoup(raw, 'html.parser').get_text(' ', strip=True)\n"
            f"print(txt[:{max_chars}])\n"
        )
    else:
        code = (
            f"raw = open({path!r}, 'rb').read().decode('utf-8', 'replace')\n"
            f"print(raw[:{max_chars}])\n"
        )
    res = sandbox.run_python(code, timeout=30)
    if res.success:
        return (res.stdout or "").strip()
    return ""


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


def _looks_compatible(extracted: dict, llm_answer: str) -> bool:
    """Sanity check: at least one numeric or string token from the
    extracted dict must appear in the sub-LLM answer.

    Designed to catch systematic miscalibration without rejecting
    benign formatting differences. Numbers are compared as substrings
    (so 4.00 matches "4.00" or "4"); strings need a 4+ char overlap.
    """
    if not isinstance(extracted, dict) or not extracted:
        return False
    haystack = (llm_answer or "").lower()
    if not haystack:
        return False
    hits = 0
    needed = max(1, len(extracted) // 2)
    for v in extracted.values():
        if v is None:
            continue
        if isinstance(v, (int, float)):
            tokens = {str(v), f"{v:.2f}".rstrip("0").rstrip("."), f"{v:.1f}"}
            if any(t and t in haystack for t in tokens):
                hits += 1
        else:
            s = str(v).strip().lower()
            if len(s) >= 4 and s in haystack:
                hits += 1
            elif len(s) < 4 and s and s in haystack.split():
                hits += 1
        if hits >= needed:
            return True
    return hits >= needed
