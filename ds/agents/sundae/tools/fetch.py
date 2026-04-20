"""``fetch`` — one-call URL retrieval that auto-routes by content shape.

Replaces five separate retrieval tools (``read_url``, ``ask_url``,
``extract_from_url``, ``fetch_js``, ``fetch_json``). The agent picks
*what* to fetch and *what to do with it*; the framework picks *how* to
get it. The expensive failure modes the old toolset enabled — picking
``ask_url`` on an 8 MB PDF, ``read_url`` on a SPA, ``extract_from_url``
on a JSON endpoint — become structurally impossible.

Routing per call:

1. **Pre-flight**: HEAD (with Range fallback) for size + content-type.
   Reject non-http URLs cheaply. Cache the result per turn so repeated
   fetches of the same URL return immediately.
2. **Large file (>2 MB)**: download to sandbox, return path metadata.
   The agent uses ``python_exec`` to process. No sub-LLM ever sees a
   multi-megabyte body.
3. **Known SPA domain**: skip the HTTP probe and go straight to a
   headless render. ``DeadEnd`` records on the store mark these.
4. **JSON content-type**: parse and (optionally) slice via dotted
   ``regex`` argument re-purposed as a JSONPath-ish hint.
5. **HTML / PDF**: standard text fetch via ``_fetch_utils.fetch_text``.
   If the body comes back flagged as a JS skeleton, automatically
   retry once with ``fetch_js`` and record the SPA dead-end so future
   fetches on this domain skip the wasted HTTP probe.
6. **Output filter**: ``regex`` / ``css`` → structured extraction;
   ``question`` → sub-LLM in an isolated context (caller never sees
   the body); else trimmed text.

The agent's decision tree is just: *which URL, what do I want?*
"""

from __future__ import annotations

import hashlib
import json
import re
import ssl
import threading
from typing import Any
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.core.tool import tool
from ds.agents.sundae.tools._fetch_utils import (
    fetch_text,
    safe_url,
)
from ds.agents.sundae.tools.ask_url import ask_url as _ask_url_cls
from ds.agents.sundae.tools.download import download as _download_cls
from ds.agents.sundae.tools.extract_from_url import (
    _html_to_text_and_soup,
    _pdf_to_text,
)
from ds.agents.sundae.tools.fetch_js import _get_client as _get_firecrawl


_UA = "ds-bench/sundae (+research)"
_LARGE_FILE_BYTES = 2 * 1024 * 1024  # 2 MB
_DEFAULT_MAX_CHARS = 12_000

# Per-process cache: hash(url+question+regex+css) → result string.
# Bounded; lives across calls within one process so repeated fetches
# in the same run don't re-fetch.
_RESULT_CACHE: dict[str, str] = {}
_RESULT_CACHE_LOCK = threading.Lock()
_RESULT_CACHE_MAX = 200

# Per-URL "the sub-LLM said 'not found'" tracking. After 2 not-found
# responses on the same URL, a third question-mode fetch short-circuits
# with a hint to try a different URL — the page clearly doesn't carry
# the kind of data the agent is asking about (often a Tableau/JS embed
# or a chrome-only page). Lives across calls in the same run; reset
# alongside _RESULT_CACHE.
_NOT_FOUND_COUNT: dict[str, list[str]] = {}  # url → [questions tried]
_NOT_FOUND_LOCK = threading.Lock()
_NOT_FOUND_THRESHOLD = 2



@tool(
    "Get data from one URL. Auto-detects PDFs, SPAs, JSON, HTML — you "
    "don't pick the fetch mechanism. Large files (>2MB) auto-download "
    "to the sandbox; the response tells you to use python_exec on the "
    "saved path. Pass `question` for a sub-LLM extraction (full body "
    "stays out of your context), `regex` or `css` for structured "
    "extraction, or none for trimmed text. URL must be http(s)."
)
def fetch(
    url: str,
    question: str = "",
    regex: str = "",
    css: str = "",
    max_chars: int = _DEFAULT_MAX_CHARS,
    render_js: bool = False,
    _router: Any = None,
    _model: str = "",
    _cost_tracker: Any = None,
    _state: Any = None,
    _sandbox: Any = None,
) -> str:
    """url: Absolute URL (http/https)
    question: A specific prose question to answer from the page (sub-LLM, isolated)
    regex: Python regex to extract matches with surrounding context
    css: CSS selector to extract matching nodes (HTML only)
    max_chars: Cap on returned text when no question/regex/css is given (default 12000)
    render_js: Force a headless-browser render even when the page looks static
    """
    if not url:
        return "Error: 'url' is required."
    if not url.startswith(("http://", "https://")):
        return (
            "Error: absolute http/https URL required. For local sandbox files, "
            "use python_exec or bash_exec on the relative path."
        )

    from ds.url_blocklist import is_blocked, block_reason

    blocked, matched = is_blocked(url)
    if blocked:
        return block_reason(matched)

    cache_key = _cache_key(url, question, regex, css, render_js)
    cached = _cache_get(cache_key)
    if cached is not None:
        bus.emit(Event("fetch.cache_hit", {"url": url}))
        return cached

    store = getattr(_state, "store", None)

    # ── 0a. Short-circuit if this URL has already returned "not
    #       found" on multiple prior questions. Burning more sub-LLM
    #       calls on a page that demonstrably lacks the data is the
    #       most common silent cost sink.
    if question and not regex and not css:
        skip = _check_not_found_shortcircuit(url)
        if skip:
            return _cache_put(cache_key, skip)

    # ── 0b. Auto-extract via SHORTCUT. If this URL's shape matches a
    #       stored shortcut that already has working extraction code,
    #       run the extractor on the downloaded file directly — no
    #       sub-LLM call. Same outcome as `batch`, just one URL at a
    #       time. After several matched fetches, also append a hint
    #       steering the agent toward batch.
    if store is not None and _sandbox is not None:
        sc = store.find_shortcut_for_url(url)
        if sc and sc.extraction_code:
            extracted = _shortcut_extract(url, sc, _sandbox)
            if extracted is not None:
                bus.emit(
                    Event(
                        "fetch.shortcut_extract",
                        {"url": url, "pattern": sc.pattern, "yields": list(extracted.keys())},
                    )
                )
                payload = json.dumps(extracted, default=str)
                hint = _batch_opportunity_hint(store, sc, url, question)
                if hint:
                    payload = payload + "\n\n" + hint
                return _cache_put(cache_key, payload)

    # ── Pre-flight: HEAD for size + content-type ───────────────────
    size, ctype = _head_probe(url)

    # ── 1. Large file → download, hand back to python_exec ─────────
    if size is not None and size > _LARGE_FILE_BYTES and _sandbox is not None:
        result = _route_large_file(
            url, size, ctype, question, regex, _sandbox
        )
        return _cache_put(cache_key, result)

    # ── 2. JSON content-type → parse and (optionally) slice ────────
    if ctype and ("json" in ctype or "application/ld+json" in ctype):
        result = _fetch_json(url, regex)
        return _cache_put(cache_key, result)

    # ── 3. Known SPA domain → straight to JS render ────────────────
    if render_js or (store is not None and _is_known_spa(url, store)):
        body = _fetch_via_js(url)
        source = "fetch_js"
        if body.startswith("[fetch_error]"):
            return _cache_put(cache_key, body)
    else:
        # Standard text fetch (handles HTML and PDF).
        body = fetch_text(url, max_chars=200_000)
        source = "http"
        # Auto-retry on skeleton: fetch_text inlines a [fetch_error]
        # skeleton response. Promote it to fetch_js once.
        if body.startswith("[fetch_error] skeleton"):
            js_body = _fetch_via_js(url)
            if js_body and not js_body.startswith("[fetch_error]"):
                body = js_body
                source = "fetch_js (auto-retry from skeleton)"
                if store is not None:
                    _record_spa_dead_end(store, url)
            # else: keep the skeleton error, agent sees the hint.

    if body.startswith("[fetch_error]"):
        return _cache_put(cache_key, body)

    bus.emit(
        Event(
            "fetch.body",
            {"url": url, "bytes": len(body), "source": source, "ctype": ctype},
        )
    )

    # ── 4. Structured extraction (regex / css) ─────────────────────
    if regex or css:
        result = _structured_extract(url, body, regex, css)
        return _cache_put(cache_key, result)

    # ── 5. Sub-LLM question (body never enters caller context) ─────
    if question:
        result = _ask_sub_llm(
            url, question, render_js or source.startswith("fetch_js"),
            _router, _model, _cost_tracker,
        )
        # Track not-found responses so future questions on the same
        # URL short-circuit instead of burning more sub-LLM calls.
        from ds.agents.sundae.tools.batch_ask import _is_not_found
        if _is_not_found(result):
            _record_not_found(url, question)
        return _cache_put(cache_key, result)

    # ── 6. Default: trimmed plain text ─────────────────────────────
    return _cache_put(cache_key, body[:max_chars])


# ── Pre-flight ─────────────────────────────────────────────────────────


def _head_probe(url: str) -> tuple[int | None, str]:
    """Get (size_bytes_or_None, content_type) without downloading the
    body. Tries HEAD first; falls back to a single-byte Range request
    for servers that don't support HEAD."""
    safe = safe_url(url)
    ctx = ssl.create_default_context()

    req = Request(safe, method="HEAD", headers={"User-Agent": _UA})
    try:
        with urlopen(req, timeout=10, context=ctx) as resp:
            cl = resp.headers.get("Content-Length")
            ct = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            return (int(cl) if cl else None), ct
    except (URLError, TimeoutError, OSError, ValueError):
        pass

    # Range fallback: server may return 206 with Content-Range: bytes 0-0/<total>
    req = Request(
        safe,
        headers={"User-Agent": _UA, "Range": "bytes=0-0"},
    )
    try:
        with urlopen(req, timeout=10, context=ctx) as resp:
            cr = resp.headers.get("Content-Range", "")
            ct = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            m = re.search(r"/(\d+)\s*$", cr)
            return (int(m.group(1)) if m else None), ct
    except (URLError, TimeoutError, OSError, ValueError):
        return None, ""


# ── Routing helpers ────────────────────────────────────────────────────


def _route_large_file(
    url: str,
    size: int,
    ctype: str,
    question: str,
    regex: str,
    sandbox: Any,
) -> str:
    """Download the large URL, return path metadata + a hint.

    For PDFs we extract text and apply the regex right here when one
    was supplied — saves the agent an extra ``python_exec`` round-trip
    for the common case.
    """
    bus.emit(
        Event(
            "fetch.large_file",
            {"url": url, "bytes": size, "ctype": ctype},
        )
    )
    try:
        raw = _download_cls().execute(url=url, _sandbox=sandbox)  # type: ignore[call-arg]
    except Exception as e:  # noqa: BLE001
        return f"[fetch_error] download failed: {type(e).__name__}: {e}"
    if not raw or raw.startswith("[download_error]"):
        return raw or "[fetch_error] download returned no result"
    try:
        rec = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    path = rec.get("path", "")
    bytes_ = rec.get("bytes", size)

    if regex and path and (".pdf" in path.lower() or "pdf" in (ctype or "")):
        try:
            with open(sandbox.root / path, "rb") as f:
                data = f.read()
            text = _pdf_to_text(data)
            return _apply_regex(url, text, regex)
        except Exception as e:  # noqa: BLE001
            # Fall through to the path-handed-back response
            return (
                f"Downloaded large file ({bytes_:,} bytes) to '{path}'. "
                f"PDF regex extraction failed ({type(e).__name__}: {e}). "
                f"Use python_exec on the saved path."
            )

    hint = "use python_exec on the saved path"
    if question:
        hint = (
            "use python_exec on the saved path to read the relevant "
            f"section, then ask the sub-LLM about: {question[:120]}"
        )
    return (
        f"Downloaded large file ({bytes_:,} bytes) to '{path}'. "
        f"Too large for sub-LLM extraction; {hint}."
    )


def _fetch_json(url: str, slice_path: str) -> str:
    """GET a JSON endpoint, return parsed (or sliced) JSON as text."""
    safe = safe_url(url)
    ctx = ssl.create_default_context()
    req = Request(safe, headers={"User-Agent": _UA, "Accept": "application/json"})
    try:
        with urlopen(req, timeout=30, context=ctx) as resp:
            data = resp.read(10 * 1024 * 1024)
    except (URLError, TimeoutError, OSError, ValueError) as e:
        return f"[fetch_error] {type(e).__name__}: {e}"
    try:
        obj = json.loads(data.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as e:
        return f"[fetch_error] JSON parse: {e}"
    if slice_path:
        obj = _walk_json(obj, slice_path)
    return json.dumps(obj, indent=1, default=str)[:_DEFAULT_MAX_CHARS * 4]


def _walk_json(obj: Any, path: str) -> Any:
    """Tiny JSON walker: dots descend, ``[N]`` indexes."""
    cur = obj
    for token in re.findall(r"[^.\[\]]+|\[\d+\]", path):
        if token.startswith("[") and token.endswith("]"):
            try:
                cur = cur[int(token[1:-1])]
            except (KeyError, IndexError, TypeError, ValueError):
                return None
        else:
            try:
                cur = cur[token]
            except (KeyError, IndexError, TypeError):
                return None
    return cur


def _fetch_via_js(url: str) -> str:
    """Render a URL via Firecrawl's headless browser, return markdown."""
    try:
        client = _get_firecrawl()
        doc = client.scrape(
            safe_url(url), formats=["markdown"], only_main_content=True, timeout=60_000
        )
        md = (getattr(doc, "markdown", None) or "").strip()
        if not md:
            return "[fetch_error] JS render returned empty body"
        return md
    except Exception as e:  # noqa: BLE001
        return f"[fetch_error] fetch_js: {type(e).__name__}: {e}"


def _structured_extract(url: str, body: str, regex: str, css: str) -> str:
    """Apply CSS selector or regex to a fetched body."""
    if css:
        # Need the soup; rebuild it.
        try:
            _, soup = _html_to_text_and_soup(body)
        except Exception:  # noqa: BLE001
            soup = None
        if soup is None:
            return f"[fetch_error] CSS extraction needs HTML, got something else for {url}"
        nodes = soup.select(css)
        if not nodes:
            return f"0 CSS matches for '{css}' on {url}"
        snippets = []
        for node in nodes[:20]:
            snippets.append(" ".join(node.get_text(" ", strip=True).split()))
        return (
            f"{len(nodes)} CSS match(es) for '{css}' on {url}:\n"
            + json.dumps(snippets, indent=1)
        )[: _DEFAULT_MAX_CHARS * 4]

    if regex:
        return _apply_regex(url, body, regex)
    return body[:_DEFAULT_MAX_CHARS]


def _apply_regex(url: str, text: str, regex: str) -> str:
    try:
        pat = re.compile(regex, re.IGNORECASE | re.DOTALL)
    except re.error as e:
        return f"Error: invalid regex: {e}"
    matches = list(pat.finditer(text))
    if not matches:
        return f"0 regex matches for /{regex}/ on {url}"
    out = []
    for m in matches[:20]:
        start = max(0, m.start() - 200)
        end = min(len(text), m.end() + 200)
        snippet = " ".join(text[start:end].split())
        out.append(snippet)
    head = f"{len(matches)} regex match(es) for /{regex}/ on {url}:"
    return (head + "\n\n" + "\n---\n".join(out))[: _DEFAULT_MAX_CHARS * 4]


def _ask_sub_llm(
    url: str,
    question: str,
    render_js: bool,
    router: Any,
    model: str,
    cost_tracker: Any,
) -> str:
    """Defer the prose-question path to ``ask_url``'s sub-LLM logic."""
    try:
        return _ask_url_cls().execute(  # type: ignore[call-arg]
            url=url,
            question=question,
            render_js=bool(render_js),
            _router=router,
            _model=model,
            _cost_tracker=cost_tracker,
        )
    except Exception as e:  # noqa: BLE001
        return f"[fetch_error] sub-LLM: {type(e).__name__}: {e}"


# ── Not-found short-circuit ────────────────────────────────────────────


def _record_not_found(url: str, question: str) -> None:
    """Note that the sub-LLM said 'not found' on this URL.

    Two such responses on the same URL flips the short-circuit on:
    further question-mode fetches return a hint instead of a third
    wasted sub-LLM call.
    """
    if not url:
        return
    with _NOT_FOUND_LOCK:
        seen = _NOT_FOUND_COUNT.setdefault(url, [])
        # Dedupe identical questions; cap memory.
        if question and question not in seen:
            seen.append(question)
            if len(seen) > 8:
                del seen[: len(seen) - 8]


def _check_not_found_shortcircuit(url: str) -> str | None:
    """Return a hint string when this URL has already returned 'not
    found' enough times; else None and the caller proceeds normally."""
    with _NOT_FOUND_LOCK:
        seen = _NOT_FOUND_COUNT.get(url, [])
    if len(seen) < _NOT_FOUND_THRESHOLD:
        return None
    sample = "; ".join(f"'{q[:60]}'" for q in seen[:3])
    bus.emit(
        Event(
            "fetch.not_found_shortcircuit",
            {"url": url, "prior_questions": len(seen), "sample": sample},
        )
    )
    return (
        f"[fetch_skip] This URL already returned 'not found' on "
        f"{len(seen)} prior question(s) ({sample}). The page likely "
        f"doesn't carry this kind of data — common cause: Tableau / "
        f"JS embed with no inline text. Don't keep asking. Try:\n"
        f"  • a different source via search()\n"
        f"  • download(url) + python_exec to inspect raw bytes\n"
        f"  • fetch(url, regex='…') if you can name the literal pattern"
    )


# ── SHORTCUT auto-extract ──────────────────────────────────────────────


def _shortcut_extract(url: str, shortcut: Any, sandbox: Any) -> dict | None:
    """Run the shortcut's extraction code on a fresh download of ``url``.

    Returns the extracted dict on success, or None to let the normal
    fetch routing take over. The execution engine handles the
    *parallel-batched* case (N matching fetches in one round become
    one download+extractor run); this path covers truly singleton
    fetches and the per-call fallback the engine uses on partial
    coalescing failures."""
    from ds.agents.sundae.tools.batch_ask import _download_one, _run_extractor_one

    path = _download_one(url, sandbox)
    if not path:
        return None
    extracted = _run_extractor_one(path, shortcut.extraction_code, sandbox)
    if not isinstance(extracted, dict) or not extracted:
        return None
    return extracted


# Per-process tracking: don't re-emit the batch hint for the same
# shortcut+question once the agent has been told. Resets per turn via
# reset_cache().
_BATCH_HINT_SENT: set[tuple[str, str]] = set()


def _batch_opportunity_hint(
    store: Any, shortcut: Any, just_processed_url: str, question: str
) -> str:
    """Cross-round nudge: when an individual fetch hits a SHORTCUT and
    WORKING MEMORY shows other candidates with open cells the same
    shortcut could fill, return a `[batch_now]` hint with the concrete
    `batch(...)` invocation pre-filled. Fires once per (pattern, hint
    bucket) per turn — we don't nag forever."""
    if not shortcut.extraction_code or not shortcut.pattern:
        return ""
    # Need a callable {c}-templated pattern to derive URLs for the hint.
    if "{c}" not in shortcut.pattern:
        return ""

    open_cands = sorted({
        q.candidate
        for q in store.open_questions
        if q.status == "open" and q.candidate
    })
    if len(open_cands) < 2:
        return ""

    # Candidate names already covered by this shortcut (this URL +
    # anything in verified_on) — exclude them from the suggestion.
    already = set(shortcut.verified_on or [])
    for cand in open_cands:
        try:
            if shortcut.pattern.format(c=cand) == just_processed_url:
                already.add(cand)
        except (KeyError, IndexError):
            pass

    pending = [c for c in open_cands if c not in already]
    if len(pending) < 2:
        return ""

    # Nag once per shortcut per turn. The pending set changes round
    # over round (newly-extracted candidates drop out), but the agent
    # only needs the suggestion the first time.
    bucket = (shortcut.pattern, "")
    with _NOT_FOUND_LOCK:
        if bucket in _BATCH_HINT_SENT:
            return ""
        _BATCH_HINT_SENT.add(bucket)

    urls_map = {c: shortcut.pattern.format(c=c) for c in pending}
    urls_repr = ",\n      ".join(
        f"{c!r}: {u!r}" for c, u in list(urls_map.items())[:8]
    )
    if len(pending) > 8:
        urls_repr += f",\n      # +{len(pending) - 8} more"
    q_repr = repr(question or "<your question>")
    yields_str = ", ".join(shortcut.yields) if shortcut.yields else "the data"

    bus.emit(
        Event(
            "fetch.batch_opportunity",
            {
                "pattern": shortcut.pattern,
                "pending": pending[:20],
                "n_pending": len(pending),
            },
        )
    )

    return (
        f"[batch_now] WORKING MEMORY shows {len(pending)} more candidate(s) "
        f"with open cells that this SHORTCUT can fill ({yields_str}). "
        f"Don't keep stacking individual fetch calls — each is a "
        f"main-loop turn. Switch to one batch:\n\n"
        f"  batch(\n"
        f"    candidates={pending[:8]!r}{f' + ...' if len(pending) > 8 else ''},\n"
        f"    question={q_repr},\n"
        f"    urls={{\n      {urls_repr}\n    }},\n"
        f"  )\n\n"
        f"Same zero-LLM-cost extraction per file, but ONE main-loop "
        f"turn instead of {len(pending)}."
    )


# ── SPA tracking ───────────────────────────────────────────────────────


def _is_known_spa(url: str, store: Any) -> bool:
    """True if this URL's domain has a SPA / skeleton dead-end on file."""
    domain = urlparse(url).netloc.lower()
    if not domain:
        return False
    for de in store.dead_ends:
        de_domain = (de.domain or "").lower()
        de_reason = (de.reason or "").lower()
        if domain in de_domain and (
            "spa" in de_reason or "skeleton" in de_reason or "js" in de_reason
        ):
            return True
    return False


def _record_spa_dead_end(store: Any, url: str) -> None:
    """Note that this domain auto-switched from HTTP to JS render."""
    from ds.agents.sundae.core.store import DeadEnd

    domain = urlparse(url).netloc.lower()
    if not domain:
        return
    pattern = f"{domain}/*"
    for de in store.dead_ends:
        if de.domain == pattern and de.tool == "http":
            de.attempts += 1
            return
    store.dead_ends.append(
        DeadEnd(
            domain=pattern,
            tool="http",
            reason="SPA skeleton — auto-switched to JS render",
            attempts=1,
        )
    )
    bus.emit(Event("fetch.spa_recorded", {"domain": pattern}))


# ── Per-call cache ─────────────────────────────────────────────────────


def _cache_key(url: str, question: str, regex: str, css: str, render_js: bool) -> str:
    h = hashlib.sha1(
        f"{url}|{question}|{regex}|{css}|{render_js}".encode("utf-8")
    ).hexdigest()
    return h


def _cache_get(key: str) -> str | None:
    with _RESULT_CACHE_LOCK:
        return _RESULT_CACHE.get(key)


def _cache_put(key: str, value: str) -> str:
    with _RESULT_CACHE_LOCK:
        _RESULT_CACHE[key] = value
        if len(_RESULT_CACHE) > _RESULT_CACHE_MAX:
            # Evict oldest (FIFO; dicts preserve insertion order in 3.7+).
            oldest = next(iter(_RESULT_CACHE))
            _RESULT_CACHE.pop(oldest, None)
    return value


def reset_cache() -> None:
    """Drop all per-process tracking. Call at the start of a fresh
    answer turn so state doesn't bleed across runs."""
    with _RESULT_CACHE_LOCK:
        _RESULT_CACHE.clear()
    with _NOT_FOUND_LOCK:
        _NOT_FOUND_COUNT.clear()
        _BATCH_HINT_SENT.clear()
