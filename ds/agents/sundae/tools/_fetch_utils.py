"""Shared URL fetch helper used by ``read_url``, ``ask_url``, and
``extract_from_url``.

Purposes:
- Auto-detect PDF responses (by URL suffix, content-type, or ``%PDF``
  magic bytes) and extract text via ``pypdf`` instead of returning
  binary garbage.
- Keep HTML fetching routed through the shared ``HttpFetcher`` so we
  don't drift two implementations.
- Return ``[fetch_error] …`` strings that tell the LLM *which other
  tool to try next* (e.g. try ``fetch_js`` for a 403).
- **Cache processed text per URL** and **dedupe concurrent fetches**
  so that N parallel tool calls on the same URL (common when the
  sub-agent fans out extract_from_url + ask_url + ask_url on one
  PDF) collapse to a single download + parse. Without this, three
  parallel calls on a 300-page PDF serialize on the GIL during
  pypdf parse and take ~3× longer than one call.
"""

from __future__ import annotations

import re
import ssl
import threading
from collections import OrderedDict
from typing import Any
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from ds.agents.deep_research.acquisition import HttpFetcher
from ds.agents.sundae.core.eventbus import Event, bus


_UA = "ds-bench/sundae (+research)"
_RAW_FETCH_LIMIT = 10 * 1024 * 1024  # 10 MB — large PDFs happen
_http_fetcher = HttpFetcher(timeout=30.0, user_agent=_UA)


def safe_url(url: str) -> str:
    """Percent-encode unsafe characters in a URL so ``urllib.request``
    accepts it. In particular, spaces produced by an LLM constructing a
    URL like ``.../country/new zealand`` become ``%20``. Already-encoded
    URLs (``%20`` present) are left alone.

    Only path and query are touched — scheme/host are kept as-is so we
    don't mangle punycode, IPv6 literals, or port numbers.
    """
    from urllib.parse import quote, urlsplit, urlunsplit

    if not url:
        return url
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    # quote leaves already-encoded chars alone when passed through the
    # standard "safe" set. Include reserved path/query chars so we don't
    # re-encode them.
    safe_path = quote(parts.path, safe="/%:@!$&'()*+,;=-._~")
    safe_query = quote(parts.query, safe="=&%:@!$'()*+,;/?-._~")
    safe_frag = quote(parts.fragment, safe="%:@!$&'()*+,;=-._~/?")
    return urlunsplit((parts.scheme, parts.netloc, safe_path, safe_query, safe_frag))


# ── Skeleton/SPA detection ─────────────────────────────────────────────

_FRAMEWORK_MARKERS = (
    re.compile(r'<div\s+id="__next"', re.IGNORECASE),
    re.compile(r'<div\s+id="__nuxt"', re.IGNORECASE),
    re.compile(r'<div\s+id="root"', re.IGNORECASE),
    re.compile(r'<div\s+id="app"', re.IGNORECASE),
    re.compile(r'data-reactroot', re.IGNORECASE),
    re.compile(r'\bng-app\b', re.IGNORECASE),
    re.compile(r'window\.__INITIAL_STATE__', re.IGNORECASE),
    re.compile(r'window\.__NUXT__', re.IGNORECASE),
    re.compile(r'window\.__APOLLO_STATE__', re.IGNORECASE),
)

# URL path segments that suggest "this should have real data on it".
_DATA_PATH_HINTS = (
    "/country/", "/countries/",
    "/company/", "/companies/",
    "/data/", "/dataset/", "/datasets/",
    "/report/", "/reports/",
    "/profile/", "/profiles/",
    "/statistics/", "/stats/",
    "/indicator/", "/indicators/",
    "/dashboard/",
    "/metric/", "/metrics/",
)

# Module-level cross-request cache: domain -> recent (prefix, url) tuples.
# Bounded. Threadsafe.
_chrome_cache: dict[str, list[tuple[str, str]]] = {}
_chrome_cache_lock = threading.Lock()
_CHROME_CACHE_PER_DOMAIN = 6
_CHROME_PREFIX_LEN = 600


def _chrome_prefix(text: str) -> str:
    """Normalized short prefix of cleaned text used for cross-URL comparison."""
    return re.sub(r"\s+", " ", text[:_CHROME_PREFIX_LEN]).strip()


def _domain_of(url: str) -> str:
    try:
        return urlparse(url).netloc.lower()
    except Exception:  # noqa: BLE001
        return ""


def _recent_chrome_match(url: str, cleaned_text: str) -> str | None:
    """Return a prior URL from the same domain whose cleaned-prefix matches
    this fetch's cleaned-prefix — signal that the same chrome shell is
    being served for multiple distinct URLs.
    """
    host = _domain_of(url)
    if not host or not cleaned_text:
        return None
    prefix = _chrome_prefix(cleaned_text)
    with _chrome_cache_lock:
        for prior_prefix, prior_url in _chrome_cache.get(host, []):
            if prior_url == url:
                continue
            if prior_prefix and prefix and prior_prefix == prefix:
                return prior_url
    return None


def _remember_fetch(url: str, cleaned_text: str) -> None:
    host = _domain_of(url)
    if not host:
        return
    prefix = _chrome_prefix(cleaned_text)
    with _chrome_cache_lock:
        entries = _chrome_cache.setdefault(host, [])
        entries.append((prefix, url))
        # Bound per-domain history.
        if len(entries) > _CHROME_CACHE_PER_DOMAIN:
            del entries[: len(entries) - _CHROME_CACHE_PER_DOMAIN]


def detect_skeleton(raw_html: str | bytes, cleaned_text: str, url: str) -> str | None:
    """Return a short diagnostic reason if this page looks like a
    JS-rendered shell (chrome only, no real data). Otherwise ``None``.

    Cheap heuristics only — no LLM, no extra HTTP. False positives
    are worse than false negatives here: a misflagged real page just
    means the agent tries `fetch_js`, which also works.
    """
    if not cleaned_text:
        return None

    raw_str = (
        raw_html.decode("utf-8", errors="ignore")
        if isinstance(raw_html, (bytes, bytearray))
        else raw_html
    )

    text_len = len(cleaned_text)
    markers = sum(1 for pat in _FRAMEWORK_MARKERS if pat.search(raw_str))
    has_framework = markers > 0

    # 1. Cross-request — same chrome prefix from a different URL on the
    #    same domain. Strongest signal, regardless of total length: it
    #    means the nav/header chrome dominates what read_url would
    #    return, and the per-candidate data (if any) is buried deep.
    dup_of = _recent_chrome_match(url, cleaned_text)
    if dup_of:
        return (
            f"identical opening content as a recent fetch of {dup_of} "
            f"(same domain) — the first block is boilerplate nav/chrome "
            f"shared across URLs, real data is buried deeper or loaded "
            f"client-side"
        )

    # 2. Framework marker + short body.
    if has_framework and text_len < 8000:
        return (
            f"JS-framework markers present and body is short ({text_len:,} chars) — "
            f"likely a React/Vue/Nuxt/Angular shell"
        )

    # 3. Very short body on what should be a data page.
    lower_url = url.lower()
    is_data_path = any(hint in lower_url for hint in _DATA_PATH_HINTS)
    if is_data_path:
        has_digits = bool(re.search(r"\d", cleaned_text))
        has_decimals = bool(re.search(r"\b\d+\.\d+\b", cleaned_text))
        has_years = bool(re.search(r"\b(19|20)\d{2}\b", cleaned_text))
        # Data path with essentially no numeric content — shell.
        if not (has_decimals or has_years) or (not has_digits):
            return (
                f"URL path suggests a data page but body has no numeric/date "
                f"tokens — likely JS-rendered shell"
            )
        # Data path with short body AND framework markers — still shell.
        if has_framework and text_len < 4000:
            return (
                f"data URL with JS-framework markers and body only "
                f"{text_len:,} chars — likely JS-rendered shell"
            )

    return None


def _skeleton_response(reason: str, url: str, cleaned_text: str) -> str:
    """Compact error-shaped response when a skeleton/chrome-only page is
    detected — saves the caller from pulling 10-30KB of nav into
    context. Uses the ``[fetch_error]`` prefix so existing error
    routing surfaces it to the model.
    """
    preview = cleaned_text[:200].replace("\n", " ").strip()
    return (
        f"[fetch_error] skeleton_page — {reason}.\n"
        f"URL: {url}\n"
        f"Shell preview (first ~200 chars): {preview}…\n"
        f"Do NOT use read_url on this URL again — you'll get the same "
        f"chrome. Switch to ONE of:\n"
        f"  • extract_from_url('{url}', regex=…) or (css=…) — target "
        f"the data block directly, past the nav.\n"
        f"  • ask_url('{url}', '<specific question>', render_js=True) — "
        f"reads the full body (past nav) in a sub-LLM.\n"
        f"  • fetch_js('{url}') — full JS-rendered content if the data "
        f"is loaded client-side.\n"
        f"  • download('<underlying dataset URL>') — often the best "
        f"option: find the linked PDF/CSV/JSON and process in sandbox."
    )


# ── Text cache + in-flight dedupe ─────────────────────────────────────
#
# Two-tier coordination so concurrent ``fetch_text`` calls on the same
# URL don't each download and parse the content independently:
#
# 1. ``_text_cache``: completed URL → full processed text (PDF text,
#    cleaned HTML, or a ``[fetch_error]`` / skeleton-response string).
#    Callers slice to their ``max_chars``; the cache stores full text
#    so different callers get the right slice from one parse.
# 2. ``_inflight_fetches``: URL → Event. When one thread starts a
#    fetch, it registers the Event. Concurrent threads on the same
#    URL wait on it instead of re-fetching. When the leader finishes
#    (success OR error), it pops the entry and sets the event.
#
# LRU eviction on ``_text_cache`` caps memory. Error strings are
# cached too — a failed fetch is still an answer worth remembering
# (avoids hammering broken URLs during one run).

_text_cache: "OrderedDict[str, str]" = OrderedDict()
_text_cache_lock = threading.Lock()
_TEXT_CACHE_MAX = 32

_inflight_fetches: dict[str, threading.Event] = {}
_inflight_lock = threading.Lock()
_INFLIGHT_WAIT_TIMEOUT = 300.0  # 5 min — bounds follower wait on a stuck leader


def _text_cache_get(url: str) -> str | None:
    with _text_cache_lock:
        val = _text_cache.get(url)
        if val is not None:
            _text_cache.move_to_end(url)
        return val


def _text_cache_put(url: str, text: str) -> None:
    with _text_cache_lock:
        _text_cache[url] = text
        while len(_text_cache) > _TEXT_CACHE_MAX:
            _text_cache.popitem(last=False)


def _acquire_inflight(url: str) -> tuple[threading.Event, bool]:
    """Return (event, is_leader). Leader populates the cache."""
    with _inflight_lock:
        ev = _inflight_fetches.get(url)
        if ev is None:
            ev = threading.Event()
            _inflight_fetches[url] = ev
            return ev, True
        return ev, False


def _release_inflight(url: str) -> None:
    with _inflight_lock:
        ev = _inflight_fetches.pop(url, None)
    if ev is not None:
        ev.set()


def _slice_for_caller(full_text: str, max_chars: int) -> str:
    """Slice cached text to a caller's ``max_chars``. Error strings
    pass through untruncated — the LLM needs the full hint to route
    to the right fallback tool.
    """
    if full_text.startswith("[fetch_error]"):
        return full_text
    if max_chars and len(full_text) > max_chars:
        return full_text[:max_chars]
    return full_text


def fetch_text(url: str, max_chars: int = 20000) -> str:
    """Fetch a URL and return plain text.

    Handles HTML (via :class:`HttpFetcher`) and PDF (via ``pypdf``).
    Returns text truncated to ``max_chars``, or a ``[fetch_error] …``
    string that includes a hint about the right fallback tool.

    Caches full processed text per URL and dedupes concurrent fetches —
    three parallel tools on one PDF collapse to a single download+parse.
    """
    # Fast path: fully cached text.
    cached = _text_cache_get(url)
    if cached is not None:
        bus.emit(Event("fetch.cache_hit", {"url": url, "bytes": len(cached)}))
        return _slice_for_caller(cached, max_chars)

    # Dedupe in-flight: if another thread is already fetching this URL,
    # wait on its event rather than re-downloading + re-parsing.
    ev, is_leader = _acquire_inflight(url)
    if not is_leader:
        bus.emit(Event("fetch.wait_inflight", {"url": url}))
        ev.wait(timeout=_INFLIGHT_WAIT_TIMEOUT)
        cached = _text_cache_get(url)
        if cached is not None:
            return _slice_for_caller(cached, max_chars)
        # Leader failed to populate the cache (crash / timeout). Fall
        # through and do it ourselves.

    try:
        full = _do_fetch_and_process(url)
        _text_cache_put(url, full)
        return _slice_for_caller(full, max_chars)
    finally:
        _release_inflight(url)


def _do_fetch_and_process(url: str) -> str:
    """The actual fetch + parse + skeleton-detect pipeline.

    Returns the FULL processed text (PDF text, cleaned HTML, or an
    error/skeleton string). Caller handles caching + truncation.
    """
    raw = _raw_fetch(url)
    if isinstance(raw, str) and raw.startswith("[fetch_error]"):
        return raw

    if isinstance(raw, tuple):
        data, ctype = raw
        is_pdf = (
            url.lower().endswith(".pdf")
            or "pdf" in (ctype or "").lower()
            or data[:4] == b"%PDF"
        )
        if is_pdf:
            return _pdf_to_text(data)
        # HTML / plain text bytes
        raw_text = data.decode("utf-8", errors="replace")
        cleaned = _strip_and_clean(raw_text)

        # Skeleton/SPA detection — return a compact shell-warning
        # instead of 10KB of chrome.
        reason = detect_skeleton(raw_text, cleaned, url)
        if reason:
            return _skeleton_response(reason, url, cleaned)

        # Record this fetch so future identical-chrome sibling URLs on
        # the same domain can be caught by the cross-request heuristic.
        _remember_fetch(url, cleaned)
        return cleaned

    # Fallback (shouldn't happen)
    return str(raw)


# ── Raw fetch ──────────────────────────────────────────────────────


def _raw_fetch(url: str) -> tuple[bytes, str] | str:
    """Return ``(body_bytes, content_type)`` or a ``[fetch_error]`` string.

    Error strings are phrased to suggest the right next tool so the LLM
    can self-correct without needing a human hint.
    """
    if not url or not url.startswith(("http://", "https://")):
        return "[fetch_error] absolute http/https URL required"

    req = Request(safe_url(url), headers={"User-Agent": _UA})
    ctx = ssl.create_default_context()
    try:
        with urlopen(req, timeout=30, context=ctx) as resp:
            data = resp.read(_RAW_FETCH_LIMIT)
            ctype = (resp.headers.get("Content-Type") or "").lower()
    except URLError as e:
        code = getattr(e, "code", None)
        if code in (401, 403, 429):
            return (
                f"[fetch_error] HTTP {code}: server blocks direct fetches. "
                f"Try fetch_js({url!r}) or ask_url({url!r}, render_js=true) "
                f"to render in a headless browser."
            )
        if code in (404, 410):
            return f"[fetch_error] HTTP {code}: page not found."
        if code is not None and 500 <= code < 600:
            return f"[fetch_error] HTTP {code}: server error. Retry later or try a different URL."
        # Non-HTTP URLError (DNS, SSL, connection refused)
        reason = getattr(e, "reason", e)
        return f"[fetch_error] {type(e).__name__}: {reason}"
    except TimeoutError as e:
        return f"[fetch_error] TimeoutError: {e}. Try fetch_js for slow or JS-heavy pages."
    except (ValueError, OSError) as e:
        return f"[fetch_error] {type(e).__name__}: {e}"
    return data, ctype


# ── PDF ────────────────────────────────────────────────────────────


def _pdf_to_text(data: bytes) -> str:
    try:
        from io import BytesIO

        from pypdf import PdfReader
    except ImportError:
        return (
            "[fetch_error] PDF detected but pypdf not installed. "
            "Install with `pip install pypdf`, or use `download(url)` "
            "to save the bytes to the sandbox and `python_exec` with "
            "pypdf or pdfplumber to extract."
        )
    try:
        reader = PdfReader(BytesIO(data))
        parts = []
        for page in reader.pages:
            try:
                parts.append(page.extract_text() or "")
            except Exception:  # noqa: BLE001
                continue
        text = "\n\n".join(parts).strip()
        if not text:
            return (
                "[fetch_error] PDF parsed but yielded no text — likely "
                "scanned/image-based. Try `download(url)` + OCR, or "
                "look for an HTML version of the document."
            )
        return text
    except Exception as e:  # noqa: BLE001
        return f"[fetch_error] PdfReader: {type(e).__name__}: {e}"


# ── HTML cleanup ───────────────────────────────────────────────────


def _strip_and_clean(html_or_text: str) -> str:
    """Delegate HTML→text to HttpFetcher's stripper.

    HttpFetcher.fetch does its own HTTP request, which we've already
    done here. Re-invoke just its stripping logic on the bytes we have.
    For plain text (non-HTML), the stripper is a no-op.
    """
    # HttpFetcher's stripping lives in a private helper. Pull it in
    # via its public fetch to keep the dependency surface thin.
    import re

    text = re.sub(r"<script[\s\S]*?</script>", " ", html_or_text, flags=re.IGNORECASE)
    text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# Re-export for callers that want it.
__all__ = ["fetch_text"]
