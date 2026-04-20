"""``search`` tool — web search over a picked provider.

Provider selection (at first use): Firecrawl → Gemini → DuckDuckGo → Mock.
The selection is cached as a module-level singleton. Call
``set_provider(...)`` from tests or the agent wrapper to override.

Free providers (DuckDuckGo) are wrapped in a per-call lock so parallel
sub-agents don't hang on rate-limits.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any

from ds.agents.deep_research.acquisition import (
    SearchProvider,
    SearchResult,
)
from ds.agents.sundae.core.tool import tool

_provider: SearchProvider | None = None
_provider_lock = threading.Lock()


def set_provider(p: SearchProvider | None) -> None:
    """Override the cached provider (mainly for tests / agent setup)."""
    global _provider
    with _provider_lock:
        _provider = p


def _pick_provider() -> SearchProvider:
    """SearxNG (if reachable) → Firecrawl → DuckDuckGo(serialized) → Mock.

    SearxNG takes priority when ``SEARXNG_URL`` is set AND the instance
    responds on a quick health-check ping — self-hosted means zero
    per-call cost and no rate limits, so it's the right default when
    available. Silent fall-through when the container is down means the
    agent keeps working during dev/restart rather than erroring out.
    """
    searxng_url = os.environ.get("SEARXNG_URL")
    if searxng_url and _searxng_reachable(searxng_url):
        return _SearxngSearchProvider(base_url=searxng_url)
    if os.environ.get("FIRECRAWL_API_KEY"):
        try:
            return _FirecrawlSearchProvider()
        except Exception:  # noqa: BLE001
            pass
    try:
        from ds.agents.deep_research.acquisition import DuckDuckGoSearchProvider

        return _SerializedSearchProvider(DuckDuckGoSearchProvider())
    except ImportError:
        pass
    from ds.agents.deep_research.acquisition import MockSearchProvider

    return MockSearchProvider()


def _searxng_reachable(base_url: str, timeout_s: float = 2.0) -> bool:
    """Quick probe — do NOT hammer the instance; just confirm it's up."""
    from urllib.request import Request, urlopen
    from urllib.error import URLError

    try:
        req = Request(
            f"{base_url.rstrip('/')}/healthz",
            headers={"User-Agent": "sundae/healthcheck"},
        )
        with urlopen(req, timeout=timeout_s) as resp:
            return resp.status < 500
    except (URLError, TimeoutError, ValueError, OSError):
        return False


def _get_provider() -> SearchProvider:
    global _provider
    with _provider_lock:
        if _provider is None:
            _provider = _pick_provider()
        return _provider


# ── Provider wrappers ──────────────────────────────────────────────────


class _SerializedSearchProvider(SearchProvider):
    """Hold a lock across the inner ``.search()`` call — avoids DDG rate-limit hangs."""

    def __init__(self, inner: SearchProvider) -> None:
        self._inner = inner
        self._lock = threading.Lock()

    def search(self, query: str, k: int = 8) -> list[SearchResult]:
        with self._lock:
            return self._inner.search(query, k=k)

    def cost(self) -> float:
        return self._inner.cost()


class _FirecrawlSearchProvider(SearchProvider):
    """Firecrawl /search — managed, handles concurrency server-side."""

    def __init__(
        self,
        api_key: str | None = None,
        sources: tuple[str, ...] = ("web",),
        timeout_ms: int = 30000,
    ) -> None:
        self._api_key = api_key
        self.sources = list(sources)
        self.timeout_ms = timeout_ms
        self._client: Any = None

    def _ensure_client(self) -> None:
        if self._client is None:
            from firecrawl import Firecrawl

            key = self._api_key or os.environ.get("FIRECRAWL_API_KEY")
            if not key:
                raise RuntimeError("FIRECRAWL_API_KEY not set")
            self._client = Firecrawl(api_key=key)

    def search(self, query: str, k: int = 8) -> list[SearchResult]:
        self._ensure_client()
        data = self._client.search(
            query, limit=k, sources=self.sources, timeout=self.timeout_ms
        )
        items = getattr(data, "web", None) or []
        out: list[SearchResult] = []
        for item in items:
            url = getattr(item, "url", "") or ""
            title = getattr(item, "title", "") or ""
            snippet = (
                getattr(item, "description", None)
                or getattr(item, "snippet", None)
                or getattr(item, "markdown", None)
                or ""
            )
            out.append(SearchResult(title=title, url=url, snippet=str(snippet)))
        return out

    def cost(self) -> float:
        return 0.005


class _SearxngSearchProvider(SearchProvider):
    """Self-hosted SearxNG JSON API.

    Reads from ``SEARXNG_URL`` (default ``http://localhost:8080``) —
    typically a Docker container running locally. Free, unlimited,
    handles its own concurrency.

    Configuration via env:
    - ``SEARXNG_URL``       base URL (e.g. ``http://localhost:8080``)
    - ``SEARXNG_ENGINES``   comma-separated allowlist of engines
                            (e.g. ``google,bing,duckduckgo``)
    - ``SEARXNG_CATEGORIES``    comma-separated categories
                                (e.g. ``general``, ``news``, ``science``)
    - ``SEARXNG_LANG``      language filter (e.g. ``en``)
    - ``SEARXNG_TIMEOUT``   request timeout in seconds (default 15)

    Requires the JSON output format enabled server-side in
    ``settings.yml``::

        search:
          formats:
            - html
            - json
    """

    def __init__(
        self,
        base_url: str | None = None,
        engines: str | None = None,
        categories: str | None = None,
        language: str | None = None,
        timeout_s: float | None = None,
        safesearch: int = 0,
    ) -> None:
        self._base_url = (base_url or os.environ.get("SEARXNG_URL", "http://localhost:8080")).rstrip("/")
        self._engines = engines or os.environ.get("SEARXNG_ENGINES") or ""
        self._categories = categories or os.environ.get("SEARXNG_CATEGORIES") or ""
        self._language = language or os.environ.get("SEARXNG_LANG") or ""
        try:
            default_to = float(os.environ.get("SEARXNG_TIMEOUT", "15"))
        except ValueError:
            default_to = 15.0
        self._timeout = float(timeout_s) if timeout_s is not None else default_to
        self._safesearch = int(safesearch)

    def search(self, query: str, k: int = 8) -> list[SearchResult]:
        import json as _json
        from urllib.error import URLError
        from urllib.parse import urlencode
        from urllib.request import Request, urlopen

        if not query:
            return []
        params: dict[str, str] = {
            "q": query,
            "format": "json",
            "safesearch": str(self._safesearch),
        }
        if self._engines:
            params["engines"] = self._engines
        if self._categories:
            params["categories"] = self._categories
        if self._language:
            params["language"] = self._language

        url = f"{self._base_url}/search?{urlencode(params)}"
        req = Request(
            url,
            headers={
                "User-Agent": "sundae/0.1 (+research)",
                "Accept": "application/json",
            },
        )
        try:
            with urlopen(req, timeout=self._timeout) as resp:
                body = resp.read().decode("utf-8", errors="replace")
        except URLError as e:
            raise RuntimeError(f"SearxNG unreachable at {self._base_url}: {e}") from e
        except TimeoutError as e:
            raise RuntimeError(f"SearxNG timed out after {self._timeout}s") from e

        try:
            data = _json.loads(body)
        except ValueError:
            # Instance returned HTML — JSON format not enabled.
            raise RuntimeError(
                f"SearxNG returned non-JSON — enable the JSON format in "
                f"settings.yml (search.formats: [html, json]) on {self._base_url}"
            )

        items = data.get("results") or []
        out: list[SearchResult] = []
        for item in items[:k]:
            out.append(
                SearchResult(
                    title=str(item.get("title") or "").strip(),
                    url=str(item.get("url") or "").strip(),
                    snippet=str(item.get("content") or item.get("snippet") or "").strip()[:500],
                )
            )
        return out

    def cost(self) -> float:
        return 0.0


# ── Tool ───────────────────────────────────────────────────────────────


@tool(
    "Run a web search and return a list of results. Each result is "
    "{title, url, snippet}. Supports precision filters: restrict to "
    "one or more domains (``site``), exclude noisy aggregators "
    "(``exclude_sites``), or filter by recency (``time_range``)."
)
def search(
    query: str,
    limit: int = 8,
    site: str = "",
    include_sites: list[str] = None,
    exclude_sites: list[str] = None,
    time_range: str = "",
) -> str:
    """query: Search query — specific terms, entity names, phrases
    limit: Max results (default 8)
    site: Single domain to restrict to (e.g. 'oecd.org'); takes precedence over include_sites
    include_sites: Multiple domains to OR-restrict to (e.g. ['oecd.org', 'worldbank.org'])
    exclude_sites: Domains to exclude (e.g. ['visualcapitalist.com', 'worldpopulationreview.com'])
    time_range: Recency filter — one of 'd' (day), 'w' (week), 'm' (month), 'y' (year)
    """
    if not query:
        return "Error: 'query' is required."
    try:
        k = int(limit) if limit else 8
    except (TypeError, ValueError):
        k = 8
    k = max(1, min(k, 20))

    q = _build_query(query, site, include_sites, exclude_sites)

    provider = _get_provider()
    results = _dispatch(provider, q, k, time_range)
    results, blocked = _drop_blocked(results)
    if not results and blocked:
        return (
            f"0 usable results for '{q[:80]}' — {blocked} result(s) were "
            f"dropped by the benchmark-integrity blocklist (answer-key "
            f"sources). Search for a structurally different source (the "
            f"underlying primary data, not the benchmark publication)."
        )
    if not results:
        return f"0 results for '{q[:80]}'. Try different terms."
    payload = [
        {"title": r.title, "url": r.url, "snippet": (r.snippet or "")[:300]}
        for r in results
    ]
    suffix = (
        f" ({blocked} additional result(s) hidden by integrity blocklist)"
        if blocked
        else ""
    )
    return f"{len(results)} results{suffix}\n" + json.dumps(payload, indent=1)


def _drop_blocked(results: list[SearchResult]) -> tuple[list[SearchResult], int]:
    """Remove results whose URL is on the benchmark-integrity blocklist."""
    from ds.url_blocklist import is_blocked

    kept: list[SearchResult] = []
    dropped = 0
    for r in results:
        blocked, _ = is_blocked(r.url or "")
        if blocked:
            dropped += 1
            continue
        kept.append(r)
    return kept, dropped


def _build_query(
    query: str,
    site: str,
    include_sites: list[str] | None,
    exclude_sites: list[str] | None,
) -> str:
    parts = [query.strip()]
    if site:
        parts.append(f"site:{site.strip()}")
    elif include_sites:
        ors = " OR ".join(f"site:{s.strip()}" for s in include_sites if s)
        if ors:
            parts.append(f"({ors})")
    if exclude_sites:
        for s in exclude_sites:
            s = s.strip()
            if s:
                parts.append(f"-site:{s}")
    return " ".join(p for p in parts if p)


def _dispatch(
    provider: SearchProvider, q: str, k: int, time_range: str
) -> list[SearchResult]:
    """Honor time_range where the provider supports it; otherwise fall back."""
    time_range = (time_range or "").strip().lower()
    # Firecrawl: client.search(..., tbs="qdr:d|w|m|y")
    if time_range and provider.__class__.__name__ == "_FirecrawlSearchProvider":
        try:
            provider._ensure_client()  # type: ignore[attr-defined]
            data = provider._client.search(  # type: ignore[attr-defined]
                q,
                limit=k,
                sources=provider.sources,  # type: ignore[attr-defined]
                tbs=f"qdr:{time_range[:1]}",
                timeout=provider.timeout_ms,  # type: ignore[attr-defined]
            )
            items = getattr(data, "web", None) or []
            return [
                SearchResult(
                    title=getattr(it, "title", "") or "",
                    url=getattr(it, "url", "") or "",
                    snippet=str(
                        getattr(it, "description", None)
                        or getattr(it, "snippet", None)
                        or getattr(it, "markdown", None)
                        or ""
                    ),
                )
                for it in items
            ]
        except Exception:  # noqa: BLE001
            pass  # fall through

    # DuckDuckGo: ddgs accepts timelimit='d'|'w'|'m'|'y'. The wrapper
    # calls the inner provider which invokes DDGS().text(..., timelimit=).
    if time_range and provider.__class__.__name__ == "_SerializedSearchProvider":
        inner = provider._inner  # type: ignore[attr-defined]
        if inner.__class__.__name__ == "DuckDuckGoSearchProvider":
            try:
                from ddgs import DDGS  # type: ignore[import]

                with provider._lock:  # type: ignore[attr-defined]
                    results = []
                    for r in DDGS().text(
                        q,
                        region=inner.region,
                        safesearch=inner.safesearch,
                        timelimit=time_range[:1],
                        max_results=k,
                    ):
                        results.append(
                            SearchResult(
                                title=r.get("title", "") or "",
                                url=r.get("href", "") or "",
                                snippet=r.get("body", "") or "",
                            )
                        )
                return results
            except Exception:  # noqa: BLE001
                pass

    # Generic path — no native time filter. The query-level site: / -site:
    # operators still work; time filter becomes a no-op for providers that
    # don't support it.
    return provider.search(q, k=k)
