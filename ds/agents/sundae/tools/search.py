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
    """Firecrawl → Gemini → DuckDuckGo(serialized) → Mock."""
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
    if not results:
        return f"0 results for '{q[:80]}'. Try different terms."
    payload = [
        {"title": r.title, "url": r.url, "snippet": (r.snippet or "")[:300]}
        for r in results
    ]
    return f"{len(results)} results\n" + json.dumps(payload, indent=1)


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
