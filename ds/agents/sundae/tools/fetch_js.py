"""``fetch_js`` — render a page with JavaScript, then return its content.

Uses Firecrawl's ``/scrape`` endpoint, which runs a headless browser
and returns the post-render DOM as markdown. Requires
``FIRECRAWL_API_KEY`` and ``pip install firecrawl-py``.

Use this for React/Vue/Angular SPAs where ``read_url`` returns empty
HTML or a skeleton — the actual content loads via client-side fetches.
"""

from __future__ import annotations

import os
import threading
from typing import Any

from ds.agents.sundae.core.tool import tool


_client: Any = None
_client_lock = threading.Lock()
_MAX_OUTPUT = 40_000


def _get_client() -> Any:
    global _client
    with _client_lock:
        if _client is None:
            key = os.environ.get("FIRECRAWL_API_KEY")
            if not key:
                raise RuntimeError("FIRECRAWL_API_KEY not set")
            from firecrawl import Firecrawl

            _client = Firecrawl(api_key=key)
        return _client


@tool(
    "Fetch a JavaScript-rendered page via a headless browser. Returns "
    "the post-render content as markdown, capped at max_chars. Use "
    "this when `read_url` returns an empty shell / skeleton / React "
    "loader — the actual content is loaded by JS after page load. "
    "Requires Firecrawl.",
    scope="retrieval",
)
def fetch_js(url: str, max_chars: int = 20000, only_main_content: bool = True) -> str:
    """url: Absolute URL (http/https) to render
    max_chars: Truncate final output to this many chars (default 20000)
    only_main_content: Drop nav/footer/sidebars (default true)
    """
    if not url:
        return "Error: 'url' is required."
    try:
        cap = int(max_chars) if max_chars else 20000
    except (TypeError, ValueError):
        cap = 20000
    cap = max(1000, min(cap, _MAX_OUTPUT))

    try:
        client = _get_client()
    except RuntimeError as e:
        return f"Error: {e}"
    except ImportError:
        return "Error: firecrawl-py not installed (pip install firecrawl-py)."

    try:
        doc = client.scrape(
            url,
            formats=["markdown"],
            only_main_content=only_main_content,
            timeout=60000,
        )
    except Exception as e:  # noqa: BLE001
        return f"[fetch_js_error] {type(e).__name__}: {e}"

    md = getattr(doc, "markdown", None) or ""
    if not md:
        return f"Empty post-render content from {url}."
    md = md.strip()
    truncated = len(md) > cap
    body = md[:cap]
    tag = " [truncated]" if truncated else ""
    return f"URL: {url}\nBytes: {len(md)}{tag}\n\n{body}"
