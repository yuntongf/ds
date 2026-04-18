"""``read_url`` tool — fetch a URL as plain text (capped).

Supports HTML and PDF. For articles and small pages. Use ``download``
for large files you'll process with code instead of read inline.
"""

from __future__ import annotations

from ds.agents.sundae.core.tool import tool
from ds.agents.sundae.tools._fetch_utils import fetch_text


@tool(
    "Fetch a URL and return its content as cleaned plain text, capped "
    "at max_chars. Handles HTML and PDF automatically. For JS-heavy "
    "pages use fetch_js; for large files to process with code use "
    "download.",
    scope="retrieval",
)
def read_url(url: str, max_chars: int = 20000) -> str:
    """url: Absolute URL (http/https) to fetch
    max_chars: Truncate to this many chars (default 20000, max 60000)
    """
    if not url:
        return "Error: 'url' is required."
    try:
        cap = int(max_chars) if max_chars else 20000
    except (TypeError, ValueError):
        cap = 20000
    cap = max(1000, min(cap, 60000))

    text = fetch_text(url, max_chars=cap)
    if not text:
        return f"Empty response from {url}."
    if text.startswith("[fetch_error]"):
        return text
    return f"URL: {url}\nBytes: {len(text)}\n\n{text}"
