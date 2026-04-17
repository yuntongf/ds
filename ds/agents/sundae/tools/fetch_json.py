"""``fetch_json`` — fetch a JSON API endpoint, optionally filter with JSONPath.

Distinct from ``read_url`` because JSON APIs shouldn't be routed through
HTML text cleaning. Supports a small subset of JSONPath via a dotted /
bracketed path (no full grammar). For complex queries, fetch the raw
JSON and process it in ``python_exec``.
"""

from __future__ import annotations

import json
import ssl
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode, urlparse, urlunparse
from urllib.request import Request, urlopen

from ds.agents.sundae.core.tool import tool


_MAX_BYTES = 10 * 1024 * 1024
_MAX_OUTPUT = 30_000


@tool(
    "GET a JSON API endpoint and return parsed JSON (or a filtered slice). "
    "Use for structured data sources (OECD, World Bank, REST APIs, etc.) "
    "instead of scraping HTML. ``params`` is a dict merged into the query "
    "string. ``path`` selects a slice with dotted/bracket syntax: "
    "``data.results``, ``items[0].name``. Skip ``path`` to get the full "
    "response."
)
def fetch_json(
    url: str,
    params: dict = None,
    path: str = "",
    headers: dict = None,
    max_bytes: int = _MAX_BYTES,
) -> str:
    """url: Absolute URL to GET
    params: Query-string parameters merged into the URL (dict[str, str])
    path: Dotted/bracket path into the JSON (e.g. 'results[0].value'); empty = full doc
    headers: Extra request headers (dict[str, str]); User-Agent and Accept are auto-set
    max_bytes: Cap on response size (default 10 MB)
    """
    if not url or not url.startswith(("http://", "https://")):
        return "Error: absolute http/https URL required."
    try:
        cap = int(max_bytes) if max_bytes else _MAX_BYTES
    except (TypeError, ValueError):
        cap = _MAX_BYTES
    cap = max(1024, min(cap, _MAX_BYTES))

    # Merge params into URL
    if params:
        parsed = urlparse(url)
        existing = parsed.query
        extra = urlencode({k: str(v) for k, v in params.items()})
        combined = f"{existing}&{extra}" if existing else extra
        url = urlunparse(parsed._replace(query=combined))

    req_headers = {
        "User-Agent": "ds-bench/sundae (+research)",
        "Accept": "application/json",
    }
    if headers:
        req_headers.update({str(k): str(v) for k, v in headers.items()})

    from ds.agents.sundae.tools._fetch_utils import safe_url as _safe_url

    req = Request(_safe_url(url), headers=req_headers)
    ctx = ssl.create_default_context()
    try:
        with urlopen(req, timeout=30, context=ctx) as resp:
            data = resp.read(cap + 1)
    except (URLError, TimeoutError, ValueError, OSError) as e:
        return f"[fetch_json_error] {type(e).__name__}: {e}"

    if len(data) > cap:
        return f"[fetch_json_error] response exceeded {cap} bytes"

    try:
        payload = json.loads(data.decode("utf-8", errors="replace"))
    except (ValueError, UnicodeDecodeError) as e:
        preview = data[:500].decode("utf-8", errors="replace")
        return f"[fetch_json_error] not JSON: {e}\n--- preview ---\n{preview}"

    if path:
        try:
            sliced = _traverse(payload, path)
        except (KeyError, IndexError, TypeError) as e:
            return f"[fetch_json_error] path '{path}': {type(e).__name__}: {e}"
        payload = sliced

    body = json.dumps(payload, indent=1, default=str)
    truncated = len(body) > _MAX_OUTPUT
    body = body[:_MAX_OUTPUT]
    tag = " [truncated]" if truncated else ""
    return f"URL: {url}\nBytes: {len(body)}{tag}\n\n{body}"


def _traverse(obj: Any, path: str) -> Any:
    """Walk a dotted/bracketed path. Supports ``a.b[0].c`` style only."""
    import re

    tokens = [t for t in re.split(r"\.(?![^\[]*\])", path) if t]
    for raw in tokens:
        # Peel trailing [idx] groups
        m = re.match(r"^([^\[]+)(.*)$", raw)
        if not m:
            raise KeyError(raw)
        key, rest = m.group(1), m.group(2)
        if key:
            obj = obj[key]
        for idx_m in re.finditer(r"\[(-?\d+|\"[^\"]*\")\]", rest):
            tok = idx_m.group(1)
            if tok.startswith('"') and tok.endswith('"'):
                obj = obj[tok[1:-1]]
            else:
                obj = obj[int(tok)]
    return obj
