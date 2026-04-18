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
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse, urlunparse
from urllib.request import Request, urlopen

from ds.agents.sundae.core.tool import tool


_MAX_BYTES = 10 * 1024 * 1024
_MAX_OUTPUT = 30_000
_ERROR_BODY_PREVIEW = 800  # chars of error response body to surface to the LLM


@tool(
    "GET a JSON API endpoint and return parsed JSON (or a filtered slice). "
    "Use for structured data sources (OECD, World Bank, Socrata/data.gov, "
    "GitHub, etc.) instead of scraping HTML. "
    "STRONGLY PREFER passing query parameters via the `params` dict — "
    "it handles urlencoding automatically. Do NOT hand-build URLs with "
    "embedded filters, SQL, or spaces; they almost always 400. "
    "For Socrata endpoints (data.*.gov), pass SoQL as "
    "`params={'$query': 'SELECT ... LIMIT 10'}`, not glued into another "
    "param's value. "
    "`path` selects a slice with dotted/bracket syntax: "
    "`data.results`, `items[0].name`. Skip `path` to get the full response. "
    "On error the response body is surfaced so you can see what the server "
    "complained about.",
    scope="retrieval",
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
    except HTTPError as e:
        # Capture the server's response body — most APIs return JSON
        # explaining what's wrong with the request. Without this, a 400
        # looks like "HTTP Error 400" and the LLM can't self-correct.
        try:
            body = e.read(_ERROR_BODY_PREVIEW + 1).decode(
                "utf-8", errors="replace"
            )
        except Exception:  # noqa: BLE001
            body = ""
        body_preview = body[:_ERROR_BODY_PREVIEW].strip()
        hint = _hint_for_status(e.code, url)
        parts = [f"[fetch_json_error] HTTP {e.code}: {e.reason}"]
        if hint:
            parts.append(f"hint: {hint}")
        if body_preview:
            parts.append(f"server response:\n{body_preview}")
        return "\n".join(parts)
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


def _hint_for_status(code: int, url: str) -> str:
    """Short LLM-facing hint keyed on HTTP status + URL shape.

    The goal is a nudge toward the fix, not a full explanation —
    the server's response body (captured separately) usually has the
    specifics, and the hint helps the LLM interpret what it sees.
    """
    low_url = url.lower()
    if code == 400:
        bits = [
            "400 usually means a malformed query param or a filter value the API doesn't accept."
        ]
        # Socrata (data.*.gov and similar) uses $query/$where/$select.
        if "/resource/" in low_url and (
            "data.ny.gov" in low_url
            or "data.cityofnewyork" in low_url
            or "opendata" in low_url
            or "socrata" in low_url
            or "data.gov" in low_url
        ):
            bits.append(
                "For Socrata endpoints (data.ny.gov, data.gov, etc.), "
                "pass SoQL via the `$query` parameter (as params={'$query': "
                "\"SELECT ... WHERE ... LIMIT 10\"}), not by embedding SQL "
                "keywords inside another column-value parameter."
            )
        bits.append(
            "Tip: use the `params` dict to build the query string — "
            "urlencoding happens automatically. Hand-built URLs with "
            "spaces, quotes, or SQL keywords rarely round-trip cleanly."
        )
        return " ".join(bits)
    if code in (401, 403):
        return (
            "auth required or blocked. Some APIs need an app token / "
            "API key passed via headers (e.g. X-App-Token for Socrata). "
            "Check the API's auth docs."
        )
    if code == 404:
        return (
            "endpoint not found. The path segment may be wrong — try "
            "opening the API's documentation root to verify the endpoint shape."
        )
    if code == 429:
        return (
            "rate-limited. Back off, or authenticate (API keys usually "
            "raise rate limits)."
        )
    if 500 <= code < 600:
        return "server error. Retry once; if it persists, try a different endpoint."
    return ""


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
