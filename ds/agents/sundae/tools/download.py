"""``download`` tool — fetch a URL's bytes into the sandbox.

This is the fetch-to-sandbox capability: the bytes never enter the
LLM's context. The tool returns only small metadata (path, size, type).
Use ``python_exec`` or ``bash_exec`` to process the saved file.
"""

from __future__ import annotations

import json
import ssl
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen

from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.core.tool import tool

_MAX_BYTES = 100 * 1024 * 1024  # 100 MB hard cap per download


@tool(
    "Download a URL straight into the sandbox without returning its "
    "contents. Use this for files you want to process with code "
    "(xlsx, csv, pdf, parquet, json dumps, large HTML archives). "
    "Returns metadata only — path, bytes, content-type. Read the file "
    "from within python_exec or bash_exec using the returned path."
)
def download(
    url: str,
    suggested_name: str = "",
    max_bytes: int = _MAX_BYTES,
    _sandbox: Any = None,
) -> str:
    """url: Absolute URL (http/https) to download
    suggested_name: Optional filename hint; otherwise derived from the URL
    max_bytes: Cap on bytes to download (default 100 MB)
    """
    if not url or not url.startswith(("http://", "https://")):
        return "Error: absolute http/https URL required."

    from ds.url_blocklist import block_reason, is_blocked

    blocked, matched = is_blocked(url)
    if blocked:
        return block_reason(matched)

    if _sandbox is None:
        return "Error: sandbox not wired."

    # URL cache — if we've already downloaded this URL, return the cached record.
    for existing in _sandbox.read_manifest():
        if existing.get("source_url") == url:
            result = dict(existing)
            result["cached"] = True
            bus.emit(
                Event("sandbox.cache_hit", {"url": url, "path": result.get("path")})
            )
            return json.dumps(result, indent=1)

    try:
        cap = int(max_bytes) if max_bytes else _MAX_BYTES
    except (TypeError, ValueError):
        cap = _MAX_BYTES
    cap = max(1024, min(cap, _MAX_BYTES))

    from ds.agents.sundae.tools._fetch_utils import safe_url as _safe_url

    req = Request(_safe_url(url), headers={"User-Agent": "ds-bench/sundae (+research)"})
    ctx = ssl.create_default_context()
    try:
        with urlopen(req, timeout=30, context=ctx) as resp:
            data = resp.read(cap + 1)
            content_type = resp.headers.get("Content-Type", "")
    except (URLError, TimeoutError, ValueError, OSError) as e:
        return f"[download_error] {type(e).__name__}: {e}"

    truncated = False
    if len(data) > cap:
        data = data[:cap]
        truncated = True

    record = _sandbox.write_file(
        data,
        suggested_name=suggested_name or None,
        source_url=url,
        content_type=content_type.split(";")[0].strip() or None,
    )
    bus.emit(
        Event(
            "sandbox.write",
            {
                "path": record["path"],
                "bytes": record["bytes"],
                "source_url": url,
            },
        )
    )
    if truncated:
        record["truncated_at"] = cap
    return json.dumps(record, indent=1)
