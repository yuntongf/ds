"""``glob`` — match sandbox files by path pattern."""

from __future__ import annotations

import json
import time
from typing import Any

from ds.agents.sundae.core.tool import tool


_DEFAULT_LIMIT = 200
_MAX_LIMIT = 1000


@tool(
    "Find files in the sandbox whose path matches a glob pattern "
    "(e.g. `files/*.csv`, `**/*.py`). Paths are relative to the "
    "sandbox root. Returns up to `limit` matches sorted by mtime "
    "(newest first). Use before python_exec/bash_exec to discover "
    "what's available."
)
def glob(pattern: str, limit: int = _DEFAULT_LIMIT, _sandbox: Any = None) -> str:
    """pattern: Glob pattern relative to sandbox root (supports **)
    limit: Max matches to return (default 200, max 1000)
    """
    if _sandbox is None:
        return "Error: sandbox not wired."
    if not pattern:
        return "Error: 'pattern' is required."
    try:
        lim = int(limit) if limit else _DEFAULT_LIMIT
    except (TypeError, ValueError):
        lim = _DEFAULT_LIMIT
    lim = max(1, min(lim, _MAX_LIMIT))

    root = _sandbox.root
    try:
        matches = [p for p in root.glob(pattern) if p.is_file()]
    except (ValueError, NotImplementedError) as e:
        return f"Error: invalid glob pattern: {e}"

    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    truncated = len(matches) > lim
    matches = matches[:lim]

    entries = [
        {
            "path": str(p.relative_to(root)),
            "bytes": p.stat().st_size,
            "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime)),
        }
        for p in matches
    ]
    header = f"{len(entries)} match(es)" + (" (truncated)" if truncated else "")
    if not entries:
        return f"{header} for pattern {pattern!r}"
    return f"{header}\n" + json.dumps(entries, indent=1)
