"""``glob`` — find sandbox files by glob pattern."""

from __future__ import annotations

import json
import time
from typing import Any

from ds.agents.sundae.core.tool import tool


@tool(
    "Find files in the sandbox matching a glob pattern. Searches under "
    "the sandbox root across all subdirs (files/, work/, extractors/, "
    "extractions/). Supports `*`, `?`, `[...]`, and recursive `**`. "
    "Examples: 'files/*.json', '**/*.csv', 'extractions/*.jsonl'. "
    "Returns newest-first by mtime."
)
def glob(
    pattern: str,
    limit: int = 100,
    _sandbox: Any = None,
) -> str:
    """pattern: Glob pattern, relative to the sandbox root (e.g. 'files/*.pdf').
    limit: Maximum number of results to return (default 100).
    """
    if _sandbox is None:
        return "Error: sandbox not wired."
    if not pattern:
        return "Error: 'pattern' is required."
    if pattern.startswith("/") or ".." in pattern.split("/"):
        return "Error: pattern must be sandbox-relative (no '/' prefix or '..')."

    root = _sandbox.root
    try:
        matches = [p for p in root.glob(pattern) if p.is_file()]
    except (ValueError, OSError) as e:
        return f"Error: {type(e).__name__}: {e}"

    entries: list[dict] = []
    for p in matches:
        try:
            stat = p.stat()
        except OSError:
            continue
        entries.append(
            {
                "path": str(p.relative_to(root)),
                "bytes": stat.st_size,
                "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stat.st_mtime)),
                "_mtime": stat.st_mtime,
            }
        )

    entries.sort(key=lambda e: e["_mtime"], reverse=True)
    total = len(entries)
    truncated = total > limit
    for e in entries:
        del e["_mtime"]
    entries = entries[:limit]

    if not entries:
        return f"No files match '{pattern}'."
    header = f"{total} match{'es' if total != 1 else ''}"
    if truncated:
        header += f" (showing first {limit})"
    return header + "\n" + json.dumps(entries, indent=1)
