"""``grep`` — regex-search sandbox file contents."""

from __future__ import annotations

import re
from typing import Any


from ds.agents.sundae.core.tool import tool


_DEFAULT_LIMIT = 200
_MAX_LIMIT = 2000
_MAX_LINE_LEN = 500
_MAX_FILE_BYTES = 20_000_000


@tool(
    "Search sandbox file contents for a regex. `path` scopes the "
    "search via a glob pattern (default `**/*`, relative to sandbox "
    "root). Returns `path:line:content` for each match. Binary files "
    "and files larger than ~20MB are skipped."
)
def grep(
    pattern: str,
    path: str = "**/*",
    case_insensitive: bool = False,
    limit: int = _DEFAULT_LIMIT,
    _sandbox: Any = None,
) -> str:
    """pattern: Regex to search for (Python `re` syntax)
    path: Glob pattern scoping files to search (default `**/*`)
    case_insensitive: Case-insensitive match (default false)
    limit: Max matching lines to return (default 200, max 2000)
    """
    if _sandbox is None:
        return "Error: sandbox not wired."
    if not pattern:
        return "Error: 'pattern' is required."
    try:
        flags = re.IGNORECASE if case_insensitive else 0
        regex = re.compile(pattern, flags)
    except re.error as e:
        return f"Error: invalid regex: {e}"
    try:
        lim = int(limit) if limit else _DEFAULT_LIMIT
    except (TypeError, ValueError):
        lim = _DEFAULT_LIMIT
    lim = max(1, min(lim, _MAX_LIMIT))

    root = _sandbox.root
    try:
        candidates = [p for p in root.glob(path or "**/*") if p.is_file()]
    except (ValueError, NotImplementedError) as e:
        return f"Error: invalid path glob: {e}"

    matches: list[str] = []
    scanned = 0
    skipped_binary = 0
    skipped_large = 0
    truncated = False

    for p in candidates:
        if len(matches) >= lim:
            truncated = True
            break
        try:
            size = p.stat().st_size
        except OSError:
            continue
        if size > _MAX_FILE_BYTES:
            skipped_large += 1
            continue
        try:
            with p.open("r", encoding="utf-8", errors="strict") as f:
                rel = str(p.relative_to(root))
                for lineno, line in enumerate(f, start=1):
                    if regex.search(line):
                        trimmed = line.rstrip("\n")
                        if len(trimmed) > _MAX_LINE_LEN:
                            trimmed = trimmed[:_MAX_LINE_LEN] + "…"
                        matches.append(f"{rel}:{lineno}:{trimmed}")
                        if len(matches) >= lim:
                            truncated = True
                            break
        except UnicodeDecodeError:
            skipped_binary += 1
            continue
        except OSError:
            continue
        scanned += 1

    header_bits = [f"{len(matches)} match(es)", f"{scanned} file(s) scanned"]
    if skipped_binary:
        header_bits.append(f"{skipped_binary} binary skipped")
    if skipped_large:
        header_bits.append(f"{skipped_large} large skipped")
    if truncated:
        header_bits.append("truncated")
    header = ", ".join(header_bits)

    if not matches:
        return f"{header}"
    return f"{header}\n" + "\n".join(matches)
