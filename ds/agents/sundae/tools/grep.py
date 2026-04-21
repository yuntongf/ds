"""``grep`` — regex search over sandbox files."""

from __future__ import annotations

import json
import re
from typing import Any

from ds.agents.sundae.core.tool import tool


_MAX_FILES_SCANNED = 2000
_MAX_MATCH_LINE_LEN = 400
_DEFAULT_LIMIT = 100


@tool(
    "Search sandbox files for a regex pattern. Files are selected by a "
    "glob (default '**/*' — every file under the sandbox root). Output "
    "modes: 'content' (matching lines with file:line prefix), "
    "'files_with_matches' (paths only), 'count' (per-file match counts). "
    "Binary-looking files are skipped. Pattern uses Python 're' syntax."
)
def grep(
    pattern: str,
    glob: str = "**/*",
    output_mode: str = "content",
    case_insensitive: bool = False,
    limit: int = _DEFAULT_LIMIT,
    _sandbox: Any = None,
) -> str:
    """pattern: Regex pattern (Python 're' syntax, e.g. 'def \\w+').
    glob: Glob selecting files to scan, relative to sandbox root (default '**/*').
    output_mode: 'content' | 'files_with_matches' | 'count' (default 'content').
    case_insensitive: Match without regard to case.
    limit: Max results to return (lines for 'content', files otherwise).
    """
    if _sandbox is None:
        return "Error: sandbox not wired."
    if not pattern:
        return "Error: 'pattern' is required."
    if glob.startswith("/") or ".." in glob.split("/"):
        return "Error: glob must be sandbox-relative (no '/' prefix or '..')."
    if output_mode not in ("content", "files_with_matches", "count"):
        return (
            f"Error: unknown output_mode '{output_mode}'. "
            "Options: content, files_with_matches, count."
        )

    flags = re.IGNORECASE if case_insensitive else 0
    try:
        regex = re.compile(pattern, flags)
    except re.error as e:
        return f"Error: bad regex: {e}"

    root = _sandbox.root
    try:
        candidates = [p for p in root.glob(glob) if p.is_file()]
    except (ValueError, OSError) as e:
        return f"Error: {type(e).__name__}: {e}"

    if len(candidates) > _MAX_FILES_SCANNED:
        candidates = candidates[:_MAX_FILES_SCANNED]
        scan_truncated = True
    else:
        scan_truncated = False

    content_hits: list[str] = []
    file_hits: list[str] = []
    counts: list[dict] = []
    total_content_hits = 0
    total_files_with_hits = 0

    for p in candidates:
        try:
            raw = p.read_bytes()
        except OSError:
            continue
        if b"\x00" in raw[:4096]:
            continue
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text = raw.decode("latin-1")
            except Exception:  # noqa: BLE001
                continue

        rel = str(p.relative_to(root))
        file_count = 0
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not regex.search(line):
                continue
            file_count += 1
            total_content_hits += 1
            if output_mode == "content" and len(content_hits) < limit:
                trimmed = line if len(line) <= _MAX_MATCH_LINE_LEN else (
                    line[:_MAX_MATCH_LINE_LEN] + "…"
                )
                content_hits.append(f"{rel}:{lineno}:{trimmed}")

        if file_count > 0:
            total_files_with_hits += 1
            if output_mode == "files_with_matches" and len(file_hits) < limit:
                file_hits.append(rel)
            if output_mode == "count" and len(counts) < limit:
                counts.append({"path": rel, "matches": file_count})

    scanned = len(candidates)
    scan_note = (
        f" (scan truncated at {_MAX_FILES_SCANNED} files)" if scan_truncated else ""
    )

    if output_mode == "content":
        if not content_hits:
            return f"No matches in {scanned} file(s){scan_note}."
        truncated = total_content_hits > len(content_hits)
        header = (
            f"{total_content_hits} match{'es' if total_content_hits != 1 else ''} "
            f"across {total_files_with_hits} file(s), scanned {scanned}{scan_note}"
        )
        if truncated:
            header += f" (showing first {len(content_hits)})"
        return header + "\n" + "\n".join(content_hits)

    if output_mode == "files_with_matches":
        if not file_hits:
            return f"No matches in {scanned} file(s){scan_note}."
        truncated = total_files_with_hits > len(file_hits)
        header = f"{total_files_with_hits} file(s) matched, scanned {scanned}{scan_note}"
        if truncated:
            header += f" (showing first {len(file_hits)})"
        return header + "\n" + "\n".join(file_hits)

    # count
    if not counts:
        return f"No matches in {scanned} file(s){scan_note}."
    counts.sort(key=lambda r: r["matches"], reverse=True)
    truncated = total_files_with_hits > len(counts)
    header = (
        f"{total_content_hits} match(es) across {total_files_with_hits} file(s), "
        f"scanned {scanned}{scan_note}"
    )
    if truncated:
        header += f" (showing first {len(counts)})"
    return header + "\n" + json.dumps(counts, indent=1)
