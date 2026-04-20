"""Shared URL blocklist — used by agents/tools to refuse lookups of
benchmark answer sources (e.g. the Hugging Face dataset page for a
benchmark whose questions the agent is currently being tested on).

Patterns are configured per-run (typically from the active benchmark)
and pushed via :func:`set_blocked_patterns` before the agent starts
answering. Enforcement lives in the tool layer: the `search` tool drops
matching results, and `fetch` / `download` refuse matching URLs.

Pattern semantics — each entry is matched case-insensitively against
both the URL's host (e.g. ``huggingface.co``) and the full URL:

- Plain substring (no ``*``): matches if it appears as a substring of
  either the host or the full URL. Good default for "block anything
  on this site path" (e.g. ``huggingface.co/datasets/google/deepsearchqa``).
- Glob (contains ``*`` or ``?``): matched via ``fnmatch`` against both
  host and full URL. Use for wildcard subdomains or path segments.
"""

from __future__ import annotations

import fnmatch
import threading
from urllib.parse import urlparse


_PATTERNS: list[str] = []
_LOCK = threading.Lock()


def set_blocked_patterns(patterns: list[str] | None) -> None:
    """Replace the active blocklist. Pass ``None`` or ``[]`` to clear."""
    global _PATTERNS
    cleaned = [p.strip() for p in (patterns or []) if p and p.strip()]
    with _LOCK:
        _PATTERNS = cleaned


def blocked_patterns() -> list[str]:
    """Snapshot of the active blocklist."""
    with _LOCK:
        return list(_PATTERNS)


def is_blocked(url: str) -> tuple[bool, str]:
    """Return ``(True, matched_pattern)`` if the URL is blocked, else
    ``(False, "")``. Matching is case-insensitive.
    """
    if not url:
        return False, ""
    try:
        parsed = urlparse(url)
    except ValueError:
        return False, ""
    host = (parsed.netloc or "").lower()
    full = url.lower()
    # "host + path + query" — the form most human-written glob patterns
    # target (e.g. ``kaggle.com/*deepsearchqa*``), since schemes are
    # interchangeable and rarely meaningful for a blocklist.
    path = parsed.path or ""
    query = ("?" + parsed.query) if parsed.query else ""
    hostpath = (host + path + query).lower()
    for p in blocked_patterns():
        pat = p.lower()
        if any(ch in pat for ch in "*?["):
            # fnmatchcase against each form; also try a bracketed
            # version so "foo*" matches anywhere inside hostpath/full.
            if (
                fnmatch.fnmatchcase(host, pat)
                or fnmatch.fnmatchcase(hostpath, pat)
                or fnmatch.fnmatchcase(full, pat)
            ):
                return True, p
        else:
            if pat in host or pat in hostpath or pat in full:
                return True, p
    return False, ""


def block_reason(matched_pattern: str) -> str:
    """Human-readable error string to return from tools that refuse a URL."""
    return (
        f"Error: URL blocked by benchmark integrity policy "
        f"(matched pattern: {matched_pattern!r}). The task is to research "
        f"the answer from primary sources, not retrieve it from the "
        f"benchmark's published answer key. Do not look for mirrors, "
        f"archives, or re-phrased queries to work around this block — "
        f"pivot to the underlying primary source instead."
    )
