"""Stale tool-output compression for the conversation history.

After the LLM has processed a tool result, the raw output sits in the
``messages`` list and is re-read on every subsequent turn. For dead
ends — failed fetches, skeleton pages, empty searches, delegations
that returned "not found" with no derivations — that's pure waste:
the LLM has already absorbed the lesson ("this URL/tool combo
doesn't work") but keeps paying tokens for the verbose evidence.

This module rewrites such tool messages in place to a one-line
summary. It runs at the end of every loop round, after results are
appended and before the next LLM call.

Why this is safe:
- The :class:`FactStore` keeps the *full* tool output in its private
  cache. Structural verification reads from there, not from
  ``messages``. Compressing the conversation never breaks substring
  checks.
- Derived facts already capture the load-bearing claims; the LLM
  doesn't need to re-read raw evidence after that.
- The fact id reference is preserved so the LLM can call
  ``get_fact(id=…)`` to pull the original content back if needed.

Why this is conservative:
- The most recent ``keep_recent_turns`` tool messages are NEVER
  compressed — the LLM is actively reasoning about them on the next
  round.
- Only tool messages matching a recognized "dead end" pattern get
  rewritten. Unknown shapes are left intact.
- A previously-compressed message carries a marker so we don't
  double-compress.
"""

from __future__ import annotations

import re

from ds.agents.sundae.core.facts import FactStore

# Don't compress these many most-recent tool results — the LLM may
# still be reasoning about them on the next turn.
DEFAULT_KEEP_RECENT = 3

# Tool messages already compressed once carry this marker so we don't
# re-process them.
_COMPRESSED_MARKER = "[compressed]"

# Regex for the fact-id hint the loop appends to every tool result.
_FACT_ID_RE = re.compile(r"\[fact:(f_[A-Za-z0-9_]+)\]")

# Skeleton-page markers (mirrors detect_skeleton in _fetch_utils, but
# operates on the post-fetch tool message text rather than raw HTML).
_SKELETON_HINTS = (
    'id="__next"',
    'id="__nuxt"',
    'id="root"',
    'id="app"',
    "data-reactroot",
    "Please enable JavaScript",
    "JavaScript is required",
)

# Fetch errors and tool errors that the loop emits. See _fetch_utils
# (`[fetch_error]`) and the loop's "ERROR: …" wrapper for failed
# tool execution.
_TOOL_ERROR_PREFIX = "ERROR:"
_FETCH_ERROR_PREFIX = "[fetch_error]"
_ASK_URL_ERROR_PREFIX = "[ask_url_error]"


def compress_tool_messages(
    messages: list[dict],
    fact_store: FactStore | None,
    *,
    keep_recent_turns: int = DEFAULT_KEEP_RECENT,
) -> dict:
    """Rewrite stale tool messages in ``messages`` in place.

    Returns a small telemetry dict ``{compressed_count, bytes_saved}``.
    """
    if not messages:
        return {"compressed_count": 0, "bytes_saved": 0}

    tool_indices = [
        i for i, m in enumerate(messages) if m.get("role") == "tool"
    ]
    if len(tool_indices) <= keep_recent_turns:
        return {"compressed_count": 0, "bytes_saved": 0}

    cutoff = tool_indices[-keep_recent_turns]

    load_bearing = _collect_load_bearing_ids(fact_store)

    compressed_count = 0
    bytes_saved = 0

    for i in tool_indices:
        if i >= cutoff:
            break
        msg = messages[i]
        content = msg.get("content") or ""
        if not content or _COMPRESSED_MARKER in content[:64]:
            continue

        new_content = _maybe_compress(content, load_bearing)
        if new_content is None or len(new_content) >= len(content):
            continue

        bytes_saved += len(content) - len(new_content)
        msg["content"] = new_content
        compressed_count += 1

    return {
        "compressed_count": compressed_count,
        "bytes_saved": bytes_saved,
    }


# ── Load-bearing detection ─────────────────────────────────────────


def _collect_load_bearing_ids(fact_store: FactStore | None) -> set[str]:
    """Return fact ids that any derivation transitively depends on.

    These were used to build a load-bearing claim. We still allow
    compression for them when their raw text is a long excerpt that
    the agent has already distilled — but we keep more of the body
    so the LLM can quote back from it if asked.
    """
    if fact_store is None:
        return set()
    try:
        facts = fact_store.all()
    except Exception:  # noqa: BLE001
        return set()
    by_id = {f.id: f for f in facts}
    parents: set[str] = set()
    for f in facts:
        src = f.source or {}
        if src.get("type") != "derivation":
            continue
        stack = list(src.get("from_") or [])
        while stack:
            fid = stack.pop()
            if fid in parents:
                continue
            parents.add(fid)
            parent_fact = by_id.get(fid)
            if parent_fact is None:
                continue
            psrc = parent_fact.source or {}
            if psrc.get("type") == "derivation":
                stack.extend(psrc.get("from_") or [])
    return parents


# ── Per-message compression ────────────────────────────────────────


def _maybe_compress(content: str, load_bearing: set[str]) -> str | None:
    """Return the compressed content, or ``None`` to leave it alone."""
    fact_id = _extract_fact_id(content)
    body = _strip_fact_hint(content)

    kind, summary = _classify(body)

    # Recognized dead-end → always compress regardless of load-bearing.
    if kind != "normal":
        return _format_compressed(fact_id, kind, summary)

    # Normal output. If it's load-bearing AND long, trim to a head
    # excerpt — the full text is in the fact store.
    if fact_id in load_bearing and len(body) > 1500:
        head = body[:600].rstrip()
        summary = (
            f"load-bearing tool output, head excerpt only "
            f"(full {len(body):,} chars cached in fact store):\n{head}…"
        )
        return _format_compressed(fact_id, "trimmed", summary)

    return None


def _classify(body: str) -> tuple[str, str]:
    """Return ``(kind, one-line summary)`` for a tool-result body."""
    stripped = (body or "").strip()
    if not stripped:
        return "empty", "empty output"

    # Tool-execution failure (the loop wraps with "ERROR: …").
    if stripped.startswith(_TOOL_ERROR_PREFIX):
        first_line = stripped.split("\n", 1)[0]
        return "error", first_line[:240]

    # Fetch errors (HTTP failures, skeleton-page detection, etc.).
    if stripped.startswith(_FETCH_ERROR_PREFIX) or stripped.startswith(
        _ASK_URL_ERROR_PREFIX
    ):
        first_line = stripped.split("\n", 1)[0]
        url_m = re.search(r"URL:\s*(\S+)", stripped)
        url_part = f" ({url_m.group(1)})" if url_m else ""
        return "fetch_error", f"{first_line[:200]}{url_part}"

    # Search returned zero results.
    if re.search(r"\b0 results\b", stripped, re.IGNORECASE):
        first_line = stripped.split("\n", 1)[0]
        return "empty_search", first_line[:200]

    # Sub-agent delegation that produced nothing usable.
    if _looks_like_dead_delegation(stripped):
        return "dead_delegation", _summarize_delegation(stripped)

    # JS skeleton page that slipped past the fetch-layer detector.
    if _looks_like_skeleton(stripped):
        first_line = stripped.split("\n", 1)[0][:120]
        return "skeleton", (
            f"SPA skeleton ({len(stripped):,} chars of chrome only); "
            f"first line: {first_line!r}"
        )

    return "normal", ""


# ── Detectors ──────────────────────────────────────────────────────


def _looks_like_skeleton(body: str) -> bool:
    """Cheap heuristic: chrome-only HTML with no real data."""
    if len(body) > 14_000:
        return False
    if any(hint in body for hint in _SKELETON_HINTS):
        return True
    # Tag-heavy body with no numeric/year tokens in the first 4KB.
    if body.count("<") > max(40, len(body) * 0.05):
        if not re.search(r"\b(19|20)\d{2}\b", body[:4000]) and not re.search(
            r"\b\d+\.\d+\b", body[:4000]
        ):
            return True
    return False


def _looks_like_dead_delegation(body: str) -> bool:
    """A delegate(...) JSON payload with no derivations and a 'not found' shape."""
    if '"narrative"' not in body:
        return False
    if not re.search(r'"new_derivation_ids"\s*:\s*\[\s*\]', body):
        return False
    low = body.lower()
    return (
        "not found" in low
        or "could not" in low
        or "unable to" in low
        or "cannot determine" in low
    )


def _summarize_delegation(body: str) -> str:
    sub_id = _json_str_field(body, "sub_id") or "?"
    role = _json_str_field(body, "role") or "?"
    nar = _json_str_field(body, "narrative") or ""
    nar_head = nar.replace("\n", " ").strip()[:160]
    tail = f" — {nar_head}…" if nar_head else ""
    return (
        f"delegation {sub_id} ({role}) → no derivations produced{tail}"
    )


def _json_str_field(body: str, key: str) -> str | None:
    m = re.search(rf'"{re.escape(key)}"\s*:\s*"((?:\\.|[^"\\])*)"', body)
    if not m:
        return None
    try:
        # Decode JSON escapes (e.g. \n, \") in the captured value.
        return re.sub(r'\\(.)', lambda mm: mm.group(1), m.group(1))
    except Exception:  # noqa: BLE001
        return m.group(1)


def _extract_fact_id(content: str) -> str | None:
    m = _FACT_ID_RE.search(content)
    return m.group(1) if m else None


def _strip_fact_hint(content: str) -> str:
    """Cut the trailing ``[fact:f_xxx] — you may cite…`` hint block.

    The loop appends it after ``\\n\\n`` so we slice at the marker and
    strip trailing whitespace.
    """
    m = _FACT_ID_RE.search(content)
    if not m:
        return content
    return content[: m.start()].rstrip()


def _format_compressed(
    fact_id: str | None, kind: str, summary: str
) -> str:
    """Build the replacement content for a compressed tool message.

    Format kept tight on purpose — every char here costs tokens on
    every subsequent turn. The fact id is enough for the LLM to
    re-fetch via ``get_fact`` if it ever needs the full output back.
    """
    fact_ref = f" [fact:{fact_id}]" if fact_id else ""
    return f"{_COMPRESSED_MARKER} {kind}:{fact_ref} {summary}"
