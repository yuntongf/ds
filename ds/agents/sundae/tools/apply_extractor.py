"""``apply_extractor`` — run a saved extractor over a file group.

One LLM round-trip, N files. Full extraction output stays in the
sandbox (``extractions/<name>.jsonl``); the tool returns a compact
summary — row counts + 3 sample rows — so the agent sees whether the
extractor is working without pulling all rows into context.
"""

from __future__ import annotations

import json
from typing import Any

from ds.agents.sundae.core.tool import tool


@tool(
    "Run a saved extractor over a file group. Returns a compact "
    "summary (counts + 3 sample rows). Full results land in "
    "`extractions/<name>.jsonl` inside the sandbox; read them with "
    "`read_extraction` or `python_exec`. Pass EITHER `group` (a tag "
    "or template_hint like 'oecd.org/country/*') OR an explicit "
    "`files` list.",
    scope="main",
)
def apply_extractor(
    name: str,
    group: str = "",
    files: list[str] = None,
    timeout: int = 120,
    _sandbox: Any = None,
) -> str:
    """name: The extractor to run (previously saved via save_extractor)
    group: A group tag or template_hint (e.g. 'oecd.org/country/*'); resolves to matching files
    files: Explicit list of sandbox paths (e.g. ['files/abc-usa.html']); alternative to group
    timeout: Seconds for the whole run (default 120, capped at 600)
    """
    if _sandbox is None:
        return "Error: sandbox not wired."
    if not name:
        return "Error: 'name' is required."

    paths: list[str] = list(files) if files else []
    if group:
        paths.extend(_sandbox.resolve_group(group))
    # De-dup preserving order
    seen = set()
    unique_paths = []
    for p in paths:
        if p not in seen:
            seen.add(p)
            unique_paths.append(p)
    if not unique_paths:
        return (
            f"Error: no files to process. Pass 'files=[...]' or tag "
            f"files into a group first. Group lookup for '{group}' returned 0 files."
        )

    try:
        to = int(timeout) if timeout else 120
    except (TypeError, ValueError):
        to = 120
    to = max(10, min(to, 600))

    try:
        summary = _sandbox.apply_extractor(name, unique_paths, timeout=to)
    except FileNotFoundError as e:
        return f"Error: {e}"

    # Record a binding so that future downloads matching the same group
    # (or template_hint) auto-run this extractor. Only bind when the
    # caller explicitly passed a group — explicit files are one-shot.
    if group and summary.get("success", 0) > 0:
        try:
            _sandbox.bind_extractor(group, name)
            summary["bound"] = {"group": group, "extractor": name}
        except Exception:  # noqa: BLE001
            pass
    return json.dumps(summary, indent=1)
