"""``read_extraction`` — read rows from an extractor's output.

Returns up to ``limit`` rows from ``extractions/<name>.jsonl``.
Useful for inspecting results after ``apply_extractor``. For heavy
analysis, skip this and open the jsonl directly in ``python_exec``.
"""

from __future__ import annotations

import json
from typing import Any

from ds.agents.sundae.core.tool import tool


@tool(
    "Read rows from an extractor's output file "
    "(extractions/<name>.jsonl). Supports column selection to thin "
    "rows to just the fields you need. For real analysis — "
    "aggregations, joins, filters — use `python_exec` to read the "
    "jsonl directly.",
    scope="main",
)
def read_extraction(
    name: str,
    limit: int = 50,
    columns: list[str] = None,
    _sandbox: Any = None,
) -> str:
    """name: The extractor name (must match a prior apply_extractor)
    limit: Max rows to return (default 50)
    columns: Optional list of field names to project from `extracted`
    """
    if _sandbox is None:
        return "Error: sandbox not wired."
    if not name:
        return "Error: 'name' is required."
    try:
        lim = int(limit) if limit else 50
    except (TypeError, ValueError):
        lim = 50
    lim = max(1, min(lim, 500))

    try:
        rows = _sandbox.read_extraction(name, limit=lim, columns=columns or None)
    except ValueError as e:
        return f"Error: {e}"
    if not rows:
        return f"No rows yet for '{name}'. Run apply_extractor first."
    return json.dumps(rows, indent=1)
