"""``scratchpad`` — keyed external memory that doesn't consume context.

Write findings here once, read them back when needed, drop them when
done. Unlike ``save_document`` (which the collection curates for the
final answer), the scratchpad is for working state: candidate lists,
intermediate totals, notes to self.

The data lives on the :class:`SundaeState` for the duration of one
``answer()`` turn. It is not persisted across agent calls.
"""

from __future__ import annotations

import json
from typing import Any

from ds.agents.sundae.core.tool import tool


_ACTIONS = {"write", "read", "list", "append", "delete", "clear"}


@tool(
    "Store/retrieve keyed notes in an external scratchpad that lives "
    "for this turn only. Use for intermediate candidate lists, running "
    "totals, or anything you'd otherwise have to keep in context. "
    "Actions: write, read, append, list, delete, clear."
)
def scratchpad(
    action: str,
    key: str = "",
    value: str = "",
    _state: Any = None,
) -> str:
    """action: One of write | read | append | list | delete | clear
    key: Scratchpad key (required for write/read/append/delete)
    value: The value to write/append (write/append only)
    """
    if _state is None:
        return "Error: state not wired."
    if action not in _ACTIONS:
        return f"Error: unknown action '{action}'. Options: {sorted(_ACTIONS)}"

    pad = _state.scratchpad

    if action == "write":
        if not key:
            return "Error: 'key' required for write."
        pad[key] = value or ""
        return f"Wrote '{key}' ({len(value or '')} chars). {len(pad)} keys total."

    if action == "append":
        if not key:
            return "Error: 'key' required for append."
        existing = pad.get(key, "")
        sep = "\n" if existing and not existing.endswith("\n") else ""
        pad[key] = existing + sep + (value or "")
        return f"Appended to '{key}' (now {len(pad[key])} chars)."

    if action == "read":
        if not key:
            return "Error: 'key' required for read."
        if key not in pad:
            return f"Error: no key '{key}'. Existing keys: {sorted(pad)}"
        return pad[key]

    if action == "delete":
        if not key:
            return "Error: 'key' required for delete."
        pad.pop(key, None)
        return f"Deleted '{key}'. {len(pad)} keys remain."

    if action == "clear":
        pad.clear()
        return "Scratchpad cleared."

    # list
    if not pad:
        return "Scratchpad is empty."
    summary = {k: {"bytes": len(v), "preview": v[:80]} for k, v in pad.items()}
    return f"{len(pad)} keys\n" + json.dumps(summary, indent=1)
