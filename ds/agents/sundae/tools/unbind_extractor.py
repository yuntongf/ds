"""``unbind_extractor`` — stop auto-applying an extractor to a group.

After ``apply_extractor(name, group=X)`` succeeds, the sandbox binds
``X → name``: every subsequent download whose template_hint or group
matches ``X`` auto-runs the extractor and appends to
``extractions/<name>.jsonl``. Call ``unbind_extractor(group)`` to
sever that binding — useful when the schema changed or you want the
auto-runs to stop.
"""

from __future__ import annotations

import json
from typing import Any

from ds.agents.sundae.core.tool import tool


@tool(
    "Remove an extractor binding so new downloads matching this group "
    "stop auto-extracting. Pass no args to list current bindings.",
    scope="main",
)
def unbind_extractor(group: str = "", _sandbox: Any = None) -> str:
    """group: The group / template_hint to unbind. Omit to list bindings.
    """
    if _sandbox is None:
        return "Error: sandbox not wired."
    if not group:
        bindings = _sandbox.list_bindings()
        if not bindings:
            return "No bindings."
        return json.dumps(bindings, indent=1)
    removed = _sandbox.unbind_extractor(group)
    if removed:
        return f"Unbound '{group}'."
    return f"No binding for '{group}'."
