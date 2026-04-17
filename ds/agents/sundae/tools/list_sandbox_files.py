"""``list_sandbox_files`` — show what's in the sandbox."""

from __future__ import annotations

import json
from typing import Any

from ds.agents.sundae.core.tool import tool


@tool(
    "List files currently in the sandbox (path, bytes, mtime). Use this "
    "after downloads to remind yourself what's available to python_exec "
    "and bash_exec."
)
def list_sandbox_files(_sandbox: Any = None) -> str:
    """(no args)"""
    if _sandbox is None:
        return "Error: sandbox not wired."
    entries = _sandbox.list_files()
    if not entries:
        return "Sandbox is empty."
    return f"{len(entries)} files\n" + json.dumps(entries, indent=1)
