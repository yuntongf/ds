"""``tag_files`` — attach a group tag to sandbox files.

Groups are named sets of "same-shape" files. In most cases you don't
need to call this — the sandbox auto-assigns a ``template_hint`` when
you download a second URL that shares a path-prefix with earlier
downloads. Use ``tag_files`` when you want an explicit human-readable
name, or to group files the auto-heuristic missed.
"""

from __future__ import annotations

import json
from typing import Any

from ds.agents.sundae.core.tool import tool


@tool(
    "Tag sandbox files with a group name. Either pass explicit "
    "`files=[...]` paths, or a `pattern` (fnmatch-style glob against "
    "source_url or template_hint, e.g. '*oecd.org/country/*'). Most "
    "groups get auto-assigned on download via template_hint — use "
    "this only when the auto-tag doesn't fit or when you want a "
    "human-readable name.",
    scope="main",
)
def tag_files(
    group: str,
    files: list[str] = None,
    pattern: str = "",
    _sandbox: Any = None,
) -> str:
    """group: The tag to apply (e.g. 'oecd_country')
    files: Explicit list of sandbox paths to tag
    pattern: fnmatch glob applied to source_url and template_hint
    """
    if _sandbox is None:
        return "Error: sandbox not wired."
    if not group:
        return "Error: 'group' is required."
    if not files and not pattern:
        return "Error: pass 'files' and/or 'pattern'."
    try:
        result = _sandbox.tag_files(group, files=files, pattern=pattern or None)
    except ValueError as e:
        return f"Error: {e}"
    return json.dumps(result, indent=1)
