"""``save_extractor`` — save a reusable Python extraction recipe.

The code must define ``def extract(path: str) -> dict``. That function
gets called for each file in a group (see :func:`apply_extractor`),
running inside the sandbox subprocess, and must return a dict of
extracted fields.
"""

from __future__ import annotations

from typing import Any

from ds.agents.sundae.core.tool import tool


@tool(
    "Save a reusable extractor script. Must define "
    "`def extract(path: str) -> dict`. The function will be called "
    "once per file by `apply_extractor`, running inside the sandbox. "
    "Write the extractor once after inspecting one file; then apply "
    "it to any group of similar files — same schema, same code, no "
    "repeated LLM round-trips.",
    scope="main",
)
def save_extractor(name: str, code: str, _sandbox: Any = None) -> str:
    """name: Name for the extractor (alphanumeric/underscore)
    code: Python source defining `def extract(path: str) -> dict`
    """
    if _sandbox is None:
        return "Error: sandbox not wired."
    if not name or not code:
        return "Error: 'name' and 'code' are required."
    try:
        info = _sandbox.save_extractor(name, code)
    except (SyntaxError, ValueError) as e:
        return f"Error: {e}"
    return (
        f"Saved extractor '{info['name']}' ({info['bytes']} chars) at "
        f"{info['path']}. Call `apply_extractor(name='{info['name']}', "
        f"group=...)` to run it over a file group."
    )
