"""``list_extractors`` — show extractors currently saved in the sandbox."""

from __future__ import annotations

import json
from typing import Any

from ds.agents.sundae.core.tool import tool


@tool(
    "List the names of all extractor scripts saved in this sandbox, "
    "plus any extractions produced so far. Use to check before "
    "writing a new extractor — you may already have one.",
    scope="main",
)
def list_extractors(_sandbox: Any = None) -> str:
    """(no args)"""
    if _sandbox is None:
        return "Error: sandbox not wired."
    names = _sandbox.list_extractors()
    extractions = sorted(p.stem for p in _sandbox.extractions_dir.glob("*.jsonl"))
    return json.dumps({"extractors": names, "extractions": extractions}, indent=1)
