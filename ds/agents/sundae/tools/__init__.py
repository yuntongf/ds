"""Sundae tools — register every ``@tool``-decorated class here.

Import this module to populate ``sundae.core.registry``. Each submodule
defines one tool class via the ``@tool`` decorator from
``sundae.core.tool``; this file instantiates each and registers it.

Tools are grouped by concern:
- **retrieval**: search, read_url, extract_from_url, fetch_js, fetch_json,
  ask_url, batch_ask, download
- **sandbox**: python_exec, bash_exec, list_sandbox_files
"""

from __future__ import annotations

from ds.agents.sundae.core.tool import registry

from ds.agents.sundae.tools import (
    search as _search_mod,
    read_url as _read_url_mod,
    extract_from_url as _extract_mod,
    fetch_js as _fetch_js_mod,
    fetch_json as _fetch_json_mod,
    ask_url as _ask_url_mod,
    batch_ask as _batch_ask_mod,
    download as _download_mod,
    python_exec as _py_mod,
    bash_exec as _bash_mod,
    list_sandbox_files as _lsb_mod,
)

_TOOLS = [
    # Retrieval — discovery
    (_search_mod.search, "retrieval/search"),
    # Retrieval — surgical fetch
    (_read_url_mod.read_url, "retrieval/read_url"),
    (_extract_mod.extract_from_url, "retrieval/extract_from_url"),
    (_fetch_js_mod.fetch_js, "retrieval/fetch_js"),
    (_fetch_json_mod.fetch_json, "retrieval/fetch_json"),
    (_ask_url_mod.ask_url, "retrieval/ask_url"),
    (_batch_ask_mod.batch_ask, "retrieval/batch_ask"),
    (_download_mod.download, "retrieval/download"),
    # Sandbox
    (_py_mod.python_exec, "sandbox/python_exec"),
    (_bash_mod.bash_exec, "sandbox/bash_exec"),
    (_lsb_mod.list_sandbox_files, "sandbox/list_sandbox_files"),
]

for cls, path in _TOOLS:
    registry.register(cls(), path=path)


def all_tool_names() -> list[str]:
    """Convenience for the default tool set."""
    return [cls().name for cls, _ in _TOOLS]
