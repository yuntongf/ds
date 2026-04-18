"""Sundae tools — register every ``@tool``-decorated class here.

Import this module to populate ``sundae.core.registry``. Each submodule
defines one tool class via the ``@tool`` decorator from
``sundae.core.tool``; this file instantiates each and registers it.

Tools are grouped by concern:
- **retrieval**: search, read_url, extract_from_url, fetch_js, fetch_json,
  ask_url, download
- **sandbox**: python_exec, bash_exec, list_sandbox_files
- **extractors**: tag_files, save_extractor, apply_extractor,
  read_extraction, list_extractors
- **utilities**: scratchpad, join_lists
- **orchestration**: delegate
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
    save_extractor as _save_ext_mod,
    apply_extractor as _apply_ext_mod,
    read_extraction as _read_ext_mod,
    list_extractors as _list_ext_mod,
    tag_files as _tag_mod,
    unbind_extractor as _unbind_mod,
    scratchpad as _scratchpad_mod,
    join_lists as _join_mod,
    derive_fact as _derive_fact_mod,
    get_fact as _get_fact_mod,
    delegate as _delegate_mod,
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
    # Extractors — write once, apply to many
    (_tag_mod.tag_files, "extractors/tag_files"),
    (_save_ext_mod.save_extractor, "extractors/save_extractor"),
    (_apply_ext_mod.apply_extractor, "extractors/apply_extractor"),
    (_read_ext_mod.read_extraction, "extractors/read_extraction"),
    (_list_ext_mod.list_extractors, "extractors/list_extractors"),
    (_unbind_mod.unbind_extractor, "extractors/unbind_extractor"),
    # Utilities
    (_scratchpad_mod.scratchpad, "util/scratchpad"),
    (_join_mod.join_lists, "util/join_lists"),
    (_derive_fact_mod.derive_fact, "util/derive_fact"),
    (_get_fact_mod.get_fact, "util/get_fact"),
    # Orchestration
    (_delegate_mod.delegate, "orchestration/delegate"),
]

for cls, path in _TOOLS:
    registry.register(cls(), path=path)


def all_tool_names() -> list[str]:
    """Convenience for the default tool set."""
    return [cls().name for cls, _ in _TOOLS]
