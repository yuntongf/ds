"""Sundae tools — register every ``@tool``-decorated class here.

The agent's *default* surface is intentionally tiny:

    search, fetch, batch, download, python_exec

``fetch`` subsumes the old read_url / ask_url / extract_from_url /
fetch_js / fetch_json by auto-routing on size + content-type + SPA
detection. ``batch`` subsumes batch_ask but refuses to run on a guessed
URL template — pre-discovered ``urls`` or a ``search_template`` is
required. The framework prevents the expensive failure modes the old
8-tool surface enabled.

The legacy retrieval tools and the supporting extractor/scratchpad/
delegate tools remain registered (other code paths still call them
internally) but aren't in the default schema list. Pass them explicitly
via ``SundaeAgent(tool_names=[...])`` to reactivate.
"""

from __future__ import annotations

from ds.agents.sundae.core.tool import registry

from ds.agents.sundae.tools import (
    search as _search_mod,
    read_url as _read_url_mod,
    extract_from_url as _extract_mod,
    fetch as _fetch_mod,
    fetch_js as _fetch_js_mod,
    fetch_json as _fetch_json_mod,
    ask_url as _ask_url_mod,
    batch_ask as _batch_ask_mod,
    download as _download_mod,
    python_exec as _py_mod,
    bash_exec as _bash_mod,
    list_sandbox_files as _lsb_mod,
    glob as _glob_mod,
    grep as _grep_mod,
    save_extractor as _save_ext_mod,
    apply_extractor as _apply_ext_mod,
    read_extraction as _read_ext_mod,
    list_extractors as _list_ext_mod,
    tag_files as _tag_mod,
    unbind_extractor as _unbind_mod,
    scratchpad as _scratchpad_mod,
    join_lists as _join_mod,
    delegate as _delegate_mod,
)

# All tools — registered, but only the DEFAULT subset below is exposed
# to the agent unless the caller overrides ``SundaeAgent.tool_names``.
_TOOLS = [
    # Default surface — exposed to the agent
    (_search_mod.search, "retrieval/search"),
    (_fetch_mod.fetch, "retrieval/fetch"),
    (_batch_ask_mod.batch_ask, "retrieval/batch"),
    (_download_mod.download, "retrieval/download"),
    (_py_mod.python_exec, "sandbox/python_exec"),
    # Legacy retrieval — registered for explicit opt-in / internal use
    (_read_url_mod.read_url, "retrieval/read_url"),
    (_extract_mod.extract_from_url, "retrieval/extract_from_url"),
    (_fetch_js_mod.fetch_js, "retrieval/fetch_js"),
    (_fetch_json_mod.fetch_json, "retrieval/fetch_json"),
    (_ask_url_mod.ask_url, "retrieval/ask_url"),
    # Sandbox extras
    (_bash_mod.bash_exec, "sandbox/bash_exec"),
    (_lsb_mod.list_sandbox_files, "sandbox/list_sandbox_files"),
    (_glob_mod.glob, "sandbox/glob"),
    (_grep_mod.grep, "sandbox/grep"),
    # Extractor primitives (used internally by batch)
    (_tag_mod.tag_files, "extractors/tag_files"),
    (_save_ext_mod.save_extractor, "extractors/save_extractor"),
    (_apply_ext_mod.apply_extractor, "extractors/apply_extractor"),
    (_read_ext_mod.read_extraction, "extractors/read_extraction"),
    (_list_ext_mod.list_extractors, "extractors/list_extractors"),
    (_unbind_mod.unbind_extractor, "extractors/unbind_extractor"),
    # Utilities — mostly subsumed by SemanticStore now
    (_scratchpad_mod.scratchpad, "util/scratchpad"),
    (_join_mod.join_lists, "util/join_lists"),
    # Orchestration
    (_delegate_mod.delegate, "orchestration/delegate"),
]

for cls, path in _TOOLS:
    registry.register(cls(), path=path)


_DEFAULT_TOOL_NAMES = (
    "search",
    "fetch",
    "batch",
    "download",
    "python_exec",
)


def all_tool_names() -> list[str]:
    """Default tool set exposed to the agent.

    Five-tool surface: search, fetch, batch, download, python_exec.
    Other registered tools remain callable when explicitly requested via
    ``SundaeAgent(tool_names=[...])``.
    """
    return list(_DEFAULT_TOOL_NAMES)


def all_registered_tool_names() -> list[str]:
    """Every tool registered with the global registry (legacy + default)."""
    return [cls().name for cls, _ in _TOOLS]
