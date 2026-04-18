"""``get_fact`` — inspect a specific fact by id.

The main agent can't call retrieval tools directly; sub-agents return
structured payloads whose ``new_tool_result_ids`` and
``new_derivation_ids`` are just handles. Use ``get_fact(fid)`` to
pull back the full record — claim, source type, and the tool-result
excerpt or derivation rule — so the main agent can judge the evidence
before citing it.

Batched form: pass ``ids=[...]`` to fetch several at once.
"""

from __future__ import annotations

import json
from typing import Any

from ds.agents.sundae.core.tool import tool


@tool(
    "Inspect a fact by id. Returns {id, claim, origin, source} where "
    "source is either {type:'tool_result', tool, call_id, excerpt} or "
    "{type:'derivation', from_, rule}. Pass `id` for one fact or `ids` "
    "for several. Use this to read the evidence behind a fact id "
    "returned by `delegate` before relying on it.",
    scope="main",
)
def get_fact(
    id: str = "",
    ids: list[str] = None,
    _state: Any = None,
) -> str:
    """id: A single fact id (e.g. 'f_abc12345' or 'f_d001')
    ids: List of fact ids to fetch in one call
    """
    if _state is None or not hasattr(_state, "fact_store"):
        return "Error: fact store not wired."
    targets: list[str] = []
    if id:
        targets.append(str(id))
    if ids:
        targets.extend(str(x) for x in ids)
    if not targets:
        return "Error: pass 'id' or 'ids'."

    store = _state.fact_store
    out = []
    for fid in targets:
        fact = store.get(fid)
        if fact is None:
            out.append({"id": fid, "error": "not found"})
            continue
        out.append(fact.as_dict())
    if len(out) == 1:
        return json.dumps(out[0], indent=1)
    return json.dumps(out, indent=1)
