"""``delegate`` — spawn a retrieval sub-agent.

This is the *only* way the main agent can reach outside data. The
main agent's own toolset is intentionally constrained to orchestration
and compute; every search, fetch, download, or scrape goes through a
sub-agent that runs with a retrieval-scoped toolset in a fresh loop
context. The sub-agent returns STRUCTURED claims (fact ids) that the
main agent reasons over, not raw tool outputs.

In-process: sub-agents run on a worker thread of the parent's tool
pool. Multiple delegations in one LLM turn fan out to separate
threads, so parallel research is just "call delegate N times in one
message."

Shared state: the fact store and sandbox are shared between parent
and sub-agent. When the sub-agent's tools execute, their auto-captured
facts land in the same store the parent can inspect. The diff of fact
ids between dispatch-time and return-time is the sub-agent's
contribution — returned explicitly in the structured payload.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.core.loop import agentic_loop
from ds.agents.sundae.core.prompts import SUB_AGENT_SYSTEM as _SUB_AGENT_SYSTEM
from ds.agents.sundae.core.router import build_priors_message, route_subagent
from ds.agents.sundae.core.tool import tool

_DEFAULT_ROLE = "retrieval sub-agent"
_DEFAULT_MAX_ROUNDS = 10

@tool(
    "Delegate a focused retrieval task to a sub-agent. The main agent "
    "cannot fetch, search, scrape, or download directly — delegation "
    "is the ONLY path to outside data. Returns a JSON payload: "
    "{narrative, new_derivations, new_tool_result_ids, "
    "new_derivation_ids, new_fact_count}. `new_derivations` is a list "
    "of {id, claim, rule, from_} — the sub-agent's load-bearing "
    "conclusions inlined so you can cite their ids directly without "
    "calling get_fact. `new_tool_result_ids` are IDs only (bulk "
    "evidence); use get_fact(id) to inspect any that look relevant. "
    "Several delegations in one message run in parallel.",
    scope="main",
)
def delegate(
    task: str,
    role: str = _DEFAULT_ROLE,
    tools: list = None,
    max_rounds: int = _DEFAULT_MAX_ROUNDS,
    _router: Any = None,
    _registry: Any = None,
    _state: Any = None,
    _sandbox: Any = None,
    _model: str = "",
    _cost_tracker: Any = None,
) -> str:
    """task: Detailed task description for the sub-agent
    role: Specialty (e.g. 'web researcher', 'table extractor', 'API caller')
    tools: Tool names available to the sub-agent. Defaults to all retrieval-scoped tools if omitted.
    max_rounds: Cap on the sub-agent's tool rounds (default 10)
    """
    if _router is None or _registry is None or _state is None:
        return "Error: delegation plumbing not wired."
    if not task:
        return "Error: 'task' is required."

    # Default tools: everything registered as retrieval-scoped.
    if not tools:
        try:
            tools = _registry.names_for_scope("retrieval")
        except Exception:  # noqa: BLE001
            tools = [
                "search", "read_url", "extract_from_url", "fetch_js",
                "fetch_json", "ask_url", "batch_ask", "download",
                "python_exec", "scratchpad", "derive_fact",
            ]

    sub_id = f"sub-{uuid.uuid4().hex[:6]}"
    schemas = _registry.get_schemas(tools)
    if not schemas:
        return f"Error: no valid tools for sub-agent from {tools}."

    # Routing layer: decide whether to pre-load priors from earlier
    # sub-agents that touched the same sources. Stateless — reads the
    # shared fact store, returns a decision, no side-effects beyond the
    # emitted event.
    fact_store = getattr(_state, "fact_store", None)
    decision = route_subagent(task=task, fact_store=fact_store, sub_id=sub_id)

    system = _SUB_AGENT_SYSTEM.format(role=role)
    messages: list[dict] = [{"role": "system", "content": system}]
    priors_msg = build_priors_message(decision)
    if priors_msg:
        messages.append({"role": "user", "content": priors_msg})
    messages.append({"role": "user", "content": task})

    bus.emit(Event("sub.routed", decision.as_event()))
    bus.emit(Event("sub.dispatch", {"sub_id": sub_id, "role": role, "tools": tools}))

    extras = {
        "_state": _state,
        "_sandbox": _sandbox,
        "_router": _router,
        "_registry": _registry,
        "_model": _model,
        "_cost_tracker": _cost_tracker,
    }

    # Snapshot fact ids before the sub-agent runs so we can report back
    # exactly what it contributed (tool_results and derivations).
    ids_before: set[str] = set()
    if fact_store is not None:
        try:
            ids_before = set(fact_store.ids())
        except Exception:  # noqa: BLE001
            ids_before = set()

    try:
        narrative = agentic_loop(
            router=_router,
            registry=_registry,
            messages=messages,
            tool_schemas=schemas,
            tool_extras=extras,
            max_rounds=max_rounds,
            model=_model or "auto",
            caller=sub_id,
            cost_tracker=_cost_tracker,
        )
    except Exception as e:  # noqa: BLE001
        bus.emit(Event("sub.result", {"sub_id": sub_id, "error": str(e)}))
        return json.dumps({
            "sub_id": sub_id,
            "role": role,
            "error": f"{type(e).__name__}: {e}",
            "narrative": "",
            "new_tool_result_ids": [],
            "new_derivation_ids": [],
            "new_fact_count": 0,
        }, indent=1)

    # Collect everything the sub-agent contributed. Derivations are
    # inlined in full (load-bearing conclusions — usually 1-5, small)
    # so the parent gets a direct {id -> claim} mapping without a
    # round-trip through get_fact. Tool_result facts stay as IDs-only
    # (bulk, heavy) — get_fact is the drill-down path.
    new_tool_result_ids: list[str] = []
    new_derivation_ids: list[str] = []
    new_derivations: list[dict] = []
    if fact_store is not None:
        try:
            ids_after = set(fact_store.ids())
            new_ids = sorted(ids_after - ids_before)
            for fid in new_ids:
                f = fact_store.get(fid)
                if not f:
                    continue
                stype = (f.source or {}).get("type")
                if stype == "derivation":
                    new_derivation_ids.append(fid)
                    src = f.source or {}
                    new_derivations.append({
                        "id": fid,
                        "claim": f.claim,
                        "rule": src.get("rule", ""),
                        "from_": list(src.get("from_") or []),
                    })
                else:
                    new_tool_result_ids.append(fid)
        except Exception:  # noqa: BLE001
            pass

    bus.emit(Event("sub.result", {
        "sub_id": sub_id,
        "chars": len(narrative),
        "tool_result_facts": len(new_tool_result_ids),
        "derivation_facts": len(new_derivation_ids),
    }))

    payload = {
        "sub_id": sub_id,
        "role": role,
        "narrative": narrative,
        "new_derivations": new_derivations,
        "new_tool_result_ids": new_tool_result_ids,
        "new_derivation_ids": new_derivation_ids,
        "new_fact_count": len(new_tool_result_ids) + len(new_derivation_ids),
    }
    return json.dumps(payload, indent=1)
