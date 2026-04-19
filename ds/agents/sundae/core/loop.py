"""Agentic ReAct loop — ported from friday.

Takes a seeded ``messages`` list, a set of tool schemas, and a litellm
router. Drives rounds of LLM → parallel tool execution → LLM until the
model stops calling tools or ``max_rounds`` is reached.

Streams assistant deltas via ``chat.delta`` events and emits
``tool.call``, ``tool.result``, ``llm.call``, and ``cost.summary`` along
the way. The execution layer never prints directly — only emits events.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from ds.agents.sundae.core.compress import compress_tool_messages
from ds.agents.sundae.core.cost import CostTracker
from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.core.tool import ToolRegistry


def agentic_loop(
    *,
    router: Any,
    registry: ToolRegistry,
    messages: list[dict],
    tool_schemas: list[dict],
    tool_extras: dict | None = None,
    max_rounds: int = 15,
    model: str,
    caller: str = "sundae",
    stream_id: str | None = None,
    cost_tracker: CostTracker | None = None,
    max_parallel_tools: int = 8,
) -> str:
    """Drive a ReAct loop. Returns the final assistant text."""
    tool_extras = dict(tool_extras or {})
    final_text = ""

    for round_num in range(max_rounds):
        rounds_left = max_rounds - round_num

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "timeout": 180,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        if rounds_left <= 1:
            # final round: strip tools so the model produces text
            pass
        elif tool_schemas:
            kwargs["tools"] = tool_schemas

        if rounds_left == 3 and tool_schemas:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "You are approaching the tool-call limit. Finish your "
                        "remaining tool calls quickly, then compile your final "
                        "answer. Do not start new research threads."
                    ),
                }
            )

        try:
            assistant_msg, usage_resp = _consume_stream(
                router.completion(**kwargs),
                caller=caller,
                stream_id=stream_id,
            )
        except Exception as e:  # noqa: BLE001
            bus.emit(Event("error", {"caller": caller, "message": f"LLM call failed: {e}"}))
            return f"LLM call failed: {e}"

        if cost_tracker and usage_resp is not None:
            info = cost_tracker.record(usage_resp, model)
            info["caller"] = caller
            bus.emit(Event("llm.call", info))

        tool_calls = assistant_msg.get("tool_calls") or []

        if not tool_calls:
            final_text = assistant_msg.get("content") or ""
            return final_text

        # Mid-turn prose — the LLM said something BEFORE deciding to use
        # tools. That's its reasoning; surface it so the user can follow
        # along without needing to reread the transcript.
        content = assistant_msg.get("content") or ""
        if content.strip():
            bus.emit(Event("llm.thought", {"caller": caller, "text": content}))

        messages.append(assistant_msg)

        parsed_calls: list[tuple[dict, str, dict]] = []
        for tc in tool_calls:
            fn_name = tc.get("function", {}).get("name", "")
            raw_args = tc.get("function", {}).get("arguments", "") or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}
                bus.emit(
                    Event(
                        "warning",
                        {"caller": caller, "message": f"Failed to parse args for {fn_name}"},
                    )
                )
            parsed_calls.append((tc, fn_name, args))
            bus.emit(Event("tool.call", {"caller": caller, "tool": fn_name, "args": args}))

        def _run_one(fn_name: str, args: dict):
            return registry.execute(fn_name, **tool_extras, **args)

        workers = min(max_parallel_tools, max(1, len(parsed_calls)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_run_one, n, a) for (_, n, a) in parsed_calls]
            results = [f.result() for f in futures]

        # Tier 1: auto-capture each tool result as a fact if the agent
        # state exposes a fact_store. The fact id is appended to the
        # tool message's content so the LLM can cite it later via
        # derive_fact(..., from_=[fid]).
        fact_store = None
        state_obj = tool_extras.get("_state")
        if state_obj is not None and hasattr(state_obj, "fact_store"):
            fact_store = state_obj.fact_store

        for (tc, fn_name, _args), result in zip(parsed_calls, results):
            bus.emit(
                Event(
                    "tool.result",
                    {
                        "caller": caller,
                        "tool": fn_name,
                        "success": result.success,
                        "output": result.output if result.success else result.error,
                    },
                )
            )
            raw = result.output if result.success else f"ERROR: {result.error}"
            fact_hint = ""
            if fact_store is not None and result.success:
                fact = fact_store.record_tool_result(
                    tool=fn_name,
                    call_id=tc.get("id") or f"{fn_name}:{len(messages)}",
                    full_output=raw,
                )
                fact_hint = (
                    f"\n\n[fact:{fact.id}] — you may cite this id from "
                    f"derive_fact(from_=[\"{fact.id}\"], rule=\"…\") when "
                    f"building an inferred claim on top of this tool output."
                )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id"),
                    "content": raw + fact_hint,
                }
            )

        # End-of-round context hygiene: rewrite stale tool messages
        # (failed fetches, skeleton pages, empty searches, dead
        # delegations) to one-line summaries before the next LLM
        # call re-reads the whole history. Skips the most recent
        # results so the model can still reason over them.
        if fact_store is not None:
            stats = compress_tool_messages(messages, fact_store)
            if stats["compressed_count"]:
                bus.emit(
                    Event(
                        "context.compressed",
                        {
                            "caller": caller,
                            "round": round_num,
                            "compressed_count": stats["compressed_count"],
                            "bytes_saved": stats["bytes_saved"],
                        },
                    )
                )

    return final_text or "Reached maximum tool rounds without a final response."


def _consume_stream(
    stream,
    caller: str = "sundae",
    stream_id: str | None = None,
) -> tuple[dict, object | None]:
    """Drain a litellm streaming response.

    Returns (assistant_message_dict, final_chunk). The assistant message
    has ``content`` and optional ``tool_calls`` suitable for appending to
    the message list. Text deltas are emitted via ``chat.delta`` when
    ``stream_id`` is set.
    """
    content_parts: list[str] = []
    tool_calls_by_index: dict[int, dict] = {}
    final_chunk = None

    for chunk in stream:
        final_chunk = chunk
        try:
            choice = chunk.choices[0]
        except (AttributeError, IndexError):
            continue

        delta = getattr(choice, "delta", None)
        if delta is None:
            continue

        piece = getattr(delta, "content", None)
        if piece:
            content_parts.append(piece)
            if stream_id:
                bus.emit(
                    Event(
                        "chat.delta",
                        {"stream_id": stream_id, "text": piece, "caller": caller},
                    )
                )

        tcs = getattr(delta, "tool_calls", None) or []
        for tc in tcs:
            idx = getattr(tc, "index", 0) or 0
            slot = tool_calls_by_index.setdefault(
                idx,
                {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
            )
            if getattr(tc, "id", None):
                slot["id"] = tc.id
            fn = getattr(tc, "function", None)
            if fn is not None:
                name = getattr(fn, "name", None)
                if name:
                    slot["function"]["name"] = name
                args_piece = getattr(fn, "arguments", None)
                if args_piece:
                    slot["function"]["arguments"] += args_piece

    content = "".join(content_parts)
    tool_calls = [tool_calls_by_index[i] for i in sorted(tool_calls_by_index.keys())]
    assistant: dict[str, Any] = {"role": "assistant", "content": content or None}
    if tool_calls:
        assistant["tool_calls"] = tool_calls
    return assistant, final_chunk
