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

from ds.agents.sundae.core.cost import CostTracker
from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.core.tool import ToolRegistry
from ds.agents.sundae.core.turn_state import TurnState, parse_commands

_STATE_MARKER = "[STATE_BLOCK]"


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
    turn_state: TurnState | None = None,
) -> str:
    """Drive a ReAct loop. Returns the final assistant text."""
    tool_extras = dict(tool_extras or {})
    final_text = ""
    state = turn_state if turn_state is not None else TurnState()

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
        content = assistant_msg.get("content") or ""

        # Parse state-mutation commands from the assistant content and
        # apply them before anything else. The commands stay in the
        # agent's visible prose (for transparency) but state lives here.
        applied = state.apply(parse_commands(content))
        if applied:
            bus.emit(
                Event(
                    "turn.state",
                    {
                        "caller": caller,
                        "commands": [
                            {"op": c.op, "args": list(c.args)} for c in applied
                        ],
                        "snapshot": state.render(),
                    },
                )
            )

        if not tool_calls:
            final_text = content
            return final_text

        # Mid-turn prose — the LLM said something BEFORE deciding to use
        # tools. That's its reasoning; surface it so the user can follow
        # along without needing to reread the transcript.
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
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id"),
                    "content": result.output if result.success else f"ERROR: {result.error}",
                }
            )

        # Replace (or clear) the injected state-block system message so
        # the next LLM turn sees only the latest snapshot, not a
        # history of them.
        _replace_state_message(messages, state.render())

    return final_text or "Reached maximum tool rounds without a final response."


def _replace_state_message(messages: list[dict], block: str) -> None:
    """Keep at most one ``[STATE_BLOCK]`` system message in the list."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") != "system":
            continue
        content = m.get("content")
        if isinstance(content, str) and content.startswith(_STATE_MARKER):
            del messages[i]
    if block:
        messages.append(
            {
                "role": "system",
                "content": f"{_STATE_MARKER}\nRuntime-maintained state:\n\n{block}",
            }
        )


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
