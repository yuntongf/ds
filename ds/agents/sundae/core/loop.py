"""Agentic ReAct loop with sliding-window context + semantic-store projection.

The classic ReAct loop accumulates the entire conversation in ``messages``
forever — every tool output stays in context. That goes quadratic and
hits 80K tokens by turn 30.

This loop replaces the unbounded history with two layers:

1. **Semantic store** (:mod:`ds.agents.sundae.core.store`) — typed,
   structured memory of claims, dead ends, shortcuts, eliminations,
   inferences and open questions. Persists across the whole turn.
   Projected into a markdown working-memory block before each LLM call.

2. **Sliding window** — the last ``window_size`` rounds of (assistant
   message, tool results) only. Older rounds drop out and survive only
   as typed entries in the store, which the LLM emits as ``CLAIM:
   {...}``, ``DEAD_END: {...}`` directives interleaved with its
   reasoning.

Per LLM call, the prompt becomes::

    [system_prompt, user_question, system_working_memory, *recent_rounds]

If the caller passes ``store=None``, the loop falls back to the legacy
flat-history behavior so sub-agents (delegate) keep working unchanged.
"""

from __future__ import annotations

import json
from typing import Any

from ds.agents.sundae.core import execution_engine
from ds.agents.sundae.core.cost import CostTracker
from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.core.store import (
    SemanticStore,
    absorb,
    is_answerable,
    project,
    strip_directives,
)
from ds.agents.sundae.core.tool import ToolRegistry


DEFAULT_WINDOW_SIZE = 4
"""Rounds of recent (assistant+tools) kept in prompt. 4 ≈ recent reasoning
continuity without unbounded growth. Per the design doc, 3-5 is the
sweet spot — under 3 the LLM loses momentum, over 5 wastes context."""


# Tool outputs that are allowed to write directly to the store via
# printed directives. Restricted to the agent's compute tools — tool
# results from search / fetch / batch are display-only, and an
# accidental ``CLAIM:`` substring there shouldn't write to the store.
_AUTO_ABSORB_TOOLS: frozenset[str] = frozenset({"python_exec", "bash_exec"})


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
    store: SemanticStore | None = None,
    window_size: int = DEFAULT_WINDOW_SIZE,
) -> str:
    """Drive a ReAct loop. Returns the final assistant text.

    ``messages`` is the seed: the system prompt plus the user question
    (and optionally any prior context). When ``store`` is provided, the
    loop rebuilds the prompt each turn as ``seed + projection + recent
    rounds``. When ``store`` is None, the loop appends rounds onto
    ``messages`` like the legacy implementation.
    """
    tool_extras = dict(tool_extras or {})
    final_text = ""

    # Snapshot the seed (system + user) for the projection rebuild path.
    # Anything in ``messages`` at call time is treated as immutable seed.
    seed_messages: list[dict] = list(messages) if store is not None else []
    rounds: list[dict] = []  # each: {"assistant": msg, "tool_msgs": [..]}

    last_projection: str | None = None
    answer_only_armed = False  # set true once we've already inserted the directive

    for round_num in range(max_rounds):
        rounds_left = max_rounds - round_num

        # ── Answer-only mode ────────────────────────────────────────
        # When the matrix is fully resolved, don't run another
        # reasoning+tools turn — ask for the bare answer and return.
        # This prevents leaked directives in the user-visible output
        # and saves tokens on the final turn.
        answer_only = (
            store is not None
            and not answer_only_armed
            and is_answerable(store)
        )
        if answer_only and store is not None:
            seed_messages.append(_answer_only_directive())
            answer_only_armed = True
            bus.emit(
                Event(
                    "store.answer_only",
                    {
                        "caller": caller,
                        "round": round_num,
                        "totals": _store_totals(store),
                    },
                )
            )

        if store is not None:
            # In answer-only mode, drop the sliding window entirely.
            # The matrix is the source of truth; recent assistant prose
            # often contains "the answer" mid-thought, and including it
            # primes the LLM to echo or duplicate it. We only want the
            # model to consult the matrix, not its own past wording.
            effective_window = 0 if answer_only_armed else window_size
            current_messages = _build_messages(
                seed_messages, store, rounds, effective_window
            )
            last_projection = _emit_projection_event(
                store=store,
                rounds=rounds,
                window_size=effective_window,
                round_num=round_num,
                caller=caller,
                prev_projection=last_projection,
                current_messages=current_messages,
            )
        else:
            current_messages = messages

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": current_messages,
            "timeout": 180,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        no_tools = rounds_left <= 1 or answer_only_armed
        if no_tools:
            # Strip tools so the model produces final text and stops.
            pass
        elif tool_schemas:
            kwargs["tools"] = tool_schemas

        if rounds_left == 3 and tool_schemas and not answer_only_armed:
            warning = {
                "role": "system",
                "content": (
                    "You are approaching the tool-call limit. Finish your "
                    "remaining tool calls quickly, then compile your final "
                    "answer. Do not start new research threads."
                ),
            }
            if store is not None:
                seed_messages.append(warning)
                # Rebuild current_messages with the warning included.
                current_messages = _build_messages(
                    seed_messages, store, rounds, window_size
                )
                kwargs["messages"] = current_messages
            else:
                messages.append(warning)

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
            info["context_messages"] = len(current_messages)
            bus.emit(Event("llm.call", info))

        tool_calls = assistant_msg.get("tool_calls") or []
        content = assistant_msg.get("content") or ""

        # ── Absorb directives from the assistant's prose ────────────
        if store is not None and content.strip():
            new_entries = absorb(store, content)
            if new_entries:
                bus.emit(
                    Event(
                        "store.absorb",
                        {
                            "caller": caller,
                            "count": len(new_entries),
                            "types": _summarize_entries(new_entries),
                            "totals": _store_totals(store),
                        },
                    )
                )

        # Mid-turn prose — surface for tracing.
        if content.strip():
            bus.emit(Event("llm.thought", {"caller": caller, "text": content}))

        if not tool_calls:
            # Final answer — scrub any leaked directives so the user
            # doesn't see ``CLAIM: {...}`` blobs in their response.
            final_text = strip_directives(content) if store is not None else content
            return final_text

        # ── Parse + run tool calls via the execution engine ─────────
        # The engine inspects the LLM's batch of tool calls, applies
        # rewrite rules (dedupe, SHORTCUT-coalesce), and dispatches
        # the optimized plan. Each original tool_call_id still gets
        # its own ToolResult — the LLM contract is preserved.
        parsed_calls: list[tuple[dict, str, dict]] = []
        engine_calls: list[execution_engine.ParsedCall] = []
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
            engine_calls.append(
                execution_engine.ParsedCall(
                    tool_call_id=tc.get("id"),
                    tool_name=fn_name,
                    args=args,
                )
            )
            bus.emit(Event("tool.call", {"caller": caller, "tool": fn_name, "args": args}))

        plan = execution_engine.optimize(
            engine_calls, store=store, sandbox=tool_extras.get("_sandbox")
        )
        # Always emit so the trace records what the engine considered,
        # not just when it found something to coalesce. Lets a reader
        # confirm "engine looked, nothing to do" vs "engine never ran".
        bus.emit(Event("execution.plan", {"caller": caller, **plan.summary()}))

        results_by_id = execution_engine.execute(
            plan,
            registry=registry,
            tool_extras=tool_extras,
            sandbox=tool_extras.get("_sandbox"),
            max_parallel=max_parallel_tools,
        )

        tool_msgs: list[dict] = []
        for (tc, fn_name, _) in parsed_calls:
            result = results_by_id[tc.get("id")]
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
            # ── Auto-absorb directives printed by compute tools ──
            # When a python_exec / bash_exec script prints
            # ``CLAIM: {...}`` / ``INFER: {...}`` / etc., the
            # framework writes them straight to the store. This
            # closes the "LLM saw the result but didn't record it"
            # gap — the script can write directly without the LLM
            # needing a follow-up turn to copy directives over.
            if (
                store is not None
                and result.success
                and fn_name in _AUTO_ABSORB_TOOLS
                and result.output
            ):
                new_entries = absorb(store, result.output)
                if new_entries:
                    bus.emit(
                        Event(
                            "store.absorb",
                            {
                                "caller": caller,
                                "from": fn_name,
                                "count": len(new_entries),
                                "types": _summarize_entries(new_entries),
                                "totals": _store_totals(store),
                            },
                        )
                    )
            tool_msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.get("id"),
                    "content": result.output if result.success else f"ERROR: {result.error}",
                }
            )

        if store is not None:
            rounds.append({"assistant": assistant_msg, "tool_msgs": tool_msgs})
        else:
            messages.append(assistant_msg)
            messages.extend(tool_msgs)

    return final_text or "Reached maximum tool rounds without a final response."


# ── Prompt assembly ────────────────────────────────────────────────────


def _build_messages(
    seed: list[dict],
    store: SemanticStore,
    rounds: list[dict],
    window_size: int,
) -> list[dict]:
    """Assemble the per-turn prompt: seed + projection + recent rounds.

    Why this shape:
    - ``seed`` (system prompt + user question, optionally a late warning)
      stays first — caches well, anchors the task.
    - The projection lives in a fresh system message between the seed
      and the rounds. It's refreshed every turn — no caching, but small.
    - Only the last ``window_size`` rounds are included. Older rounds
      survive only as entries in ``store``.
    """
    msgs: list[dict] = list(seed)

    proj = project(store)
    if proj:
        msgs.append(
            {
                "role": "system",
                "content": "## WORKING MEMORY (current state — refreshed each turn)\n\n"
                + proj,
            }
        )

    for r in rounds[-window_size:]:
        msgs.append(r["assistant"])
        msgs.extend(r["tool_msgs"])

    return msgs


def _answer_only_directive() -> dict:
    """The system message that switches the loop into answer-only mode."""
    return {
        "role": "system",
        "content": (
            "All conditions in the candidate matrix are now resolved. "
            "Emit ONLY the final answer, formatted to match the user's "
            "question exactly. Do not call tools. Do not emit any "
            "directives (CLAIM, INFER, ELIMINATE, etc.). No preamble, "
            "no methodology recap, no caveats. Just the answer."
        ),
    }


def _emit_projection_event(
    *,
    store: SemanticStore,
    rounds: list[dict],
    window_size: int,
    round_num: int,
    caller: str,
    prev_projection: str | None,
    current_messages: list[dict],
) -> str:
    """Log the working-memory state the LLM is about to see.

    Emits two events:
    - ``store.project`` — full rendered projection + meta. Verbose; lets
      a reader replay exactly what the model saw on a given turn.
    - ``store.project.delta`` — only when the projection changed since
      the last turn, with new-line counts for a quick at-a-glance diff.
    """
    proj = project(store)
    visible_rounds = min(len(rounds), window_size)
    bytes_in_window = sum(
        len((r["assistant"].get("content") or ""))
        + sum(len(t.get("content") or "") for t in r["tool_msgs"])
        for r in rounds[-window_size:]
    )

    bus.emit(
        Event(
            "store.project",
            {
                "caller": caller,
                "round": round_num,
                "projection": proj,
                "projection_chars": len(proj),
                "totals": _store_totals(store),
                "window_rounds": visible_rounds,
                "window_chars": bytes_in_window,
                "prompt_messages": len(current_messages),
            },
        )
    )

    if prev_projection is not None and proj != prev_projection:
        added, removed = _line_diff(prev_projection, proj)
        if added or removed:
            bus.emit(
                Event(
                    "store.project.delta",
                    {
                        "caller": caller,
                        "round": round_num,
                        "added": added[:30],
                        "removed": removed[:30],
                        "added_count": len(added),
                        "removed_count": len(removed),
                    },
                )
            )

    return proj


def _line_diff(old: str, new: str) -> tuple[list[str], list[str]]:
    """Cheap set-based diff: lines in new not in old, and vice versa.

    Order-insensitive — fine for the projection, which is sectioned
    output not prose. Used only for the delta event."""
    old_lines = {ln for ln in old.splitlines() if ln.strip()}
    new_lines = {ln for ln in new.splitlines() if ln.strip()}
    added = [ln for ln in new.splitlines() if ln.strip() and ln not in old_lines]
    removed = [ln for ln in old.splitlines() if ln.strip() and ln not in new_lines]
    return added, removed


def _summarize_entries(entries: list[Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for e in entries:
        t = type(e).__name__
        counts[t] = counts.get(t, 0) + 1
    return counts


def _store_totals(store: SemanticStore) -> dict[str, int]:
    return {
        "candidates": len(store.candidates),
        "conditions": len(store.conditions),
        "claims": len(store.claims),
        "dead_ends": len(store.dead_ends),
        "shortcuts": len(store.shortcuts),
        "open_questions": sum(1 for q in store.open_questions if q.status == "open"),
        "inferences": len(store.inferences),
        "eliminations": len(store.eliminations),
    }


# ── Streaming consumer (unchanged) ─────────────────────────────────────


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
