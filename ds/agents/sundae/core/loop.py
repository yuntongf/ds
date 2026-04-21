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
"""Rounds of recent assistant prose kept in prompt. Raw tool output is
kept for ONLY the most recent round — older rounds' tool messages get
collapsed to a stub (see :func:`_build_messages`). This enforces the
one-turn-absorption rule: the agent sees each tool result exactly once
and must emit a directive to retain any fact."""


_STALE_TOOL_STUB = (
    "[earlier tool result — not carried forward. Facts from this call "
    "survive only if you absorbed them into WORKING MEMORY via a "
    "directive (CLAIM / DEAD_END / SHORTCUT / OPEN_QUESTION / etc.).]"
)
"""Replaces the body of tool messages from older rounds. The role and
``tool_call_id`` are preserved so the OpenAI/LiteLLM assistant/tool
message-pairing contract still holds; only the content is dropped."""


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
    # One-shot audit note, injected into the next turn only. Populated
    # when a round produced substantial tool output but the following
    # assistant message absorbed zero directives — i.e. the agent let a
    # tool result drop without recording anything.
    pending_audit_note: str | None = None

    for round_num in range(max_rounds):
        rounds_left = max_rounds - round_num

        # ── Answer-only mode ────────────────────────────────────────
        # When the matrix is fully resolved, don't run another
        # reasoning+tools turn — ask for the bare answer and return.
        # This prevents leaked directives in the user-visible output
        # and saves tokens on the final turn.
        answer_only = (
            store is not None and not answer_only_armed and is_answerable(store)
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

        # A "final-answer turn" is one where tools are stripped and
        # the LLM should emit plain text. Two triggers: (a) the matrix
        # just became fully answerable and we armed answer-only mode
        # above; (b) we're on the last allowed round, so tools are no
        # longer productive anyway.
        is_final_turn = answer_only_armed or rounds_left <= 1

        if store is not None:
            # On the final-answer turn, drop the sliding window
            # entirely. The matrix is the source of truth; recent
            # assistant prose in the window contains the model's
            # *drafts* of the answer, and including them primes the
            # LLM to echo or restate them — sometimes twice back-to-
            # back, which looks like a formatting bug in the final
            # output. Only the matrix + the question should be visible
            # when the model is asked to emit the bare answer.
            effective_window = 0 if is_final_turn else window_size
            current_messages = _build_messages(
                seed_messages, store, rounds, effective_window
            )
            # Inject the one-shot audit note from the prior turn if any.
            if pending_audit_note and not answer_only_armed:
                current_messages.append(
                    {"role": "system", "content": pending_audit_note}
                )
                pending_audit_note = None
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

        if is_final_turn:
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
            bus.emit(
                Event("error", {"caller": caller, "message": f"LLM call failed: {e}"})
            )
            return f"LLM call failed: {e}"

        if cost_tracker and usage_resp is not None:
            info = cost_tracker.record(usage_resp, model)
            info["caller"] = caller
            info["context_messages"] = len(current_messages)
            bus.emit(Event("llm.call", info))

        tool_calls = assistant_msg.get("tool_calls") or []
        content = assistant_msg.get("content") or ""

        # ── Absorb directives from the assistant's prose ────────────
        new_entries: list[Any] = []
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

        # ── Unabsorbed-result audit ──────────────────────────────────
        # If the previous round produced substantial tool output and
        # this turn's assistant absorbed nothing, those results are
        # about to drop (they were in this turn's prompt, but the next
        # turn will stub them). Ping the agent with a one-shot note
        # for the very next turn so it can recover or explicitly
        # acknowledge.
        if store is not None and rounds and not answer_only_armed:
            prev_round = rounds[-1]
            prev_tool_chars = sum(
                len(t.get("content") or "") for t in prev_round["tool_msgs"]
            )
            # >500 chars of real output is the threshold for "worth
            # capturing." Shorter results are plausibly one-liners
            # (errors, "0 results", cache hits) where no directive is
            # expected.
            if prev_tool_chars > 500 and not new_entries:
                tool_names = sorted(
                    {
                        _tool_name_from_call(tc)
                        for tc in (prev_round["assistant"].get("tool_calls") or [])
                    }
                )
                # Grace period: keep the unabsorbed round's raw tool
                # results visible ONE extra turn instead of stubbing
                # them. Without this, the sliding window would drop
                # those results next turn even though the LLM hasn't
                # extracted anything from them — a reliable source of
                # silently-lost work. The flag is consumed on the
                # next ``_build_messages`` call (see the builder).
                prev_round["unabsorbed_grace"] = True
                pending_audit_note = (
                    f"UNABSORBED WARNING: last turn your tool calls "
                    f"({', '.join(tool_names) or 'unknown'}) returned "
                    f"{prev_tool_chars:,} characters of output and you emitted "
                    f"no directive this turn. To avoid losing them, their raw "
                    f"content is STILL visible in the most recent tool "
                    f"messages for ONE more turn — absorb NOW with CLAIM / "
                    f"DEAD_END / OPEN_QUESTION / INFER directives. After this "
                    f"turn the content is gone; if you still need a fact, "
                    f"re-call the tool (cached — no cost) and absorb the "
                    f"same turn. If the output was genuinely irrelevant, "
                    f"emit a DEAD_END so you don't repeat the query."
                )
                bus.emit(
                    Event(
                        "store.unabsorbed",
                        {
                            "caller": caller,
                            "round": round_num - 1,
                            "tool_chars": prev_tool_chars,
                            "tools": tool_names,
                            "grace": True,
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
                        {
                            "caller": caller,
                            "message": f"Failed to parse args for {fn_name}",
                        },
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
            bus.emit(
                Event("tool.call", {"caller": caller, "tool": fn_name, "args": args})
            )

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
        for tc, fn_name, _ in parsed_calls:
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
                    "content": result.output
                    if result.success
                    else f"ERROR: {result.error}",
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

    visible = rounds[-window_size:] if window_size > 0 else []
    # Older rounds: keep the assistant message (the agent's own
    # reasoning thread) but collapse tool results to a stub. The
    # assistant/tool pairing is preserved — required by the OpenAI /
    # LiteLLM message-format contract — while raw tool output is only
    # ever shown once.
    #
    # Grace-period exception: if a round was flagged ``unabsorbed_grace``
    # by the prior turn's audit (big tool output that the LLM didn't
    # extract any directive from), keep its raw tool messages visible
    # this one extra turn so the absorption warning has a real target
    # to absorb from. Consume the flag inline so it only fires once.
    for r in visible[:-1]:
        msgs.append(r["assistant"])
        if r.get("unabsorbed_grace"):
            msgs.extend(r["tool_msgs"])
            r["unabsorbed_grace"] = False
        else:
            for t in r["tool_msgs"]:
                msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": t.get("tool_call_id"),
                        "content": _STALE_TOOL_STUB,
                    }
                )
    # Most recent round: the one-shot absorption window. The model sees
    # raw tool output exactly once, right after the tool runs, and must
    # emit directives this turn to retain anything.
    if visible:
        last = visible[-1]
        msgs.append(last["assistant"])
        msgs.extend(last["tool_msgs"])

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


def _tool_name_from_call(tc: dict) -> str:
    return (tc.get("function") or {}).get("name", "?") or "?"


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
                {
                    "id": None,
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                },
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
