"""``delegate`` — spawn a sub-agent with a task and a subset of tools.

Friday's ZMQ/multiprocess broker is overkill for sundae's single-turn
flow: sub-agents here run in-process on a thread (the caller's loop
batches multiple tool calls via ThreadPoolExecutor, so several
delegates can still run in parallel). Each sub-agent shares the parent
sandbox and state — isolation is role-based (tool subset + system
prompt), not process-based.

Returns the sub-agent's final text.
"""

from __future__ import annotations

import uuid
from typing import Any

from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.core.loop import agentic_loop
from ds.agents.sundae.core.tool import tool

_DEFAULT_ROLE = "research sub-agent"
_DEFAULT_MAX_ROUNDS = 8


@tool(
    "Delegate a focused sub-task to a specialist sub-agent. The "
    "sub-agent gets the given role (system prompt), a subset of tools, "
    "and your task; it runs its own tool-calling loop and returns its "
    "final text. Use this for parts of a question that benefit from "
    "focused scope or parallel fan-out (call delegate several times in "
    "one message to run them concurrently)."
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
    _subagent_model: str = "",
    _cost_tracker: Any = None,
) -> str:
    """task: Detailed task description for the sub-agent
    role: Specialty (e.g. 'table wrangler', 'web researcher', 'code reviewer')
    tools: Names of tools the sub-agent may use; defaults to search/read_url/download/python_exec/save_document
    max_rounds: Cap on the sub-agent's tool rounds (default 8)
    """
    if _router is None or _registry is None or _state is None:
        return "Error: delegation plumbing not wired."
    if not task:
        return "Error: 'task' is required."

    if not tools:
        tools = [
            "search",
            "read_url",
            "extract_from_url",
            "ask_url",
            "download",
            "python_exec",
            "scratchpad",
        ]

    sub_id = f"sub-{uuid.uuid4().hex[:6]}"
    schemas = _registry.get_schemas(tools)
    if not schemas:
        return f"Error: no valid tools for sub-agent from {tools}."

    system = """
        f"You are a {role} sub-agent with ONE focused task from a parent "
        "agent. Complete it and return. Don't expand scope, don't 'also "
        "check,' don't speculate about the broader question. If the task "
        "has multiple parts, answer all — but nothing more.\n\n"

        "## Evidence\n"
        "- Every fact in your reply must come from a tool output. If you "
        "didn't read it, you don't know it.\n"
        "- Paraphrase is fine; inference past the evidence is not. "
        "'19%' does not support '~20%'.\n"
        "- `[fetch_error]` is an error, not data. Follow the hint; don't "
        "fill in what 'should' be there.\n\n"

        "## Numeric values must carry provenance\n"
        "When returning a number tied to a year, definition, or unit, "
        "include the qualifier from the source — not a bare value.\n"
        "  Good: \"20.2%\" — source text: \"Foreign-born population – 2022: "
        "20.2% of the population\"\n"
        "  Bad:  \"20.2% of the population\"\n"
        "The parent cannot verify year-match or definition-match without "
        "this. Strip the qualifier and you force the parent to guess.\n\n"

        "## Confabulation checks (before returning ANY numbers)\n"
        "1. Ctrl-F check: does the fetched text contain the LITERAL "
        "number string you're about to report? If no → 'not found'. If "
        "the page looks JS-rendered, say so: 'not found — page appears "
        "JS-rendered, retry with render_js=true'.\n"
        "2. Identical-values check: are the numbers you're reporting "
        "suspiciously uniform across distinct fields (e.g. '3.92, 3.92, "
        "3.92, 3.92')? That's hallucination from a skeleton page — "
        "return 'not found'.\n"
        "3. Question-shape check: does the format of your answer match "
        "what the source actually contained, or what the question asked "
        "for? If you're shaping to fit the question without a literal "
        "substring to point at, return 'not found'.\n"
        "Silent confabulation is worse than 'not found.' Always.\n\n"

        If the question asks for "the year" of an event, and the event in
        the source appears to span multiple years (construction, projects,
        tenures, operations), return BOTH the start and end years.
        Example:
          Good: "Construction: began August 2023, completed July 2025.
                 Source text: 'scheduled to begin mid-August 2023';
                 'officially opened on July 15, 2025'"
          Bad:  "2023"
        Flattening a span to a point is data loss. Let the parent decide
        which boundary matters.

        ## Range answers require verified endpoints

        For questions asking for a range of years (inclusive), both the
        start and end year must be directly verified — do not infer the
        end from the start or vice versa.

        If an event has a span (construction, service, occupation), verify
        which boundary of the span the question wants:
        - "Completion of X" → end of span
        - "Beginning of X" / "when X started" → start of span
        - "X" (ambiguous) → ask for both boundaries, pick based on
           context, flag ambiguity in reasoning

        If you cannot verify one endpoint, the list is not ready.

        "## Output\n"
        "- Terse. No preamble, no meta-commentary. Give the answer "
        "directly with exact numbers, names, dates.\n"
        "- If the source truly lacks the answer: 'not found' plus the "
        "source you checked. Don't guess.\n\n"

        "## Stopping\n"
        "- When you have the answer, stop calling tools and reply.\n"
        "- If three structurally different approaches fail, reply 'not "
        "found' — don't thrash."
        """
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": task},
    ]

    # The sub-agent's planning loop is itself sub-LLM work — run it on
    # the configured sub-agent model when one is set.
    sub_loop_model = _subagent_model or _model or "auto"
    bus.emit(
        Event(
            "sub.dispatch",
            {"sub_id": sub_id, "role": role, "tools": tools, "model": sub_loop_model},
        )
    )

    extras = {
        "_state": _state,
        "_sandbox": _sandbox,
        "_router": _router,
        "_registry": _registry,
        # Sub-agents see the sub-agent model as both their planner
        # (`_model`) and their own sub-LLM override; nested calls keep
        # using the same cheaper model.
        "_model": sub_loop_model,
        "_subagent_model": _subagent_model,
        "_cost_tracker": _cost_tracker,
    }

    try:
        result = agentic_loop(
            router=_router,
            registry=_registry,
            messages=messages,
            tool_schemas=schemas,
            tool_extras=extras,
            max_rounds=max_rounds,
            model=sub_loop_model,
            caller=sub_id,
            cost_tracker=_cost_tracker,
        )
    except Exception as e:  # noqa: BLE001
        bus.emit(Event("sub.result", {"sub_id": sub_id, "error": str(e)}))
        return f"[{sub_id} FAILED] {type(e).__name__}: {e}"

    bus.emit(Event("sub.result", {"sub_id": sub_id, "chars": len(result)}))
    return result
