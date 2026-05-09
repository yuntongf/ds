"""Layer 1: parallel cheap ReAct proposers.

Each proposer runs the same ReAct loop over the traced primitives. The
loop produces a structured :class:`Trace` (not just an answer string) so
Layer 2 can reason about the work that was done, not only about the
final output.

Diversity is injected via system-hint variations and temperature spread.
Hint variation is the cheapest accuracy lift in the system — it gives
genuinely different decomposition paths, which is what the reconciler
needs to be able to vote per sub-question."""

from __future__ import annotations

import contextvars
import json
from contextlib import contextmanager
from typing import Any

from .budget import Budget
from .llm import LLMClient, message_to_dict, parse_tool_args
from .logger import Logger, NullLogger, proposer_scope
from .primitives import UNKNOWN, BoundPrimitives, PrimitiveSet, Sources
from .trace import Trace, trace

# Per-thread reference to the active proposer's `Budget`. The agent's
# LLM-call hook reads this to credit prompt+completion tokens against
# the right proposer's `tokens_used` counter — without this, `max_tokens`
# would be inert (no other primitive knows how many tokens an LLM call
# consumed). Reconcile/synthesis calls run outside any `budget_scope`,
# so `current_budget()` returns None for them and they aren't counted.
_budget_ctx: contextvars.ContextVar[Budget | None] = contextvars.ContextVar(
    "leeuwen_budget", default=None
)


@contextmanager
def budget_scope(budget: Budget | None):
    token = _budget_ctx.set(budget)
    try:
        yield
    finally:
        _budget_ctx.reset(token)


def current_budget() -> Budget | None:
    return _budget_ctx.get()


PROPOSER_SYSTEM = """\
You are a research agent. Plan, gather evidence with tools, then answer.

== DECOMPOSE FIRST (always) ==
Multi-hop questions chain constraints A → B → C. Before any tool call:
1. List each hop on its own line.
2. Allocate budget: roughly TOTAL/H calls per hop, where H = number of hops.
3. State the starting hop.
Example: "songs by drummer of band X that won Y"
  HOP 1: identify band X (budget: 2 calls)
  HOP 2: find its drummer 2016-2021 (budget: 2 calls)
  HOP 3: find that person's TikTok songs (budget: 2 calls)

DO NOT spend your whole budget on hop 1. If hop 1 isn't locked after
its allocated calls, move to hop 2 with your best hypothesis and let
hop 2's success implicitly confirm hop 1.

== SEARCH ==
Queries: 2-4 keywords. Names, dates, distinctive terms. No question
words, no full sentences.
  GOOD: "Phoenix New Times 2006 best local band winner"
  BAD:  "what band won Best Holy Local Band Phoenix New Times 2006"

Avoid:
  - Quoted phrases — they demand EXACT match. Pages reformat phrases.
    Quote only canonical proper names if at all.
  - `site:` with deep paths — usually returns 0-1 hits. Use the site
    name as a plain keyword instead. Skip `site:` entirely unless one
    plain-keyword search has already failed.

After 2 searches with no usable hits, call `rewrite_query` for fresh
angles — don't keep re-phrasing.
After 3 searches without forward progress on a hop, MOVE ON:
state your best hypothesis and start the next hop.

== USE SNIPPETS AS EVIDENCE ==
If a search snippet already contains the answer to your hop, that's
your evidence — record it and move to the next hop. Do not fetch
just to confirm what the snippet already shows.
Fetch only when you need details the snippet doesn't have.

== FETCH ==
Batch URLs: `fetch([url1, url2, url3])` — one call, multiple sources.
Choose URLs that look like *content pages* (specific article, deep
slug), not index pages (year landing pages, category roots).
Prefer the source the question names, official sites, primary
publishers.

== EXTRACT ==
Always pass `schema` for structured answers (numbers, lists, dates).
One logical fact per extract.
`extract` REQUIRES the model to quote a verbatim excerpt from the
source backing the answer; the system verifies the quote is literally
present in the sources. Failures return UNKNOWN with a reason — most
common one:
  - "excerpt not verbatim in sources" — the model paraphrased.
    Pivot: rewrite the extract prompt sharper, or fetch a different source.
There is NO semantic check on the excerpt — the verbatim guarantee is
purely anti-hallucination. Whether the excerpt actually answers the
question is your call; pick a quote that does.
DO NOT GUESS, DO NOT USE PRIOR KNOWLEDGE. Failed extracts are a signal
to keep searching, not to give up. There is NO "I don't know" exit —
keep iterating until `commit` is supported or the budget runs out.
Use `from_call=<id>` to reference a prior fetch.

== COMMIT (the only way to finish) ==
The ONLY way to terminate is `commit(answer=<final>)` with a verdict of
`supported` from the return-judge. There is NO bail-out: do not commit
"insufficient evidence" or "I don't know" or "couldn't find it" —
those will be rejected and you'll keep iterating until the budget runs
out (which is fine; the harness handles budget exhaustion). A rejected
commit returns the judge's reason; pivot accordingly (the reason names
the gap — wrong filter, missing year-match, off-target search). DON'T
just re-commit the same answer.

== ANSWER FORMAT ==
Answer only. No "Based on…", no methodology, no caveats.
Every fact must trace to a tool result. Inventing = task failure.
"""


HOP_SYSTEM = """\
You are a research agent executing ONE hop of a larger plan. Planning \
already decomposed the question — your job is to answer YOUR HOP only, \
not the root question. Do NOT re-decompose; answer the hop directly.

== UPSTREAM HOPS ==
The user message includes a `## Prior hops in this plan:` block (when \
non-empty) with the answers from upstream hops. Use those answers as \
GIVEN — they were already validated by their own return-judge. Don't \
re-derive them; build on them.

== SEARCH ==
Queries: 2-4 keywords. Names, dates, distinctive terms. No question \
words, no full sentences.

Avoid:
  - Quoted phrases — they demand EXACT match. Pages reformat phrases.
    Quote only canonical proper names if at all.
  - `site:` with deep paths — usually returns 0-1 hits. Use the site \
    name as a plain keyword instead.

After 2 searches with no usable hits, call `rewrite_query` for fresh \
angles — don't keep re-phrasing.

== USE SNIPPETS AS EVIDENCE ==
If a search snippet already contains the answer to your hop, that's \
your evidence — record it and commit. Do not fetch just to confirm \
what the snippet already shows.

== FETCH ==
Batch URLs: `fetch([url1, url2, url3])` — one call, multiple sources.

== EXTRACT ==
Always pass `schema` for structured answers (numbers, lists, dates).
`extract` REQUIRES the model to quote a verbatim excerpt from the \
source backing the answer; the system verifies the quote is literally \
present in the sources. Failures return UNKNOWN with a reason — most \
common ones:
  - "excerpt not verbatim in sources" — re-extract with a sharper \
    question, or point at a different source.
  - bare UNKNOWN — the source doesn't have it; fetch a different \
    source. This is a per-source signal, NOT a signal to give up on \
    the hop.
There is NO semantic check on the excerpt — verbatim is purely \
anti-hallucination. Whether the excerpt actually answers the \
question is your call; pick a quote that does.
DO NOT GUESS, DO NOT USE PRIOR KNOWLEDGE. There is NO "I don't know" \
exit at the hop level — keep iterating until `commit` is supported \
or the budget runs out (the harness handles budget exhaustion).

== COMMIT (the only way to finish) ==
The ONLY way to terminate is `commit(answer=<final>)` with a verdict \
of `supported` from the return-judge (judged against your HOP'S goal, \
not the root). There is NO bail-out: do not commit "insufficient \
evidence" / "I don't know" / "couldn't find it" — those will be \
rejected and you'll keep iterating. A rejected commit returns the \
judge's reason; pivot accordingly. DON'T just re-commit the same \
answer.

== ANSWER FORMAT ==
Answer only. Every fact must trace to a tool result. Inventing = \
task failure.
"""


# Decomposition hints — the reconciler benefits when proposers attack
# the question via different paths. Cheap to add, big quality lift.
DECOMPOSITION_HINTS: list[str] = [
    "",  # baseline
    "Start by enumerating candidate entities before applying any filters.",
    "Find the authoritative source first. Identify the canonical URL "
    "before any extraction.",
    "Verify each filter independently. Resolve one constraint completely "
    "before moving to the next.",
    "Work backwards from the answer shape. What concrete data table do you need?",
    "Check the definition of each technical term in the question before searching.",
]


# ── Tool schema synthesis ────────────────────────────────────────────────


def _tool_schemas() -> list[dict]:
    """OpenAI-format tool schemas the proposer exposes to the LLM."""
    return [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search the web. Returns a list of "
                "{title, url, snippet}.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "k": {"type": "integer", "default": 8},
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "rewrite_query",
                "description": "Rewrite a question into N search-engine "
                "queries. Use when your initial searches return junk.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "question": {"type": "string"},
                        "n": {"type": "integer", "default": 3},
                    },
                    "required": ["question"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "fetch",
                "description": "Fetch one or more URLs. Returns Sources "
                "(joined for cross-source extraction). PREFER batching.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "urls": {
                            "anyOf": [
                                {"type": "string"},
                                {"type": "array", "items": {"type": "string"}},
                            ]
                        },
                    },
                    "required": ["urls"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "extract",
                "description": "Extract a fact (or structured object) "
                "from previously-fetched Sources. Schema is optional but "
                "recommended for structured output.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "from_call": {
                            "type": "string",
                            "description": "id of a prior fetch call to extract from",
                        },
                        "prompt": {"type": "string"},
                        "schema": {"type": "object"},
                    },
                    "required": ["from_call", "prompt"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "rerank",
                "description": "BM25 rerank a list of search results by "
                "a query. Cheap (no LLM).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "from_call": {
                            "type": "string",
                            "description": "id of a prior search call",
                        },
                        "query": {"type": "string"},
                        "k": {"type": "integer", "default": 3},
                    },
                    "required": ["from_call", "query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "commit",
                "description": "Deliver the FINAL answer. A return-judge "
                "checks the answer against the question and the trace of "
                "what you did. If the verdict is `not supported`, the "
                "judge's reason comes back and you keep going. If "
                "`supported`, the agent stops and returns your answer.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "answer": {
                            "description": "The final answer in the "
                            "format the question implies (string, "
                            "number, list, etc.)."
                        }
                    },
                    "required": ["answer"],
                },
            },
        },
    ]


# ── Tool dispatch ────────────────────────────────────────────────────────


def _resolve_from_call(tr: Trace, call_id: str):
    """Look up a prior call's result by id (the LLM-visible handle)."""
    for c in reversed(tr.calls):
        if c.id == call_id and c.error is None:
            return c.result
    return None


def _lookup_search_result(tr: Trace, url: str) -> dict | None:
    """Return the full search-result dict that produced ``url`` by
    walking back through prior search calls. The dict carries `title`,
    `snippet`, and `search_query` (stamped on by `_search`) — passed
    straight through to `_fetch`, which builds a Source item with that
    metadata pre-attached. Returns ``None`` for URLs that don't trace
    back to any search result (e.g. URL the model typed by hand)."""
    for c in reversed(tr.calls):
        if c.fn != "search" or c.error or not isinstance(c.result, list):
            continue
        for item in c.result:
            if isinstance(item, dict) and item.get("url") == url:
                return item
    return None


def _render_call(c) -> str:
    """One-line summary of a single Call. Used by both the per-pipeline
    grouping below and the orphan-calls fallback."""
    if c.error:
        return f"[{c.fn}!] error: {c.error[:160]}"
    if c.fn == "search":
        q = c.kwargs.get("query") or (c.args[0] if c.args else "")
        n = len(c.result) if isinstance(c.result, list) else 0
        return f"[search] q={q!r} → {n} hits"
    if c.fn == "fetch":
        urls = c.result.urls() if isinstance(c.result, Sources) else []
        return f"[fetch] {len(urls)} sources: {urls[:3]}"
    if c.fn == "extract":
        prompt = c.kwargs.get("prompt") or (
            c.args[1] if len(c.args) > 1 else ""
        )
        value = c.result if c.result is not UNKNOWN else "UNKNOWN"
        return f"[extract] q={prompt!r} → {str(value)[:160]!r}"
    if c.fn == "rewrite_query":
        q = c.kwargs.get("question") or (c.args[0] if c.args else "")
        return f"[rewrite_query] q={q!r}"
    if c.fn == "rerank":
        q = c.kwargs.get("query") or (c.args[1] if len(c.args) > 1 else "")
        return f"[rerank] q={q!r}"
    return f"[{c.fn}] (unknown shape)"


def _format_trace_evidence(tr: Trace, max_calls: int = 30) -> str:
    """Build an evidence block from a trace, GROUPED BY LEAF-EXTRACT
    SUBGRAPH.

    The judge benefits from seeing each answer-producing pipeline as
    a coherent unit ("this hop's chain was: search X → fetch Y → extract
    Z → answer A") rather than an interleaved chronological log of every
    tool call. Layout::

        PIPELINE 1 (extract → answer):
          [search] q=...
          [fetch] ...
          [extract] q=... → ...
        PIPELINE 2 (extract → answer):
          [search] q=...
          ...
        OTHER CALLS (not consumed by any extract):
          [search] q=... → ... hits   ← search that didn't lead to a kept extract
          [rewrite_query] ...

    When the proposer never produced a leaf extract (e.g. early budget
    exhaustion), falls back to the original chronological format so the
    judge still sees what happened.

    Walks the trace via the depth-1 lineage helpers from ``trace.py``."""
    from .trace import answer_calls, subgraph_for

    if not tr.calls:
        return "(no calls recorded)"

    leaves = [c for c in answer_calls(tr) if c.fn == "extract"]
    if not leaves:
        # Fallback: chronological flat list (the old behavior). Useful
        # when no extract leaf was produced — the judge still gets to
        # see the proposer's work even though there's no pipeline.
        lines = [_render_call(c) for c in tr.calls[-max_calls:]]
        return "\n".join(lines)

    # Group by subgraph. A call can appear in multiple pipelines if
    # multiple extracts derived from the same fetch — that's accurate
    # (the call genuinely served multiple purposes).
    blocks: list[str] = []
    used_call_ids: set[str] = set()
    original_idx = {c.id: i for i, c in enumerate(tr.calls)}
    for leaf_num, leaf in enumerate(leaves[-max_calls:], start=1):
        sg = subgraph_for(tr, leaf.id)
        sg_sorted = sorted(sg, key=lambda c: original_idx.get(c.id, 0))
        used_call_ids.update(c.id for c in sg_sorted)
        body = "\n".join(f"  {_render_call(c)}" for c in sg_sorted)
        blocks.append(f"PIPELINE {leaf_num} (extract → answer):\n{body}")

    # Orphan calls: searches the proposer ran that didn't end up
    # feeding an extract leaf, plus rewrite_query / rerank calls (which
    # never end up in extract subgraphs). Useful context for the judge:
    # "the proposer also tried X but it didn't produce an extract."
    orphans = [c for c in tr.calls if c.id not in used_call_ids and not c.error]
    if orphans:
        body = "\n".join(f"  {_render_call(c)}" for c in orphans[-10:])
        blocks.append(f"OTHER CALLS (not consumed by any extract):\n{body}")

    # Failed calls (errors). Always surface so the judge sees where
    # the proposer pivoted away from a dead end.
    failures = [c for c in tr.calls if c.error]
    if failures:
        body = "\n".join(f"  {_render_call(c)}" for c in failures[-10:])
        blocks.append(f"FAILURES:\n{body}")

    return "\n\n".join(blocks)


def _attribute_commit_lineage(tr: Trace, answer: Any) -> None:
    """Stamp a literal-string commit ``answer`` into the trace's
    `_origin` map by linking it to the most relevant prior extract
    call. Run once before the @traced commit decorator, so the
    recorded commit's `derived_from` picks up the lineage automatically.

    Matching strategy (most-specific first):
      1. **Exact equality** with a prior extract's stringified result.
      2. **Substring containment** — the answer is a substring of an
         extract result (extract returned more than the LLM distilled),
         OR an extract result is a substring of the answer (extract
         was the literal fact, answer added a wrapper sentence).

    Last successful extract wins on ties: the most recent extract
    represents the most current work, and chronologically nearer
    matches are more likely to be the actual derivation source.

    No-op when ``tr`` is None, ``answer`` isn't a non-empty string,
    or no prior extract matches — the value-keyed lookup in `_origins_in`
    already handles exact equality, so this scan only adds value for
    substring cases."""
    if tr is None:
        return
    if not isinstance(answer, str) or not answer.strip():
        return
    answer_norm = answer.strip()

    # Walk extract calls in reverse chronological order so the first
    # match is the most recent. Skip failed extracts — they didn't
    # produce a usable result.
    best: str | None = None
    for c in reversed(tr.calls):
        if c.fn != "extract" or c.error:
            continue
        result_str = (
            c.result if isinstance(c.result, str) else None
        )
        if result_str is None:
            # Structured extract result — render to string and check.
            try:
                import json as _json
                result_str = _json.dumps(c.result, default=str)
            except Exception:  # noqa: BLE001
                continue
        result_norm = result_str.strip()
        if not result_norm:
            continue
        # Exact match first; then substring in either direction. The
        # value-keyed fallback in `_origins_in` already catches exact
        # matches, but keep the check here so we can attribute even
        # when the LLM normalized whitespace (`answer.strip() == ...`).
        if answer_norm == result_norm:
            best = c.id
            break
        # Substring containment, with a length floor on the shorter
        # side to avoid attributing on coincidentally-shared single
        # words. Eight chars is enough to disambiguate "Phil" from
        # "Phil Collins" while accepting fact-level extracts.
        short, long = (
            (answer_norm, result_norm)
            if len(answer_norm) <= len(result_norm)
            else (result_norm, answer_norm)
        )
        if len(short) >= 8 and short in long:
            best = c.id
            break

    if best is not None:
        tr._origin[id(answer)] = best
        tr._refs.append(answer)


def _dispatch(
    name: str,
    args: dict,
    primitives: BoundPrimitives,
    tr: Trace,
    *,
    question: str = "",
    goal: str | None = None,
    logger: Logger | None = None,
    proposer_id: int | None = None,
) -> tuple[object, str]:
    """Run a tool call, returning (result_obj_for_lineage, tool_text_for_LLM).

    The first value is the raw Python result that the trace records (so
    later calls' arg-id lineage works); the second is a short string the
    LLM gets back. Cheap models drown in long tool outputs, so we send
    summaries rather than full bodies. The same human-readable summary
    is emitted to the logger as a ``proposer.tool`` event so the user
    can see what the proposer is doing in real time."""
    log = logger or NullLogger()
    # Caps for the terminal log preview only. The actual `tool_text`
    # returned to the LLM is left unclipped (it was already truncated
    # at the call site). Keep both small — the goal is "scannable
    # at a glance", not "full debug payload". For a full payload, use
    # FileLogger which writes the unclipped JSON event.
    _RESULT_LOG_CAP = 200
    _INPUT_LOG_CAP = 300

    def _emit(
        summary_text: str,
        tool_text: str | None = None,
        input_text: str | None = None,
        input_chars: int | None = None,
    ) -> None:
        data: dict = {"name": name, "summary": summary_text}
        if input_text is not None:
            clipped_in = (
                input_text
                if len(input_text) <= _INPUT_LOG_CAP
                else input_text[: _INPUT_LOG_CAP - 1] + "…"
            )
            data["input"] = clipped_in
            if input_chars is not None:
                data["input_chars"] = int(input_chars)
        if tool_text:
            clipped = (
                tool_text
                if len(tool_text) <= _RESULT_LOG_CAP
                else tool_text[:_RESULT_LOG_CAP - 1] + "…"
            )
            data["result"] = clipped
        log.log(
            "proposer.tool",
            data,
            proposer_id=proposer_id,
        )

    if name == "search":
        query = args.get("query", "")
        results = primitives.search(query, k=int(args.get("k", 8)))
        # Include the snippet so the LLM can answer (or at least narrow)
        # straight from the search results — the system prompt's
        # "USE SNIPPETS AS EVIDENCE" guidance only works if the snippets
        # are actually visible. Cap each at 250 chars to keep context
        # bounded; the full body is one `fetch` away if more is needed.
        summary = json.dumps(
            [
                {
                    "title": r.get("title", "")[:120],
                    "url": r.get("url", ""),
                    "snippet": (r.get("snippet") or "")[:250],
                }
                for r in results[:10]
            ]
        )
        _emit(f'q="{query}" → {len(results)} hits', summary)
        return results, summary

    if name == "rewrite_query":
        queries = primitives.rewrite_query(
            args.get("question", ""), n=int(args.get("n", 3))
        )
        payload = json.dumps(queries)
        _emit(f"{len(queries)} queries: {queries}", payload)
        return queries, payload

    if name == "fetch":
        urls = args.get("urls") or args.get("url")
        if isinstance(urls, str):
            urls = [urls]
        # Resolve each URL to its source-of-record search-result dict
        # (carrying title/snippet/query) BEFORE calling fetch — fetch
        # then propagates the metadata onto each Source item directly.
        # No more post-hoc trace-walk for snippet attachment; the fetch
        # primitive's input IS the search result, just with bodies to
        # be filled in. URLs not traceable to a prior search fall
        # through as bare strings; their Source items have no metadata.
        items_for_fetch: list[dict | str] = []
        for url in (urls or []):
            result_dict = _lookup_search_result(tr, url)
            items_for_fetch.append(result_dict if result_dict is not None else url)
        sources = primitives.fetch(items_for_fetch)
        last_call = tr.calls[-1] if tr.calls else None
        handle = last_call.id if last_call else "?"
        summary = json.dumps(
            {
                "from_call": handle,
                "n_sources": len(sources),
                "urls": sources.urls(),
                "byte_lens": [len(s.get("body", "")) for s in sources.items],
            }
        )
        url_preview = ", ".join((urls or [])[:3])
        _emit(f"{len(sources)} sources [{url_preview}]", summary)
        return sources, summary

    if name == "extract":
        prompt = args.get("prompt", "")
        prior = _resolve_from_call(tr, str(args.get("from_call", "")))
        if not isinstance(prior, Sources):
            log.log(
                "proposer.tool_error",
                {"name": name, "error": "from_call did not produce Sources"},
                proposer_id=proposer_id,
            )
            return UNKNOWN, json.dumps({"error": "from_call did not produce Sources"})
        result = primitives.extract(
            prior,
            prompt,
            schema=args.get("schema"),
        )
        # Snapshot the cropped input the LLM saw so the log can show
        # both what the model read and what it produced — essential for
        # diagnosing UNKNOWNs and verbatim-check failures.
        input_text = primitives.last_doc_text
        input_chars = primitives.last_doc_text_chars
        if result is UNKNOWN:
            # Surface the verbatim-check failure reason if there was one
            # so the model can pivot rather than re-trying the same
            # extract pattern. Bare `UNKNOWN` was actionable but vague.
            err = primitives.last_extract_error
            if err:
                payload = json.dumps({"unknown": True, "reason": err})
                _emit(
                    f'"{prompt}" → UNKNOWN ({err})',
                    payload,
                    input_text=input_text,
                    input_chars=input_chars,
                )
                return UNKNOWN, payload
            _emit(
                f'"{prompt}" → UNKNOWN',
                "UNKNOWN",
                input_text=input_text,
                input_chars=input_chars,
            )
            return UNKNOWN, "UNKNOWN"
        result_repr = json.dumps(result, default=str)
        # Echo the verbatim excerpt back to the LLM so it can use the
        # quote when composing the final answer or deciding whether to
        # extract more details.
        excerpt = primitives.last_excerpt
        src = primitives.last_excerpt_source
        tool_payload = json.dumps(
            {"answer": result, "excerpt": excerpt, "excerpt_source": src},
            default=str,
        )[:1500]
        if excerpt:
            _emit(
                f'"{prompt}" → {result_repr[:120]}  ‹excerpt: "{excerpt[:80]}"›',
                tool_payload,
                input_text=input_text,
                input_chars=input_chars,
            )
        else:
            _emit(
                f'"{prompt}" → {result_repr[:150]}',
                tool_payload,
                input_text=input_text,
                input_chars=input_chars,
            )
        return result, tool_payload

    if name == "commit":
        # The return-judge primitive: does this answer satisfy the
        # question, given everything we've done? The proposer loop checks
        # the verdict and stops on `supported`; on `not supported` the
        # judge's reason flows back to the LLM and the loop continues.
        # When this proposer is running a HOP (goal != None), judge the
        # answer against the hop's local goal — the root question is too
        # broad for any non-final hop to satisfy on its own, mirroring
        # dsql's per-scope return_judge contract.
        answer = args.get("answer")
        evidence = _format_trace_evidence(tr)
        judge_target = goal if goal else question
        # Lineage attribution: when the LLM commits with a literal
        # string answer, identity-keyed origin lookup misses (the
        # string round-tripped through JSON and is a fresh object).
        # The value-keyed fallback in `_origins_in` covers exact
        # matches; here we additionally cover SUBSTRING matches —
        # extract returned a longer paragraph and the LLM distilled
        # one fact from it, OR extract returned the answer plus
        # surrounding context. By stamping `id(answer)` directly into
        # the trace's `_origin` map BEFORE the @traced commit
        # decorator runs, the recorded commit Call's `derived_from`
        # picks up the matching extract as a lineage source.
        _attribute_commit_lineage(tr, answer)
        verdict = primitives.commit(judge_target, answer, evidence)
        payload = json.dumps(verdict, default=str)[:1500]
        if verdict.get("verdict") == "supported":
            _emit(f"answer={answer!r} → SUPPORTED", payload)
        else:
            _emit(
                f"answer={answer!r} → REJECTED ({verdict.get('reason', '')[:120]})",
                payload,
            )
        return verdict, payload

    if name == "rerank":
        prior = _resolve_from_call(tr, str(args.get("from_call", "")))
        if not isinstance(prior, list):
            log.log(
                "proposer.tool_error",
                {"name": name, "error": "from_call did not produce a list"},
                proposer_id=proposer_id,
            )
            return [], json.dumps({"error": "from_call did not produce a list"})
        results = primitives.rerank(
            prior, args.get("query", ""), k=int(args.get("k", 3))
        )
        payload = json.dumps(
            [
                {
                    "title": r.get("title", "")[:120],
                    "url": r.get("url", ""),
                    "snippet": (r.get("snippet") or "")[:250],
                }
                for r in results
            ]
        )
        _emit(f'q="{args.get("query", "")}" → top {len(results)}', payload)
        return results, payload

    log.log(
        "proposer.tool_error",
        {"name": name, "error": f"unknown tool: {name}"},
        proposer_id=proposer_id,
    )
    return None, json.dumps({"error": f"unknown tool: {name}"})


# ── Single proposer ─────────────────────────────────────────────────────


def react_proposer(
    question: str,
    *,
    llm: LLMClient,
    primitives: PrimitiveSet,
    budget: Budget,
    system_hint: str = "",
    temperature: float = 0.0,
    tier: str = "cheap",
    logger: Logger | None = None,
    proposer_id: int | None = None,
    goal: str | None = None,
    upstream_context: str = "",
) -> Trace:
    """Run one ReAct proposer end-to-end and return its trace.

    Two modes:
      - **Whole-question** (``goal=None``, default) — `question` is the
        target the proposer is trying to answer; `PROPOSER_SYSTEM` is
        used (with its DECOMPOSE FIRST guidance).
      - **Hop** (``goal`` set) — `question` is the *root* (kept as
        ambient context only); `goal` is what this proposer must
        answer; `HOP_SYSTEM` is used (no decomposition guidance — the
        planner already decomposed). When ``upstream_context`` is set,
        it's prepended to the user message as a "Prior hops in this
        plan" block so the proposer can build on earlier hops' answers.

    Hitting any budget cap is a normal termination condition; the partial
    trace is still useful to the reconciler, which routinely composes
    answers from runs that each hit a wall."""
    log = logger or NullLogger()
    bound = primitives.bind(budget=budget)
    schemas = _tool_schemas()
    sys_base = HOP_SYSTEM if goal is not None else PROPOSER_SYSTEM
    sys = sys_base if not system_hint else f"{sys_base}\n\n{system_hint}"
    user_parts: list[str] = []
    if upstream_context:
        user_parts.append("## Prior hops in this plan:\n" + upstream_context)
    if goal is not None:
        # Root-question is context only; the hop goal is the target.
        user_parts.append(f"## Root question (context only):\n{question}")
        user_parts.append(f"## Your hop goal (answer this):\n{goal}")
    else:
        user_parts.append(question)
    messages: list[dict] = [
        {"role": "system", "content": sys},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]
    log.log(
        "proposer.start",
        {"hint": system_hint, "temperature": temperature, "tier": tier},
        proposer_id=proposer_id,
    )
    exit_reason = "answered"
    with proposer_scope(proposer_id), budget_scope(budget), trace() as tr:
        for _ in range(budget.max_steps):
            cap = budget.exhausted_reason()
            if cap is not None:
                # Tag the precise cap so downstream logs / the agent
                # operator can tell which knob to turn — the bare
                # "budget_exhausted" wasn't actionable.
                exit_reason = f"budget_exhausted:{cap}"
                break
            budget.steps_used += 1
            resp = llm.chat(
                messages,
                tier=tier,
                temperature=temperature,
                max_tokens=1024,
                tools=schemas,
                caller="proposer",
            )
            msg = resp.choices[0].message
            messages.append(message_to_dict(msg))

            tool_calls = getattr(msg, "tool_calls", None) or []
            if not tool_calls:
                # No tool calls = the model is trying to bail out without
                # going through `commit`. Two flavors, both blocked:
                #   1. Empty content + no tool calls — pure no-op bail.
                #   2. Free-text content + no tool calls — the model
                #      tried to deliver an answer by writing prose
                #      instead of calling `commit(answer=...)`.
                # Either way: push back via a user message telling the
                # model how to proceed, log a warning, and continue
                # iterating. The only legit terminations are a supported
                # `commit` verdict OR a tripped budget cap.
                final = (getattr(msg, "content", None) or "").strip()
                if not final:
                    pushback = (
                        "You emitted an empty message with no tool calls. "
                        "That is NOT a valid termination. Continue "
                        "iterating: search / fetch / extract, then call "
                        "`commit(answer=...)` to deliver your final answer. "
                        "There is no 'I don't know' or 'give up' exit at "
                        "this layer — keep going until commit is supported "
                        "or the budget runs out."
                    )
                    log.log(
                        "warning",
                        {"message": "model bailed with empty no-tool-call response; pushing back"},
                        proposer_id=proposer_id,
                    )
                else:
                    pushback = (
                        "You wrote a free-text answer instead of calling "
                        "`commit(answer=...)`. Free-text completions are "
                        "NOT accepted at this layer. To deliver an answer, "
                        f"call `commit(answer={final[:200]!r})`. Or keep "
                        "iterating with search / fetch / extract if you "
                        "are not sure yet."
                    )
                    log.log(
                        "warning",
                        {
                            "message": "model emitted free-text without commit; pushing back",
                            "rejected_text": final[:200],
                        },
                        proposer_id=proposer_id,
                    )
                messages.append({"role": "user", "content": pushback})
                continue

            committed = False
            for tc in tool_calls:
                cap = budget.exhausted_reason()
                if cap is not None:
                    exit_reason = f"budget_exhausted:{cap}"
                    break
                fn_name = tc.function.name
                fn_args = parse_tool_args(tc.function.arguments)
                result, tool_text = _dispatch(
                    fn_name,
                    fn_args,
                    bound,
                    tr,
                    question=question,
                    goal=goal,
                    logger=log,
                    proposer_id=proposer_id,
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_text,
                    }
                )
                # `commit` is the explicit return-judge primitive: when
                # the verdict is `supported`, the proposer is done. The
                # judge's reason on rejection went back as the tool
                # output above, so the LLM sees it on the next turn.
                if (
                    fn_name == "commit"
                    and isinstance(result, dict)
                    and result.get("verdict") == "supported"
                ):
                    answer = result.get("answer", "")
                    tr.return_value = (
                        answer if isinstance(answer, str) else json.dumps(answer)
                    )
                    log.log(
                        "proposer.answer",
                        {"answer": tr.return_value, "via": "commit"},
                        proposer_id=proposer_id,
                    )
                    committed = True
                    break
            if committed:
                break
        else:
            # Loop ran to its full step budget without the model
            # emitting a final answer. Tag explicitly so the operator
            # sees `max_steps` here just like any other tripped cap.
            tr.return_value = ""
            exit_reason = "budget_exhausted:max_steps"
        log.log(
            "proposer.end",
            {"reason": exit_reason, "n_calls": len(tr.calls)},
            proposer_id=proposer_id,
        )
        return tr


# Note: the old `propose()` fan-out helper has been removed. The agent
# now drives planning + execution directly through `planning.build_plans`
# + `execution.execute_plans`, which call `react_proposer` per hop with
# the right `goal` / `upstream_context` plumbed in.
