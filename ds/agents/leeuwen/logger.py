"""Terminal + file logging for the Leeuwen ensemble.

Mirrors the surface dsql settled on (a small `Logger` interface plus
`Null` / `Terminal` / `File` / `Multi` implementations), with event kinds
adapted for Leeuwen's three-layer pipeline:

- ``run.start`` / ``run.end``       — top-level question + final answer
- ``plan.start``                    — planner begins (N perturbations, max hops)
- ``plan.decomposed``               — one perturbation's hops (per perturbation)
- ``plan.retry`` / ``plan.failed``  — decomposer retry / hard failure
- ``exec.start`` / ``exec.end``     — executor enter / exit
- ``job.start`` / ``job.end``       — per-hop entry + result
- ``job.cancelled``                 — hop skipped because an earlier hop failed
- ``proposer.start`` / ``proposer.end``
- ``proposer.tool``                 — search / fetch / extract from a proposer
- ``proposer.answer``               — proposer's free-text answer
- ``reconcile.start``               — merged-DAG reconciliation begins
- ``dag.dump``                      — full ordered listing of every
                                      super-node (search → fetch → extract)
                                      with id, member count, inputs, and
                                      a layer-specific summary
- ``analysis.report``               — one structured event for the full
                                      GraphInsights breakdown:
                                      CANDIDATES (with provenance), CONFLICTS,
                                      DEAD BRANCHES, CROSS-VALIDATIONS,
                                      FATAL ISSUES
- ``synthesis.start`` / ``synthesis.end``
- ``llm_call``                      — token / cost line, same shape as dsql
- ``cost.summary``                  — final running totals

Per-call telemetry from the LiteLLM client is piped here so the user
sees per-call tokens + dollar cost + cumulative cost the same way they
do with dsql. Proposers run in parallel, so writes are guarded by a
lock — log lines are tagged with the proposer index (``[p3]``) so the
user can disentangle them in real time.
"""

from __future__ import annotations

import contextvars
import json
import os
import sys
import threading
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO


# Per-thread proposer id, set by `react_proposer` so any LLM call made
# inside that proposer's stack is tagged with its index. Lives here so
# the agent's LiteLLM-call hook can read it without depending on the
# proposer module.
_proposer_ctx: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "leeuwen_proposer_id", default=None
)


# Per-thread perturbation id + hop order, set by the executor so LLM
# calls and primitive logs inside a hop's proposer inherit a richer
# `[pN.hK]` tag. The proposer scope is still used (one perturbation can
# spawn many proposers if N=many; we just don't use that today). When
# only the proposer scope is set, log lines fall back to `[pN]`.
_perturbation_ctx: contextvars.ContextVar[
    tuple[int | None, int | None]
] = contextvars.ContextVar(
    "leeuwen_perturbation", default=(None, None)
)


@contextmanager
def proposer_scope(proposer_id: int | None):
    """Bind a proposer id for the duration of a block. Each ReAct
    proposer wraps its loop in this so LLM-call telemetry inherits the
    right ``[pN]`` tag without threading the id through every layer."""
    token = _proposer_ctx.set(proposer_id)
    try:
        yield
    finally:
        _proposer_ctx.reset(token)


@contextmanager
def perturbation_scope(perturbation_id: int | None, order: int | None):
    """Bind (perturbation_id, order) for the duration of a hop. The
    executor wraps each hop's proposer call so LLM telemetry, planner
    retries, and primitive logs all inherit the right `[pN.hK]` tag."""
    token = _perturbation_ctx.set((perturbation_id, order))
    try:
        yield
    finally:
        _perturbation_ctx.reset(token)


def current_proposer_id() -> int | None:
    return _proposer_ctx.get()


def current_perturbation() -> tuple[int | None, int | None]:
    return _perturbation_ctx.get()


@dataclass
class LogEvent:
    kind: str
    data: dict[str, Any] = field(default_factory=dict)
    proposer_id: int | None = None
    # Optional perturbation + hop tags. When the executor is driving,
    # both are set on every event; legacy proposer-only callers leave
    # them None and the formatter falls back to `[pN]`.
    perturbation_id: int | None = None
    order: int | None = None


class Logger(ABC):
    @abstractmethod
    def emit(self, event: LogEvent) -> None: ...

    def close(self) -> None:
        return None

    # Convenience — callers pass kind/data/proposer_id positionally and
    # the logger boxes it into a `LogEvent`. Keeps call sites short.
    # When `perturbation_id` / `order` aren't passed explicitly, we read
    # the active `perturbation_scope` so executor-driven calls get
    # tagged automatically.
    def log(
        self,
        kind: str,
        data: dict[str, Any] | None = None,
        *,
        proposer_id: int | None = None,
        perturbation_id: int | None = None,
        order: int | None = None,
    ) -> None:
        if perturbation_id is None and order is None:
            perturbation_id, order = current_perturbation()
        self.emit(
            LogEvent(
                kind=kind,
                data=data or {},
                proposer_id=proposer_id,
                perturbation_id=perturbation_id,
                order=order,
            )
        )


class NullLogger(Logger):
    def emit(self, event: LogEvent) -> None:
        del event


class MultiLogger(Logger):
    def __init__(self, loggers: list[Logger]) -> None:
        self.loggers = loggers

    def emit(self, event: LogEvent) -> None:
        for logger in self.loggers:
            logger.emit(event)

    def close(self) -> None:
        for logger in self.loggers:
            logger.close()


# ── ANSI helpers (same palette as dsql so colors feel consistent) ────


RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
RED = "\x1b[31m"
GREEN = "\x1b[32m"
YELLOW = "\x1b[33m"
BLUE = "\x1b[34m"
MAGENTA = "\x1b[35m"
CYAN = "\x1b[36m"
GRAY = "\x1b[90m"
BRIGHT_GREEN = "\x1b[92m"
BRIGHT_CYAN = "\x1b[96m"


def _should_color(stream: TextIO) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    try:
        return stream.isatty()
    except Exception:  # noqa: BLE001
        return False


def _paint(text: str, codes: str, color: bool) -> str:
    return f"{codes}{text}{RESET}" if color else text


def _shorten(text: Any, limit: int) -> str:
    s = str(text).replace("\n", " ").strip()
    if len(s) > limit:
        return s[: limit - 1] + "…"
    return s


# ── Reconcile rich-formatters: dag dump + analysis report ────────────


def _short_id(node_id: str, width: int = 12) -> str:
    """Compact super-node id rendering for the dump. The kind prefix
    (`fetch:`, `extract:`, `search:`) is stripped to save horizontal
    space; the formatter's section header conveys the kind."""
    return node_id.split(":", 1)[-1][:width]


def _format_dag_dump(data: dict, color: bool) -> str:
    """Render every super-node in the merged DAG, grouped by layer
    (search → fetch → extract). Each line shows id, member count,
    inputs, and a layer-specific summary (query for search, URL for
    fetch, prompt → value for extract)."""
    n_search = int(data.get("n_search", 0))
    n_fetch = int(data.get("n_fetch", 0))
    n_extract = int(data.get("n_extract", 0))
    header = _paint("[dag]", BOLD + CYAN, color) + (
        f" supernodes: search={n_search} fetch={n_fetch} extract={n_extract}"
    )
    out: list[str] = [header]

    search_nodes = data.get("search") or []
    if search_nodes:
        out.append(_paint("  SEARCH:", BOLD + DIM, color))
        for n in search_nodes:
            queries = n.get("queries") or []
            queries_str = " | ".join(_shorten(q, 60) for q in queries[:3])
            extra_q = (
                f" +{len(queries) - 3} more" if len(queries) > 3 else ""
            )
            n_urls = int(n.get("n_result_urls", 0))
            tag = _paint(f"    [{_short_id(n['id'])}]", DIM + CYAN, color)
            out.append(
                f"{tag} q={queries_str!r}{extra_q}  ({n['n_members']} traces, {n_urls} urls)"
            )

    fetch_nodes = data.get("fetch") or []
    if fetch_nodes:
        out.append(_paint("  FETCH:", BOLD + DIM, color))
        for n in fetch_nodes:
            url = n.get("url", "?")
            disagree = (
                _paint("  ⚠ bodies disagree", BOLD + YELLOW, color)
                if n.get("bodies_disagree")
                else ""
            )
            inputs = n.get("inputs") or []
            inputs_str = (
                _paint(
                    f"  ← search:[{', '.join(_short_id(i, 8) for i in inputs[:3])}{'+' if len(inputs) > 3 else ''}]",
                    DIM,
                    color,
                )
                if inputs
                else ""
            )
            tag = _paint(f"    [{_short_id(n['id'])}]", DIM + CYAN, color)
            out.append(
                f"{tag} {url}  ({n['n_members']} traces){disagree}{inputs_str}"
            )

    extract_nodes = data.get("extract") or []
    if extract_nodes:
        out.append(_paint("  EXTRACT:", BOLD + DIM, color))
        for n in extract_nodes:
            prompt = _shorten(n.get("prompt", ""), 60)
            value = _shorten(n.get("value", ""), 80)
            inputs = n.get("inputs") or []
            inputs_str = (
                _paint(
                    f"  ← fetch:[{', '.join(_short_id(i, 8) for i in inputs[:3])}{'+' if len(inputs) > 3 else ''}]",
                    DIM,
                    color,
                )
                if inputs
                else ""
            )
            tag = _paint(f"    [{_short_id(n['id'])}]", DIM + CYAN, color)
            line = (
                f"{tag} q={prompt!r} → {value!r}  "
                f"({n['n_members']} traces){inputs_str}"
            )
            out.append(line)
            # When members disagreed, dump the distinct values so the
            # operator can see what each trace produced before
            # consensus picked the modal.
            if n.get("members_disagree"):
                distinct = n.get("distinct_values") or []
                for v in distinct[:5]:
                    out.append(
                        _paint(f"        ↯ {_shorten(v, 100)}", BOLD + YELLOW, color)
                    )
    return "\n".join(out)


def _format_analysis_report(data: dict, color: bool) -> str:
    """Render the analyzer's full GraphInsights report as one event.
    Sections: CANDIDATES (with provenance + sources), CONFLICTS,
    DEAD BRANCHES, CROSS-VALIDATIONS, FATAL ISSUES."""
    n_c = int(data.get("n_candidates", 0))
    n_cf = int(data.get("n_conflicts", 0))
    n_d = int(data.get("n_dead_branches", 0))
    n_cv = int(data.get("n_cross_validations", 0))
    fatal = data.get("fatal_issues") or []

    header = (
        _paint("[analysis]", BOLD + CYAN, color)
        + f" candidates={n_c} conflicts={n_cf} dead={n_d} cross_val={n_cv}"
    )
    out: list[str] = [header]

    # CANDIDATES — the core deliverable. Each entry shows value,
    # member_count, cross_validated flag, sources, search context, and
    # the full provenance chain.
    candidates = data.get("candidates") or []
    out.append(_paint(f"  CANDIDATES ({len(candidates)}):", BOLD + GREEN, color))
    if not candidates:
        out.append(_paint("    (none — synth will report Insufficient evidence)", DIM, color))
    for i, c in enumerate(candidates):
        value = _shorten(c.get("value", ""), 120)
        n_members = int(c.get("member_count", 0))
        cv = "✓ cross-validated" if c.get("cross_validated") else ""
        cv_paint = _paint(cv, BOLD + GREEN, color) if cv else ""
        out.append(
            _paint(f"    [{i}]", BOLD + GREEN, color)
            + f" value={value!r}  (n={n_members}) {cv_paint}"
        )
        sources = c.get("sources") or []
        if sources:
            shown = sources[:5]
            extra = f" +{len(sources) - 5} more" if len(sources) > 5 else ""
            out.append(
                _paint(f"        sources: {', '.join(shown)}{extra}", DIM, color)
            )
        queries = c.get("search_queries") or []
        if queries:
            shown_q = ", ".join(_shorten(q, 40) for q in queries[:3])
            extra_q = f" +{len(queries) - 3} more" if len(queries) > 3 else ""
            out.append(
                _paint(f"        search queries: {shown_q}{extra_q}", DIM, color)
            )
        provenance = c.get("provenance") or []
        if provenance:
            out.append(_paint("        provenance:", DIM, color))
            for step in provenance:
                out.append(
                    _paint(
                        f"          {step.get('kind', '?'):>7} → {_shorten(step.get('summary', ''), 100)}",
                        DIM,
                        color,
                    )
                )

    # CONFLICTS — non-zero only when members of a super-node disagreed.
    conflicts = data.get("conflicts") or []
    out.append(_paint(f"  CONFLICTS ({len(conflicts)}):", BOLD + YELLOW, color))
    if not conflicts:
        out.append(_paint("    (none)", DIM, color))
    for cf in conflicts:
        layer = cf.get("layer", "?")
        intent = _shorten(cf.get("intent", ""), 100)
        out.append(_paint(f"    [{layer}] {intent}", YELLOW, color))
        for v in (cf.get("values") or [])[:5]:
            value = _shorten(v.get("value", ""), 80)
            n = int(v.get("member_count", 0))
            out.append(_paint(f"        {value!r} (×{n})", DIM, color))

    # DEAD BRANCHES — candidates the analyzer dropped, with reason.
    dead = data.get("dead_branches") or []
    out.append(_paint(f"  DEAD BRANCHES ({len(dead)}):", DIM + GRAY, color))
    if not dead:
        out.append(_paint("    (none)", DIM, color))
    for d in dead[:10]:
        reason = _shorten(d.get("reason", ""), 80)
        leaf = _short_id(d.get("leaf_node_id", ""), 12)
        n = int(d.get("n_member_extracts", 0))
        out.append(
            _paint(f"    [{leaf}] {reason} ({n} member extracts)", DIM, color)
        )
    if len(dead) > 10:
        out.append(_paint(f"    + {len(dead) - 10} more", DIM, color))

    # CROSS-VALIDATIONS — pairs of extracts on the same fetch that agreed.
    cross_vals = data.get("cross_validations") or []
    out.append(
        _paint(f"  CROSS-VALIDATIONS ({len(cross_vals)}):", BOLD + GREEN, color)
    )
    if not cross_vals:
        out.append(_paint("    (none)", DIM, color))
    for cv in cross_vals[:10]:
        pair = cv.get("extract_pair") or []
        pair_str = " ↔ ".join(_short_id(p, 8) for p in pair)
        agreed = cv.get("agreed_fields") or []
        agreed_str = (
            f" on fields {agreed}" if agreed else " (scalar agreement)"
        )
        fetch = _short_id(cv.get("fetch_super_node_id", ""), 8)
        out.append(_paint(f"    {pair_str} on fetch:{fetch}{agreed_str}", DIM, color))

    # FATAL ISSUES — non-empty only when every candidate was dropped.
    if fatal:
        out.append(_paint(f"  FATAL ISSUES ({len(fatal)}):", BOLD + RED, color))
        for issue in fatal:
            out.append(_paint(f"    - {_shorten(issue, 240)}", BOLD + RED, color))

    return "\n".join(out)


# Per-perturbation color rotation. Same ANSI palette dsql uses elsewhere
# so the agent's terminal output matches the rest of the project. We
# colorize by perturbation_id when present (the executor-driven flow);
# fall back to proposer_id (legacy direct-proposer flow).
_PROPOSER_COLORS = (CYAN, MAGENTA, BLUE, GREEN, YELLOW, BRIGHT_CYAN)


def _scope_tag(
    perturbation_id: int | None,
    order: int | None,
    proposer_id: int | None,
    color: bool,
) -> str:
    """Build the leading `[p2.h1]` / `[p0]` tag for an event.

    Priority: perturbation+order (executor flow) → perturbation only →
    proposer_id (legacy direct-proposer flow) → no tag."""
    if perturbation_id is not None:
        label = (
            f"[p{perturbation_id}.h{order}]" if order is not None else f"[p{perturbation_id}]"
        )
        idx = perturbation_id
    elif proposer_id is not None:
        label = f"[p{proposer_id}]"
        idx = proposer_id
    else:
        return ""
    if not color:
        return label
    return _paint(label, BOLD + _PROPOSER_COLORS[idx % len(_PROPOSER_COLORS)], True)


def _scope_visible_label(event: "LogEvent") -> str:
    """Plain (uncolored) label for the event's scope tag — used by
    continuation-line indentation calculations."""
    if event.perturbation_id is not None:
        if event.order is not None:
            return f"[p{event.perturbation_id}.h{event.order}]"
        return f"[p{event.perturbation_id}]"
    if event.proposer_id is not None:
        return f"[p{event.proposer_id}]"
    return ""


def format_event(event: LogEvent, *, color: bool = False) -> str:
    """Render one event to a single (possibly multi-line) string."""
    kind = event.kind
    data = event.data
    tag_pid = _scope_tag(
        event.perturbation_id, event.order, event.proposer_id, color
    )
    prefix = f"{tag_pid} " if tag_pid else ""

    if kind == "run.start":
        tag = _paint("[run]", BOLD + MAGENTA, color)
        return f"{tag} {data.get('question', '')}"

    if kind == "run.end":
        tag = _paint("[done]", BOLD + MAGENTA, color)
        ans = _shorten(data.get("answer", ""), 500)
        return f"{tag} {_paint(ans, BOLD, color)}"

    if kind == "proposers.start":
        tag = _paint("[fan-out]", BOLD + CYAN, color)
        n = int(data.get("n", 0))
        tier = data.get("tier", "?")
        return f"{tag} N={n} tier={tier}"

    if kind == "proposer.start":
        tag = _paint("[start]", BOLD + GREEN, color)
        hint = _shorten(data.get("hint", "") or "(no hint)", 80)
        temp = data.get("temperature", 0.0)
        return f"{prefix}{tag} t={temp} hint={hint}"

    if kind == "proposer.end":
        tag = _paint("[end]", BOLD + GREEN, color)
        reason = data.get("reason", "?")
        n_calls = int(data.get("n_calls", 0))
        return f"{prefix}{tag} reason={reason} calls={n_calls}"

    if kind == "proposer.answer":
        tag = _paint("[answer]", GREEN, color)
        ans = _shorten(data.get("answer", ""), 200)
        return f"{prefix}{tag} {ans}"

    if kind == "proposer.tool":
        name = data.get("name", "?")
        summary = _shorten(data.get("summary", ""), 200)
        tag = _paint(f"[{name}]", BLUE, color)
        line = f"{prefix}{tag} {summary}"
        # Continuation lines, dimmed so they stay visually subordinate
        # to the one-line summary. `←` = input the LLM saw, `→` = output
        # the tool returned. For extract calls we now have both; other
        # tools only have output. Lets the user trace exactly what the
        # model is reasoning over without adding extra event kinds.
        # Indent under the scope tag (or no indent if no tag). Compute
        # visible width — the raw `tag_pid` may have ANSI escapes when
        # color is on.
        visible_pid = _scope_visible_label(event)
        indent = " " * (len(visible_pid) + 1) if visible_pid else ""
        input_text = data.get("input")
        if input_text:
            chars = data.get("input_chars")
            if chars and chars > len(input_text):
                header = f"  ← (input, {chars} chars cropped to {len(input_text)}):"
            else:
                header = f"  ← (input, {len(input_text)} chars):"
            # Replace newlines with `↵` so multi-line bodies stay on a
            # single visual line — easier to scan, no risk of the input
            # eating the rest of the log.
            preview = input_text.replace("\n", " ↵ ")
            line += "\n" + indent + _paint(header + " " + preview, DIM, color)
        result = data.get("result")
        if result:
            line += "\n" + indent + _paint(f"  → {result}", DIM, color)
        return line

    if kind == "proposer.tool_error":
        name = data.get("name", "?")
        err = _shorten(data.get("error", ""), 200)
        tag = _paint(f"[{name}!]", BOLD + RED, color)
        return f"{prefix}{tag} {err}"

    # ── Planning + execution events ──────────────────────────────

    if kind == "plan.start":
        tag = _paint("[plan.start]", BOLD + CYAN, color)
        n = int(data.get("n_perturbations", 0))
        h = int(data.get("max_hops", 0))
        tier = data.get("tier", "?")
        return f"{tag} N={n} max_hops={h} tier={tier}"

    if kind == "plan.decomposed":
        tag = _paint("[plan.decomposed]", BOLD + CYAN, color)
        hops = data.get("hops", [])
        hint = _shorten(data.get("hint", "") or "(no hint)", 60)
        # One line per hop, indented under the tag for readability when
        # decompositions are long.
        out = [f"{prefix}{tag} hint={hint} hops={len(hops)}"]
        for h in hops:
            order = h.get("order", "?")
            goal = _shorten(h.get("goal", ""), 200)
            out.append(_paint(f"    [{order}] {goal}", DIM, color))
        return "\n".join(out)

    if kind == "plan.retry":
        tag = _paint("[plan.retry]", YELLOW, color)
        attempt = int(data.get("attempt", 0))
        err = _shorten(data.get("error", ""), 160)
        return f"{prefix}{tag} attempt={attempt} {err}"

    if kind == "plan.failed":
        tag = _paint("[plan.failed]", BOLD + RED, color)
        err = _shorten(data.get("error", ""), 240)
        return f"{prefix}{tag} {err}"

    if kind == "exec.start":
        tag = _paint("[exec.start]", BOLD + CYAN, color)
        nj = int(data.get("n_jobs", 0))
        np_ = int(data.get("n_perturbations", 0))
        return f"{tag} n_jobs={nj} n_perturbations={np_}"

    if kind == "exec.end":
        tag = _paint("[exec.end]", BOLD + CYAN, color)
        nt = int(data.get("n_traces", 0))
        nf = int(data.get("n_failed", 0))
        nc = int(data.get("n_cancelled", 0))
        return f"{tag} traces={nt} failed={nf} cancelled={nc}"

    if kind == "job.start":
        tag = _paint("[job.start]", BOLD + GREEN, color)
        goal = _shorten(data.get("goal", ""), 200)
        return f"{prefix}{tag} {goal}"

    if kind == "job.end":
        status = data.get("status", "?")
        codes = {
            "ok": BOLD + GREEN,
            "failed": BOLD + RED,
            "cancelled": GRAY,
        }.get(status, GREEN)
        tag = _paint(f"[job.end {status}]", codes, color)
        n_calls = int(data.get("n_calls", 0))
        ans = _shorten(data.get("answer", ""), 160)
        return f"{prefix}{tag} calls={n_calls} answer={ans}"

    if kind == "job.cancelled":
        tag = _paint("[job.cancelled]", GRAY, color)
        goal = _shorten(data.get("goal", ""), 160)
        reason = _shorten(data.get("reason", ""), 160)
        return f"{prefix}{tag} {goal} :: {reason}"

    # ── Adaptive hint generation ────────────────────────────────

    if kind == "hints.generated":
        source = data.get("source", "?")
        hints = data.get("hints") or []
        codes = BOLD + CYAN if source == "llm" else BOLD + YELLOW
        tag = _paint(f"[hints {source}]", codes, color)
        out = [f"{tag} n={len(hints)}"]
        for i, h in enumerate(hints):
            out.append(_paint(f"    [{i}] {_shorten(h, 140)}", DIM, color))
        err = data.get("error")
        if err:
            out.append(
                _paint(f"    fallback reason: {_shorten(err, 200)}", DIM + RED, color)
            )
        return "\n".join(out)

    # ── Iteration loop ───────────────────────────────────────────

    if kind == "iteration.start":
        tag = _paint("[iter.start]", BOLD + MAGENTA, color)
        i = int(data.get("iteration", 0))
        m = int(data.get("max_iterations", 0))
        np_ = int(data.get("n_prior_plans", 0))
        nt = int(data.get("n_accumulated_traces", 0))
        return f"{tag} {i}/{m}  prior_plans={np_} accumulated_traces={nt}"

    if kind == "iteration.end":
        terminated = bool(data.get("terminated", False))
        codes = BOLD + GREEN if terminated else BOLD + MAGENTA
        label = "[iter.end ✓]" if terminated else "[iter.end]"
        tag = _paint(label, codes, color)
        i = int(data.get("iteration", 0))
        added = int(data.get("n_traces_added", 0))
        total = int(data.get("n_accumulated_traces", 0))
        nc = int(data.get("n_candidates", 0))
        ncf = int(data.get("n_conflicts", 0))
        ndb = int(data.get("n_dead_branches", 0))
        ncv = int(data.get("n_cross_validations", 0))
        line = (
            f"{tag} {i}  +{added} traces (total {total})  "
            f"candidates={nc} conflicts={ncf} dead={ndb} cross_val={ncv}"
        )
        fatal = data.get("fatal_issues") or []
        if fatal:
            line += "\n" + _paint(
                "  fatal: " + "; ".join(str(f) for f in fatal[:3]),
                BOLD + RED,
                color,
            )
        return line

    # ── Reconcile + synthesis (existing) ─────────────────────────

    if kind == "reconcile.start":
        tag = _paint("[reconcile]", BOLD + CYAN, color)
        n_traces = int(data.get("n_traces", 0))
        return f"{tag} traces={n_traces}"

    if kind == "reconcile.done":
        tag = _paint("[reconcile-done]", BOLD + CYAN, color)
        n = int(data.get("n_candidates", 0))
        return f"{tag} candidates={n}"

    if kind == "dag.dump":
        return _format_dag_dump(data, color)

    if kind == "analysis.report":
        return _format_analysis_report(data, color)

    if kind == "synthesis.start":
        tag = _paint("[synth]", BOLD + MAGENTA, color)
        c = int(data.get("n_candidates", 0))
        cf = int(data.get("n_conflicts", 0))
        d = int(data.get("n_dead_branches", 0))
        cv = int(data.get("n_cross_validations", 0))
        tier = data.get("tier", "expensive")
        out = f"{tag} candidates={c} conflicts={cf} dead={d} cross_val={cv} tier={tier}"
        fatal = data.get("fatal_issues") or []
        if fatal:
            out += "\n" + _paint(
                "  fatal: " + "; ".join(str(f) for f in fatal[:3]),
                BOLD + RED,
                color,
            )
        return out

    if kind == "synthesis.end":
        tag = _paint("[synth-done]", BOLD + MAGENTA, color)
        ans = _shorten(data.get("answer", ""), 200)
        return f"{tag} {ans}"

    if kind == "llm_call":
        # Mirror dsql's `[llm]` line exactly so the per-call telemetry
        # looks the same across both agents.
        prompt_t = int(data.get("prompt_tokens", 0))
        completion_t = int(data.get("completion_tokens", 0))
        cost = float(data.get("cost", 0.0))
        total_cost = float(data.get("total_cost", 0.0))
        caller = data.get("caller", "?")
        model = data.get("model", "")
        call_num = int(data.get("call_num", 0))
        line = (
            f"[llm] in={prompt_t:,} out={completion_t:,}  "
            f"${cost:.4f} (total ${total_cost:.4f})  "
            f"[call #{call_num} {caller}] {model}"
        )
        return f"{prefix}{_paint(line, DIM, color)}"

    if kind == "cost.summary":
        calls = int(data.get("calls", 0))
        toks = int(data.get("total_tokens", 0))
        cost = float(data.get("total_cost", 0.0))
        tag = _paint("[cost]", BOLD + MAGENTA, color)
        return f"{tag} {calls} calls · {toks:,} tokens · ${cost:.4f}"

    if kind == "warning":
        tag = _paint("[warn]", BOLD + YELLOW, color)
        return f"{prefix}{tag} {data.get('message', '')}"

    return f"{prefix}[{kind}] {data}"


# ── Concrete loggers ────────────────────────────────────────────────


class StreamLogger(Logger):
    """Base class — writes formatted events to a TextIO. Thread-safe."""

    def __init__(self, stream: TextIO, color: bool = False) -> None:
        self.stream = stream
        self.color = color
        self._lock = threading.Lock()

    def emit(self, event: LogEvent) -> None:
        text = format_event(event, color=self.color)
        if not text:
            return
        with self._lock:
            self.stream.write(text + "\n")
            try:
                self.stream.flush()
            except Exception:  # noqa: BLE001
                pass


class TerminalLogger(StreamLogger):
    """Default human-readable logger — writes to stderr in color when
    the stream is a TTY (respects ``NO_COLOR`` / ``FORCE_COLOR``)."""

    def __init__(
        self,
        stream: TextIO | None = None,
        color: bool | None = None,
    ) -> None:
        out = stream or sys.stderr
        super().__init__(out, _should_color(out) if color is None else color)


class FileLogger(Logger):
    """Append every event as a single JSON line. Thread-safe."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: TextIO = open(self.path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def emit(self, event: LogEvent) -> None:
        record = {
            "kind": event.kind,
            "proposer_id": event.proposer_id,
            "data": _json_safe(event.data),
        }
        with self._lock:
            self._fh.write(json.dumps(record, default=str) + "\n")
            try:
                self._fh.flush()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:  # noqa: BLE001
            pass


def _json_safe(obj: Any) -> Any:
    """Coerce dataclasses/sets to JSON-serializable shapes."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "__dict__"):
        try:
            return _json_safe(vars(obj))
        except Exception:  # noqa: BLE001
            return repr(obj)
    return obj


def build_default_logger(
    log_to_terminal: bool = True,
    log_file: str | Path | None = None,
) -> Logger:
    """Build a sensible default logger from coarse on/off knobs."""
    parts: list[Logger] = []
    if log_to_terminal:
        parts.append(TerminalLogger())
    if log_file:
        parts.append(FileLogger(log_file))
    if not parts:
        return NullLogger()
    if len(parts) == 1:
        return parts[0]
    return MultiLogger(parts)
