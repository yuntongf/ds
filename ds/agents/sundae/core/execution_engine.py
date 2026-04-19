"""Execution engine — optimization layer between LLM tool calls and dispatch.

The agentic loop used to dispatch every tool call the LLM emitted
straight to the registry. That made cost-amplifying mistakes (16
individual ``fetch(pdf, ...)`` calls when one ``batch`` would do; N
identical fetches with slightly different questions; etc.) cost the
agent every main-loop turn.

This module sits between parsing the LLM's tool calls and dispatching
them. It runs a set of rewrite rules over the call list and produces
a :class:`Plan` describing how to execute them efficiently. Common
optimizations:

- **Coalesce SHORTCUT-matching fetches** — N parallel ``fetch`` calls
  whose URLs match the same stored shortcut become one download +
  one extractor run. Each LLM tool_call_id still gets a result.
- **Dedupe identical calls** — same ``(tool_name, args)`` twice in a
  round runs once, fans the result out.

Rules are ordered (dedupe first, then coalesce). Each consumes calls
from a working list; whatever's left at the end runs as pass-through
through the existing parallel registry dispatch.

Critical invariant: every input ``tool_call_id`` ends up in the
returned results dict. The LLM asked for N tool messages; it gets N
tool messages, even if the framework executed them as one batch.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.core.tool import ToolRegistry, ToolResult


# ── Data structures ────────────────────────────────────────────────────


@dataclass
class ParsedCall:
    """A single tool call after JSON-decoding its args."""

    tool_call_id: str
    tool_name: str
    args: dict


@dataclass
class CoalescedFetchGroup:
    """N ``fetch`` calls grouped into one download + extractor run.

    All calls in the group share a stored SHORTCUT (matched via
    ``store.find_shortcut_for_url``) with non-empty ``extraction_code``.
    """

    pattern: str
    extraction_code: str
    calls: list[ParsedCall]


@dataclass
class DedupeGroup:
    """N identical ``(tool_name, args)`` calls. The canonical one runs;
    the rest receive copies of the same result."""

    canonical: ParsedCall
    duplicates: list[ParsedCall]


@dataclass
class Plan:
    """The optimized execution plan for one round of tool calls."""

    pass_through: list[ParsedCall] = field(default_factory=list)
    coalesced_fetches: list[CoalescedFetchGroup] = field(default_factory=list)
    deduped: list[DedupeGroup] = field(default_factory=list)

    def total_calls(self) -> int:
        """Number of tool_call_ids the LLM asked for. Each call appears
        in exactly one bucket since dedup canonicals are pulled out of
        pass_through."""
        return (
            len(self.pass_through)
            + sum(len(g.calls) for g in self.coalesced_fetches)
            + sum(1 + len(g.duplicates) for g in self.deduped)
        )

    def total_executions(self) -> int:
        """Number of underlying executions we'll actually run. One per
        coalesced group, one per dedup group, one per pass-through."""
        return (
            len(self.pass_through)
            + len(self.coalesced_fetches)
            + len(self.deduped)
        )

    def calls_saved(self) -> int:
        return self.total_calls() - self.total_executions()

    def summary(self) -> dict:
        return {
            "calls": self.total_calls(),
            "executions": self.total_executions(),
            "calls_saved": self.calls_saved(),
            "coalesced_groups": len(self.coalesced_fetches),
            "deduped_groups": len(self.deduped),
        }


# ── Public API ─────────────────────────────────────────────────────────


def optimize(calls: list[ParsedCall], *, store: Any, sandbox: Any) -> Plan:
    """Apply rewrite rules in order. Each rule pulls calls out of the
    working list; whatever remains becomes pass-through."""
    remaining = list(calls)
    deduped, remaining = _rule_dedup(remaining)
    coalesced, remaining = _rule_coalesce_shortcut_fetches(remaining, store)
    return Plan(pass_through=remaining, coalesced_fetches=coalesced, deduped=deduped)


def execute(
    plan: Plan,
    *,
    registry: ToolRegistry,
    tool_extras: dict,
    sandbox: Any,
    max_parallel: int = 8,
) -> dict[str, ToolResult]:
    """Run the plan. Returns ``{tool_call_id: ToolResult}`` for every
    original call in the plan (including coalesced and dedup members)."""
    results: dict[str, ToolResult] = {}

    # 1. Coalesced fetch groups — one download+extractor run per group.
    for group in plan.coalesced_fetches:
        bus.emit(
            Event(
                "execution.coalesce_fetch",
                {
                    "pattern": group.pattern,
                    "n_calls": len(group.calls),
                    "urls": [c.args.get("url", "") for c in group.calls],
                },
            )
        )
        group_results = _execute_coalesced_fetch(
            group, sandbox=sandbox, registry=registry, tool_extras=tool_extras
        )
        results.update(group_results)

    # 2. Dedup groups — one execution, copy result to every duplicate.
    for group in plan.deduped:
        bus.emit(
            Event(
                "execution.dedupe",
                {"tool_name": group.canonical.tool_name, "n_dupes": len(group.duplicates)},
            )
        )
        result = registry.execute(
            group.canonical.tool_name, **tool_extras, **group.canonical.args
        )
        results[group.canonical.tool_call_id] = result
        for dup in group.duplicates:
            results[dup.tool_call_id] = result

    # 3. Pass-through — existing parallel dispatch via the registry.
    if plan.pass_through:
        workers = min(max_parallel, max(1, len(plan.pass_through)))

        def _run(c: ParsedCall) -> ToolResult:
            return registry.execute(c.tool_name, **tool_extras, **c.args)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_run, c): c for c in plan.pass_through}
            for fut in as_completed(futs):
                c = futs[fut]
                results[c.tool_call_id] = fut.result()

    return results


# ── Rules ──────────────────────────────────────────────────────────────


def _rule_dedup(
    calls: list[ParsedCall],
) -> tuple[list[DedupeGroup], list[ParsedCall]]:
    """Pull identical (tool_name, args) calls out into dedup groups.

    Canonical-with-duplicates calls leave the remaining list — the
    dedup group's execution runs the canonical and copies the result
    to each duplicate. Singletons (no duplicates) stay in remaining
    so a later rule (or pass-through) can run them normally."""
    canonical_by_key: dict[tuple, ParsedCall] = {}
    dupes_by_canonical_id: dict[str, list[ParsedCall]] = {}
    seen_order: list[ParsedCall] = []

    for c in calls:
        key = (c.tool_name, _hashable(c.args))
        if key in canonical_by_key:
            canonical = canonical_by_key[key]
            dupes_by_canonical_id.setdefault(canonical.tool_call_id, []).append(c)
        else:
            canonical_by_key[key] = c
            seen_order.append(c)

    groups: list[DedupeGroup] = []
    remaining: list[ParsedCall] = []
    for canonical in seen_order:
        dupes = dupes_by_canonical_id.get(canonical.tool_call_id, [])
        if dupes:
            groups.append(DedupeGroup(canonical=canonical, duplicates=dupes))
        else:
            remaining.append(canonical)
    return groups, remaining


def _rule_coalesce_shortcut_fetches(
    calls: list[ParsedCall], store: Any
) -> tuple[list[CoalescedFetchGroup], list[ParsedCall]]:
    """Group fetch() calls whose URLs match the same SHORTCUT.

    Skips calls with regex/css set — those want match-against-body
    behavior, not the deterministic extractor's output. Singleton
    matches stay in the remaining list (the per-call SHORTCUT
    auto-extract path inside fetch.py handles them)."""
    if store is None:
        return [], calls

    grouped: dict[str, list[ParsedCall]] = {}
    code_by_pattern: dict[str, str] = {}
    remaining: list[ParsedCall] = []

    for c in calls:
        if c.tool_name != "fetch":
            remaining.append(c)
            continue
        if c.args.get("regex") or c.args.get("css"):
            remaining.append(c)
            continue
        url = c.args.get("url", "")
        if not url:
            remaining.append(c)
            continue
        sc = store.find_shortcut_for_url(url)
        if not (sc and sc.extraction_code):
            remaining.append(c)
            continue
        grouped.setdefault(sc.pattern, []).append(c)
        code_by_pattern[sc.pattern] = sc.extraction_code

    coalesced: list[CoalescedFetchGroup] = []
    for pattern, group_calls in grouped.items():
        if len(group_calls) >= 2:
            coalesced.append(
                CoalescedFetchGroup(
                    pattern=pattern,
                    extraction_code=code_by_pattern[pattern],
                    calls=group_calls,
                )
            )
        else:
            # Singleton — let fetch.py's per-call auto-extract handle it.
            remaining.extend(group_calls)
    return coalesced, remaining


# ── Coalesced fetch executor ───────────────────────────────────────────


def _execute_coalesced_fetch(
    group: CoalescedFetchGroup,
    *,
    sandbox: Any,
    registry: ToolRegistry,
    tool_extras: dict,
) -> dict[str, ToolResult]:
    """Download all URLs in the group, run the extractor on all, fan
    the per-file extracted dicts back to the original tool_call_ids.

    On per-URL failure (download or extractor error), fall back to
    running that single ``fetch`` call through the registry — the
    rest of the group still benefits from coalescing.

    Emits ``execution.coalesce_result`` after the run with per-URL
    outcomes so the trace shows which URLs were served from the
    coalesced extractor vs which fell back to individual fetches."""
    # Lazy import to avoid a tools→core→tools cycle.
    from ds.agents.sundae.tools.batch_ask import _download_all, _run_extractor

    # Synthetic candidate keys keep the {cand: url} contract that
    # batch_ask helpers expect.
    cand_to_call: dict[str, ParsedCall] = {
        f"_call{i}": c for i, c in enumerate(group.calls)
    }
    cand_urls: dict[str, str] = {
        cand: c.args.get("url", "") for cand, c in cand_to_call.items()
    }

    paths = _download_all(cand_urls, sandbox, max_parallel=8)
    inputs = [(cand, p) for cand, p in paths.items() if p]
    download_failed = {cand for cand, p in paths.items() if not p}

    rows, runner_err = _run_extractor(
        [p for _, p in inputs], group.extraction_code, sandbox
    )
    file_to_cand = {p: cand for cand, p in inputs}
    extracted_by_cand: dict[str, dict] = {}
    extract_failed: set[str] = set()
    for row in rows:
        cand = file_to_cand.get(row.get("file", ""), "")
        if not cand:
            continue
        if "error" in row:
            extract_failed.add(cand)
        else:
            ext = row.get("extracted")
            if isinstance(ext, dict):
                extracted_by_cand[cand] = ext
            else:
                extract_failed.add(cand)

    results: dict[str, ToolResult] = {}
    via_extractor: list[str] = []
    via_fallback: list[str] = []
    for cand, parsed_call in cand_to_call.items():
        url = cand_urls[cand]
        if cand in extracted_by_cand:
            results[parsed_call.tool_call_id] = ToolResult(
                success=True,
                output=json.dumps(extracted_by_cand[cand], default=str),
            )
            via_extractor.append(url)
        else:
            # Per-URL fallback: run the original fetch call through the
            # registry. fetch.py's own SHORTCUT auto-extract will get a
            # second chance, plus the full normal-routing pipeline if
            # the extractor really doesn't fit this URL.
            results[parsed_call.tool_call_id] = registry.execute(
                parsed_call.tool_name, **tool_extras, **parsed_call.args
            )
            via_fallback.append(url)

    bus.emit(
        Event(
            "execution.coalesce_result",
            {
                "pattern": group.pattern,
                "n_calls": len(group.calls),
                "via_extractor": len(via_extractor),
                "via_fallback": len(via_fallback),
                "fallback_urls": via_fallback[:10],
                "download_failed": sorted(
                    cand_urls[c] for c in download_failed
                )[:10],
                "extract_failed": sorted(
                    cand_urls[c] for c in extract_failed
                )[:10],
                "runner_err": (runner_err or "")[:200] if runner_err else "",
            },
        )
    )

    return results


# ── Helpers ────────────────────────────────────────────────────────────


def _hashable(args: dict) -> tuple:
    """Make a kwargs dict hashable for use as a dedup key.

    Sorts top-level keys; for nested dicts/lists, falls back to a JSON
    encoding so any JSON-serializable args work. Non-serializable args
    get a fallback ``repr`` key — those simply won't dedupe."""
    try:
        return (("__json__", json.dumps(args, sort_keys=True, default=str)),)
    except Exception:  # noqa: BLE001
        return (("__repr__", repr(sorted(args.items()))),)
