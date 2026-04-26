"""Path diversification & reconciliation for multi-goal `sub` calls.

A multi-goal `sub` runs each goal as an independent child scope, then merges
the results via a single LLM call. This module owns:

- The data model (`SourceEntry`, `TraceEvent`, `BranchRecord`,
  `ReconciliationContext`) — no dependency on interpreter internals.
- Stable S-tag assignment so the same URL touched by two branches gets the
  same S-tag, making source overlap visible to the judge.
- The reconciliation prompt builder.
- The single-LLM-call entry point `reconcile`.

The interpreter populates a `ReconciliationContext` per multi-goal sub, then
calls `reconcile` and binds the result. `reconcile` returns a structured
`ReconciledResult` so the answer (clean scalar or JSON list) is separated
from the reasoning prose — the interpreter binds the former as the variable
value and surfaces the latter as `# comment`-style content in the history.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from .interfaces.llm import LLMInterface
from .types import Source


BranchStatus = Literal["ok", "failed"]


@dataclass
class SourceEntry:
    sid: str          # "S1", "S2", ...
    url: str
    chars: int = 0    # length of the fetched body (0 if unknown)


@dataclass
class TraceEvent:
    """One primitive call inside a branch, in compact form for the judge."""

    primitive: str            # "web_search", "fetch", "sem_extract", "exec", "sub", ...
    args_repr: str            # the original line text, e.g. `web_search("q")`
    result_repr: str          # the primitive's content_summary (one-liner ideal)
    source_urls: list[str] = field(default_factory=list)
    success: bool = True


@dataclass
class BranchRecord:
    goal: str
    status: BranchStatus
    value: str = ""                                # returned Entity's value (if ok)
    events: list[TraceEvent] = field(default_factory=list)
    error: str = ""
    sources: list[Source] = field(default_factory=list)  # final sources from the branch's answer


@dataclass
class ReconciliationContext:
    """Owns the shared source index and accumulates branches.

    Each unique URL across all branches gets one stable S-tag. Use
    `register_source(url, ...)` once per occurrence; subsequent calls return
    the same sid (and update `chars` upward if a longer fetch is seen).
    """

    sources: dict[str, SourceEntry] = field(default_factory=dict)
    branches: list[BranchRecord] = field(default_factory=list)
    _next_id: int = 1

    def register_source(self, url: str, chars: int = 0) -> str:
        existing = self.sources.get(url)
        if existing is not None:
            if chars > existing.chars:
                existing.chars = chars
            return existing.sid
        sid = f"S{self._next_id}"
        self._next_id += 1
        self.sources[url] = SourceEntry(sid=sid, url=url, chars=chars)
        return sid

    def sid_for(self, url: str) -> str | None:
        entry = self.sources.get(url)
        return entry.sid if entry else None

    def add_branch(self, branch: BranchRecord) -> None:
        for ev in branch.events:
            for url in ev.source_urls:
                self.register_source(url)
        for s in branch.sources:
            self.register_source(s.url)
        self.branches.append(branch)


def build_reconciliation_prompt(
    ctx: ReconciliationContext, parent_goal: str
) -> str:
    """Render the context as a prompt for the reconciliation LLM call.

    Pure function — no I/O, no LLM. Easy to unit-test.
    """
    lines: list[str] = []
    lines.append(
        "You are reconciling the results of several independent research "
        "paths into one final answer. Each path investigated the same parent "
        "goal from a different angle (different source / different method)."
    )
    lines.append("")
    lines.append(f'PARENT GOAL: "{parent_goal}"')
    lines.append("")

    lines.append("SOURCES (shared across all paths)")
    if not ctx.sources:
        lines.append("  (none — no source-bearing primitives ran)")
    else:
        for entry in ctx.sources.values():
            chars = f"  ({entry.chars:,} chars)" if entry.chars else ""
            lines.append(f"  [{entry.sid}] {entry.url}{chars}")
    lines.append("")

    for i, branch in enumerate(ctx.branches, start=1):
        lines.append(f'PATH {i}: "{branch.goal}"')
        if branch.status == "failed":
            lines.append(f"  (scope failed: {branch.error or 'no result'})")
            lines.append("")
            continue
        for ev in branch.events:
            tags = _render_source_tags(ev.source_urls, ctx)
            tag_suffix = f"  [{tags}]" if tags else ""
            status = "" if ev.success else "  [FAIL]"
            lines.append(f"  {ev.args_repr}{status}")
            if ev.result_repr:
                preview = ev.result_repr.splitlines()[0]
                lines.append(f"    → {preview}{tag_suffix}")
        sources_tag = _render_source_tags(
            [s.url for s in branch.sources], ctx
        )
        sources_suffix = f"  [{sources_tag}]" if sources_tag else ""
        lines.append(f"  → RETURNED: {branch.value}{sources_suffix}")
        lines.append("")

    lines.append("RECONCILIATION RULES")
    lines.append(
        "  • Items confirmed by 2+ paths using DIFFERENT S-tags are strong "
        "evidence."
    )
    lines.append(
        "  • Items confirmed by 2+ paths using the SAME S-tag count as ONE "
        "confirmation, not two."
    )
    lines.append(
        "  • A FAILED path or a missing item from a partial source is NOT "
        "evidence against an item — it's just absence of evidence."
    )
    lines.append(
        "  • An item found by only one path is uncertain. Include it only "
        "if the source is clearly authoritative for the question."
    )
    lines.append(
        "  • Watch for METRIC mismatches between paths (e.g. 'gun deaths' "
        "vs 'gun homicides'). Prefer items whose source matches the metric "
        "the parent goal asks for."
    )
    lines.append(
        "  • Return ONLY items that one of the paths actually returned. Do "
        "NOT invent new items from outside knowledge."
    )
    lines.append("")
    lines.append(
        "RESPONSE FORMAT — reply with EXACTLY two sections, in this order, "
        "each on its own labeled line. NOTHING outside these sections."
    )
    lines.append("")
    lines.append("REASONING:")
    lines.append(
        "  <one short paragraph explaining your choice — cite S-tags for "
        "the items you kept, note any conflicts you resolved>"
    )
    lines.append("")
    lines.append("ANSWER:")
    lines.append(
        '  <the reconciled answer ONLY — a plain scalar string, OR a valid '
        'JSON array of strings if the answer is a list (e.g. '
        '["Austria", "Singapore"]), OR exactly "UNKNOWN" if no path '
        "produced a confident answer. Do NOT include reasoning, prose, or "
        "S-tags in this section.>"
    )
    return "\n".join(lines)


@dataclass
class ReconciledResult:
    """Structured output of `reconcile`. `answer` is the clean parseable
    string the interpreter binds (scalar or JSON list); `reasoning` is the
    prose explanation surfaced as `# comment`-style content in history."""

    answer: str
    reasoning: str = ""


_SECTION_RE = re.compile(
    r"REASONING\s*:\s*(?P<reasoning>.*?)\s*ANSWER\s*:\s*(?P<answer>.*)",
    re.IGNORECASE | re.DOTALL,
)


def parse_reconciliation_response(text: str) -> ReconciledResult:
    """Split a reconciliation LLM response into `reasoning` + `answer`.

    Falls back to treating the whole response as the answer (with empty
    reasoning) if the labeled sections aren't present — this keeps a
    sloppy LLM response usable instead of erroring."""
    stripped = text.strip()
    m = _SECTION_RE.search(stripped)
    if not m:
        return ReconciledResult(answer=stripped, reasoning="")
    return ReconciledResult(
        answer=m.group("answer").strip(),
        reasoning=m.group("reasoning").strip(),
    )


def reconcile(
    ctx: ReconciliationContext, parent_goal: str, llm: LLMInterface
) -> ReconciledResult:
    prompt = build_reconciliation_prompt(ctx, parent_goal)
    text = llm.generate(prompt, caller="reconcile")
    return parse_reconciliation_response(text)


def _render_source_tags(urls: list[str], ctx: ReconciliationContext) -> str:
    seen: list[str] = []
    for url in urls:
        sid = ctx.sid_for(url)
        if sid and sid not in seen:
            seen.append(sid)
    return ", ".join(seen)
