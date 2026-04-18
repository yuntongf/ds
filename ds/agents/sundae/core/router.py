"""Sub-agent router — the seam between ``delegate`` and sub-agent creation.

The main agent calls ``delegate(task=...)`` describing WHAT retrieval
work it wants. The router decides HOW that work is fulfilled:

* **Tier 1 (default for a blank fact store)** — spin a fresh, stateless
  sub-agent. Same as the pre-router behavior.
* **Tier 2 (this module, active when the fact store has source-matched
  facts)** — spin a fresh sub-agent BUT pre-load its context with
  tool_result facts from prior delegations whose captured outputs touch
  the same source. Dead-end URLs, extraction schemas embedded in prior
  excerpts, and already-fetched document pointers carry forward.

The router is intentionally stateless — it only reads the shared
:class:`FactStore` and produces a per-call decision. Persistent routing
(tier 3: long-lived source-affine actors) is a future step that would
introduce a router-owned registry; the interface here is shaped so
that migration is local.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ds.agents.sundae.core.facts import Fact


# ── Config ────────────────────────────────────────────────────────────

# Max priors to surface. Beyond this the priors message bloats the
# sub-agent's context without adding marginal signal — most wins come
# from the 2-3 most-recent facts on the matched source.
_MAX_PRIORS = 6

# Skip priors whose excerpt is larger than this when building the
# prompt. A full 1KB excerpt × 6 priors is 6KB of priors alone; keep
# each one short.
_PRIOR_EXCERPT_MAX = 300

# Common "not really a source" domains in sub-agent prose. Filtered to
# avoid false affinity to the model's own reasoning filler.
_DOMAIN_STOPLIST: frozenset[str] = frozenset({
    "example.com", "example.org", "example.net",
    "localhost.localdomain",
})

# Match URLs and bare domains inside task prose. Intentionally loose:
# if the main agent mentioned ``oecd.org`` in a task, we want to find
# that even without ``https://`` wrapping.
_DOMAIN_RE = re.compile(
    r"""
    (?:https?://)?              # optional scheme
    (                           # capture: the domain
      [a-z0-9][a-z0-9-]*        # first label
      (?:\.[a-z0-9-]+){1,}      # at least one more label
    )
    (?=[/:?#\s\"'),.!?]|$)      # boundary: URL punctuation or text end
    """,
    re.IGNORECASE | re.VERBOSE,
)


# ── Decision record ───────────────────────────────────────────────────


@dataclass
class RoutingDecision:
    """What the router decided for one ``delegate`` call."""

    sub_id: str
    affinity_domains: list[str] = field(default_factory=list)
    prior_facts: list[Fact] = field(default_factory=list)

    @property
    def has_priors(self) -> bool:
        return bool(self.prior_facts)

    def as_event(self) -> dict:
        """Payload shape for ``sub.routed`` bus events."""
        return {
            "sub_id": self.sub_id,
            "affinity_domains": list(self.affinity_domains),
            "prior_fact_count": len(self.prior_facts),
            "prior_fact_ids": [f.id for f in self.prior_facts],
        }


# ── Extraction helpers ────────────────────────────────────────────────


def extract_domains(text: str) -> list[str]:
    """Pull domain-like substrings from a task description.

    Returns lowercase, deduplicated, order-preserved. Filters known
    non-informative placeholders.
    """
    if not text:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for raw in _DOMAIN_RE.findall(text):
        d = raw.lower().strip(".")
        if not d or d in seen or d in _DOMAIN_STOPLIST:
            continue
        seen.add(d)
        out.append(d)
    return out


def find_prior_facts(
    fact_store: Any,
    domains: list[str],
    k: int = _MAX_PRIORS,
) -> list[Fact]:
    """Tool_result facts whose captured excerpt mentions any affinity domain.

    Scanned most-recent-first. A naive substring check is deliberate —
    the tools that surface a URL in their output (``read_url``,
    ``fetch_js``, ``fetch_json``, ``extract_from_url``) all echo the
    URL somewhere in the result, so the excerpt carries enough signal
    without needing to re-parse the original tool args.
    """
    if not domains or fact_store is None:
        return []
    try:
        all_facts = fact_store.all()
    except Exception:  # noqa: BLE001
        return []

    out: list[Fact] = []
    for f in reversed(all_facts):
        src = f.source or {}
        if src.get("type") != "tool_result":
            continue
        hay = (src.get("excerpt") or "").lower()
        if not hay:
            continue
        if any(d in hay for d in domains):
            out.append(f)
            if len(out) >= k:
                break
    return out


# ── Routing ───────────────────────────────────────────────────────────


def route_subagent(
    *,
    task: str,
    fact_store: Any,
    sub_id: str,
) -> RoutingDecision:
    """Produce a routing decision for one ``delegate`` call.

    Tier-2 behavior: extract domain mentions from the task, then pull
    matching tool_result facts as priors. Decision is stateless — the
    same ``(task, fact_store)`` pair always yields the same routing.
    """
    domains = extract_domains(task)
    priors = find_prior_facts(fact_store, domains) if domains else []
    return RoutingDecision(
        sub_id=sub_id,
        affinity_domains=domains,
        prior_facts=priors,
    )


def build_priors_message(decision: RoutingDecision) -> str | None:
    """Render a priors-summary message for the sub-agent's context.

    ``None`` when there are no priors to surface — caller should skip
    appending the message entirely in that case rather than adding a
    useless "no priors known" turn.
    """
    if not decision.has_priors:
        return None

    doms = decision.affinity_domains
    lines: list[str] = [
        "## Prior context on related sources",
        "",
        (
            f"The shared fact store already holds "
            f"{len(decision.prior_facts)} tool_result fact(s) whose "
            f"captured output mentions "
            f"{', '.join(doms) if doms else 'a matching source'}. "
            "These came from earlier sub-agents on THIS question and "
            "represent work already paid for."
        ),
        "",
    ]
    for f in decision.prior_facts:
        src = f.source or {}
        tool = src.get("tool", "?")
        excerpt = (src.get("excerpt") or "").replace("\n", " ")
        if len(excerpt) > _PRIOR_EXCERPT_MAX:
            excerpt = excerpt[: _PRIOR_EXCERPT_MAX - 1] + "…"
        lines.append(f"- [{f.id}] {tool}: {excerpt}")
    lines += [
        "",
        (
            "How to use this:\n"
            "- If one of these excerpts already contains what you need, "
            "cite its fact id in `derive_fact(from_=[\"<id>\"], rule=\"…\")` "
            "instead of re-fetching.\n"
            "- If one was a fetch_error or an empty skeleton, remember "
            "the URL/method already failed — try a structurally "
            "different angle, not the same one.\n"
            "- Only re-fetch the same source when the prior excerpt "
            "truly doesn't cover your current task."
        ),
    ]
    return "\n".join(lines)
