"""Layer 2: subgraph clustering + per-cluster reconciliation.

The whole point of producing structured traces is that downstream layers
can reason over them. Layer 2's job: identify subtasks that multiple
proposers attempted, cluster their attempts, and reconcile per cluster.

This is **self-consistency at the subtask level** rather than at the
final-answer level. Standard self-consistency votes on final answers;
subgraph reconciliation votes on each sub-answer and composes — strictly
more powerful, because it lets you stitch correct partial answers
together from runs that each got the overall question wrong.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable

from .llm import LLMClient, message_text
from .logger import Logger, NullLogger
from .primitives import UNKNOWN, Sources
from .trace import Call, Trace


# ── Subgraph extraction ─────────────────────────────────────────────────


def subgraph_for(trace: Trace, call_id: str) -> list[Call]:
    """Transitive closure under `derived_from` of a leaf call.

    Returns every call that fed into ``call_id``, including itself."""
    by_id = {c.id: c for c in trace.calls}
    seen: set[str] = set()
    stack = [call_id]
    while stack:
        cid = stack.pop()
        if cid in seen or cid not in by_id:
            continue
        seen.add(cid)
        stack.extend(by_id[cid].derived_from)
    return [by_id[c] for c in seen]


def answer_calls(trace: Trace) -> list[Call]:
    """Leaf-level extracts whose outputs aren't consumed downstream.

    These are the "answer-producing" calls — the points where the
    proposer committed to a sub-answer. We cluster across these."""
    consumed: set[str] = set()
    for c in trace.calls:
        for dep in c.derived_from:
            consumed.add(dep)
    leaves = [
        c
        for c in trace.calls
        if c.id not in consumed and c.fn == "extract" and c.error is None
    ]
    if leaves:
        return leaves
    # Fallback: if the proposer never extracted anything, surface the
    # final tool/string call so the cluster still has a representative.
    return [c for c in trace.calls if c.error is None][-1:]


def collect_urls(subgraph: list[Call]) -> list[str]:
    """Pull every source URL touched in a subgraph (for citation + voting weight)."""
    urls: list[str] = []
    seen: set[str] = set()
    for c in subgraph:
        if c.fn == "fetch" and isinstance(c.result, Sources):
            for u in c.result.urls():
                if u and u not in seen:
                    seen.add(u)
                    urls.append(u)
    return urls


def collect_fetch_url_sets(subgraph: list[Call]) -> list[frozenset[str]]:
    """Return one frozenset of URLs PER fetch call in the subgraph.

    Distinct from ``collect_urls`` (which flattens everything to one
    list): the per-fetch grouping is what the cross-source disjointness
    check needs — "did this leaf's path touch URLs that don't overlap
    with another leaf's path?"."""
    out: list[frozenset[str]] = []
    for c in subgraph:
        if c.fn == "fetch" and isinstance(c.result, Sources):
            urls = frozenset(u for u in c.result.urls() if u)
            if urls:
                out.append(urls)
    return out


def collect_search_queries(subgraph: list[Call]) -> list[str]:
    """Pull every search query that appears anywhere upstream of the
    subgraph's leaf. With the depth-1 lineage stamping in `Trace`, a
    leaf extract's subgraph reaches back through fetch → search, so
    these queries are the ones that actually produced the leaf's
    evidence (not every search the proposer ran)."""
    out: list[str] = []
    seen: set[str] = set()
    for c in subgraph:
        if c.fn != "search" or c.error:
            continue
        q = c.kwargs.get("query") or (c.args[0] if c.args else "")
        if isinstance(q, str) and q and q not in seen:
            seen.add(q)
            out.append(q)
    return out


def summarize_pipeline(subgraph: list[Call]) -> str:
    """One-line ``search → fetch → extract → answer`` summary of a leaf
    extract's subgraph. The synthesizer renders this as the "via:"
    chain alongside each cluster member's value, so the synth can
    cite the path of evidence in its final answer."""
    # Walk in chronological order (calls were appended in order). The
    # subgraph is the leaf's transitive ancestors via derived_from, so
    # sorting by index in the original trace gives the right order.
    parts: list[str] = []
    for c in subgraph:
        if c.error:
            continue
        if c.fn == "search":
            q = c.kwargs.get("query") or (c.args[0] if c.args else "")
            parts.append(f"search '{str(q)[:60]}'")
        elif c.fn == "fetch":
            urls = c.result.urls() if isinstance(c.result, Sources) else []
            url_preview = urls[0] if urls else "?"
            extra = f", +{len(urls) - 1}" if len(urls) > 1 else ""
            parts.append(f"fetch [{url_preview}{extra}]")
        elif c.fn == "extract":
            prompt = c.kwargs.get("prompt") or (
                c.args[1] if len(c.args) > 1 else ""
            )
            value = c.result if c.result is not UNKNOWN else "UNKNOWN"
            parts.append(f"extract '{str(prompt)[:60]}' → {str(value)[:80]!r}")
    return " → ".join(parts) if parts else "(empty pipeline)"


# ── Semantic clustering by extract-prompt content ───────────────────────


_TOKEN = re.compile(r"\w+")


def _signature_text(trace: Trace, leaf: Call) -> str:
    """A short text that captures the SUBTASK INTENT of a subgraph.

    We embed the extract prompt (what the proposer was trying to find)
    and the seed search queries (how it framed the lookup). Structural
    shape isn't a useful signal — every subgraph is search → fetch →
    extract — so we don't try to encode it."""
    sg = subgraph_for(trace, leaf.id)
    parts: list[str] = []
    for c in sg:
        if c.fn == "extract":
            prompt = c.kwargs.get("prompt") or (
                c.args[1] if len(c.args) > 1 else ""
            )
            parts.append(f"Q: {prompt}")
        elif c.fn == "search":
            q = c.kwargs.get("query") or (c.args[0] if c.args else "")
            parts.append(f"S: {q}")
    return " || ".join(parts)


# Tiny English stoplist. With these gone, BoW cosine on short extract
# prompts actually discriminates between sub-questions instead of being
# dominated by "what / is / the / of". Still no new deps.
_STOPWORDS = frozenset(
    "a an the and or but if of on in to for with by as at from is are was "
    "were be been being do does did has have had this that these those "
    "what which who whom whose when where why how it its its' i you he "
    "she we they them us our your their".split()
)


def _bow_vector(text: str) -> dict[str, float]:
    """Simple BoW unit vector — good enough fallback when no embedding
    model is available. Ships zero new deps."""
    counts = Counter(
        t.lower() for t in _TOKEN.findall(text) if t.lower() not in _STOPWORDS
    )
    if not counts:
        return {}
    norm = math.sqrt(sum(v * v for v in counts.values()))
    return {k: v / norm for k, v in counts.items()}


def _cosine_dict(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(a[k] * b[k] for k in a if k in b)


def _cosine_vec(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class ClusterMember:
    trace_idx: int
    leaf: Call
    sig_text: str


def cluster_subtasks(
    traces: list[Trace],
    *,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    threshold: float = 0.55,
) -> list[list[ClusterMember]]:
    """Greedy single-pass clustering of leaf subtasks across proposers.

    With ``embed_fn``, similarity is true cosine on embedding vectors;
    without, it falls back to BoW cosine — adequate for the vocabularies
    cheap proposers actually use."""
    items: list[ClusterMember] = []
    for ti, t in enumerate(traces):
        for leaf in answer_calls(t):
            items.append(
                ClusterMember(trace_idx=ti, leaf=leaf, sig_text=_signature_text(t, leaf))
            )
    if not items:
        return []

    if embed_fn is not None:
        try:
            vecs_list = embed_fn([m.sig_text or " " for m in items])
        except Exception:  # noqa: BLE001
            vecs_list = []
        if vecs_list and len(vecs_list) == len(items):
            sim = lambda a, b: _cosine_vec(a, b)  # noqa: E731
            vecs: list[Any] = vecs_list
        else:
            sim = lambda a, b: _cosine_dict(a, b)  # noqa: E731
            vecs = [_bow_vector(m.sig_text) for m in items]
    else:
        sim = lambda a, b: _cosine_dict(a, b)  # noqa: E731
        vecs = [_bow_vector(m.sig_text) for m in items]

    clusters: list[list[int]] = []
    centroids: list[Any] = []
    for i, v in enumerate(vecs):
        best_j, best_s = -1, threshold
        for j, c in enumerate(centroids):
            s = sim(v, c)
            if s > best_s:
                best_j, best_s = j, s
        if best_j >= 0:
            clusters[best_j].append(i)
        else:
            clusters.append([i])
            centroids.append(v)
    return [[items[i] for i in cl] for cl in clusters]


# ── Reconciliation ──────────────────────────────────────────────────────


@dataclass
class ClusterAnswer:
    value: Any
    sources: list[str]
    had_unknown: bool
    n_searches: int
    trace_idx: int
    # Search queries that produced (anywhere upstream of) this answer's
    # extract leaf. Surfaced to the cluster judge in `to_summary` so it
    # can disambiguate conflicting candidates by their search context
    # (e.g. "candidate A came from search '... 2024', B from '... 2023'").
    search_queries: list[str] = field(default_factory=list)
    # Compact one-line pipeline summary of the leaf's subgraph:
    # "search 'q' → fetch [url1, url2] → extract 'prompt' → 'answer'".
    # Used by the synthesizer's "via:" attribution chain.
    pipeline: str = ""

    def to_summary(self) -> dict:
        return {
            "value": _value_for_display(self.value),
            "sources": self.sources,
            "had_unknown": self.had_unknown,
            "n_searches": self.n_searches,
            "search_queries": self.search_queries,
            "pipeline": self.pipeline,
            "trace_idx": self.trace_idx,
        }


@dataclass
class ReconciledCluster:
    intent: str
    value: Any
    confidence: str  # "high" | "medium" | "low"
    agreement: str  # "unanimous" | "majority" | "judged" | "singleton"
    sources: list[str]
    members: list[ClusterAnswer] = field(default_factory=list)


def _value_for_display(value: Any) -> Any:
    if value is UNKNOWN:
        return "UNKNOWN"
    return value


def _normalize(value: Any) -> str:
    """Make values from cheap proposers comparable for exact-agreement check."""
    if value is UNKNOWN:
        return "__unknown__"
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value).strip().lower()
    if isinstance(value, (dict, list)):
        try:
            return json.dumps(value, sort_keys=True, default=str)
        except Exception:  # noqa: BLE001
            return repr(value)
    return repr(value).lower()


_DEFAULT_TRUSTED_DOMAINS = (
    "wikipedia.org",
    "wikidata.org",
    "britannica.com",
    "nih.gov",
    "nasa.gov",
    "europa.eu",
    "un.org",
    "who.int",
    "imf.org",
    "worldbank.org",
    "census.gov",
)


def _domain_of(url: str) -> str:
    try:
        from urllib.parse import urlparse
        return (urlparse(url).hostname or "").lower()
    except Exception:  # noqa: BLE001
        return ""


def _source_weight(url: str, trusted: tuple[str, ...]) -> float:
    d = _domain_of(url)
    if not d:
        return 0.5
    for t in trusted:
        if d == t or d.endswith("." + t):
            return 1.5
    return 1.0


def _vote_with_source_authority(
    answers: list[ClusterAnswer],
    *,
    trusted: tuple[str, ...] = _DEFAULT_TRUSTED_DOMAINS,
) -> dict:
    """Source-authority-weighted vote. No LLM, just bookkeeping."""
    bins: dict[str, dict] = {}
    for a in answers:
        if a.value is UNKNOWN:
            continue
        key = _normalize(a.value)
        weight = sum(_source_weight(u, trusted) for u in a.sources) or 1.0
        b = bins.setdefault(key, {"value": a.value, "weight": 0.0, "sources": []})
        b["weight"] += weight
        for u in a.sources:
            if u not in b["sources"]:
                b["sources"].append(u)
    if not bins:
        return {"value": UNKNOWN, "confidence": 0.0, "sources": []}
    total = sum(b["weight"] for b in bins.values())
    best = max(bins.values(), key=lambda b: b["weight"])
    return {
        "value": best["value"],
        "confidence": best["weight"] / total if total > 0 else 0.0,
        "sources": best["sources"],
    }


def _llm_judge_reconcile(
    intent: str,
    answers: list[ClusterAnswer],
    llm: LLMClient,
    *,
    tier: str = "mid",
    logger: Logger | None = None,
) -> dict:
    """Tier-3: ask a mid-tier judge to reconcile a genuine conflict.

    Emits a ``cluster.judge`` event with both the input the judge saw
    (sub-question + candidate values + source URLs) and its output
    (parsed verdict + raw response). Lets the operator debug "why did
    the judge pick this candidate?" without re-running."""
    log = logger or NullLogger()
    sys = (
        "You are reconciling conflicting answers to the same sub-question, "
        "produced by independent agents. Pick the best supported answer "
        "given the cited sources. Respond as JSON: "
        '{"value": <best answer>, "confidence": "high"|"medium"|"low", '
        '"reason": "<one sentence>"}.'
    )
    answer_blob = json.dumps([a.to_summary() for a in answers], default=str, indent=2)
    user = f"SUB-QUESTION: {intent}\n\nCANDIDATES:\n{answer_blob}"
    resp = llm.chat(
        [
            {"role": "system", "content": sys},
            {"role": "user", "content": user},
        ],
        tier=tier,
        temperature=0.0,
        max_tokens=512,
        response_format={"type": "json_object"},
        caller="reconcile",
    )
    text = message_text(resp.choices[0].message).strip()
    parse_error: str | None = None
    try:
        out = json.loads(text)
    except json.JSONDecodeError as e:
        parse_error = repr(e)
        out = {"value": UNKNOWN, "confidence": "low"}
    log.log(
        "cluster.judge",
        {
            "intent": intent,
            "candidates": [a.to_summary() for a in answers],
            "verdict": out,
            "raw_response": text,
            "parse_error": parse_error,
        },
    )
    return out


def _intent_label(members: list[ClusterMember]) -> str:
    """A short human-readable intent for the cluster.

    We just take the first member's sig text — clusters are by design
    semantically tight, so any member's intent is representative."""
    return (members[0].sig_text or "<no signature>").split(" || ")[0][:200]


def reconcile_cluster(
    members: list[ClusterMember],
    traces: list[Trace],
    *,
    llm: LLMClient | None = None,
    judge_tier: str = "mid",
    trusted_domains: tuple[str, ...] = _DEFAULT_TRUSTED_DOMAINS,
    logger: Logger | None = None,
) -> ReconciledCluster:
    """Three-tier reconciliation. Most clusters never reach the judge."""
    # Per-member subgraph (computed once, used for sources, search
    # queries, pipeline summary, and cross-source detection).
    answers: list[ClusterAnswer] = []
    member_url_sets: list[frozenset[str]] = []
    for m in members:
        sg = subgraph_for(traces[m.trace_idx], m.leaf.id)
        # Sort the subgraph by index in the original trace so the
        # pipeline summary reads chronologically (search → fetch →
        # extract), not whatever order the depth-first walk emitted.
        original_indices = {c.id: i for i, c in enumerate(traces[m.trace_idx].calls)}
        sg = sorted(sg, key=lambda c: original_indices.get(c.id, 0))
        urls = collect_urls(sg)
        # Per-fetch URL sets within this leaf's subgraph — flattened
        # into one set for the cross-source disjointness check below.
        per_fetch = collect_fetch_url_sets(sg)
        member_url_sets.append(
            frozenset().union(*per_fetch) if per_fetch else frozenset()
        )
        answers.append(
            ClusterAnswer(
                value=m.leaf.result,
                sources=urls,
                had_unknown=any(c.result is UNKNOWN for c in sg),
                n_searches=sum(1 for c in sg if c.fn == "search"),
                trace_idx=m.trace_idx,
                search_queries=collect_search_queries(sg),
                pipeline=summarize_pipeline(sg),
            )
        )
    intent = _intent_label(members)

    if len(members) == 1:
        only = answers[0]
        return ReconciledCluster(
            intent=intent,
            value=only.value,
            confidence="medium" if only.value is not UNKNOWN else "low",
            agreement="singleton",
            sources=only.sources,
            members=answers,
        )

    # All-UNKNOWN short-circuit: when every member returned UNKNOWN,
    # the verdict is structurally UNKNOWN. Skip the judge entirely —
    # there's nothing for it to pick between, and invoking it would
    # waste a mid-tier LLM call on a question that's already been
    # answered "no evidence found" by every proposer that tried.
    if all(a.value is UNKNOWN for a in answers):
        return ReconciledCluster(
            intent=intent,
            value=UNKNOWN,
            confidence="low",
            agreement="all_unknown",
            sources=sorted({u for a in answers for u in a.sources}),
            members=answers,
        )

    # Tier 1: exact agreement (modulo normalization).
    keys = {_normalize(a.value) for a in answers if a.value is not UNKNOWN}
    if len(keys) == 1 and answers:
        winner = next(a for a in answers if _normalize(a.value) in keys)
        # Cross-source boost: if any two members reached the same
        # answer through DISJOINT fetch-URL sets, that's independent
        # corroboration — a stronger signal than just "they agreed
        # via the same source." Mark the agreement as `cross_source`
        # so downstream (the synth, the operator) can see this is
        # the high-confidence-of-high-confidences case.
        non_unknown_url_sets = [
            member_url_sets[i]
            for i, a in enumerate(answers)
            if a.value is not UNKNOWN and member_url_sets[i]
        ]
        is_cross_source = False
        for i in range(len(non_unknown_url_sets)):
            for j in range(i + 1, len(non_unknown_url_sets)):
                if non_unknown_url_sets[i].isdisjoint(non_unknown_url_sets[j]):
                    is_cross_source = True
                    break
            if is_cross_source:
                break
        return ReconciledCluster(
            intent=intent,
            value=winner.value,
            confidence="high",
            agreement="cross_source" if is_cross_source else "unanimous",
            sources=sorted({u for a in answers for u in a.sources}),
            members=answers,
        )

    # Tier 2: source-weighted majority (no LLM).
    weighted = _vote_with_source_authority(answers, trusted=trusted_domains)
    if weighted["confidence"] >= 0.66:
        return ReconciledCluster(
            intent=intent,
            value=weighted["value"],
            confidence="high" if weighted["confidence"] >= 0.8 else "medium",
            agreement="majority",
            sources=weighted["sources"],
            members=answers,
        )

    # Tier 3: judge — only when tiers 1-2 didn't settle and an LLM is wired.
    if llm is None:
        return ReconciledCluster(
            intent=intent,
            value=weighted["value"],
            confidence="low",
            agreement="majority",
            sources=weighted["sources"],
            members=answers,
        )
    verdict = _llm_judge_reconcile(
        intent, answers, llm, tier=judge_tier, logger=logger
    )
    return ReconciledCluster(
        intent=intent,
        value=verdict.get("value", UNKNOWN),
        confidence=verdict.get("confidence", "medium"),
        agreement="judged",
        sources=sorted({u for a in answers for u in a.sources}),
        members=answers,
    )


# ── Top-level driver ────────────────────────────────────────────────────


@dataclass
class ReconciliationResult:
    clusters: list[ReconciledCluster]
    proposer_answers: list[str]  # raw return text per proposer trace

    def verified(self) -> list[ReconciledCluster]:
        """Multi-member clusters with a positive (non-UNKNOWN) verdict —
        the load-bearing evidence the synth composes from."""
        return [
            c for c in self.clusters
            if c.agreement not in ("singleton", "all_unknown")
        ]

    def singletons(self) -> list[ReconciledCluster]:
        """Single-member clusters — supplementary contributions the
        synth can use as additional context."""
        return [c for c in self.clusters if c.agreement == "singleton"]

    def gaps(self) -> list[ReconciledCluster]:
        """Multi-member clusters where every member returned UNKNOWN —
        known evidence gaps. Surfaced separately so the synth can choose
        to mention "we tried but couldn't find X" rather than silently
        drop the sub-question."""
        return [c for c in self.clusters if c.agreement == "all_unknown"]


def reconcile_traces(
    traces: list[Trace],
    *,
    llm: LLMClient | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    cluster_threshold: float = 0.55,
    judge_tier: str = "mid",
    logger: Logger | None = None,
) -> ReconciliationResult:
    """End-to-end Layer 2: cluster, reconcile, return a typed result.

    Singleton clusters are kept as evidence for the synthesizer rather
    than discarded — they often represent unique contributions like a
    definitional check or a non-obvious source another proposer missed."""
    log = logger or NullLogger()
    clusters = cluster_subtasks(traces, embed_fn=embed_fn, threshold=cluster_threshold)
    log.log(
        "reconcile.start",
        {"n_traces": len(traces), "n_leaves": sum(len(c) for c in clusters)},
    )
    reconciled: list[ReconciledCluster] = []
    for members in clusters:
        rc = reconcile_cluster(
            members, traces, llm=llm, judge_tier=judge_tier, logger=log,
        )
        reconciled.append(rc)
        log.log(
            "cluster",
            {
                "intent": rc.intent,
                "value": rc.value if rc.value is not UNKNOWN else "UNKNOWN",
                "agreement": rc.agreement,
                "confidence": rc.confidence,
                "n_members": len(rc.members),
                # Surfaces the source URLs the cluster's answer was
                # extracted from — essential for debugging "why does this
                # cluster have this value?". Includes ALL sources across
                # the cluster's members; the formatter clips for display.
                "sources": list(rc.sources),
            },
        )
    n_verified = sum(1 for r in reconciled if r.agreement != "singleton")
    log.log(
        "reconcile.done",
        {
            "n_clusters": len(reconciled),
            "n_verified": n_verified,
            "n_singletons": len(reconciled) - n_verified,
        },
    )
    proposer_answers = [
        (t.return_value or "") if isinstance(t.return_value, str) else ""
        for t in traces
    ]
    return ReconciliationResult(clusters=reconciled, proposer_answers=proposer_answers)
