"""Deterministic analyzer over the merged DAG.

Pure Python — no LLM calls, no embedding lookups. Each rule is an
independent function operating on the ``MergedDAG`` so the unit-test
surface is "build a fixture DAG, assert the rule's output."

The pipeline composes four extraction rules (which surface raw
observations) with three filter rules (which drop unsafe candidates
before they reach the synthesizer):

  extraction    extract_terminal_candidates
                detect_conflicts
                detect_dead_branches
                detect_cross_validations
  filter        drop_all_unknown
                drop_unsupported_chains
                drop_uncorroborated_singletons

The filter pipeline is the structural correctness layer. It prevents
the synthesizer from ever seeing a candidate whose evidence chain
contains UNKNOWN consensus, ensuring no hallucination-from-empty-
evidence at the synthesis step. The output validator on the synth
closes the loop by enforcing the synth's answer is structurally
derivable from `insights.candidates`."""

from __future__ import annotations

from typing import Any

from ..primitives import UNKNOWN
from .types import (
    AnswerCandidate,
    ConflictPoint,
    CrossValidation,
    DeadBranch,
    GraphInsights,
    MergedDAG,
    ProvenanceStep,
    SuperNode,
)


# ── Provenance walking ──────────────────────────────────────────────


def _build_provenance(
    terminal: SuperNode, dag: MergedDAG
) -> tuple[ProvenanceStep, ...]:
    """Walk back from a terminal extract through its inputs to build a
    chronological search → fetch → extract provenance chain. Stops at
    search nodes (no upstream layer in this design)."""
    steps: list[ProvenanceStep] = []
    visited: set[str] = set()

    def walk(node: SuperNode) -> None:
        if node.id in visited:
            return
        visited.add(node.id)
        for upstream in dag.upstream(node.id):
            walk(upstream)
        steps.append(
            ProvenanceStep(
                kind=node.kind,
                summary=_summarize_super_node(node),
                super_node_id=node.id,
            )
        )

    walk(terminal)
    return tuple(steps)


def _summarize_super_node(node: SuperNode) -> str:
    if node.kind == "search":
        # Members are search calls; pull the query.
        m = node.members[0]
        q = m.kwargs.get("query") or (m.args[0] if m.args else "")
        n_members = len(node.members)
        return f"search '{str(q)[:80]}' ({n_members} traces)"
    if node.kind == "fetch":
        url = node.consensus_value if isinstance(node.consensus_value, str) else "?"
        n_members = len(node.members)
        flag = " (page changed)" if node.has_disagreement else ""
        return f"fetch {url} ({n_members} traces){flag}"
    if node.kind == "extract":
        m = node.members[0]
        prompt = m.kwargs.get("prompt") or (m.args[1] if len(m.args) > 1 else "")
        value = node.consensus_value if not node.is_consensus_unknown else "UNKNOWN"
        n_members = len(node.members)
        flag = " (members disagree)" if node.has_disagreement else ""
        return (
            f"extract '{str(prompt)[:60]}' → {str(value)[:80]!r} "
            f"({n_members} traces){flag}"
        )
    return f"{node.kind} ({len(node.members)} members)"


def _collect_sources(terminal: SuperNode, dag: MergedDAG) -> tuple[str, ...]:
    """URLs of every fetch super-node in the terminal's upstream
    closure."""
    urls: list[str] = []
    seen: set[str] = set()
    visited: set[str] = set()

    def walk(node: SuperNode) -> None:
        if node.id in visited:
            return
        visited.add(node.id)
        if node.kind == "fetch" and isinstance(node.consensus_value, str):
            url = node.consensus_value
            if url and url not in seen:
                seen.add(url)
                urls.append(url)
        for upstream in dag.upstream(node.id):
            walk(upstream)

    walk(terminal)
    return tuple(urls)


def _collect_search_queries(
    terminal: SuperNode, dag: MergedDAG
) -> tuple[str, ...]:
    """Search queries from every search super-node upstream of the
    terminal. Useful for the synth to disambiguate by search context."""
    queries: list[str] = []
    seen: set[str] = set()
    visited: set[str] = set()

    def walk(node: SuperNode) -> None:
        if node.id in visited:
            return
        visited.add(node.id)
        if node.kind == "search":
            for m in node.members:
                q = m.kwargs.get("query") or (m.args[0] if m.args else "")
                q = str(q) if q else ""
                if q and q not in seen:
                    seen.add(q)
                    queries.append(q)
        for upstream in dag.upstream(node.id):
            walk(upstream)

    walk(terminal)
    return tuple(queries)


def _supporting_extract_ids(terminal: SuperNode) -> tuple[str, ...]:
    """Original extract call ids whose outputs constitute the consensus.
    Used by the synth's prompt and for citation."""
    return tuple(m.id for m in terminal.members)


# ── Extraction rules ────────────────────────────────────────────────


def extract_terminal_candidates(dag: MergedDAG) -> list[AnswerCandidate]:
    """Find extract super-nodes whose results aren't consumed by any
    other extract. Build provenance + sources + search-query context
    for each, plus cross-validation status."""
    terminals = dag.terminals()
    cross_validation_pairs = detect_cross_validations(dag)
    cross_validated_ids: set[str] = set()
    for cv in cross_validation_pairs:
        cross_validated_ids.add(cv.extract_pair[0])
        cross_validated_ids.add(cv.extract_pair[1])

    out: list[AnswerCandidate] = []
    for t in terminals:
        provenance = _build_provenance(t, dag)
        sources = _collect_sources(t, dag)
        queries = _collect_search_queries(t, dag)
        out.append(
            AnswerCandidate(
                value=t.consensus_value,
                super_node_id=t.id,
                member_count=len(t.members),
                supporting_extract_ids=_supporting_extract_ids(t),
                provenance=provenance,
                sources=sources,
                search_queries=queries,
                cross_validated=t.id in cross_validated_ids,
            )
        )
    return out


def detect_conflicts(dag: MergedDAG) -> list[ConflictPoint]:
    """Surface every super-node whose members produced ≥2 distinct
    non-UNKNOWN values. Layered: fetch-layer conflicts (page changed
    mid-run) AND extract-layer conflicts (different facts from the
    same evidence) AND search-layer conflicts (URL set drifted)."""
    out: list[ConflictPoint] = []
    for s in dag.super_nodes.values():
        if not s.has_disagreement:
            continue
        # Pull non-UNKNOWN value groups into the structured shape the
        # synth's prompt expects: list of (value, member_call_ids).
        candidate_values: list[tuple[Any, tuple[str, ...]]] = []
        for key, member_ids in s.member_groups:
            if key == "__unknown__":
                continue
            # Find a representative member to recover the original
            # (un-normalized) value.
            rep = next((m for m in s.members if m.id == member_ids[0]), None)
            value = rep.result if rep is not None else key
            candidate_values.append((value, member_ids))
        out.append(
            ConflictPoint(
                super_node_id=s.id,
                layer=s.kind,
                intent=_summarize_super_node(s),
                candidate_values=tuple(candidate_values),
            )
        )
    return out


def detect_cross_validations(dag: MergedDAG) -> list[CrossValidation]:
    """Pairs of extract super-nodes sharing a fetch super-node, with
    overlapping fields whose values agree across the pair.

    For scalar answers (no schema), 'agreement' means the values
    normalize to the same string. For dict answers, agreement applies
    per field; we report the list of fields that agreed."""
    extracts = dag.by_kind("extract")
    by_input: dict[str, list[SuperNode]] = {}
    for e in extracts:
        for inp in e.inputs:
            by_input.setdefault(inp, []).append(e)

    out: list[CrossValidation] = []
    seen_pairs: set[tuple[str, str]] = set()
    for fetch_id, group in by_input.items():
        if len(group) < 2:
            continue
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                ids = sorted([a.id, b.id])
                pair_key: tuple[str, str] = (ids[0], ids[1])
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                agreed = _fields_agree(a.consensus_value, b.consensus_value)
                if agreed is None:
                    continue
                out.append(
                    CrossValidation(
                        fetch_super_node_id=fetch_id,
                        extract_pair=pair_key,
                        agreed_fields=agreed,
                    )
                )
    return out


def _fields_agree(va: Any, vb: Any) -> tuple[str, ...] | None:
    """Return the list of agreeing fields between two extract values,
    or ``None`` if no agreement.

    Scalar values: return ``()`` when they normalize equal (the values
    themselves agreed; no field-level breakdown). Dict values: return
    the field names whose values agreed. Different-shape values:
    return ``None``."""
    if va is UNKNOWN or vb is UNKNOWN:
        return None
    if isinstance(va, dict) and isinstance(vb, dict):
        agreed: list[str] = []
        for k in set(va) & set(vb):
            if _normalize(va[k]) == _normalize(vb[k]):
                agreed.append(k)
        return tuple(sorted(agreed)) if agreed else None
    if not isinstance(va, dict) and not isinstance(vb, dict):
        return () if _normalize(va) == _normalize(vb) else None
    return None


def _normalize(v: Any) -> str:
    if v is UNKNOWN:
        return "__unknown__"
    if isinstance(v, str):
        return " ".join(v.lower().split())
    return repr(v).lower()


def detect_dead_branches(dag: MergedDAG) -> list[DeadBranch]:
    """Subgraphs whose terminal extract has UNKNOWN consensus. Surfaced
    as known evidence gaps so the synth can mention "we tried but
    couldn't find it" rather than silently dropping the question."""
    out: list[DeadBranch] = []
    for t in dag.terminals():
        if not t.is_consensus_unknown:
            continue
        out.append(
            DeadBranch(
                leaf_node_id=t.id,
                reason="terminal extract consensus is UNKNOWN",
                member_extracts=tuple(m.id for m in t.members),
            )
        )
    return out


# ── Filter rules ────────────────────────────────────────────────────


def drop_all_unknown(
    candidates: list[AnswerCandidate],
) -> tuple[list[AnswerCandidate], list[DeadBranch]]:
    """Remove candidates whose terminal value is UNKNOWN. Structurally
    prevents "hallucination from empty consensus" — the synth never
    sees a candidate where every proposer-member returned UNKNOWN."""
    kept: list[AnswerCandidate] = []
    dropped: list[DeadBranch] = []
    for c in candidates:
        if c.value is UNKNOWN:
            dropped.append(
                DeadBranch(
                    leaf_node_id=c.super_node_id,
                    reason="all_unknown_consensus",
                    member_extracts=c.supporting_extract_ids,
                )
            )
            continue
        kept.append(c)
    return kept, dropped


def drop_unsupported_chains(
    candidates: list[AnswerCandidate], dag: MergedDAG
) -> tuple[list[AnswerCandidate], list[DeadBranch]]:
    """Remove candidates whose provenance chain contains any
    super-node with ``is_consensus_unknown=True``. The chain cannot
    claim source-anchored support."""
    kept: list[AnswerCandidate] = []
    dropped: list[DeadBranch] = []
    for c in candidates:
        chain_unknown = False
        for step in c.provenance:
            node = dag.super_nodes.get(step.super_node_id)
            if node is None:
                continue
            if node.is_consensus_unknown and node.id != c.super_node_id:
                # The terminal itself can't be UNKNOWN here — that's
                # caught by drop_all_unknown — but its upstream chain
                # might be. Reject when an upstream node is unknown.
                chain_unknown = True
                break
        if chain_unknown:
            dropped.append(
                DeadBranch(
                    leaf_node_id=c.super_node_id,
                    reason="unsupported_chain",
                    member_extracts=c.supporting_extract_ids,
                )
            )
            continue
        kept.append(c)
    return kept, dropped


def drop_uncorroborated_singletons(
    candidates: list[AnswerCandidate], dag: MergedDAG
) -> tuple[list[AnswerCandidate], list[DeadBranch]]:
    """Remove candidates derived from a singleton fetch super-node AND
    with no sibling extract on that fetch.

    "Singleton fetch" = a fetch super-node with exactly one member
    (only one trace fetched this URL). Without sibling extracts on
    the same fetch (cross-validation) AND without other traces
    fetching the same URL (member > 1), the candidate stands on a
    single uncorroborated piece of evidence — too risky to surface
    as a high-confidence candidate."""
    kept: list[AnswerCandidate] = []
    dropped: list[DeadBranch] = []
    for c in candidates:
        terminal = dag.super_nodes.get(c.super_node_id)
        if terminal is None:
            kept.append(c)
            continue
        # Only filter if BOTH the terminal extract IS a singleton AND
        # all upstream fetches are singletons too. Multi-member
        # extracts are corroborated by sibling traces; multi-member
        # fetches mean ≥2 traces independently fetched the URL.
        if c.member_count > 1:
            kept.append(c)
            continue
        if c.cross_validated:
            kept.append(c)
            continue
        upstream_fetches = [
            dag.super_nodes[i] for i in terminal.inputs
            if i in dag.super_nodes and dag.super_nodes[i].kind == "fetch"
        ]
        any_corroborated_fetch = any(len(f.members) > 1 for f in upstream_fetches)
        if any_corroborated_fetch:
            kept.append(c)
            continue
        dropped.append(
            DeadBranch(
                leaf_node_id=c.super_node_id,
                reason="uncorroborated_singleton",
                member_extracts=c.supporting_extract_ids,
            )
        )
    return kept, dropped


# ── Pipeline orchestrator ───────────────────────────────────────────


def analyze(dag: MergedDAG) -> GraphInsights:
    """Compose the extraction + filter rules into a single pass."""
    raw = extract_terminal_candidates(dag)
    conflicts = detect_conflicts(dag)
    cross_vals = detect_cross_validations(dag)
    detected_dead = detect_dead_branches(dag)

    candidates = raw
    accumulated_dead = list(detected_dead)
    candidates, dead = drop_all_unknown(candidates)
    accumulated_dead.extend(dead)
    candidates, dead = drop_unsupported_chains(candidates, dag)
    accumulated_dead.extend(dead)
    candidates, dead = drop_uncorroborated_singletons(candidates, dag)
    accumulated_dead.extend(dead)

    fatal: list[str] = []
    if not candidates and raw:
        fatal.append(
            f"every candidate dropped by filters; "
            f"reasons: {sorted({d.reason for d in accumulated_dead})}"
        )
    elif not raw:
        fatal.append("no terminal extract candidates produced by any proposer")

    # Dedupe dead branches by (leaf_node_id, reason).
    seen: set[tuple[str, str]] = set()
    deduped_dead: list[DeadBranch] = []
    for d in accumulated_dead:
        key = (d.leaf_node_id, d.reason)
        if key in seen:
            continue
        seen.add(key)
        deduped_dead.append(d)

    return GraphInsights(
        candidates=tuple(candidates),
        conflicts=tuple(conflicts),
        dead_branches=tuple(deduped_dead),
        cross_validations=tuple(cross_vals),
        coverage_gaps=(),  # deferred to v2 (shape detection)
        fatal_issues=tuple(fatal),
    )


