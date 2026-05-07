"""Data types for the merged-DAG reconciler.

The reconciler unions N proposer traces into a single ``MergedDAG`` of
``SuperNode`` objects (one per equivalent group of original ``Call``
instances), then a deterministic analyzer walks the DAG and produces a
``GraphInsights`` report. The synthesizer consumes the report and
picks a final value — no LLM judge in the reconciliation step itself.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..trace import Call


@dataclass(frozen=True)
class SuperNode:
    """A group of equivalent original ``Call`` instances across one or
    more proposer traces. Each layer (search / fetch / extract) merges
    by its own equivalence rule:

    - **fetch**: URL identity (deterministic; no LLM, no embeddings).
    - **search**: query-embedding cosine ≥ threshold AND result-URL
      Jaccard ≥ threshold.
    - **extract**: shared input super-nodes AND prompt cosine ≥
      threshold (different output schemas never merge).

    `inputs` lists the super-node ids of every upstream input across
    the merged members, deduped. Walking inputs back is how the
    analyzer builds provenance chains and detects cross-validation."""

    id: str
    kind: str  # "search" | "fetch" | "extract"
    members: tuple[Call, ...]
    inputs: tuple[str, ...]
    consensus_value: Any
    is_consensus_unknown: bool
    has_disagreement: bool
    # Member-equivalence-class breakdown of the consensus computation.
    # Each entry: (normalized_value_key, list_of_member_call_ids).
    # Surfaced for `ConflictPoint.candidate_values` + the cluster-judge
    # debug surface (when v2 adds it back).
    member_groups: tuple[tuple[str, tuple[str, ...]], ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class MergedDAG:
    """The unioned DAG of all proposer traces. Indexed by super-node id
    for cheap upstream/downstream walks."""

    super_nodes: dict[str, SuperNode]

    def by_kind(self, kind: str) -> list[SuperNode]:
        return [s for s in self.super_nodes.values() if s.kind == kind]

    def upstream(self, node_id: str) -> list[SuperNode]:
        node = self.super_nodes.get(node_id)
        if node is None:
            return []
        return [self.super_nodes[i] for i in node.inputs if i in self.super_nodes]

    def downstream(self, node_id: str) -> list[SuperNode]:
        return [
            s for s in self.super_nodes.values()
            if node_id in s.inputs
        ]

    def terminals(self) -> list[SuperNode]:
        """Extract super-nodes whose outputs aren't consumed by any
        other extract — the answer-bearing leaves."""
        consumed_by_extract: set[str] = set()
        for s in self.super_nodes.values():
            if s.kind != "extract":
                continue
            consumed_by_extract.update(s.inputs)
        return [
            s for s in self.super_nodes.values()
            if s.kind == "extract" and s.id not in consumed_by_extract
        ]


@dataclass(frozen=True)
class ProvenanceStep:
    """One step in a candidate's evidence chain. The chain reads
    naturally as "search → fetch → extract" when rendered."""

    kind: str  # "search" | "fetch" | "extract"
    summary: str  # one-line human-readable description
    super_node_id: str


@dataclass(frozen=True)
class AnswerCandidate:
    """An answer the analyzer accepted as viable. The synth's final
    output MUST be present in this list — output validation enforces
    that structurally so the synth cannot confabulate.

    `cross_validated` flips True when this candidate's terminal
    super-node has a sibling extract on the same fetch super-node
    whose value agrees on overlapping fields. Strong "different
    question shapes, same evidence" signal."""

    value: Any
    super_node_id: str
    member_count: int
    supporting_extract_ids: tuple[str, ...]
    provenance: tuple[ProvenanceStep, ...]
    sources: tuple[str, ...]
    search_queries: tuple[str, ...]
    cross_validated: bool


@dataclass(frozen=True)
class ConflictPoint:
    """A super-node whose members produced ≥2 distinct non-UNKNOWN
    values. Surfaced at every layer (search / fetch / extract) — the
    synth needs to see fetch-layer conflicts (e.g. same URL produced
    different bodies in two fetches → page changed mid-run) as well
    as extract-layer."""

    super_node_id: str
    layer: str
    intent: str
    candidate_values: tuple[tuple[Any, tuple[str, ...]], ...]


@dataclass(frozen=True)
class DeadBranch:
    """A subgraph the analyzer dropped from the candidate list. The
    `reason` names which filter rule fired so the operator (and the
    synth, if it asks) can see WHY a branch was pruned."""

    leaf_node_id: str
    reason: str
    member_extracts: tuple[str, ...]


@dataclass(frozen=True)
class CrossValidation:
    """A pair of extract super-nodes sharing a fetch super-node, with
    overlapping fields whose values agree across the pair. For scalar
    answers, `agreed_fields` is empty (the values themselves agree)."""

    fetch_super_node_id: str
    extract_pair: tuple[str, str]
    agreed_fields: tuple[str, ...]


@dataclass(frozen=True)
class GraphInsights:
    """The analyzer's output, consumed by the synthesizer.

    `candidates` is POST-FILTER: only viable candidates make it here.
    Filtered ones surface in `dead_branches` with the rule that
    dropped them. `fatal_issues` is non-empty only when EVERY candidate
    was dropped — synth handles that case explicitly (insufficient
    evidence; do not confabulate)."""

    candidates: tuple[AnswerCandidate, ...]
    conflicts: tuple[ConflictPoint, ...]
    dead_branches: tuple[DeadBranch, ...]
    cross_validations: tuple[CrossValidation, ...]
    coverage_gaps: tuple[str, ...]
    fatal_issues: tuple[str, ...]
