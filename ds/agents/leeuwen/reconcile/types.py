"""Data types for the hop-centric merged DAG.

Each per-perturbation hop becomes one ``HopMember``. Members are
grouped into ``HopNode``s by goal similarity (one node per equivalence
class of goals across perturbations), and the resulting ``HopDAG`` is
the only structure the synthesizer sees.

There is intentionally NO analyzer in this design: the DAG is the
final output of the reconciliation step, and the synthesizer reads
the leaves' committed values directly. The DAG is simple enough to
read top-to-bottom in the log without a separate analysis pass."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..trace import Call

# A member key uniquely identifies one ``HopMember`` across the entire
# run by its (perturbation_id, order) pair. These keys are stable across
# reconcile passes — unlike super-node ids, which are regenerated every
# pass — so they're what we use for cross-iteration parent wiring (a
# re-rooted plan's order==0 hop carries the anchor's member key, and
# the reconciler translates it through the current ``member_to_node``
# map at parent-wiring time).
MemberKey = tuple[int, int]

_MEMBER_ID_RE = re.compile(r"^p(\d+)\.h(\d+)$")


def format_member_id(perturbation_id: int, order: int) -> str:
    """Canonical string form of a member key — what the judge sees in
    the DAG-format prompt and what it emits back as a frontier pick."""
    return f"p{perturbation_id}.h{order}"


def parse_member_id(s: str) -> "MemberKey | None":
    """Parse a ``"p<pid>.h<order>"`` string back to a ``MemberKey``.
    Returns ``None`` if the string doesn't match the expected shape (the
    judge hallucinated a syntactically invalid id, e.g.)."""
    m = _MEMBER_ID_RE.match((s or "").strip())
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)))


@dataclass(frozen=True)
class HopMember:
    """One perturbation's contribution to a merged hop node.

    Carries the per-hop metadata the executor stamped on the job
    (``perturbation_id``, ``order``, ``goal``), the value that was
    successfully committed, and the *filtered* lineage of primitive
    calls that produced that value.

    The lineage is the search → fetch → extract chain reachable from
    the commit's ``derived_from``. When the LLM dispatched commit with
    a literal answer string (no ``_origin`` to chain through), the
    lineage falls back to a SURROGATE: every successful search/fetch/
    extract call between the commit and the most recent failed extract
    in the same hop. Failed extracts mark dead-end exploration; calls
    after them led to the eventual successful commit. The
    ``is_surrogate`` flag tells the synth (and the operator reading
    logs) that the lineage was inferred rather than derivation-proven."""

    perturbation_id: int
    order: int
    goal: str
    committed_value: Any
    lineage: tuple[Call, ...]
    is_surrogate: bool
    # Member-key anchor for re-rooted plans. When the judge picked a
    # frontier and the planner extended from it, this is the
    # (perturbation_id, order) of the EXACT member the new sub-chain
    # built on — which the reconciler translates through the current
    # ``member_to_node`` map at parent-wiring time. None for plans
    # rooted at the original question. Only set on order==0 hops.
    starting_member_key: "MemberKey | None" = None

    @property
    def key(self) -> MemberKey:
        return (self.perturbation_id, self.order)


@dataclass(frozen=True)
class HopNode:
    """A merged hop in the DAG. One node per equivalence class of
    semantically similar goals across perturbations.

    ``parent_ids`` is the set of hop super-node ids whose members are
    the per-perturbation prior hops (order-1) of any member in this
    node. A merged node CAN have multiple parents when its members
    came from perturbations whose own prior hops didn't merge — that's
    a real DAG, not a tree. Roots have no parents. Leaves have no
    children (no other node lists this node in its parent_ids)."""

    id: str
    goal: str
    members: tuple[HopMember, ...]
    parent_ids: tuple[str, ...]


@dataclass(frozen=True)
class HopDAG:
    """The reconciled hop-centric DAG. Indexed by super-node id."""

    nodes: dict[str, HopNode]

    def roots(self) -> list[HopNode]:
        return [n for n in self.nodes.values() if not n.parent_ids]

    def children_of(self, node_id: str) -> list[HopNode]:
        return [n for n in self.nodes.values() if node_id in n.parent_ids]

    def leaves(self) -> list[HopNode]:
        """Nodes that no other node lists as a parent — the
        perturbations' final-hop answers."""
        consumed: set[str] = set()
        for n in self.nodes.values():
            consumed.update(n.parent_ids)
        return [n for n in self.nodes.values() if n.id not in consumed]
