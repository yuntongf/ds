"""Shared types for the deep research agent.

These are the data structures that flow between components. Components depend on
this module; this module depends on nothing else in the package. Keep it pure.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# --- Schema ---------------------------------------------------------------

@dataclass(frozen=True)
class Predicate:
    name: str
    arity: int
    arg_types: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.arg_types and len(self.arg_types) != self.arity:
            raise ValueError(f"predicate {self.name}: arg_types length must equal arity")


@dataclass(frozen=True)
class Fact:
    """An atomic ground fact: predicate(arg1, arg2, ...). Args must be hashable."""
    predicate: str
    args: tuple[Any, ...]

    def __str__(self) -> str:
        return f"{self.predicate}({', '.join(repr(a) for a in self.args)})"


# --- Provenance -----------------------------------------------------------

@dataclass(frozen=True)
class Source:
    tool: str
    detail: tuple[tuple[str, Any], ...]   # frozen dict for hashability
    timestamp: float

    @classmethod
    def make(cls, tool: str, timestamp: float, **detail: Any) -> "Source":
        return cls(tool=tool, detail=tuple(sorted(detail.items())), timestamp=timestamp)

    def detail_dict(self) -> dict[str, Any]:
        return dict(self.detail)


@dataclass(frozen=True)
class Provenance:
    """Conservative semiring: confidence as min/max, sources as set-of-sets.

    A source_set ({s1, s2, ...}) means "this fact is supported by all of these sources
    together". Multiple source_sets means "any one of these support sets is enough".
    """
    confidence: float
    source_sets: frozenset[frozenset[str]]

    @classmethod
    def from_source(cls, source_id: str, confidence: float) -> "Provenance":
        return cls(confidence=confidence, source_sets=frozenset({frozenset({source_id})}))

    def conjoin(self, other: "Provenance") -> "Provenance":
        new_sets = frozenset(
            frozenset(a | b) for a in self.source_sets for b in other.source_sets
        )
        return Provenance(confidence=min(self.confidence, other.confidence), source_sets=new_sets)

    def disjoin(self, other: "Provenance") -> "Provenance":
        return Provenance(
            confidence=max(self.confidence, other.confidence),
            source_sets=self.source_sets | other.source_sets,
        )


@dataclass(frozen=True)
class BoundFact:
    fact_id: str
    fact: Fact
    provenance: Provenance


# --- Rules / patterns -----------------------------------------------------

@dataclass(frozen=True)
class Atom:
    """A predicate template: predicate name + variable or constant args.

    A string starting with uppercase is a variable; anything else is a constant.
    """
    predicate: str
    args: tuple[Any, ...]

    @staticmethod
    def is_variable(arg: Any) -> bool:
        return isinstance(arg, str) and len(arg) > 0 and arg[0].isupper()


@dataclass(frozen=True)
class Rule:
    head: Atom
    body: tuple[Atom, ...]
    judged: bool = False
    name: str = ""

    def variables(self) -> set[str]:
        out: set[str] = set()
        for atom in (self.head, *self.body):
            for a in atom.args:
                if Atom.is_variable(a):
                    out.add(a)
        return out


@dataclass(frozen=True)
class Pattern:
    """A query pattern, same shape as Atom."""
    predicate: str
    args: tuple[Any, ...]


# --- Goal -----------------------------------------------------------------

@dataclass
class Goal:
    question: str                       # original natural-language question
    pattern: Pattern                    # the predicate to evaluate
    target_confidence: float = 0.7
    max_results: int = 10
    notes: str = ""                     # natural-language gloss for the LLM


# --- Evaluation -----------------------------------------------------------

@dataclass
class Obligation:
    pattern: Pattern
    current_confidence: float
    target_confidence: float
    sensitivity: float                  # estimated marginal value to the goal
    rationale: str
    estimated_cost: float = 0.0

    def value_per_dollar(self) -> float:
        return self.sensitivity / max(self.estimated_cost, 1e-3)


@dataclass
class EvaluationResult:
    bindings: list[tuple[dict[str, Any], float]]   # (binding, confidence)
    obligations: list[Obligation]
    is_satisfied: bool


# --- Plan / IR ------------------------------------------------------------

@dataclass
class Op:
    """A single operation in a plan. `args` may contain `$op_id` references."""
    id: str
    op: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass
class Plan:
    ops: list[Op]
    reasoning: str = ""


@dataclass
class TerminatePlan:
    reason: str


# --- Execution ------------------------------------------------------------

@dataclass
class CompiledDag:
    ops: list[Op]                       # topologically ordered, post-optimization
    cached_op_ids: set[str] = field(default_factory=set)
    parallel_groups: list[list[str]] = field(default_factory=list)


@dataclass
class CostEstimate:
    total: float
    per_op: dict[str, float] = field(default_factory=dict)


@dataclass
class ExecutionResult:
    facts_asserted: list[str]            # FactIds
    handles: dict[str, str]              # OpId -> HandleId
    op_summaries: dict[str, str]         # OpId -> short description for history
    cost_incurred: float
    per_op_costs: dict[str, float]
    errors: list[str]


# --- Run / orchestration --------------------------------------------------

@dataclass
class Turn:
    plan: Plan
    cost_estimated: float
    cost_actual: float
    summary: str
    revisions: int = 0


@dataclass
class ResearchResult:
    answer: str
    bindings: list[BoundFact]
    cost: float
    transcript: list[Turn]
    terminated_reason: str = ""


# --- Tool descriptions ----------------------------------------------------

@dataclass
class ToolDescription:
    name: str
    summary: str
    args_schema: dict[str, str]
    returns: str
    estimated_cost: float


# --- Extracted facts (from acquisition extractor) -------------------------

@dataclass
class ExtractedFact:
    fact: Fact
    confidence: float
    rationale: str = ""
