"""Belief Store — authoritative state for the agent.

Holds typed facts with provenance and confidence. Supports rule-based derivation
via semi-naive Datalog evaluation. In-memory, append-only in v0.1.

The interface is `BeliefStore`; the default implementation is `InMemoryBeliefStore`.
Replace by subclassing `BeliefStore` and re-implementing the abstract methods.
"""

from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from .types import Atom, BoundFact, Fact, Pattern, Predicate, Provenance, Rule, Source


# --- Interface ------------------------------------------------------------

class BeliefStore(ABC):
    @abstractmethod
    def declare_predicate(self, predicate: Predicate) -> None: ...

    @abstractmethod
    def predicates(self) -> dict[str, Predicate]: ...

    @abstractmethod
    def assert_fact(self, fact: Fact, source: Source, confidence: float) -> str: ...

    @abstractmethod
    def query(self, pattern: Pattern) -> list[BoundFact]: ...

    @abstractmethod
    def all_facts(self) -> list[BoundFact]: ...

    @abstractmethod
    def explain(self, fact_id: str) -> list[Source]: ...

    @abstractmethod
    def add_rule(self, rule: Rule) -> str: ...

    @abstractmethod
    def rules(self) -> list[Rule]: ...

    @abstractmethod
    def derive(self, judge: Callable[[Atom, dict[str, Any]], tuple[bool, float]] | None = None) -> int: ...

    @abstractmethod
    def fact_count(self) -> int: ...


# --- Helpers --------------------------------------------------------------

def _matches(pattern_arg: Any, fact_arg: Any, binding: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Try to unify a single pattern arg against a fact arg under a binding."""
    if Atom.is_variable(pattern_arg):
        if pattern_arg in binding:
            return (binding[pattern_arg] == fact_arg, binding)
        new_binding = dict(binding)
        new_binding[pattern_arg] = fact_arg
        return (True, new_binding)
    return (pattern_arg == fact_arg, binding)


def _unify(pattern: Pattern | Atom, fact: Fact, binding: dict[str, Any]) -> dict[str, Any] | None:
    if pattern.predicate != fact.predicate:
        return None
    if len(pattern.args) != len(fact.args):
        return None
    cur = binding
    for pa, fa in zip(pattern.args, fact.args):
        ok, cur = _matches(pa, fa, cur)
        if not ok:
            return None
    return cur


def _ground_atom(atom: Atom, binding: dict[str, Any]) -> Fact | None:
    args: list[Any] = []
    for a in atom.args:
        if Atom.is_variable(a):
            if a not in binding:
                return None
            args.append(binding[a])
        else:
            args.append(a)
    return Fact(predicate=atom.predicate, args=tuple(args))


# --- Implementation -------------------------------------------------------

@dataclass
class _StoredFact:
    fact_id: str
    fact: Fact
    provenance: Provenance
    sources: list[Source] = field(default_factory=list)


class InMemoryBeliefStore(BeliefStore):
    """Default in-memory belief store. Predicates indexed by name."""

    def __init__(self) -> None:
        self._predicates: dict[str, Predicate] = {}
        self._facts_by_pred: dict[str, dict[tuple[Any, ...], _StoredFact]] = defaultdict(dict)
        self._fact_by_id: dict[str, _StoredFact] = {}
        self._rules: list[Rule] = []

    def declare_predicate(self, predicate: Predicate) -> None:
        self._predicates[predicate.name] = predicate

    def predicates(self) -> dict[str, Predicate]:
        return dict(self._predicates)

    def assert_fact(self, fact: Fact, source: Source, confidence: float) -> str:
        confidence = max(0.0, min(1.0, confidence))
        existing = self._facts_by_pred[fact.predicate].get(fact.args)
        source_id = f"{source.tool}:{uuid.uuid4().hex[:8]}"
        new_prov = Provenance.from_source(source_id, confidence)
        if existing is None:
            stored = _StoredFact(
                fact_id=uuid.uuid4().hex,
                fact=fact,
                provenance=new_prov,
                sources=[source],
            )
            self._facts_by_pred[fact.predicate][fact.args] = stored
            self._fact_by_id[stored.fact_id] = stored
            return stored.fact_id
        # Disjoin with existing provenance — multiple sources support same fact.
        existing.provenance = existing.provenance.disjoin(new_prov)
        existing.sources.append(source)
        return existing.fact_id

    def query(self, pattern: Pattern) -> list[BoundFact]:
        out: list[BoundFact] = []
        for stored in self._facts_by_pred.get(pattern.predicate, {}).values():
            if _unify(pattern, stored.fact, {}) is not None:
                out.append(BoundFact(stored.fact_id, stored.fact, stored.provenance))
        return out

    def all_facts(self) -> list[BoundFact]:
        return [
            BoundFact(s.fact_id, s.fact, s.provenance) for s in self._fact_by_id.values()
        ]

    def explain(self, fact_id: str) -> list[Source]:
        stored = self._fact_by_id.get(fact_id)
        return list(stored.sources) if stored else []

    def add_rule(self, rule: Rule) -> str:
        rule_id = rule.name or uuid.uuid4().hex[:8]
        self._rules.append(rule)
        return rule_id

    def rules(self) -> list[Rule]:
        return list(self._rules)

    def fact_count(self) -> int:
        return len(self._fact_by_id)

    # --- Derivation (semi-naive Datalog) ---

    def derive(self, judge: Callable[[Atom, dict[str, Any]], tuple[bool, float]] | None = None) -> int:
        """Run all rules to fixed point. Returns number of new facts asserted.

        `judge` is invoked for atoms in rules whose predicate matches a "judged"
        rule. Returns (holds, confidence). If `judge` is None, judged atoms fail.
        """
        added_total = 0
        ts = time.time()
        while True:
            new_added = 0
            for rule in self._rules:
                for binding, prov in self._evaluate_rule_body(rule, judge):
                    head = _ground_atom(rule.head, binding)
                    if head is None:
                        continue
                    existing = self._facts_by_pred[head.predicate].get(head.args)
                    if existing is None:
                        source = Source.make("derive", ts, rule=rule.name or "anon")
                        source_id = f"derive:{uuid.uuid4().hex[:8]}"
                        derived_prov = Provenance(prov.confidence, prov.source_sets)
                        # Mix in the derive source so the explain trace includes it.
                        derived_prov = derived_prov.conjoin(
                            Provenance.from_source(source_id, 1.0)
                        )
                        stored = _StoredFact(
                            fact_id=uuid.uuid4().hex,
                            fact=head,
                            provenance=derived_prov,
                            sources=[source],
                        )
                        self._facts_by_pred[head.predicate][head.args] = stored
                        self._fact_by_id[stored.fact_id] = stored
                        new_added += 1
                    else:
                        merged = existing.provenance.disjoin(prov)
                        if merged.confidence > existing.provenance.confidence + 1e-9:
                            existing.provenance = merged
            added_total += new_added
            if new_added == 0:
                break
        return added_total

    def _evaluate_rule_body(
        self,
        rule: Rule,
        judge: Callable[[Atom, dict[str, Any]], tuple[bool, float]] | None,
    ) -> Iterable[tuple[dict[str, Any], Provenance]]:
        """Yield (binding, provenance) for each satisfying assignment of rule body."""
        return self._eval_atoms(list(rule.body), {}, None, rule.judged, judge)

    def _eval_atoms(
        self,
        atoms: list[Atom],
        binding: dict[str, Any],
        prov: Provenance | None,
        judged: bool,
        judge: Callable[[Atom, dict[str, Any]], tuple[bool, float]] | None,
    ) -> Iterable[tuple[dict[str, Any], Provenance]]:
        if not atoms:
            yield (binding, prov or Provenance(1.0, frozenset({frozenset()})))
            return
        atom, rest = atoms[0], atoms[1:]
        if judged and judge is not None:
            grounded = _ground_atom(atom, binding)
            if grounded is None:
                return
            holds, conf = judge(atom, binding)
            if not holds:
                return
            j_prov = Provenance.from_source(f"judge:{uuid.uuid4().hex[:8]}", conf)
            new_prov = j_prov if prov is None else prov.conjoin(j_prov)
            yield from self._eval_atoms(rest, binding, new_prov, judged, judge)
            return

        for stored in self._facts_by_pred.get(atom.predicate, {}).values():
            unified = _unify(atom, stored.fact, binding)
            if unified is None:
                continue
            new_prov = stored.provenance if prov is None else prov.conjoin(stored.provenance)
            yield from self._eval_atoms(rest, unified, new_prov, judged, judge)
