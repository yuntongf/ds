"""Evaluator — given a goal and a belief store, identify open obligations.

Goal-directed backward chaining over the rule base. For each unsatisfied atom
that contributes to the goal, computes a sensitivity (delta in goal confidence
if that atom were satisfied at target).

Replace by subclassing `Evaluator`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .belief_store import BeliefStore
from .types import Atom, EvaluationResult, Goal, Obligation, Pattern, Rule


class Evaluator(ABC):
    @abstractmethod
    def evaluate(self, goal: Goal, store: BeliefStore) -> EvaluationResult: ...


class GoalDirectedEvaluator(Evaluator):
    """Brute-force backward chaining. Adequate for small fact bases (<10k)."""

    def __init__(self, max_obligations: int = 5) -> None:
        self.max_obligations = max_obligations

    def evaluate(self, goal: Goal, store: BeliefStore) -> EvaluationResult:
        # Force derivation before reading bindings so IDB facts are visible.
        store.derive()

        bindings = self._query_with_confidence(goal.pattern, store)
        is_satisfied = any(c >= goal.target_confidence for _, c in bindings)

        obligations = self._collect_obligations(goal, store)
        # Rank by sensitivity descending, then by current confidence ascending.
        obligations.sort(key=lambda o: (-o.sensitivity, o.current_confidence))
        obligations = obligations[: self.max_obligations]

        return EvaluationResult(
            bindings=bindings,
            obligations=obligations,
            is_satisfied=is_satisfied,
        )

    # --- queries ---

    def _query_with_confidence(self, pattern: Pattern, store: BeliefStore) -> list[tuple[dict, float]]:
        """Return list of (binding, confidence). For ground patterns, binding is empty."""
        results = store.query(pattern)
        out: list[tuple[dict, float]] = []
        for bf in results:
            binding: dict[str, object] = {}
            for pa, fa in zip(pattern.args, bf.fact.args):
                if isinstance(pa, str) and pa[:1].isupper():
                    binding[pa] = fa
            out.append((binding, bf.provenance.confidence))
        return out

    # --- obligations ---

    def _collect_obligations(self, goal: Goal, store: BeliefStore) -> list[Obligation]:
        """For each rule whose head can match the goal, walk back; for each unsatisfied
        body atom, emit an obligation with a sensitivity estimate."""
        rules = store.rules()
        obligations: dict[tuple[str, tuple], Obligation] = {}

        # Direct obligation: the goal pattern itself, if no high-conf bindings.
        bindings = self._query_with_confidence(goal.pattern, store)
        best = max((c for _, c in bindings), default=0.0)
        if best < goal.target_confidence:
            obligations[("__goal__", goal.pattern.args)] = Obligation(
                pattern=goal.pattern,
                current_confidence=best,
                target_confidence=goal.target_confidence,
                sensitivity=goal.target_confidence - best,
                rationale=f"Direct evidence for {goal.pattern.predicate} is below target.",
            )

        for rule in rules:
            if rule.head.predicate != goal.pattern.predicate:
                continue
            self._collect_from_rule(rule, goal, store, obligations)

        return list(obligations.values())

    def _collect_from_rule(
        self,
        rule: Rule,
        goal: Goal,
        store: BeliefStore,
        obligations: dict[tuple[str, tuple], Obligation],
    ) -> None:
        """Project goal bindings through rule head, then look at body atoms."""
        head_binding = self._unify_atom_pattern(rule.head, goal.pattern)
        if head_binding is None:
            return

        # For each body atom, try to find facts satisfying it under the binding.
        for body_atom in rule.body:
            ground = self._project(body_atom, head_binding)
            pattern = Pattern(predicate=body_atom.predicate, args=ground)
            current = self._best_confidence(pattern, store)
            if current >= goal.target_confidence:
                continue
            sensitivity = self._estimate_sensitivity(rule, body_atom, store, head_binding, goal)
            key = (pattern.predicate, pattern.args)
            existing = obligations.get(key)
            if existing is None or sensitivity > existing.sensitivity:
                obligations[key] = Obligation(
                    pattern=pattern,
                    current_confidence=current,
                    target_confidence=goal.target_confidence,
                    sensitivity=sensitivity,
                    rationale=(
                        f"Required by rule '{rule.name or 'anon'}' "
                        f"to derive {goal.pattern.predicate}."
                    ),
                )

    def _unify_atom_pattern(self, atom: Atom, pattern: Pattern) -> dict | None:
        """Unify a rule head (vars) against the goal pattern (vars or constants)."""
        if atom.predicate != pattern.predicate or len(atom.args) != len(pattern.args):
            return None
        binding: dict = {}
        for aa, pa in zip(atom.args, pattern.args):
            a_is_var = Atom.is_variable(aa)
            p_is_var = Atom.is_variable(pa) if isinstance(pa, str) else False
            if a_is_var and not p_is_var:
                binding[aa] = pa
            elif a_is_var and p_is_var:
                binding[aa] = pa  # variable rename; treat as opaque
            elif not a_is_var and not p_is_var:
                if aa != pa:
                    return None
            # constant in atom, variable in pattern: ok, no binding produced.
        return binding

    def _project(self, atom: Atom, binding: dict) -> tuple:
        return tuple(binding.get(a, a) if Atom.is_variable(a) else a for a in atom.args)

    def _best_confidence(self, pattern: Pattern, store: BeliefStore) -> float:
        results = store.query(pattern)
        if not results:
            return 0.0
        return max(bf.provenance.confidence for bf in results)

    def _estimate_sensitivity(
        self,
        rule: Rule,
        target_atom: Atom,
        store: BeliefStore,
        head_binding: dict,
        goal: Goal,
    ) -> float:
        """How much would the goal's confidence rise if this atom were at target?
        Approximated as: target * min(other_body_confs)."""
        other_confs = []
        for atom in rule.body:
            if atom == target_atom:
                continue
            ground = self._project(atom, head_binding)
            pattern = Pattern(predicate=atom.predicate, args=ground)
            other_confs.append(self._best_confidence(pattern, store))
        baseline_conjunct = min(other_confs) if other_confs else 1.0
        return goal.target_confidence * baseline_conjunct
