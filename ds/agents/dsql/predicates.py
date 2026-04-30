from __future__ import annotations

import re
from dataclasses import dataclass

from .symbol_table import SymbolTable
from .types import Entity


@dataclass
class PredicateResult:
    passed: bool
    reason: str


class PredicateError(Exception):
    pass


_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_OPS = ("<=", ">=", "==", "!=", "<", ">")


def evaluate(
    expression: str, entity: Entity | None, symbol_table: SymbolTable
) -> PredicateResult:
    expr = expression.strip()
    try:
        return _dispatch(expr, entity, symbol_table)
    except PredicateError as e:
        return PredicateResult(False, str(e))


def _dispatch(expr: str, entity: Entity | None, st: SymbolTable) -> PredicateResult:
    for op in _OPS:
        if op in expr:
            left, right = expr.split(op, 1)
            return _eval_comparison(left.strip(), op, right.strip(), entity, st)
    return _eval_unary(expr, entity, st)


def _eval_unary(expr: str, entity: Entity | None, st: SymbolTable) -> PredicateResult:
    m = re.fullmatch(r"(\w+)\.is_nonempty", expr)
    if m:
        binding = st.lookup(m.group(1))
        if binding is None:
            return PredicateResult(False, f"{m.group(1)} is not bound")
        if isinstance(binding, list):
            return PredicateResult(
                len(binding) > 0, f"{m.group(1)} list size = {len(binding)}"
            )
        return PredicateResult(
            binding.is_nonempty(), f"{m.group(1)}.is_nonempty"
        )
    m = re.fullmatch(r"(\w+)\.sources\.mention\((\w+)\)", expr)
    if m:
        return _mention(m.group(1), m.group(2), st)
    raise PredicateError(f"unrecognized predicate: {expr!r}")


def _eval_comparison(
    left: str, op: str, right: str, entity: Entity | None, st: SymbolTable
) -> PredicateResult:
    a = _eval_numeric(left, entity, st)
    b = _eval_numeric(right, entity, st)
    passed = _apply_op(a, op, b)
    return PredicateResult(passed, f"{left}={a} {op} {right}={b}")


def _eval_numeric(token: str, entity: Entity | None, st: SymbolTable) -> float:
    token = token.strip()
    if _NUMBER_RE.fullmatch(token):
        return float(token)
    m = re.fullmatch(r"len\((\w+)\)", token)
    if m:
        name = m.group(1)
        binding = st.lookup(name)
        if binding is None:
            raise PredicateError(f"len(): {name!r} is not bound")
        if isinstance(binding, list):
            return float(len(binding))
        raise PredicateError(
            f"len({name}): {name!r} is a SCALAR binding, not a list — "
            f"len() only works on list-typed bindings. Either declare "
            f"`{name}[] = ...` so the RHS produces a list, or drop this "
            f"assertion (it doesn't apply to a single value)."
        )
    m = re.fullmatch(r"(\w+)\.sources\.count", token)
    if m:
        binding = st.lookup(m.group(1))
        if binding is None:
            raise PredicateError(f"{m.group(1)}.sources.count: not bound")
        ids: set[str] = set()
        if isinstance(binding, list):
            for e in binding:
                ids |= e.source_ids()
        else:
            ids |= binding.source_ids()
        return float(len(ids))
    raise PredicateError(f"unrecognized numeric expression: {token!r}")


def _apply_op(a: float, op: str, b: float) -> bool:
    if op == "<":
        return a < b
    if op == "<=":
        return a <= b
    if op == ">":
        return a > b
    if op == ">=":
        return a >= b
    if op == "==":
        return a == b
    if op == "!=":
        return a != b
    raise PredicateError(f"unknown operator {op!r}")


def _mention(var_name: str, other_name: str, st: SymbolTable) -> PredicateResult:
    var_binding = st.lookup(var_name)
    other_binding = st.lookup(other_name)
    if var_binding is None:
        return PredicateResult(False, f"{var_name} is not bound")
    if other_binding is None:
        return PredicateResult(False, f"{other_name} is not bound")
    if isinstance(other_binding, list):
        needle = ", ".join(e.value for e in other_binding)
    else:
        needle = other_binding.value
    needle = needle.strip().lower()
    if not needle:
        return PredicateResult(False, f"{other_name} has empty value")
    sources = []
    if isinstance(var_binding, list):
        for e in var_binding:
            sources.extend(e.sources)
    else:
        sources = list(var_binding.sources)
    for s in sources:
        if needle in (s.passage or "").lower():
            return PredicateResult(
                True, f"sources of {var_name} mention {other_name}"
            )
    return PredicateResult(
        False, f"no source of {var_name} mentions {other_name}"
    )
