from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from typing import Union

from .ast_nodes import Line
from .interfaces.llm import LLMInterface, is_unknown
from .types import Entity


Binding = Union[Entity, list[Entity]]


@dataclass
class AssignmentResult:
    passed: bool
    error: str = ""
    # The (possibly post-processed) binding that should land in the symbol
    # table when `passed`. None means the caller should keep the binding
    # it already had.
    binding: Binding | None = None


class AssignmentChecker:
    """Centralized post-condition pipeline for variable assignments.

    Every successful RHS evaluation flows through `check()` BEFORE the
    binding lands in the symbol table. The checker validates
    well-formedness AND performs a best-effort coercion:

      0. coerce       — if the scalar value is a JSON list literal
                        (e.g. `["a","b","c"]`), convert it into a
                        list[Entity] so downstream `for` loops and
                        list-aware primitives work without the LLM
                        having to know to use `list(...)` explicitly.
      1. existence    — the RHS produced a value (not None).
      2. non-emptiness — list is non-empty, scalar value is non-blank.
      3. UNKNOWN      — scalar isn't an UNKNOWN sentinel, list items aren't.
    """

    def __init__(self, llm: LLMInterface) -> None:
        self.llm = llm

    def check(self, line: Line, binding: Binding | None) -> AssignmentResult:
        if binding is None:
            return AssignmentResult(False, "assignment: RHS produced no value")

        binding = self._maybe_coerce_to_list(binding)

        empty_outcome = self._check_non_empty(line, binding)
        if not empty_outcome.passed:
            return empty_outcome

        unknown_outcome = self._check_unknown(line, binding)
        if not unknown_outcome.passed:
            return unknown_outcome

        return AssignmentResult(True, binding=binding)

    @staticmethod
    def _maybe_coerce_to_list(binding: Binding) -> Binding:
        """If `binding` is a scalar Entity whose value parses as a list
        literal, split it into a `list[Entity]`. Each element inherits
        the original Entity's sources and pipeline — we have no
        finer-grained provenance, so the whole bag of sources rides
        along on every item. Non-string elements get re-serialized
        with `json.dumps`.

        Tries `json.loads` first (canonical JSON: `["a", "b"]`), falling
        back to `ast.literal_eval` which also accepts Python-repr-style
        single quotes (`['a', 'b']`) — small models often emit one
        flavor or the other. Anything else (unquoted prose, mismatched
        brackets, code expressions) leaves the binding untouched.

        Catches the common case where a SELECT sub returned its
        N-item answer as a single stringified `[a, b, c]` instead of
        binding a list-typed value. Without coercion the downstream
        `for x in xs:` loop and `len(...)` assertions reject it as a
        scalar."""
        if isinstance(binding, list):
            return binding
        text = (binding.value or "").strip()
        if not (text.startswith("[") and text.endswith("]")):
            return binding
        parsed: object | None = None
        try:
            parsed = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            try:
                parsed = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return binding
        if not isinstance(parsed, list):
            return binding
        items: list[Entity] = []
        for elem in parsed:
            if isinstance(elem, str):
                value_text = elem
            else:
                value_text = json.dumps(elem, ensure_ascii=False, default=str)
            items.append(
                Entity(
                    value=value_text,
                    sources=list(binding.sources),
                    pipeline=list(binding.pipeline),
                )
            )
        return items

    @staticmethod
    def _check_non_empty(line: Line, binding: Binding) -> AssignmentResult:
        var = getattr(line, "variable", "?")
        if isinstance(binding, list):
            if not binding:
                return AssignmentResult(
                    False,
                    f"empty: {var!r} would bind to an empty list. The RHS "
                    f"produced no items — change the inputs (different query, "
                    f"different source, looser filter) and try again.",
                )
            return AssignmentResult(True)
        if not binding.value.strip():
            return AssignmentResult(
                False,
                f"empty: {var!r} would bind to a blank value. The RHS produced "
                f"no usable content.",
            )
        return AssignmentResult(True)

    @staticmethod
    def _check_unknown(line: Line, binding: Binding) -> AssignmentResult:
        var = getattr(line, "variable", "?")
        if isinstance(binding, Entity) and is_unknown(binding.value):
            return AssignmentResult(
                False,
                f"UNKNOWN: {var!r} would bind to UNKNOWN — the RHS could not "
                f"produce a supported value. Change the source / question / "
                f"approach; do not retry the same line.",
            )
        if isinstance(binding, list):
            # Per-item UNKNOWN is now ALLOWED — for-loop iterations that
            # fail leave an UNKNOWN sentinel in their slot to keep the
            # output positionally aligned with the input. Reject only
            # if EVERY item is UNKNOWN, in which case the list carries
            # no usable content.
            if binding and all(is_unknown(item.value) for item in binding):
                return AssignmentResult(
                    False,
                    f"UNKNOWN: every item in {var!r} is UNKNOWN — the "
                    f"list has no usable values. Change the source / "
                    f"question / approach; do not retry the same line.",
                )
        return AssignmentResult(True)


__all__ = ["AssignmentChecker", "AssignmentResult"]
