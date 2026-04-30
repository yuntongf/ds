from __future__ import annotations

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
    # it already had — kept as a hook for future coercions; today the
    # checker passes the value through unchanged.
    binding: Binding | None = None


class AssignmentChecker:
    """Centralized post-condition pipeline for variable assignments.

    Every successful RHS evaluation flows through `check()` BEFORE the
    binding lands in the symbol table. List-vs-scalar typing is now
    tracked implicitly by the runtime — there is no LHS `[]` marker to
    enforce, so the checker only validates well-formedness:

      1. existence       — the RHS produced a value (not None).
      2. non-emptiness   — list is non-empty, scalar value is non-blank.
      3. UNKNOWN         — scalar isn't an UNKNOWN sentinel, list items aren't.
    """

    def __init__(self, llm: LLMInterface) -> None:
        self.llm = llm

    def check(self, line: Line, binding: Binding | None) -> AssignmentResult:
        if binding is None:
            return AssignmentResult(False, "assignment: RHS produced no value")

        empty_outcome = self._check_non_empty(line, binding)
        if not empty_outcome.passed:
            return empty_outcome

        unknown_outcome = self._check_unknown(line, binding)
        if not unknown_outcome.passed:
            return unknown_outcome

        return AssignmentResult(True, binding=binding)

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
            for i, item in enumerate(binding):
                if is_unknown(item.value):
                    return AssignmentResult(
                        False,
                        f"UNKNOWN: {var!r}[{i}] is UNKNOWN — at least one item "
                        f"in the produced list is unsupported.",
                    )
        return AssignmentResult(True)


__all__ = ["AssignmentChecker", "AssignmentResult"]
