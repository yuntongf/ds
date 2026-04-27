from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from .ast_nodes import Line, SubLine
from .binding import bind_auto
from .interfaces.llm import LLMInterface, is_unknown
from .reconciliation import (
    BranchRecord,
    ReconciledResult,
    ReconciliationContext,
    reconcile as reconcile_branches,
)
from .types import Entity, Source


Binding = Union[Entity, list[Entity]]


@dataclass
class AssignmentResult:
    passed: bool
    error: str = ""


@dataclass
class MergeResult:
    """Outcome of merging multiple branch results into a single binding.

    On success: `binding` is the reconciled value, `summary` is the human-
    readable trace line, `reasoning` is the reconciler's prose (surfaced as
    `#`-comment lines in history), and `ok_count` / `total` describe the
    branch tally for telemetry.

    On failure: `passed=False` with `error` populated; the other fields stay
    at their defaults.
    """

    passed: bool
    error: str = ""
    binding: Binding | None = None
    summary: str = ""
    reasoning: str = ""
    ok_count: int = 0
    total: int = 0
    unique_sources: int = 0
    preview: str = ""


class AssignmentChecker:
    """Centralized post-condition pipeline for variable assignments.

    Every successful RHS evaluation flows through `check()` BEFORE the
    binding lands in the symbol table. The checker enforces a single
    invariant: a variable only gets bound if the value is well-formed and
    matches its declared type.

    Stages run top-to-bottom and short-circuit on the first failure:
      1. existence       — the RHS produced a value (not None).
      2. declared type   — `var[] = ...` ↔ list, `var = ...` ↔ scalar.
      3. non-emptiness   — list is non-empty, scalar value is non-blank.
      4. UNKNOWN         — scalar isn't an UNKNOWN sentinel, list items aren't.

    The checker is also the natural home for MULTI-BRANCH MERGING — a
    diversified `sub` produces N branch results that need to collapse into
    one binding. `merge_branches()` runs the reconciler (one LLM call),
    binds the answer, and runs the same check pipeline on the result. The
    interpreter delegates to it instead of inlining reconciliation in the
    diversified-sub executor.
    """

    def __init__(self, llm: LLMInterface) -> None:
        self.llm = llm

    def check(self, line: Line, binding: Binding | None) -> AssignmentResult:
        if binding is None:
            return AssignmentResult(False, "assignment: RHS produced no value")

        type_outcome = self._check_declared_type(line, binding)
        if not type_outcome.passed:
            return type_outcome

        empty_outcome = self._check_non_empty(line, binding)
        if not empty_outcome.passed:
            return empty_outcome

        unknown_outcome = self._check_unknown(line, binding)
        if not unknown_outcome.passed:
            return unknown_outcome

        return AssignmentResult(True)

    def merge_branches(
        self,
        line: SubLine,
        ctx: ReconciliationContext,
        parent_goal: str,
    ) -> MergeResult:
        """Reconcile N branch results into a single binding and validate it.

        Pre-condition: at least one branch in `ctx.branches` has
        `status="ok"`. The caller (the diversified-sub executor) is
        responsible for the all-branches-failed early return — that's a
        branch-management concern, not an assignment concern.
        """
        ok_count = sum(1 for b in ctx.branches if b.status == "ok")
        total = len(ctx.branches)
        unique_sources = len(ctx.sources)

        reconciled: ReconciledResult = reconcile_branches(
            ctx, parent_goal=parent_goal, llm=self.llm
        )
        if is_unknown(reconciled.answer):
            return MergeResult(
                passed=False,
                error="reconciliation returned UNKNOWN",
                ok_count=ok_count,
                total=total,
                unique_sources=unique_sources,
                reasoning=reconciled.reasoning,
            )

        merged_sources = _merge_branch_sources(ctx.branches)
        binding = bind_auto(reconciled.answer, sources=merged_sources)

        outcome = self.check(line, binding)
        preview, count_prefix = _binding_preview(binding)
        summary = _format_merge_summary(
            ok_count, total, unique_sources, preview, count_prefix, reconciled.reasoning
        )

        if not outcome.passed:
            return MergeResult(
                passed=False,
                error=outcome.error,
                binding=binding,
                summary=summary,
                reasoning=reconciled.reasoning,
                ok_count=ok_count,
                total=total,
                unique_sources=unique_sources,
                preview=preview,
            )

        return MergeResult(
            passed=True,
            binding=binding,
            summary=summary,
            reasoning=reconciled.reasoning,
            ok_count=ok_count,
            total=total,
            unique_sources=unique_sources,
            preview=preview,
        )

    @staticmethod
    def _check_declared_type(line: Line, binding: Binding) -> AssignmentResult:
        is_list_decl = bool(getattr(line, "is_list_typed", False))
        is_list_value = isinstance(binding, list)
        var = getattr(line, "variable", "?")
        if is_list_decl and not is_list_value:
            return AssignmentResult(
                False,
                f"type: {var!r} was declared as a list (`{var}[] = ...`) but the "
                f"RHS produced a scalar value. Either drop the `[]` if you meant "
                f"a single value, or change the RHS so it returns a list.",
            )
        if (not is_list_decl) and is_list_value:
            return AssignmentResult(
                False,
                f"type: {var!r} was declared as a scalar but the RHS produced a "
                f"list. Re-emit as `{var}[] = ...` if you expect a list, or "
                f"index into the result (`{var} = <call>[k]`) if you only need "
                f"one item.",
            )
        return AssignmentResult(True)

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


def _merge_branch_sources(branches: list[BranchRecord]) -> list[Source]:
    seen: set[str] = set()
    out: list[Source] = []
    for branch in branches:
        if branch.status != "ok":
            continue
        for src in branch.sources:
            if src.source_id in seen:
                continue
            seen.add(src.source_id)
            out.append(src)
    return out


def _binding_preview(binding: Binding) -> tuple[str, str]:
    if isinstance(binding, list):
        preview = ", ".join(e.value for e in binding[:3])
        count_prefix = f"[{len(binding)}] "
    else:
        preview = binding.value
        count_prefix = ""
    return preview, count_prefix


def _format_merge_summary(
    ok_count: int,
    total: int,
    unique_sources: int,
    preview: str,
    count_prefix: str,
    reasoning: str,
) -> str:
    lines = [
        f"reconciled {ok_count}/{total} paths, "
        f"{unique_sources} unique sources → {count_prefix}{preview}"
    ]
    if reasoning:
        lines.append("# reconciliation reasoning:")
        for ln in reasoning.splitlines():
            if ln.strip():
                lines.append(f"#   {ln.strip()}")
    return "\n".join(lines)


__all__ = [
    "AssignmentChecker",
    "AssignmentResult",
    "MergeResult",
]
