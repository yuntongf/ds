from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Union

from .assignment import AssignmentChecker
from .ast_nodes import (
    AliasLine,
    Arg,
    ForLine,
    Line,
    PrimitiveLine,
    ReturnLine,
    SubLine,
)
from .binding import bind_auto
from .code_generator import (
    CodeGenerationError,
    CodeGenerator,
    GenerationContext,
    GenerationOutput,
)
from .cost import CostTracker
from .interfaces.llm import is_unknown
from .predicates import evaluate as evaluate_predicate
from .primitives import PrimitiveError, PrimitiveSet, run_sem_filter
from .reconciliation import (
    BranchRecord,
    ReconciliationContext,
    TraceEvent,
)
from .sinks import LogEvent, LogSink, NullSink
from .static_pool import StaticPool
from .symbol_table import SymbolTable
from .types import Entity, ExecutionResult

Binding = Union[Entity, list[Entity]]


class InterpreterError(Exception):
    pass


class MaxCallsExceeded(InterpreterError):
    pass


class MaxDepthExceeded(InterpreterError):
    pass


class RepeatedFailure(InterpreterError):
    """Raised when the LLM emits the same failing statement N times in a
    row. The trace shows the failure each turn but the model isn't
    pivoting — bailing out lets the parent scope try a different
    approach."""


@dataclass
class InterpreterConfig:
    max_calls: int = 30
    # Depth budget. Depth 0 is the interpreter's synthetic root (no LLM
    # turns). The LLM gets 4 nesting levels (depths 1 → 2 → 3 → 4):
    #   1 — entry plan; pure decomposition, no diversification
    #   2 — sub-plan; may decompose further OR diversify across sources
    #   3 — sub-plan; may decompose further OR diversify across sources
    #   4 — leaf; primitives only, no `sub`
    max_depth: int = 5
    max_consecutive_repeat_failures: int = 2
    # The most recent N history entries render in full (multi-line bodies,
    # full fetched-page previews, child sub histories). Older entries
    # collapse to one line each — keeps the prompt bounded as the scope
    # accumulates turns. Set to None / 0 to disable compaction.
    history_verbose_window: int = 8


@dataclass
class HistoryEntry:
    step: int
    line_repr: str
    success: bool
    content_summary: str = ""
    error: str = ""
    warning: str = ""
    child_history: "ExecutionHistory | None" = None
    turn: int = 0


@dataclass
class ExecutionHistory:
    entries: list[HistoryEntry] = field(default_factory=list)

    def record(
        self,
        line: Line,
        result: ExecutionResult,
        content_summary: str = "",
        turn: int = 0,
    ) -> None:
        self.entries.append(
            HistoryEntry(
                step=len(self.entries) + 1,
                line_repr=_format_line(line),
                success=result.success,
                content_summary=content_summary or result.content_summary or "",
                error=result.error or "",
                warning=result.warning or "",
                turn=turn,
            )
        )

    def record_failure(self, line: Line, reason: str, turn: int = 0) -> None:
        self.entries.append(
            HistoryEntry(
                step=len(self.entries) + 1,
                line_repr=_format_line(line),
                success=False,
                error=reason,
                turn=turn,
            )
        )

    def attach_child(self, child_history: "ExecutionHistory") -> None:
        if self.entries:
            self.entries[-1].child_history = child_history

    def as_text(self, keep_verbose: int | None = None) -> str:
        """Render this scope's history.

        If `keep_verbose` is set, only the LAST `keep_verbose` entries
        render in full. Older entries collapse to a single line each
        (status + line + first non-empty body line, truncated). Fetched-
        page bodies and nested child-scope histories drop entirely on
        the compact entries — the LLM rarely re-reads them and they
        dominate prompt size after a dozen turns. `None` (or non-positive)
        disables compaction (full rendering for every entry)."""
        return self._render_entries(self.entries, indent=0, keep_verbose=keep_verbose)

    def older_text(self, keep_verbose: int | None = None) -> str:
        """Render every entry EXCEPT those from the most recent turn.

        The most recent turn is rendered separately by `previous_turn_text`,
        so the prompt can split it into its own section.
        """
        if not self.entries:
            return ""
        last_turn = self.entries[-1].turn
        older = [e for e in self.entries if e.turn != last_turn]
        return self._render_entries(older, indent=0, keep_verbose=keep_verbose)

    def previous_turn_text(self) -> str:
        """Render only the entries from the most recent turn (always
        verbose — this is what the LLM most needs to see)."""
        if not self.entries:
            return ""
        last_turn = self.entries[-1].turn
        latest = [e for e in self.entries if e.turn == last_turn]
        return self._render_entries(latest, indent=0, keep_verbose=None)

    def _render(self, indent: int, keep_verbose: int | None = None) -> str:
        return self._render_entries(self.entries, indent=indent, keep_verbose=keep_verbose)

    def _render_entries(
        self,
        entries: list[HistoryEntry],
        indent: int,
        keep_verbose: int | None = None,
    ) -> str:
        pad = "  " * indent
        out: list[str] = []
        compact_until = (
            len(entries) - keep_verbose
            if keep_verbose is not None and keep_verbose > 0
            else 0
        )
        for i, e in enumerate(entries):
            if e.warning and e.success:
                status = "WARN"
            elif e.success:
                status = "OK"
            else:
                status = "FAIL"
            header = f"{pad}[{e.step}] ({status}) {e.line_repr}"
            if i < compact_until:
                preview = _first_nonempty_line(e.content_summary or e.error)
                if preview:
                    out.append(f"{header}  →  {_truncate_line(preview, 140)}")
                else:
                    out.append(header)
                # Drop child histories and multi-line bodies on compact
                # entries — the parent's preview already summarizes the
                # sub's outcome and the LLM almost never re-reads old
                # children.
                continue
            out.append(header)
            body = e.content_summary or e.error
            if body:
                for line in body.splitlines():
                    out.append(f"{pad}    {line}")
            if e.child_history:
                out.append(f"{pad}  (child scope:)")
                out.append(
                    e.child_history._render(indent + 2, keep_verbose=keep_verbose)
                )
        return "\n".join(out)

    def to_json(self) -> list[dict[str, Any]]:
        return [
            {
                "step": e.step,
                "line": e.line_repr,
                "success": e.success,
                "summary": e.content_summary,
                "error": e.error,
                "warning": e.warning,
                "children": e.child_history.to_json() if e.child_history else [],
            }
            for e in self.entries
        ]


@dataclass
class Scope:
    goal: str
    symbol_table: SymbolTable
    history: ExecutionHistory
    depth: int
    name: str = ""
    call_count: int = 0
    events: list[TraceEvent] = field(default_factory=list)
    last_failed_line: str = ""
    consecutive_repeat_failures: int = 0


@dataclass
class ExecutionTrace:
    answer: Entity
    history: ExecutionHistory
    symbol_table: SymbolTable


class Interpreter:
    def __init__(
        self,
        primitives: PrimitiveSet,
        code_gen: CodeGenerator,
        config: InterpreterConfig | None = None,
        sink: LogSink | None = None,
        cost_tracker: CostTracker | None = None,
    ) -> None:
        self.primitives = primitives
        self.gen = code_gen
        self.config = config or InterpreterConfig()
        self.sink: LogSink = sink or NullSink()
        self.cost_tracker = cost_tracker
        self.static_pool = StaticPool()
        self.call_stack: list[Scope] = []
        self._fetch_cache: dict[tuple[str, int], ExecutionResult] = {}
        self._unknown_extract_counts: dict[tuple[str, frozenset[str]], int] = {}
        self._max_unknown_per_source = 3
        self.assignment_checker = AssignmentChecker(primitives.llm)

    def run(self, question: str) -> ExecutionTrace:
        """Drive a question through the interpreter.

        The interpreter itself plays the synthetic root: every run is
        equivalent to executing
            res = sub "<question>"
            return res
        at depth -1, where the LLM never has a turn. The LLM picks up
        inside the sub scope (depth 0) with `<question>` as its goal.
        Doing this from the interpreter — instead of letting the LLM
        choose the first move — guarantees a uniform "every scope
        answers a sub goal" model and removes a degree of freedom that
        used to let the LLM skip decomposition at depth 0.
        """
        self.sink.emit(LogEvent(kind="run_start", data={"question": question}))
        # Synthetic root: parent Scope at depth -1 used only for the
        # child's depth bookkeeping. NOT pushed onto `call_stack`, so
        # the LLM scope at depth 0 sees an empty ancestor list (the
        # synthetic root never appears in `=== CALL STACK ===`).
        synthetic_root = Scope(
            goal="(interpreter-driven root)",
            symbol_table=SymbolTable(),
            history=ExecutionHistory(),
            depth=0,
            name="root",
        )
        # Spawn the LLM's first scope directly with the user's question
        # as its goal. Inlines `_execute_single_sub`'s scope construction
        # so we can keep a reference to the child scope (needed to
        # surface its symbol_table on the returned trace).
        child = Scope(
            goal=question,
            symbol_table=synthetic_root.symbol_table.copy(),
            history=ExecutionHistory(),
            depth=synthetic_root.depth + 1,  # = 1
            name=f"{synthetic_root.name}/q-{uuid.uuid4().hex[:6]}",
        )
        try:
            try:
                trace = self._run_scope(child)
            except (MaxCallsExceeded, RepeatedFailure) as e:
                # The LLM scope failed terminally (max_calls hit, or a
                # nested sub bubbled up RepeatedFailure). Synthesize an
                # empty trace carrying the partial history so the agent
                # still surfaces SOMETHING instead of crashing.
                self.sink.emit(
                    LogEvent(
                        kind="run_aborted",
                        depth=0,
                        data={"reason": str(e), "kind": type(e).__name__},
                    )
                )
                trace = ExecutionTrace(
                    answer=Entity(value="", sources=[]),
                    history=child.history,
                    symbol_table=child.symbol_table,
                )
            self.sink.emit(
                LogEvent(kind="run_end", data={"answer": trace.answer.as_text()})
            )
            if self.cost_tracker is not None:
                self.sink.emit(
                    LogEvent(kind="cost_summary", data=self.cost_tracker.summary())
                )
            return trace
        finally:
            # Lazy scratch dir created by `download(...)` /
            # `${__scratch__}` is per-run; clean it up unconditionally so
            # back-to-back runs don't leak files.
            self.primitives.cleanup_scratch()

    def _run_scope(self, scope: Scope) -> ExecutionTrace:
        self.call_stack.append(scope)
        self.sink.emit(
            LogEvent(
                kind="scope_enter",
                depth=scope.depth,
                data={"name": scope.name, "goal": scope.goal},
            )
        )
        try:
            while True:
                if scope.call_count >= self.config.max_calls:
                    self.sink.emit(
                        LogEvent(
                            kind="scope_fail",
                            depth=scope.depth,
                            data={"reason": "max_calls exceeded"},
                        )
                    )
                    raise MaxCallsExceeded(
                        f"scope at depth {scope.depth} exceeded max_calls={self.config.max_calls}"
                    )

                try:
                    output = self.gen.generate(self._build_context(scope))
                except CodeGenerationError as e:
                    scope.call_count += 1
                    scope.history.entries.append(
                        HistoryEntry(
                            step=len(scope.history.entries) + 1,
                            line_repr="(code generator)",
                            success=False,
                            error=str(e),
                            turn=scope.call_count,
                        )
                    )
                    self.sink.emit(
                        LogEvent(
                            kind="gen_fail",
                            depth=scope.depth,
                            data={"reason": str(e)},
                        )
                    )
                    continue

                scope.call_count += 1
                self._emit_turn(scope, output)

                trace = self._run_lines(scope, output.lines)
                if trace is not None:
                    return trace
        finally:
            self.call_stack.pop()

    def _run_lines(self, scope: Scope, lines: list[Line]) -> ExecutionTrace | None:
        for line in lines:
            if isinstance(line, ReturnLine):
                trace = self._finalize(line, scope)
                self.sink.emit(
                    LogEvent(
                        kind="scope_exit",
                        depth=scope.depth,
                        data={"preview": _preview(trace.answer)},
                    )
                )
                return trace

            self.sink.emit(
                LogEvent(
                    kind="exec",
                    depth=scope.depth,
                    data={"line": _format_line(line)},
                )
            )

            result = self._execute_line(line, scope)

            self.sink.emit(
                LogEvent(
                    kind="result",
                    depth=scope.depth,
                    data={
                        "success": result.success,
                        "summary": result.content_summary or "",
                        "error": result.error or "",
                        "warning": result.warning or "",
                    },
                )
            )

            if not result.success:
                scope.history.record_failure(
                    line, result.error or "unknown error", turn=scope.call_count
                )
                if isinstance(result.child_history, ExecutionHistory):
                    scope.history.attach_child(result.child_history)
                self._note_repeat_failure(scope, line)
                return None

            binding = result.value
            assignment_outcome = self.assignment_checker.check(line, binding)
            if not assignment_outcome.passed:
                self.sink.emit(
                    LogEvent(
                        kind="assignment_fail",
                        depth=scope.depth,
                        data={
                            "var": getattr(line, "variable", "?"),
                            "line": _format_line(line),
                            "reason": assignment_outcome.error,
                        },
                    )
                )
                scope.history.record_failure(
                    line, assignment_outcome.error, turn=scope.call_count
                )
                if isinstance(result.child_history, ExecutionHistory):
                    scope.history.attach_child(result.child_history)
                self._note_repeat_failure(scope, line)
                return None

            assert binding is not None  # checker rejects None bindings
            scope.symbol_table.bind(line.variable, binding)
            if getattr(line, "static", False) and line.comment:
                self.static_pool.bind(
                    line.variable,
                    binding,
                    comment=line.comment,
                    scope_name=scope.name,
                )
                self.sink.emit(
                    LogEvent(
                        kind="static_bind",
                        depth=scope.depth,
                        data={
                            "var": line.variable,
                            "value": _binding_preview(binding),
                            "comment": line.comment,
                        },
                    )
                )

            assert_outcome = self._check_asserts(line, binding, scope)
            if not assert_outcome.passed:
                scope.history.record_failure(
                    line, assert_outcome.reason, turn=scope.call_count
                )
                self.sink.emit(
                    LogEvent(
                        kind="assert",
                        depth=scope.depth,
                        data={
                            "passed": False,
                            "assert_kind": assert_outcome.assert_kind,
                            "expression": assert_outcome.expression,
                            "reason": assert_outcome.reason,
                        },
                    )
                )
                self._note_repeat_failure(scope, line)
                return None

            # Successful line — clear the repeat-failure tracker.
            scope.last_failed_line = ""
            scope.consecutive_repeat_failures = 0

            scope.history.record(line, result, turn=scope.call_count)
            if isinstance(result.child_history, ExecutionHistory):
                scope.history.attach_child(result.child_history)
            scope.events.append(_event_for(line, result, binding))
            self.sink.emit(
                LogEvent(
                    kind="bind",
                    depth=scope.depth,
                    data={
                        "var": line.variable,
                        "value": _binding_preview(binding),
                        "sources": _binding_source_count(binding),
                    },
                )
            )
        return None

    def _note_repeat_failure(self, scope: Scope, line: Line) -> None:
        """Track consecutive identical failed statements.

        If the LLM emits the SAME failing line N times in a row at a
        non-root scope, raise `RepeatedFailure` so the parent can try a
        different approach. At the ROOT scope there is no parent to
        delegate to — so instead of raising (which would crash the run)
        we record the abort message in history, reset the counter, and
        let the loop continue. The LLM sees the abort note on the next
        turn and gets a fresh chance to pivot.
        """
        repr_ = _format_line(line)
        if repr_ == scope.last_failed_line:
            scope.consecutive_repeat_failures += 1
        else:
            scope.last_failed_line = repr_
            scope.consecutive_repeat_failures = 1
        cap = self.config.max_consecutive_repeat_failures
        if scope.consecutive_repeat_failures >= cap:
            scope.history.record_failure(
                line,
                (
                    f"scope aborted after {cap} consecutive identical "
                    f"failures — make a different choice (different "
                    f"primitive, different source, or return)."
                ),
                turn=scope.call_count,
            )
            if scope.depth == 1:
                # The LLM's entry scope (depth 1; depth 0 is the
                # interpreter's synthetic root). No LLM ancestor to
                # delegate to — keep the scope alive so the LLM sees
                # the abort note and pivots on the next turn.
                scope.last_failed_line = ""
                scope.consecutive_repeat_failures = 0
                return
            raise RepeatedFailure(
                f"scope at depth {scope.depth} repeated the same failing "
                f"line {cap} times: {repr_}"
            )

    def _build_context(self, scope: Scope) -> GenerationContext:
        ancestors = [s.goal for s in self.call_stack[:-1]]
        root = self.call_stack[0].goal if self.call_stack else scope.goal
        return GenerationContext(
            goal=scope.goal,
            variables=scope.symbol_table.snapshot(),
            depth=scope.depth,
            history_text=scope.history.older_text(
                keep_verbose=self.config.history_verbose_window
            ),
            previous_turn_text=scope.history.previous_turn_text(),
            root_question=root,
            ancestor_goals=ancestors,
            max_depth=self.config.max_depth,
            static_pool=self.static_pool.snapshot(),
        )

    def _emit_turn(self, scope: Scope, output: GenerationOutput) -> None:
        self.sink.emit(
            LogEvent(
                kind="turn",
                depth=scope.depth,
                data={
                    "call_num": scope.call_count,
                    "max_calls": self.config.max_calls,
                    "code": output.code,
                },
            )
        )

    def _execute_line(self, line: Line, scope: Scope) -> ExecutionResult:
        if isinstance(line, SubLine):
            return self._execute_sub(line, scope)
        if isinstance(line, PrimitiveLine):
            return self._execute_primitive(line, scope)
        if isinstance(line, ForLine):
            return self._execute_for(line, scope)
        if isinstance(line, AliasLine):
            return self._execute_alias(line, scope)
        return ExecutionResult(success=False, error=f"unsupported line: {line!r}")

    def _execute_alias(self, line: AliasLine, scope: Scope) -> ExecutionResult:
        binding = scope.symbol_table.lookup(line.source_name)
        if binding is None:
            binding = self.static_pool.lookup(line.source_name)
        if binding is None:
            return ExecutionResult(
                success=False, error=f"alias: {line.source_name!r} is not bound"
            )
        if line.source_index is not None:
            if not isinstance(binding, list):
                return ExecutionResult(
                    success=False,
                    error=f"alias: {line.source_name!r} is not a list — cannot index",
                )
            if line.source_index < 0 or line.source_index >= len(binding):
                return ExecutionResult(
                    success=False,
                    error=f"alias: {line.source_name}[{line.source_index}] out of bounds",
                )
            entity = binding[line.source_index]
            preview = _preview(entity)
            return ExecutionResult(
                success=True,
                value=entity,
                content_summary=f"alias → {preview}",
            )
        preview = _binding_preview(binding)
        return ExecutionResult(
            success=True, value=binding, content_summary=f"alias → {preview}"
        )

    def _execute_for(self, line: ForLine, scope: Scope) -> ExecutionResult:
        binding = scope.symbol_table.lookup(line.list_name)
        if binding is None:
            binding = self.static_pool.lookup(line.list_name)
        if binding is None:
            return ExecutionResult(
                success=False,
                error=f"for: {line.list_name!r} is not bound (check spelling)",
            )
        if not isinstance(binding, list):
            return ExecutionResult(
                success=False,
                error=(
                    f"for: {line.list_name!r} is a scalar, not a list — "
                    f"only list-typed variables can be iterated"
                ),
            )
        if not binding:
            return ExecutionResult(
                success=False, error=f"for: {line.list_name!r} is empty"
            )

        had_prior = scope.symbol_table.is_bound(line.item_name)
        prior = scope.symbol_table.lookup(line.item_name) if had_prior else None

        results: list[Entity] = []
        failures: list[str] = []
        try:
            for i, item_entity in enumerate(binding):
                scope.symbol_table.bind(line.item_name, item_entity)
                result = self._execute_line(line.body, scope)
                preview = _preview(item_entity)
                self.sink.emit(
                    LogEvent(
                        kind="for_iter",
                        depth=scope.depth,
                        data={
                            "index": i,
                            "total": len(binding),
                            "item_name": line.item_name,
                            "item": preview,
                            "success": result.success,
                            "summary": result.content_summary or "",
                            "error": result.error or "",
                        },
                    )
                )
                if result.success and isinstance(result.value, Entity):
                    results.append(result.value)
                elif result.success and isinstance(result.value, list):
                    results.extend(result.value)
                else:
                    failures.append(result.error or "unknown")
        finally:
            if had_prior and prior is not None:
                scope.symbol_table.bind(line.item_name, prior)
            else:
                scope.symbol_table._bindings.pop(line.item_name, None)

        if not results:
            return ExecutionResult(
                success=False,
                error=f"for: all {len(binding)} iterations failed",
            )
        summary = (
            f"for {line.item_name} in {line.list_name}: "
            f"{len(results)} succeeded, {len(failures)} failed"
        )
        return ExecutionResult(success=True, value=results, content_summary=summary)

    def _execute_sub(self, line: SubLine, scope: Scope) -> ExecutionResult:
        if not line.goals:
            return ExecutionResult(success=False, error="sub: empty goal list")
        if scope.depth >= self.config.max_depth:
            return ExecutionResult(
                success=False, error=f"max_depth={self.config.max_depth} reached"
            )
        if line.is_diversified:
            if scope.depth != 3:
                return ExecutionResult(
                    success=False,
                    error=(
                        "diversified `sub` is only allowed at the cross-"
                        "validation tier (depth 3). Depths 1 and 2 are "
                        "for atomic decomposition; depth 4 is the leaf "
                        "primitives tier. Use a single-goal `sub` here."
                    ),
                )
            return self._execute_diversified_sub(line, scope)
        return self._execute_single_sub(
            line.goals[0], child_name_suffix=line.variable, parent=scope
        )

    def _execute_single_sub(
        self, raw_goal: str, child_name_suffix: str, parent: Scope
    ) -> ExecutionResult:
        instruction = self._substitute_with_static(raw_goal, parent)
        child = Scope(
            goal=instruction,
            symbol_table=parent.symbol_table.copy(),
            history=ExecutionHistory(),
            depth=parent.depth + 1,
            name=f"{parent.name}/{child_name_suffix}",
        )
        try:
            child_trace = self._run_scope(child)
        except MaxCallsExceeded as e:
            return ExecutionResult(
                success=False,
                error=f"sub exhausted max_calls: {e}",
                child_history=child.history,
            )
        except RepeatedFailure as e:
            return ExecutionResult(
                success=False,
                error=f"sub aborted: {e}",
                child_history=child.history,
            )
        answer = child_trace.answer
        if is_unknown(answer.value):
            return ExecutionResult(
                success=False,
                error=f"sub returned UNKNOWN for: {instruction}",
                child_history=child.history,
            )
        summary = f'→ "{_preview(answer)}"'
        return ExecutionResult(
            success=True,
            value=answer,
            content_summary=summary,
            child_history=child.history,
        )

    def _execute_diversified_sub(self, line: SubLine, scope: Scope) -> ExecutionResult:
        ctx = ReconciliationContext()
        for i, raw_goal in enumerate(line.goals, start=1):
            instruction = self._substitute_with_static(raw_goal, scope)
            child = Scope(
                goal=instruction,
                symbol_table=scope.symbol_table.copy(),
                history=ExecutionHistory(),
                depth=scope.depth + 1,
                name=f"{scope.name}/{line.variable}#{i}",
            )
            self.sink.emit(
                LogEvent(
                    kind="branch_start",
                    depth=scope.depth,
                    data={"branch": i, "of": len(line.goals), "goal": instruction},
                )
            )
            try:
                child_trace = self._run_scope(child)
            except MaxCallsExceeded as e:
                ctx.add_branch(
                    BranchRecord(
                        goal=instruction,
                        status="failed",
                        error=f"max_calls: {e}",
                        events=list(child.events),
                    )
                )
                continue
            except RepeatedFailure as e:
                ctx.add_branch(
                    BranchRecord(
                        goal=instruction,
                        status="failed",
                        error=f"aborted: {e}",
                        events=list(child.events),
                    )
                )
                continue
            answer = child_trace.answer
            if is_unknown(answer.value) or not answer.is_nonempty():
                ctx.add_branch(
                    BranchRecord(
                        goal=instruction,
                        status="failed",
                        error="UNKNOWN",
                        events=list(child.events),
                    )
                )
                continue
            ctx.add_branch(
                BranchRecord(
                    goal=instruction,
                    status="ok",
                    value=answer.value,
                    events=list(child.events),
                    sources=list(answer.sources),
                )
            )

        ok_count = sum(1 for b in ctx.branches if b.status == "ok")
        if ok_count == 0:
            return ExecutionResult(
                success=False,
                error=f"all {len(line.goals)} diversified paths failed",
            )

        # Reconciliation + binding + check pipeline live in the assignment
        # operator — that's the natural home for "merge multiple RHS results
        # into one bound value." This call may fire one LLM call (the
        # reconciler) and short-circuits on UNKNOWN / type / shape failures.
        merged = self.assignment_checker.merge_branches(
            line, ctx, parent_goal=scope.goal
        )
        self.sink.emit(
            LogEvent(
                kind="reconcile",
                depth=scope.depth,
                data={
                    "ok": merged.ok_count,
                    "total": merged.total,
                    "sources": merged.unique_sources,
                    "preview": merged.preview,
                    "reasoning": merged.reasoning,
                },
            )
        )
        if not merged.passed:
            return ExecutionResult(success=False, error=merged.error)
        return ExecutionResult(
            success=True,
            value=merged.binding,
            content_summary=merged.summary,
        )

    def _execute_primitive(self, line: PrimitiveLine, scope: Scope) -> ExecutionResult:
        if line.function_name == "sem_filter":
            return self._execute_sem_filter(line, scope)
        if line.function_name == "exec":
            return self._execute_exec_or_bash(line, scope, is_bash=False)
        if line.function_name == "bash":
            return self._execute_exec_or_bash(line, scope, is_bash=True)
        if line.function_name == "sem_extract":
            err = self._check_sem_extract_args(line)
            if err is not None:
                return err
        if line.function_name == "pack":
            err = self._check_pack_args(line)
            if err is not None:
                return err
        if not self.primitives.is_primitive(line.function_name):
            return ExecutionResult(
                success=False, error=f"unknown primitive {line.function_name!r}"
            )
        try:
            if line.function_name == "sem_extract":
                resolved = self._resolve_sem_extract_args(line.args, scope.symbol_table)
            else:
                resolved = self._resolve_args(line.args, scope.symbol_table)
        except (KeyError, IndexError, TypeError) as e:
            return ExecutionResult(success=False, error=f"arg resolution: {e}")
        if line.function_name == "fetch":
            cached = self._lookup_fetch_cache(resolved)
            if cached is not None:
                return cached
        if line.function_name == "sem_extract":
            guard = self._check_fetch_warning_text(resolved)
            if guard is not None:
                return guard
            guard = self._check_extraction_loop(resolved)
            if guard is not None:
                return guard
        try:
            result = self.primitives.execute(line.function_name, resolved)
        except PrimitiveError as e:
            result = ExecutionResult(success=False, error=str(e))
        if line.function_name == "fetch" and result.success:
            self._store_fetch_cache(resolved, result)
        if (
            line.function_name == "sem_extract"
            and not result.success
            and result.error
            and "UNKNOWN" in result.error
        ):
            self._record_extraction_failure(resolved)
        return result

    def _lookup_fetch_cache(self, resolved: list[Entity]) -> ExecutionResult | None:
        key = self._fetch_cache_key(resolved)
        if key is None:
            return None
        hit = self._fetch_cache.get(key)
        if hit is None:
            return None
        url, max_chars = key
        del max_chars
        cached_summary = (
            f"[cached] {hit.content_summary or ''}".rstrip()
            + f"\n   (replayed cached fetch for {url})"
        )
        return ExecutionResult(
            success=True,
            value=hit.value,
            content_summary=cached_summary,
        )

    def _store_fetch_cache(
        self, resolved: list[Entity], result: ExecutionResult
    ) -> None:
        key = self._fetch_cache_key(resolved)
        if key is None:
            return
        self._fetch_cache[key] = result

    def _fetch_cache_key(self, resolved: list[Entity]) -> tuple[str, int] | None:
        if not resolved:
            return None
        from .primitives import _extract_first_url

        url = _extract_first_url(resolved[0].value.strip())
        if not url:
            return None
        max_chars = 0
        if len(resolved) >= 2:
            try:
                max_chars = int(str(resolved[1].value).strip())
            except (TypeError, ValueError):
                max_chars = 0
        return (url, max_chars)

    def _extraction_key(
        self, resolved: list[Entity]
    ) -> tuple[str, frozenset[str]] | None:
        if len(resolved) != 2:
            return None
        question = resolved[0].value.strip().lower()
        text_entity = resolved[1]
        if text_entity.sources:
            ids = frozenset(s.source_id for s in text_entity.sources)
        else:
            ids = frozenset({f"hash:{hash(text_entity.value)}"})
        return (question, ids)

    def _check_fetch_warning_text(
        self, resolved: list[Entity]
    ) -> ExecutionResult | None:
        """Block `sem_extract` from running on a fetch-warning Entity.

        `_fetch_warning` produces an Entity whose value is just a
        `URL:` prelude plus `FETCHED CONTENT:\\nERROR: <msg>` — there
        is no real page content to extract from, so calling sem_extract
        on it would burn an LLM call to produce a near-certain UNKNOWN.
        Return a fast failure with a concrete next-step instead.

        For list inputs (concatenated by `_resolve_sem_extract_args`),
        we only block when EVERY item is a warning — a mixed list with
        at least one good fetch still has content worth extracting.
        """
        if len(resolved) < 2:
            return None
        text = resolved[1].value or ""
        if "FETCHED CONTENT:" not in text:
            return None
        # Each item ends with `FETCHED CONTENT:` followed by either an
        # ERROR line (warning) or real content. Split and inspect each
        # post-marker chunk; if any chunk starts with non-error content,
        # there's something worth extracting.
        chunks = text.split("FETCHED CONTENT:")
        if not all(chunk.lstrip().startswith("ERROR:") for chunk in chunks[1:]):
            return None
        return ExecutionResult(
            success=False,
            error=(
                "sem_extract: refusing to run on a fetch warning. The "
                "passed text holds an ERROR in its FETCHED CONTENT field "
                "(the underlying fetch failed); calling the LLM on it "
                "would burn a turn for a near-certain UNKNOWN. Pick a "
                "different URL from the search results, or re-run "
                '`web_search(query, k, "exclude=that-domain.com")` to '
                "drop the unfetchable domain."
            ),
        )

    def _check_extraction_loop(self, resolved: list[Entity]) -> ExecutionResult | None:
        key = self._extraction_key(resolved)
        if key is None:
            return None
        count = self._unknown_extract_counts.get(key, 0)
        if count >= self._max_unknown_per_source:
            question, ids = key
            return ExecutionResult(
                success=False,
                error=(
                    f"sem_extract loop guard: this (question, source) pair has "
                    f"already returned UNKNOWN {count} times. Stop retrying — "
                    f"the answer is not in this source. "
                    f"question={question!r}, source_ids={sorted(ids)}"
                ),
            )
        return None

    def _record_extraction_failure(self, resolved: list[Entity]) -> None:
        key = self._extraction_key(resolved)
        if key is None:
            return
        self._unknown_extract_counts[key] = self._unknown_extract_counts.get(key, 0) + 1

    def _check_sem_extract_args(self, line: PrimitiveLine) -> ExecutionResult | None:
        if len(line.args) < 2 or line.args[1].kind == "string":
            return ExecutionResult(
                success=False,
                error=(
                    "sem_extract: text argument must be a variable reference "
                    '(e.g., `sem_extract("Q?", page)`), not a string literal. '
                    "Literals have no provenance."
                ),
            )
        return None

    def _check_pack_args(self, line: PrimitiveLine) -> ExecutionResult | None:
        if not line.args:
            return ExecutionResult(
                success=False,
                error="pack: needs at least one variable, e.g. `pack(a, b, c)`",
            )
        allowed = {"ref", "index"}
        for arg in line.args:
            if arg.kind not in allowed:
                return ExecutionResult(
                    success=False,
                    error=(
                        "pack: every argument must be a bound variable "
                        "name (`a`) or an indexed list ref (`mylist[0]`). "
                        "String literals and numbers are not allowed — "
                        "pack composes already-bound scalars (with their "
                        f"sources) into a list. Got {arg.kind!r} arg "
                        f"{arg.value!r}."
                    ),
                )
        return None

    def _execute_exec_or_bash(
        self, line: PrimitiveLine, scope: Scope, is_bash: bool
    ) -> ExecutionResult:
        name = "bash" if is_bash else "exec"
        if not line.args or line.args[0].kind != "string":
            return ExecutionResult(
                success=False, error=f"{name}: first arg must be a string literal"
            )
        raw_code = line.args[0].value
        try:
            clean_code, namespace, inherited = self._extract_template_refs(
                raw_code, scope.symbol_table, is_bash=is_bash
            )
        except PrimitiveError as e:
            return ExecutionResult(success=False, error=str(e))
        try:
            if is_bash:
                output = self.primitives.sandbox.run_bash(clean_code, env=namespace)
            else:
                output = self.primitives.sandbox.run_python(
                    clean_code, namespace=namespace
                )
        except PrimitiveError as e:
            return ExecutionResult(success=False, error=str(e))
        if not output.strip():
            return ExecutionResult(
                success=False,
                error=(
                    f"{name}: no output. Add a `print(...)` at the end of "
                    f"your code so the result reaches stdout."
                ),
            )
        deduped = _dedupe_sources(inherited)
        value = bind_auto(output, sources=deduped)
        summary = f"stdout ({len(output):,} chars):\n{_truncate_line(output, 500)}"
        return ExecutionResult(success=True, value=value, content_summary=summary)

    def _substitute_with_static(self, template: str, scope: Scope) -> str:
        def repl(match: re.Match[str]) -> str:
            name = match.group(1)
            binding = scope.symbol_table.lookup(name)
            if binding is None:
                binding = self.static_pool.lookup(name)
            if binding is None:
                return match.group(0)
            if isinstance(binding, list):
                return ", ".join(e.value for e in binding)
            return binding.value

        return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}", repl, template)

    def _extract_template_refs(
        self, code: str, st: SymbolTable, is_bash: bool
    ) -> tuple[str, dict[str, Any], list]:
        namespace: dict[str, Any] = {}
        sources: list = []
        # Pre-resolve every referenced name once. Records sources so
        # repeat lookups during in-string substitution don't duplicate
        # provenance entries.
        scalar_value: dict[str, str] = {}
        original_binding: dict[str, Any] = {}
        for name in dict.fromkeys(re.findall(r"\$\{(\w+)\}", code)):
            # Special template var: `${__scratch__}` resolves to the
            # per-run scratch directory path so exec/bash can read files
            # written by `download(...)`. Lazy-creates the dir on first
            # use; no entry in the symbol table.
            if name == "__scratch__":
                scalar_value[name] = self.primitives.scratch_dir()
                continue
            binding = st.lookup(name)
            if binding is None:
                binding = self.static_pool.lookup(name)
            if binding is None:
                raise PrimitiveError(f"unbound variable in template: ${{{name}}}")
            original_binding[name] = binding
            if isinstance(binding, list):
                for entity in binding:
                    sources.extend(entity.sources)
                # Single string view used for in-string substitution.
                # Bash uses space-separated, Python uses newline-separated
                # (matches the existing bash convention).
                scalar_value[name] = (
                    " ".join(e.value for e in binding)
                    if is_bash
                    else "\n".join(e.value for e in binding)
                )
            else:
                sources.extend(binding.sources)
                scalar_value[name] = binding.value

        if is_bash:
            # bash's own `${var}` syntax expands env vars; leave the
            # template untouched and inject every name as an env var.
            for name, value in scalar_value.items():
                namespace[name] = value
            return code, namespace, sources

        # Python path: distinguish in-string vs out-of-string occurrences.
        # `${name}` INSIDE a string literal is replaced with the value,
        # escaped for the surrounding quote type. `${name}` OUTSIDE any
        # string is replaced with the bare identifier `name` and gets
        # injected into the namespace as a Python variable.
        clean_code, names_as_var = _resolve_python_template(
            code, lambda n: scalar_value[n]
        )
        for name in names_as_var:
            if name == "__scratch__":
                namespace[name] = scalar_value[name]
                continue
            binding = original_binding.get(name)
            if isinstance(binding, list):
                namespace[name] = [e.value for e in binding]
            elif binding is not None:
                namespace[name] = binding.value
            else:
                namespace[name] = scalar_value[name]
        return clean_code, namespace, sources

    def _execute_sem_filter(self, line: PrimitiveLine, scope: Scope) -> ExecutionResult:
        if len(line.args) != 2:
            return ExecutionResult(
                success=False, error="sem_filter requires (list, criteria)"
            )
        list_arg = line.args[0]
        criteria_arg = line.args[1]
        if list_arg.kind != "ref":
            return ExecutionResult(
                success=False, error="sem_filter's first arg must be a list variable"
            )
        binding = scope.symbol_table.lookup(list_arg.value)
        if binding is None:
            binding = self.static_pool.lookup(list_arg.value)
        if binding is None:
            return ExecutionResult(
                success=False,
                error=f"sem_filter: {list_arg.value!r} is not bound",
            )
        if not isinstance(binding, list):
            return ExecutionResult(
                success=False,
                error=(f"sem_filter: {list_arg.value!r} is a scalar, not a list"),
            )
        try:
            criteria_entity = scope.symbol_table.resolve_arg(criteria_arg)
        except (KeyError, IndexError, TypeError) as e:
            return ExecutionResult(success=False, error=f"arg resolution: {e}")
        try:
            return run_sem_filter(self.primitives, binding, criteria_entity.value)
        except PrimitiveError as e:
            return ExecutionResult(success=False, error=str(e))

    def _resolve_args(self, args: list[Arg], st: SymbolTable) -> list[Entity]:
        resolved: list[Entity] = []
        for arg in args:
            try:
                resolved.append(st.resolve_arg(arg))
            except KeyError:
                if arg.kind == "ref":
                    static_binding = self.static_pool.lookup(arg.value)
                    if static_binding is not None and isinstance(
                        static_binding, Entity
                    ):
                        resolved.append(static_binding)
                        continue
                if arg.kind == "index":
                    static_binding = self.static_pool.lookup(arg.value)
                    if isinstance(static_binding, list) and arg.index is not None:
                        if 0 <= arg.index < len(static_binding):
                            resolved.append(static_binding[arg.index])
                            continue
                raise
        return resolved

    def _resolve_sem_extract_args(
        self, args: list[Arg], st: SymbolTable
    ) -> list[Entity]:
        """Resolve sem_extract args, with one extra rule for the text arg:
        if it is a `ref` to a list-typed binding, flatten the list into a
        single concatenated Entity (values joined with `--- ITEM N ---`
        dividers; sources merged). All other shapes fall through to the
        generic `_resolve_args` so behavior for scalar text is unchanged."""
        if len(args) != 2:
            return self._resolve_args(args, st)
        text_arg = args[1]
        if text_arg.kind != "ref":
            return self._resolve_args(args, st)
        binding = st.lookup(text_arg.value)
        if binding is None:
            binding = self.static_pool.lookup(text_arg.value)
        if not isinstance(binding, list):
            return self._resolve_args(args, st)
        question_entity = st.resolve_arg(args[0])
        return [question_entity, _concatenate_list_entities(binding)]

    def _check_asserts(
        self, line: Line, binding: Binding, scope: Scope
    ) -> _AssertOutcome:
        asserts = getattr(line, "asserts", [])
        scalar_for_predicate = binding if isinstance(binding, Entity) else None
        for assertion in asserts:
            if assertion.kind == "deterministic":
                result = evaluate_predicate(
                    assertion.expression, scalar_for_predicate, scope.symbol_table
                )
                if not result.passed:
                    return _AssertOutcome(
                        False, result.reason, "deterministic", assertion.expression
                    )
                continue
            claim = scope.symbol_table.substitute(assertion.expression)
            evidence = _sources_text(binding)
            judge_args = [
                Entity(value=claim, sources=[]),
                Entity(value=evidence, sources=list(_binding_sources(binding))),
            ]
            verdict = self.primitives.execute("sem_judge", judge_args)
            verdict_entity = verdict.value
            text = verdict_entity.value if isinstance(verdict_entity, Entity) else ""
            if "not supported" in text.lower():
                return _AssertOutcome(False, text, "semantic", assertion.expression)
        return _AssertOutcome(True, "ok")

    def _finalize(self, line: ReturnLine, scope: Scope) -> ExecutionTrace:
        binding = scope.symbol_table.lookup(line.variable)
        if binding is None:
            answer = Entity.unresolved()
        elif isinstance(binding, list):
            answer = Entity(
                value=", ".join(e.value for e in binding),
                sources=[s for e in binding for s in e.sources],
            )
        else:
            answer = binding
        return ExecutionTrace(
            answer=answer, history=scope.history, symbol_table=scope.symbol_table
        )


@dataclass
class _AssertOutcome:
    passed: bool
    reason: str
    assert_kind: str = ""
    expression: str = ""


def _format_line(line: Line) -> str:
    if isinstance(line, SubLine):
        prefix = "static " if line.static else ""
        suffix = "[]" if line.is_list_typed else ""
        goals_repr = ", ".join(f'"{g}"' for g in line.goals) if line.goals else '""'
        if line.variable == "_for_body":
            return f"{prefix}sub {goals_repr}"
        return f"{prefix}{line.variable}{suffix} = sub {goals_repr}"
    if isinstance(line, PrimitiveLine):
        args = ", ".join(_format_arg(a) for a in line.args)
        prefix = "static " if line.static else ""
        suffix = "[]" if line.is_list_typed else ""
        if line.variable == "_for_body":
            return f"{prefix}{line.function_name}({args})"
        return f"{prefix}{line.variable}{suffix} = {line.function_name}({args})"
    if isinstance(line, AliasLine):
        prefix = "static " if line.static else ""
        suffix = "[]" if line.is_list_typed else ""
        if line.source_index is not None:
            return f"{prefix}{line.variable}{suffix} = {line.source_name}[{line.source_index}]"
        return f"{prefix}{line.variable}{suffix} = {line.source_name}"
    if isinstance(line, ForLine):
        body = _format_line(line.body)
        prefix = "static " if line.static else ""
        suffix = "[]" if line.is_list_typed else ""
        return f"{prefix}{line.variable}{suffix} = for {line.item_name} in {line.list_name}: {body}"
    if isinstance(line, ReturnLine):
        return f"return {line.variable}"
    return repr(line)


_TEMPLATE_RE = re.compile(r"\$\{(\w+)\}")
_TEMPLATE_PLACEHOLDER_PREFIX = "_DSQLTPL_"


def _resolve_python_template(code: str, lookup: "Any") -> tuple[str, set[str]]:
    """Substitute `${name}` in Python `code`, distinguishing in-string
    vs out-of-string occurrences.

    Inside a string literal: replace with `lookup(name)`'s value,
    escaped so it can't break out of the surrounding quote. The name
    does NOT need to be a Python identifier in scope, so the caller
    skips namespace injection for these.

    Outside any string: replace with the bare identifier `name`. The
    caller is expected to inject `name = <value>` into the sandbox
    namespace so the rewritten code resolves it as a Python variable.

    Returns `(rewritten_code, names_used_as_variable)`. If tokenize
    fails (despite the placeholder trick) the function falls back to
    the old behavior — every `${name}` becomes the bare identifier.
    """
    matches = list(_TEMPLATE_RE.finditer(code))
    if not matches:
        return code, set()

    # Replace each `${name}` with a placeholder Python identifier so
    # the code is syntactically valid and can be tokenized.
    placeholders: list[tuple[str, str]] = []
    pieces: list[str] = []
    last = 0
    for i, m in enumerate(matches):
        ph = f"{_TEMPLATE_PLACEHOLDER_PREFIX}{i}_"
        pieces.append(code[last : m.start()])
        pieces.append(ph)
        placeholders.append((ph, m.group(1)))
        last = m.end()
    pieces.append(code[last:])
    placeholder_code = "".join(pieces)

    string_regions = _python_string_regions(placeholder_code)
    if string_regions is None:
        # Tokenize bailed — fall back to the old behavior so we don't
        # regress correctness on code we can't analyze.
        out = placeholder_code
        for ph, name in placeholders:
            out = out.replace(ph, name, 1)
        return out, {name for _, name in placeholders}

    out_pieces: list[str] = []
    used_as_var: set[str] = set()
    cursor = 0
    for ph, name in placeholders:
        pos = placeholder_code.find(ph, cursor)
        if pos < 0:
            continue
        out_pieces.append(placeholder_code[cursor:pos])
        in_quote: str | None = None
        for s_start, s_end, q in string_regions:
            if s_start <= pos < s_end:
                in_quote = q
                break
        if in_quote is not None:
            out_pieces.append(_escape_for_python_string(lookup(name), in_quote))
        else:
            out_pieces.append(name)
            used_as_var.add(name)
        cursor = pos + len(ph)
    out_pieces.append(placeholder_code[cursor:])
    return "".join(out_pieces), used_as_var


def _python_string_regions(
    code: str,
) -> list[tuple[int, int, str]] | None:
    """Tokenize `code` and return `(start, end, quote_kind)` for each
    string token. quote_kind is one of: single quote, double quote,
    triple-single, triple-double. Offsets are absolute character
    positions in `code`. Returns None if tokenize raises (caller
    falls back to a safe default)."""
    import io
    import tokenize as _tk

    line_starts = [0]
    for i, ch in enumerate(code):
        if ch == "\n":
            line_starts.append(i + 1)

    def _at(line: int, col: int) -> int:
        return line_starts[line - 1] + col

    regions: list[tuple[int, int, str]] = []
    try:
        for tok in _tk.generate_tokens(io.StringIO(code).readline):
            if tok.type != _tk.STRING:
                continue
            quote = _python_string_quote_kind(tok.string)
            if not quote:
                continue
            try:
                start = _at(tok.start[0], tok.start[1])
                end = _at(tok.end[0], tok.end[1])
            except IndexError:
                continue
            regions.append((start, end, quote))
    except (_tk.TokenizeError, IndentationError, SyntaxError):
        return None
    return regions


def _python_string_quote_kind(token_text: str) -> str:
    """Return the quote kind of a Python STRING token, stripping any
    string prefix (`r`, `b`, `f`, `u`, `rb`, `br`, `fr`, `rf`, etc.)."""
    i = 0
    while i < len(token_text) and token_text[i].lower() in "rbfu":
        i += 1
    rest = token_text[i:]
    if rest.startswith("'''"):
        return "'''"
    if rest.startswith('"""'):
        return '"""'
    if rest.startswith("'"):
        return "'"
    if rest.startswith('"'):
        return '"'
    return ""


def _escape_for_python_string(value: str, quote: str) -> str:
    """Escape `value` so it can be inlined inside a Python string
    literal that uses `quote` as its delimiter. Backslashes always
    escape; the closing-quote sequence escapes against early
    termination; newlines / carriage returns escape inside single-line
    string types so the resulting literal stays well-formed."""
    out = value.replace("\\", "\\\\")
    if quote == '"':
        out = out.replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    elif quote == "'":
        out = out.replace("'", "\\'").replace("\n", "\\n").replace("\r", "\\r")
    elif quote == '"""':
        out = out.replace('"""', '\\"\\"\\"')
    elif quote == "'''":
        out = out.replace("'''", "\\'\\'\\'")
    return out


def _format_arg(arg: Arg) -> str:
    if arg.kind == "string":
        return f'"{arg.value}"'
    if arg.kind == "index":
        return f"{arg.value}[{arg.index}]"
    return arg.value


def _preview(entity: Entity) -> str:
    flat = entity.value.replace("\n", " ")
    return flat[:120] + ("…" if len(flat) > 120 else "")


def _binding_preview(binding: Binding) -> str:
    if isinstance(binding, list):
        items = ", ".join(e.value for e in binding[:3])
        suffix = f" …(+{len(binding) - 3})" if len(binding) > 3 else ""
        return f"[{len(binding)}] {items}{suffix}"
    return _preview(binding)


def _binding_source_count(binding: Binding) -> int:
    if isinstance(binding, list):
        seen: set[str] = set()
        for e in binding:
            seen |= e.source_ids()
        return len(seen)
    return len(binding.source_ids())


def _binding_sources(binding: Binding) -> list:
    if isinstance(binding, list):
        seen: set[str] = set()
        out = []
        for e in binding:
            for s in e.sources:
                if s.source_id not in seen:
                    seen.add(s.source_id)
                    out.append(s)
        return out
    return list(binding.sources)


def _dedupe_sources(sources: list) -> list:
    seen: set[str] = set()
    out: list = []
    for s in sources:
        sid = getattr(s, "source_id", None)
        if sid is None or sid in seen:
            continue
        seen.add(sid)
        out.append(s)
    return out


def _truncate_line(text: str, limit: int) -> str:
    flat = str(text).replace("\n", " ").strip()
    if len(flat) <= limit:
        return flat
    return flat[:limit] + "…"


def _first_nonempty_line(text: str) -> str:
    for line in (text or "").splitlines():
        if line.strip():
            return line.strip()
    return ""


def _sources_text(binding: Binding) -> str:
    sources = _binding_sources(binding)
    if sources:
        return "\n\n".join(f"[{s.url}] {s.passage}" for s in sources)
    if isinstance(binding, Entity):
        return binding.value
    return "\n".join(e.value for e in binding)


def _event_for(line: Line, result: ExecutionResult, binding: Binding) -> TraceEvent:
    """Build a compact TraceEvent from a successfully-bound line.

    Used by the multi-goal `sub` reconciliation flow to give the judge a
    structured view of what each branch did. Lives outside `Scope` so the
    capture point in `_run_lines` stays a one-liner.
    """
    return TraceEvent(
        primitive=_line_primitive_kind(line),
        args_repr=_format_line(line),
        result_repr=(result.content_summary or "").strip(),
        source_urls=_unique_source_urls(binding),
        success=result.success,
    )


def _line_primitive_kind(line: Line) -> str:
    if isinstance(line, SubLine):
        return "sub"
    if isinstance(line, PrimitiveLine):
        return line.function_name
    if isinstance(line, ForLine):
        return "for"
    if isinstance(line, AliasLine):
        return "alias"
    return "?"


def _concatenate_list_entities(items: list[Entity]) -> Entity:
    """Flatten a list of Entities into one synthetic Entity for sem_extract.

    Values are joined with `--- ITEM N ---` dividers so the LLM sees
    explicit boundaries between concatenated chunks. Sources are merged
    (deduped by source_id) so the resulting extraction inherits provenance
    from every contributing item.
    """
    parts: list[str] = []
    seen: set[str] = set()
    sources: list = []
    for i, ent in enumerate(items, start=1):
        if not ent.value.strip():
            continue
        parts.append(f"--- ITEM {i} ---\n{ent.value}")
        for s in ent.sources:
            if s.source_id in seen:
                continue
            seen.add(s.source_id)
            sources.append(s)
    return Entity(value="\n\n".join(parts), sources=sources)


def _unique_source_urls(binding: Binding) -> list[str]:
    items = binding if isinstance(binding, list) else [binding]
    seen: set[str] = set()
    out: list[str] = []
    for ent in items:
        for src in ent.sources:
            if src.url and src.url not in seen:
                seen.add(src.url)
                out.append(src.url)
    return out


