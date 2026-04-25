from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from typing import Any, Union

from .ast_nodes import (
    AliasLine,
    Arg,
    ForLine,
    Line,
    PrimitiveLine,
    ReturnLine,
    SubLine,
)
from .code_generator import (
    CodeGenerationError,
    CodeGenerator,
    GenerationContext,
    GenerationOutput,
)
from .binding import bind_auto
from .predicates import evaluate as evaluate_predicate
from .cost import CostTracker
from .interfaces.llm import is_unknown
from .primitives import PrimitiveError, PrimitiveSet, run_sem_filter
from .reconciliation import (
    BranchRecord,
    ReconciliationContext,
    TraceEvent,
    reconcile as reconcile_branches,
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


@dataclass
class InterpreterConfig:
    max_calls: int = 20
    max_depth: int = 5


@dataclass
class HistoryEntry:
    step: int
    line_repr: str
    success: bool
    content_summary: str = ""
    error: str = ""
    child_history: "ExecutionHistory | None" = None


@dataclass
class ExecutionHistory:
    entries: list[HistoryEntry] = field(default_factory=list)

    def record(
        self, line: Line, result: ExecutionResult, content_summary: str = ""
    ) -> None:
        self.entries.append(
            HistoryEntry(
                step=len(self.entries) + 1,
                line_repr=_format_line(line),
                success=result.success,
                content_summary=content_summary or result.content_summary or "",
                error=result.error or "",
            )
        )

    def record_failure(self, line: Line, reason: str) -> None:
        self.entries.append(
            HistoryEntry(
                step=len(self.entries) + 1,
                line_repr=_format_line(line),
                success=False,
                error=reason,
            )
        )

    def attach_child(self, child_history: "ExecutionHistory") -> None:
        if self.entries:
            self.entries[-1].child_history = child_history

    def as_text(self) -> str:
        return self._render(indent=0)

    def _render(self, indent: int) -> str:
        pad = "  " * indent
        out: list[str] = []
        for e in self.entries:
            status = "OK" if e.success else "FAIL"
            out.append(f"{pad}[{e.step}] ({status}) {e.line_repr}")
            body = e.content_summary or e.error
            if body:
                for line in body.splitlines():
                    out.append(f"{pad}    {line}")
            if e.child_history:
                out.append(f"{pad}  (child scope:)")
                out.append(e.child_history._render(indent + 2))
        return "\n".join(out)

    def to_json(self) -> list[dict[str, Any]]:
        return [
            {
                "step": e.step,
                "line": e.line_repr,
                "success": e.success,
                "summary": e.content_summary,
                "error": e.error,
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

    def run(self, question: str) -> ExecutionTrace:
        self.sink.emit(LogEvent(kind="run_start", data={"question": question}))
        root = Scope(
            goal=question,
            symbol_table=SymbolTable(),
            history=ExecutionHistory(),
            depth=0,
            name=f"scope-{uuid.uuid4().hex[:6]}",
        )
        trace = self._run_scope(root)
        self.sink.emit(
            LogEvent(kind="run_end", data={"answer": trace.answer.as_text()})
        )
        if self.cost_tracker is not None:
            self.sink.emit(LogEvent(kind="cost_summary", data=self.cost_tracker.summary()))
        return trace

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

    def _run_lines(
        self, scope: Scope, lines: list[Line]
    ) -> ExecutionTrace | None:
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
                    },
                )
            )

            if not result.success:
                scope.history.record_failure(line, result.error or "unknown error")
                if isinstance(result.child_history, ExecutionHistory):
                    scope.history.attach_child(result.child_history)
                return None

            binding = result.value
            if binding is None:
                scope.history.record_failure(line, "primitive produced no value")
                return None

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
                scope.history.record_failure(line, assert_outcome.reason)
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
                return None

            scope.history.record(line, result)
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

    def _build_context(self, scope: Scope) -> GenerationContext:
        ancestors = [s.goal for s in self.call_stack[:-1]]
        root = self.call_stack[0].goal if self.call_stack else scope.goal
        return GenerationContext(
            goal=scope.goal,
            variables=scope.symbol_table.snapshot(),
            depth=scope.depth,
            history_text=scope.history.as_text(),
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

    def _execute_diversified_sub(
        self, line: SubLine, scope: Scope
    ) -> ExecutionResult:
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

        reconciled = reconcile_branches(
            ctx, parent_goal=scope.goal, llm=self.primitives.llm
        )
        if is_unknown(reconciled):
            return ExecutionResult(
                success=False,
                error="reconciliation returned UNKNOWN",
            )

        merged_sources = _merge_branch_sources(ctx.branches)
        binding = bind_auto(reconciled, sources=merged_sources)
        if isinstance(binding, list):
            preview = ", ".join(e.value for e in binding[:3])
            count = f"[{len(binding)}] "
        else:
            preview = binding.value
            count = ""
        summary = (
            f"reconciled {ok_count}/{len(line.goals)} paths, "
            f"{len(ctx.sources)} unique sources → {count}{preview}"
        )
        self.sink.emit(
            LogEvent(
                kind="reconcile",
                depth=scope.depth,
                data={
                    "ok": ok_count,
                    "total": len(line.goals),
                    "sources": len(ctx.sources),
                    "preview": preview,
                },
            )
        )
        return ExecutionResult(
            success=True,
            value=binding,
            content_summary=summary,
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
        if not self.primitives.is_primitive(line.function_name):
            return ExecutionResult(
                success=False, error=f"unknown primitive {line.function_name!r}"
            )
        try:
            resolved = self._resolve_args(line.args, scope.symbol_table)
        except (KeyError, IndexError, TypeError) as e:
            return ExecutionResult(success=False, error=f"arg resolution: {e}")
        if line.function_name == "fetch":
            cached = self._lookup_fetch_cache(resolved)
            if cached is not None:
                return cached
        if line.function_name == "sem_extract":
            guard = self._check_extraction_loop(resolved)
            if guard is not None:
                return guard
        try:
            result = self.primitives.execute(line.function_name, resolved)
        except PrimitiveError as e:
            result = ExecutionResult(success=False, error=str(e))
        if line.function_name == "fetch" and result.success:
            self._store_fetch_cache(resolved, result)
        if line.function_name == "sem_extract" and not result.success and result.error and "UNKNOWN" in result.error:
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

    def _fetch_cache_key(
        self, resolved: list[Entity]
    ) -> tuple[str, int] | None:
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

    def _check_extraction_loop(
        self, resolved: list[Entity]
    ) -> ExecutionResult | None:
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
        self._unknown_extract_counts[key] = (
            self._unknown_extract_counts.get(key, 0) + 1
        )

    def _check_sem_extract_args(self, line: PrimitiveLine) -> ExecutionResult | None:
        if len(line.args) < 2 or line.args[1].kind == "string":
            return ExecutionResult(
                success=False,
                error=(
                    "sem_extract: text argument must be a variable reference "
                    "(e.g., `sem_extract(\"Q?\", page)`), not a string literal. "
                    "Literals have no provenance."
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
                output = self.primitives.sandbox.run_python(clean_code, namespace=namespace)
        except PrimitiveError as e:
            return ExecutionResult(success=False, error=str(e))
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
        for name in dict.fromkeys(re.findall(r"\$\{(\w+)\}", code)):
            binding = st.lookup(name)
            if binding is None:
                binding = self.static_pool.lookup(name)
            if binding is None:
                raise PrimitiveError(f"unbound variable in template: ${{{name}}}")
            if isinstance(binding, list):
                if is_bash:
                    namespace[name] = " ".join(e.value for e in binding)
                else:
                    namespace[name] = [e.value for e in binding]
                for entity in binding:
                    sources.extend(entity.sources)
            else:
                namespace[name] = binding.value
                sources.extend(binding.sources)
        if is_bash:
            clean_code = code
        else:
            clean_code = re.sub(r"\$\{(\w+)\}", r"\1", code)
        return clean_code, namespace, sources

    def _execute_sem_filter(self, line: PrimitiveLine, scope: Scope) -> ExecutionResult:
        if len(line.args) != 2:
            return ExecutionResult(success=False, error="sem_filter requires (list, criteria)")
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
                error=(
                    f"sem_filter: {list_arg.value!r} is a scalar, not a list"
                ),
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
                    if static_binding is not None and isinstance(static_binding, Entity):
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
            text = (
                verdict_entity.value if isinstance(verdict_entity, Entity) else ""
            )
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
        goals_repr = ", ".join(f'"{g}"' for g in line.goals) if line.goals else '""'
        if line.variable == "_for_body":
            return f"{prefix}sub {goals_repr}"
        return f"{prefix}{line.variable} = sub {goals_repr}"
    if isinstance(line, PrimitiveLine):
        args = ", ".join(_format_arg(a) for a in line.args)
        prefix = "static " if line.static else ""
        if line.variable == "_for_body":
            return f"{prefix}{line.function_name}({args})"
        return f"{prefix}{line.variable} = {line.function_name}({args})"
    if isinstance(line, AliasLine):
        prefix = "static " if line.static else ""
        if line.source_index is not None:
            return f"{prefix}{line.variable} = {line.source_name}[{line.source_index}]"
        return f"{prefix}{line.variable} = {line.source_name}"
    if isinstance(line, ForLine):
        body = _format_line(line.body)
        prefix = "static " if line.static else ""
        return f"{prefix}{line.variable} = for {line.item_name} in {line.list_name}: {body}"
    if isinstance(line, ReturnLine):
        return f"return {line.variable}"
    return repr(line)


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


def _merge_branch_sources(branches: list) -> list:
    seen: set[str] = set()
    out: list = []
    for branch in branches:
        if branch.status != "ok":
            continue
        for src in branch.sources:
            if src.source_id in seen:
                continue
            seen.add(src.source_id)
            out.append(src)
    return out
