from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Union

from .assignment import AssignmentChecker
from .ast_nodes import (
    AliasLine,
    Arg,
    AssertLine,
    ForLine,
    Line,
    PrimitiveLine,
    ReturnLine,
    SubLine,
)
from .binding import bind_scalar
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


class UnproductiveStreak(InterpreterError):
    """Raised when the LLM produces N unproductive turns in a row — a
    "turn" being unproductive when the codegen exhausted parse-error
    retries (no parseable code) OR returned a program containing only
    comments and no executable lines. Unproductive turns don't burn the
    main `call_count` budget, but a streak of them means the LLM is
    stuck and the scope should bail out so the parent can pivot."""


@dataclass
class InterpreterConfig:
    # Default per-scope turn budget, applied when no per-depth override
    # exists. See `calls_for(depth)`.
    max_calls: int = 30
    # Per-depth turn budget. Keys are INTERPRETER depths (1 = d=0
    # Decomposer's scope, 3 = d=2 Executor's scope). Missing keys fall
    # back to `max_calls`. Example:
    #     max_calls_per_depth={1: 10, 2: 15, 3: 20}
    max_calls_per_depth: dict[int, int] = field(default_factory=dict)
    # Default cap on the number of DSQL statements one turn may emit
    # (comments don't count). 0 / None = unbounded. Per-depth override
    # below; this is the fallback.
    max_lines_per_turn: int = 0
    # Per-depth statement cap, same key convention as max_calls_per_depth.
    max_lines_per_turn_per_depth: dict[int, int] = field(default_factory=dict)
    # Depth budget. Depth 0 is the interpreter's synthetic root (no
    # LLM turn). The LLM gets up to 3 layered roles at depths 1 → 3:
    #   1 — d=0 Decomposer:    LLM entry; plan + dispatch hops, math
    #                          via `python`. Spawns `sub` to the
    #                          Executor.
    #   2 — d=1 Executor:      JOINT-FIRST. Tries to answer the sub
    #                          goal from a single index/ranking/table
    #                          source in one pass. Falls back to
    #                          `sub` / `for_loop` fan-out when the
    #                          joint path fails — those children land
    #                          at the Sub-Executor below.
    #   3 — d=2 Sub-Executor:  leaf — drives primitives (web_search,
    #                          fetch, sem_extract, ...) and returns.
    #                          Cannot `sub`. `max_depth=3` blocks
    #                          `sub` here.
    max_depth: int = 3
    # Per-scope cap on how many `sub` statements one scope may spawn.
    # Keys are INTERPRETER depths (the depth of the scope DOING the
    # spawning). Missing keys = unlimited (subject only to `max_depth`
    # and `max_calls_per_depth`). `max_depth=3` already prevents the
    # d=2 Sub-Executor from spawning at all, so meaningful caps live
    # at depths 1 (Decomposer) and 2 (Executor) — e.g. set
    # `max_child_subs_per_depth={1: 6, 2: 6}` to cap each at 6 siblings.
    max_child_subs_per_depth: dict[int, int] = field(default_factory=dict)
    max_consecutive_repeat_failures: int = 2
    # Cap on consecutive UNPRODUCTIVE turns — turns where the codegen
    # exhausted its parse-error retries OR the LLM emitted only comments
    # and no executable lines. Unproductive turns don't count against
    # `call_count`, but a streak this long means the LLM is stuck and
    # the scope bails out via `UnproductiveStreak` so the parent can
    # pivot. Default 3 leaves room for a thinking turn between two
    # productive ones without burning out the scope.
    max_consecutive_unproductive_turns: int = 3
    # Inside-scope history rendering: the last N non-comment entries
    # show their `content_summary` output; older successful entries
    # show CODE ONLY (drops search snippets, fetched bodies, exec
    # stdout, etc. that are stale for planning the next turn).
    # Failed entries ALWAYS show their error regardless of position
    # — so the LLM can still learn from past mistakes. Set to None /
    # 0 to disable the window (every successful entry shows output).
    history_verbose_window: int | None = 3

    def calls_for(self, depth: int) -> int:
        """Turn budget at this scope depth. Per-depth overrides win;
        otherwise fall back to `max_calls`."""
        return self.max_calls_per_depth.get(depth, self.max_calls)

    def lines_for(self, depth: int) -> int:
        """Per-turn statement cap at this scope depth. 0 means
        unbounded. Per-depth overrides win; otherwise fall back to
        `max_lines_per_turn`."""
        return self.max_lines_per_turn_per_depth.get(depth, self.max_lines_per_turn)


@dataclass
class _GraphEdge:
    """One edge in a scope's variable dependency graph.

    Represents a single successful binding `output = <call>(...)` and
    records WHICH variables that call read (`inputs`) so a backward walk
    can reconstruct the pipeline.
    """

    output: str
    inputs: list[str]
    line_repr: str
    step: int


class VariableGraph:
    """Per-scope DAG: producer[var] is the edge that bound `var`.

    Only successful assignments are recorded (the assignment checker
    must have passed). Static-pool reads count as input edges — the
    backward walk simply terminates at any input that has no producer
    in this scope (e.g. a static-pool var produced by a sibling).

    `pipeline_for(var)` reports ONLY the LOCAL execution trace of this
    scope — the lines that this scope itself ran to bind `var` (and
    transitively its inputs). Code that ran inside a child `sub` scope
    is NOT inlined here; it lives on the returned value's
    `Entity.pipeline`, accessible directly on the binding. This keeps
    each scope's pipeline tied to what THAT scope did, not what
    happened across the boundary.
    """

    def __init__(self) -> None:
        self.producer: dict[str, _GraphEdge] = {}

    def record(
        self,
        output: str,
        inputs: list[str],
        line_repr: str,
        step: int,
    ) -> None:
        if not output:
            return
        self.producer[output] = _GraphEdge(
            output=output,
            inputs=inputs,
            line_repr=line_repr,
            step=step,
        )

    def pipeline_for(self, var: str) -> list[str]:
        """Walk back from `var`, collect every reachable edge, emit in
        execution order. Local code only — sub edges contribute their
        own `sub "..."` line, not the child's internals."""
        seen: set[str] = set()
        edges: list[_GraphEdge] = []
        stack = [var]
        while stack:
            v = stack.pop()
            if v in seen or v not in self.producer:
                continue
            seen.add(v)
            edge = self.producer[v]
            edges.append(edge)
            for inp in edge.inputs:
                if inp not in seen:
                    stack.append(inp)
        edges.sort(key=lambda e: e.step)
        return [edge.line_repr for edge in edges]


@dataclass
class HistoryEntry:
    step: int
    line_repr: str
    success: bool
    content_summary: str = ""
    error: str = ""
    warning: str = ""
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

    def as_text(self, keep_verbose: int | None = None) -> str:
        """Render this scope's history for the LLM running INSIDE this
        scope. Code lines for every successful entry; the LAST
        `keep_verbose` non-comment entries also show their output.
        Failed entries always show their error so the LLM can learn
        from past mistakes. `keep_verbose=None` (or 0) shows output
        for every successful entry.
        """
        return self._render_entries(
            self.entries, indent=0, compressed=False, verbose_window=keep_verbose
        )

    def older_text(self, keep_verbose: int | None = None) -> str:
        """Render every entry EXCEPT those from the most recent turn,
        for the LLM running INSIDE this scope. The most recent turn is
        rendered separately by `previous_turn_text` so the prompt can
        split it into its own section. The `keep_verbose` window
        applies GLOBALLY across the full history — older entries
        outside the last-N window show code only.
        """
        if not self.entries:
            return ""
        last_turn = self.entries[-1].turn
        older = [e for e in self.entries if e.turn != last_turn]
        return self._render_entries(
            older, indent=0, compressed=False, verbose_window=keep_verbose
        )

    def previous_turn_text(self, keep_verbose: int | None = None) -> str:
        """Render only the entries from the most recent turn for the
        LLM running INSIDE this scope. The `keep_verbose` window
        applies GLOBALLY across the full history — entries outside
        the last-N window show code only, even within the most recent
        turn (uncommon, but possible if a single turn emits more than
        N statements)."""
        if not self.entries:
            return ""
        last_turn = self.entries[-1].turn
        latest = [e for e in self.entries if e.turn == last_turn]
        return self._render_entries(
            latest, indent=0, compressed=False, verbose_window=keep_verbose
        )

    def lines_only_text(self) -> str:
        """One-line-per-entry header view of SUCCEEDED entries only:
        `[step] (status) line_repr`.

        Strips content_summary, error / warning bodies, and any attached
        child histories. Used to give a CHILD scope visibility into what
        its parent has executed so far — a cross-scope view, so failed
        entries drop entirely (the child sees what the parent landed,
        not what the parent fumbled). Doesn't leak the parent's
        actual values, fetched content, or extracted answers. The child
        sees what the parent landed; nothing more.
        """
        out: list[str] = []
        for e in self.entries:
            if not e.success:
                continue  # cross-scope view: succeeded entries only
            status = "WARN" if e.warning else "OK"
            out.append(f"[{e.step}] ({status}) {e.line_repr}")
        return "\n".join(out)

    def _render(self, indent: int, compressed: bool = False) -> str:
        return self._render_entries(self.entries, indent=indent, compressed=compressed)

    def _render_entries(
        self,
        entries: list[HistoryEntry],
        indent: int,
        compressed: bool = False,
        verbose_window: int | None = None,
    ) -> str:
        """Render a scope's history for the LLM prompt.

        Two views, controlled by `compressed`:

        Inside-scope view (`compressed=False`): every successful entry
        shows its CODE; the last `verbose_window` non-comment entries
        of the FULL history additionally show their `content_summary`
        (so recent action context survives, but older snippets /
        fetched bodies / exec stdout drop). Failed entries always show
        their error regardless of window position — past mistakes
        remain visible so the LLM can pivot. `verbose_window=None`
        (or 0) shows output for every successful entry.

        Cross-scope view (`compressed=True`): only succeeded entries
        render, and only the code (`line_repr`). Content summaries are
        dropped, EXCEPT for sub lines whose `content_summary` is the
        return-value printout (e.g. `→ "Andrew Jackson Jihad"`) —
        that's the value the parent cares about. Nested child
        histories within a child render with the same compressed view
        all the way down.
        """
        pad = "  " * indent
        out: list[str] = []
        # The verbose-window threshold is computed against the FULL
        # history (`self.entries`), not the slice passed in — so a
        # caller rendering only "older turns" or only "the most recent
        # turn" still sees a globally-consistent view of which entries
        # are recent enough to keep their output.
        if compressed or verbose_window is None or verbose_window <= 0:
            window_threshold = 0  # 0 = no threshold, all in-window
        else:
            window_threshold = max(0, len(self.entries) - verbose_window)
        for e in entries:
            # Cross-scope view drops failed entries entirely — the
            # parent only needs to see what the child landed.
            if compressed and not e.success:
                continue
            if e.warning and e.success:
                status = "WARN"
            elif e.success:
                status = "OK"
            else:
                status = "FAIL"
            out.append(f"{pad}[{e.step}] ({status}) {e.line_repr}")
            if not compressed:
                # Inside-scope:
                # - Failed entries always show their error.
                # - Successful entries show output ONLY if they're in
                #   the verbose window (the last N entries globally).
                if not e.success and e.error:
                    body = e.error
                elif e.success and e.step > window_threshold and e.content_summary:
                    body = e.content_summary
                else:
                    body = ""
                if body:
                    for line in body.splitlines():
                        out.append(f"{pad}    {line}")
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
    # Counts `sub` statements this scope has spawned (whether they
    # succeeded or failed). Enforced against
    # `InterpreterConfig.max_child_subs_per_depth[scope.depth]` in
    # `_execute_sub`. Failed spawns still consume the budget — otherwise
    # the LLM could hammer the budget by retrying bad goals.
    child_sub_count: int = 0
    last_failed_line: str = ""
    consecutive_repeat_failures: int = 0
    # Repeat-error tracker: distinct from `last_failed_line`, which
    # keys on the LINE repr. This keys on the ERROR MESSAGE itself —
    # so when the LLM emits a different line that produces the SAME
    # error twice (e.g. two different `fetch(...)` calls both returning
    # 403), the next codegen prompt gets a high-visibility warning.
    last_error: str = ""
    consecutive_same_error: int = 0
    # Tracks consecutive turns where the LLM either failed to produce
    # parseable code (codegen raised) or emitted only comments. Reset to
    # 0 the moment the scope sees a productive turn. Capped by
    # `InterpreterConfig.max_consecutive_unproductive_turns` —
    # `_run_scope` raises `UnproductiveStreak` when it crosses.
    consecutive_unproductive: int = 0
    # Snapshot of the parent scope's history (line headers only — no
    # values, errors, or attached child histories) at the moment THIS
    # scope was spawned. Empty for the root LLM scope. Surfaced to the
    # child's prompt so it knows what the parent has already tried,
    # without leaking the parent's bound values.
    parent_history_lines: str = ""
    # Persistent Python kernel for this scope. Lazily spawned on the
    # first `python(...)` call; killed in `_run_scope`'s finally
    # block. Sub-scopes get their OWN kernel (no sharing) so child
    # scopes can't see / mutate the parent's Python state. Typed as
    # `Any` to avoid a forward reference cycle with `primitives.py`.
    python_kernel: Any = None
    # Per-scope variable dependency graph. Successful bindings register
    # edges (output, inputs, line_repr); on `return <var>` the scope's
    # pipeline_for(var) is computed and shipped across the sub boundary
    # so the parent can inline the child's code path.
    var_graph: VariableGraph = field(default_factory=VariableGraph)


@dataclass
class ExecutionTrace:
    # Joined-scalar view of the returned value. Always an Entity — list
    # bindings collapse here to a comma-joined scalar so downstream readers
    # (run loop, sinks, tests asserting `trace.answer.value`) keep working.
    answer: Entity
    # Shape-preserving view of the returned value. `Entity` for scalar
    # returns, `list[Entity]` for list returns. The parent's `_execute_sub`
    # always reads this so whatever shape the child returned flows
    # through the sub boundary intact (the runtime tracks list-vs-scalar
    # implicitly).
    binding: Entity | list[Entity]
    history: ExecutionHistory
    symbol_table: SymbolTable
    # The scope hit `return` with no argument — forfeit. The parent's
    # `_execute_sub` treats this as a sub failure (distinct from a child
    # that returned UNKNOWN), so the parent can pivot rather than wire
    # an empty answer into downstream work.
    forfeited: bool = False
    # The flat DSQL pipeline (line reprs) that produced the returned
    # variable, walked back through the scope's `var_graph`. Empty for
    # the root run and for forfeit traces. The parent's `_execute_sub`
    # ships this in `ExecutionResult.child_pipeline` and the parent
    # records it as the new edge's `sub_pipeline`.
    pipeline: list[str] = field(default_factory=list)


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
        # Per-source UNKNOWN counter. Keyed by the text variable's
        # `source_ids` (frozenset) — NOT by (question, source). So a
        # source that produced UNKNOWN three times across DIFFERENT
        # questions trips the same guard as three repeats of one
        # question. The signal we want to catch is "this source doesn't
        # carry the answer the agent is looking for," which holds
        # regardless of how the question is phrased.
        self._unknown_extract_counts: dict[frozenset[str], int] = {}
        self._max_unknown_per_source = 3
        # Judge-internal verification cache. Keyed by (scope.goal,
        # value_text). Once the return-judge accepts an answer for a
        # given goal, future returns with the same (goal, answer) pair
        # auto-pass without spending another LLM call. Persists across
        # all scopes in a single run; discarded when the Interpreter
        # itself is garbage-collected. The agent has no view into this.
        self._verified_answers: set[tuple[str, str]] = set()
        self.assignment_checker = AssignmentChecker(primitives.llm)
        # Share the sink with the code generator so it can emit the
        # rendered prompt before every LLM call. Test fixtures that
        # don't implement `set_sink` (e.g. `_ScriptedGen`) are skipped.
        if hasattr(code_gen, "set_sink"):
            code_gen.set_sink(self.sink)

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
            except (MaxCallsExceeded, RepeatedFailure, UnproductiveStreak) as e:
                # The LLM scope failed terminally (max_calls hit, a
                # nested sub bubbled up RepeatedFailure, or the LLM got
                # stuck producing parse errors / comments-only). Synthesize
                # an empty trace carrying the partial history so the agent
                # still surfaces SOMETHING instead of crashing.
                self.sink.emit(
                    LogEvent(
                        kind="run_aborted",
                        depth=0,
                        data={"reason": str(e), "kind": type(e).__name__},
                    )
                )
                empty = Entity(value="", sources=[])
                trace = ExecutionTrace(
                    answer=empty,
                    binding=empty,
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
                cap = self.config.calls_for(scope.depth)
                if scope.call_count >= cap:
                    self.sink.emit(
                        LogEvent(
                            kind="scope_fail",
                            depth=scope.depth,
                            data={"reason": "max_calls exceeded"},
                        )
                    )
                    raise MaxCallsExceeded(
                        f"scope at depth {scope.depth} exceeded max_calls={cap}"
                    )

                try:
                    output = self.gen.generate(self._build_context(scope))
                except CodeGenerationError as e:
                    # Parse-error retries exhausted — UNPRODUCTIVE turn:
                    # don't burn the budget, but track the streak so a
                    # genuinely-stuck LLM can't loop forever.
                    self._note_unproductive_turn(scope)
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

                if not output.lines:
                    # Comments-only — ALLOWED, but UNPRODUCTIVE: the
                    # turn is a pure thought, no executable work, so
                    # `call_count` stays put. Surface it in the trace
                    # via `[turn]` so the comment shows in the log.
                    self._note_unproductive_turn(scope)
                    self._emit_turn(scope, output)
                    self.sink.emit(
                        LogEvent(
                            kind="thought_turn",
                            depth=scope.depth,
                            data={"code": output.code},
                        )
                    )
                    continue

                # Productive turn — reset the streak and tick the budget.
                scope.consecutive_unproductive = 0
                scope.call_count += 1
                self._emit_turn(scope, output)

                trace = self._run_lines(scope, output.lines)
                if trace is not None:
                    return trace
        finally:
            # Kill the scope's persistent Python kernel (if one was
            # spawned by a `python(...)` call). Sub-scopes get fresh
            # kernels, so we never want this process to outlive the
            # scope it was created for. Idempotent — `close()` no-ops
            # if the kernel is already dead.
            if scope.python_kernel is not None:
                try:
                    scope.python_kernel.close()
                except Exception:  # noqa: BLE001
                    pass  # teardown is best-effort
                scope.python_kernel = None
            self.call_stack.pop()

    def _run_lines(self, scope: Scope, lines: list[Line]) -> ExecutionTrace | None:
        for line in lines:
            if isinstance(line, ReturnLine):
                self.sink.emit(
                    LogEvent(
                        kind="exec",
                        depth=scope.depth,
                        data={"line": _format_line(line)},
                    )
                )
                trace = self._finalize(line, scope)
                if trace is None:
                    # Implicit return-judge rejected the answer. The
                    # failure is already in history; loop back so the
                    # LLM can pivot on the next turn (the variable is
                    # still bound for re-use).
                    return None
                self.sink.emit(
                    LogEvent(
                        kind="scope_exit",
                        depth=scope.depth,
                        data={"preview": _preview(trace.answer)},
                    )
                )
                return trace

            if isinstance(line, AssertLine):
                # Standalone `assert(...)` — evaluate the predicate but
                # NEVER touch the symbol table. A failed assert records
                # a (FAIL) entry; a passed assert records a (OK) entry.
                # The previously-bound variable referenced by the
                # predicate stays available for the next turn either
                # way, so the LLM can pivot on a wrong-format binding
                # (e.g. wrap a scalar in a list) without re-fetching.
                self.sink.emit(
                    LogEvent(
                        kind="exec",
                        depth=scope.depth,
                        data={"line": _format_line(line)},
                    )
                )
                outcome = self._execute_assert(line, scope)
                self.sink.emit(
                    LogEvent(
                        kind="assert",
                        depth=scope.depth,
                        data={
                            "passed": outcome.passed,
                            "assert_kind": line.kind,
                            "expression": line.expression,
                            "reason": outcome.reason,
                        },
                    )
                )
                if outcome.passed:
                    scope.history.record(
                        line,
                        ExecutionResult(
                            success=True, content_summary=outcome.reason or "ok"
                        ),
                        turn=scope.call_count,
                    )
                    scope.last_failed_line = ""
                    scope.consecutive_repeat_failures = 0
                    scope.last_error = ""
                    scope.consecutive_same_error = 0
                    continue
                scope.history.record_failure(
                    line, outcome.reason, turn=scope.call_count
                )
                self._note_repeat_failure(scope, line)
                self._note_error(scope, outcome.reason)
                return None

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
                err_text = result.error or "unknown error"
                scope.history.record_failure(line, err_text, turn=scope.call_count)
                self._note_repeat_failure(scope, line)
                self._note_error(scope, err_text)
                return None

            binding = result.value
            assignment_outcome = self.assignment_checker.check(line, binding)
            if assignment_outcome.binding is not None:
                binding = assignment_outcome.binding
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
                self._note_repeat_failure(scope, line)
                self._note_error(scope, assignment_outcome.error)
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

            # Successful line — clear the repeat-failure and
            # repeat-error trackers.
            scope.last_failed_line = ""
            scope.consecutive_repeat_failures = 0
            scope.last_error = ""
            scope.consecutive_same_error = 0

            # Record the variable-graph edge BEFORE history. Successful
            # bindings only — failed lines never produce edges. Sub
            # edges record their LOCAL line repr; the child's pipeline
            # is INTENTIONALLY NOT surfaced to the parent — the only
            # things crossing the sub boundary are the value, its
            # provenance, and a one-line summary.
            scope.var_graph.record(
                output=line.variable,
                inputs=_input_vars(line),
                line_repr=_format_line(line),
                step=len(scope.history.entries) + 1,
            )

            scope.history.record(line, result, turn=scope.call_count)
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

    def _note_unproductive_turn(self, scope: Scope) -> None:
        """Track consecutive unproductive turns (parse failure exhausted
        OR comments-only). Raises `UnproductiveStreak` once the streak
        crosses `max_consecutive_unproductive_turns`.

        Called only after the unproductive event has been recorded /
        emitted by the caller — this method is just bookkeeping and
        the bail-out trigger.
        """
        scope.consecutive_unproductive += 1
        cap = self.config.max_consecutive_unproductive_turns
        if scope.consecutive_unproductive >= cap:
            self.sink.emit(
                LogEvent(
                    kind="scope_fail",
                    depth=scope.depth,
                    data={
                        "reason": (
                            f"unproductive streak: {scope.consecutive_unproductive} "
                            f"turns in a row produced no executable code "
                            f"(parse failures or comments-only)"
                        )
                    },
                )
            )
            raise UnproductiveStreak(
                f"scope at depth {scope.depth} stalled — "
                f"{scope.consecutive_unproductive} consecutive unproductive "
                f"turns (cap={cap})"
            )

    def _note_error(self, scope: Scope, error: str) -> None:
        """Track consecutive identical error messages on this scope.

        When the same exact error string fires twice or more in a row
        — regardless of which line caused it — the next codegen prompt
        will surface a high-visibility warning telling the LLM to stop
        retrying minor variations and try a different approach
        altogether. Reset to zero on any success."""
        normalized = (error or "").strip()
        if not normalized:
            return
        if normalized == scope.last_error:
            scope.consecutive_same_error += 1
        else:
            scope.last_error = normalized
            scope.consecutive_same_error = 1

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
        ancestor_budgets = [
            (s.call_count, self.config.calls_for(s.depth)) for s in self.call_stack[:-1]
        ]
        root = self.call_stack[0].goal if self.call_stack else scope.goal
        warning = self._format_repeated_error_warning(scope)
        return GenerationContext(
            goal=scope.goal,
            variables=scope.symbol_table.snapshot(),
            variable_sources=scope.symbol_table.sources_snapshot(),
            depth=scope.depth,
            history_text=scope.history.older_text(
                keep_verbose=self.config.history_verbose_window
            ),
            previous_turn_text=scope.history.previous_turn_text(
                keep_verbose=self.config.history_verbose_window
            ),
            root_question=root,
            ancestor_goals=ancestors,
            ancestor_turn_budgets=ancestor_budgets,
            turn_count=scope.call_count,
            turn_cap=self.config.calls_for(scope.depth),
            parent_history_lines=scope.parent_history_lines,
            max_depth=self.config.max_depth,
            max_lines_per_turn=self.config.lines_for(scope.depth),
            static_pool=self.static_pool.snapshot(),
            repeated_error_warning=warning,
            local_wiki_mode=self.primitives.is_local_wiki(),
        )

    def _format_repeated_error_warning(self, scope: Scope) -> str | None:
        """Build the high-visibility banner the codegen prompt shows when
        the same error has fired twice or more in a row at this scope.
        Returns None when there's no streak."""
        if scope.consecutive_same_error < 2:
            return None
        return (
            f"=== ⚠ REPEATED ERROR — TRY SOMETHING DIFFERENT ===\n"
            f"This exact error has fired {scope.consecutive_same_error} "
            f"turns in a row:\n"
            f"  {scope.last_error}\n\n"
            f"Don't retry the same approach with cosmetic tweaks. Pick a "
            f"DIFFERENT primitive, a DIFFERENT source / URL, a DIFFERENT "
            f"decomposition, or `return` (or bare `return` to forfeit) "
            f"and let the parent re-plan."
        )

    def _emit_turn(self, scope: Scope, output: GenerationOutput) -> None:
        self.sink.emit(
            LogEvent(
                kind="turn",
                depth=scope.depth,
                data={
                    "call_num": scope.call_count,
                    "max_calls": self.config.calls_for(scope.depth),
                    "code": output.code,
                },
            )
        )

    def _execute_line(self, line: Line, scope: Scope) -> ExecutionResult:
        if isinstance(line, SubLine):
            return self._execute_sub(line, scope)
        if isinstance(line, PrimitiveLine):
            return self._execute_primitive(line, scope)
        if isinstance(line, AliasLine):
            return self._execute_alias(line, scope)
        if isinstance(line, ForLine):
            return self._execute_for(line, scope)
        return ExecutionResult(success=False, error=f"unsupported line: {line!r}")

    def _execute_for(self, line: ForLine, scope: Scope) -> ExecutionResult:
        """Iterate `line.list_name` (a list-typed binding), executing
        `line.body` once per item with `line.item_name` bound to the
        current element. Successful per-iteration results are
        collected into a list-typed binding for `line.variable`.

        Loop semantics:
          - Each iteration runs the body in the current scope's
            symbol table; the loop variable is bound BEFORE the body
            runs and restored / removed AFTER (so the loop doesn't
            leak its iteration var beyond the for-line).
          - Failed iterations are SKIPPED (the for-line records its
            own success based on whether ANY iteration produced a
            result).
          - When every iteration fails, the for-line fails too — the
            error message lists how many iterations were attempted.
        """
        binding = scope.symbol_table.lookup(line.list_name)
        if binding is None:
            binding = self.static_pool.lookup(line.list_name)
        if binding is None:
            return ExecutionResult(
                success=False,
                error=(
                    f"for: {line.list_name!r} is not bound — declare it "
                    f"first via a primitive that returns a list (e.g. "
                    f"`urls = web_search(...)`)."
                ),
            )
        if not isinstance(binding, list):
            return ExecutionResult(
                success=False,
                error=(
                    f"for: {line.list_name!r} is a scalar, not a list. "
                    f"`for` only iterates list-valued bindings — re-bind "
                    f"the source from a list-producing call (e.g. "
                    f"`web_search`, `list(...)`)."
                ),
            )
        if not binding:
            return ExecutionResult(
                success=False,
                error=f"for: {line.list_name!r} is an empty list",
            )

        had_prior = scope.symbol_table.is_bound(line.item_name)
        prior = scope.symbol_table.lookup(line.item_name) if had_prior else None

        # Per-loop iteration cache, keyed on the loop variable's
        # `.value`. If two items have the same value (e.g. duplicates
        # in the iterable, or the agent built `list(a, a)` accidentally),
        # the second iteration short-circuits to the cached result
        # without re-running the body. Successes and failures are both
        # cached so a failure replays as a failure too.
        iter_cache: dict[str, ExecutionResult] = {}

        # Cross-iteration hint: the body's local pipeline from the
        # MOST RECENT successful iteration, plus the item value that
        # produced it. The next iteration with a `sub` body sees this
        # appended to its goal so it can copy the retrieval pattern
        # (concrete URLs / queries / extraction questions) instead of
        # re-deriving from scratch. Only applies to `sub` bodies —
        # primitive bodies don't have goals.
        prev_pipeline: list[str] = []
        prev_item_value: str = ""

        results: list[Entity] = []
        failures: list[str] = []
        try:
            for i, item_entity in enumerate(binding):
                scope.symbol_table.bind(line.item_name, item_entity)
                cache_key = item_entity.value
                cached = iter_cache.get(cache_key)
                if cached is not None:
                    result = cached
                    cached_summary = (
                        f"[cached] {result.content_summary or ''}".rstrip()
                        + f"\n   (replayed iter for {line.item_name}={_preview(item_entity)})"
                    )
                    result = ExecutionResult(
                        success=result.success,
                        value=result.value,
                        error=result.error,
                        warning=result.warning,
                        content_summary=cached_summary if result.success else result.content_summary,
                    )
                else:
                    body_to_run = self._maybe_inject_iter_hint(
                        line.body, prev_pipeline, prev_item_value
                    )
                    result = self._execute_line(body_to_run, scope)
                    iter_cache[cache_key] = result
                    if (
                        result.success
                        and isinstance(line.body, SubLine)
                        and result.child_pipeline
                    ):
                        # Capture this iteration's body pipeline for
                        # the NEXT iteration's hint. Failed iterations
                        # leave the prior hint in place — better to
                        # propagate the last KNOWN-GOOD pattern than
                        # to forget it after a hiccup.
                        prev_pipeline = list(result.child_pipeline)
                        prev_item_value = item_entity.value
                self.sink.emit(
                    LogEvent(
                        kind="for_iter",
                        depth=scope.depth,
                        data={
                            "index": i,
                            "total": len(binding),
                            "item_name": line.item_name,
                            "item": _preview(item_entity),
                            "success": result.success,
                            "summary": result.content_summary or "",
                            "error": result.error or "",
                            "cached": cached is not None,
                        },
                    )
                )
                if result.success and isinstance(result.value, Entity):
                    results.append(result.value)
                elif result.success and isinstance(result.value, list):
                    # A list-valued body result is flattened — but
                    # that breaks positional alignment with the input.
                    # Bodies that fan out lists are rare; if needed,
                    # reconsider this branch.
                    results.extend(result.value)
                else:
                    # Push an UNKNOWN sentinel so the OUTPUT list stays
                    # positionally aligned with the input list — the
                    # Nth output corresponds to the Nth input even
                    # when iteration N failed. Downstream code can use
                    # `is_unknown(item.value)` to skip / inspect failed
                    # slots.
                    results.append(Entity(value="UNKNOWN", sources=[]))
                    failures.append(result.error or "unknown")
        finally:
            if had_prior and prior is not None:
                scope.symbol_table.bind(line.item_name, prior)
            else:
                scope.symbol_table._bindings.pop(line.item_name, None)

        # `results` is positionally aligned with `binding` (UNKNOWN
        # sentinels fill failed slots), so it's never empty here. The
        # all-failed case is detected via `failures` length.
        if len(failures) == len(binding):
            return ExecutionResult(
                success=False,
                error=(
                    f"for: all {len(binding)} iterations failed. First "
                    f"error: {failures[0] if failures else 'unknown'}"
                ),
            )
        successes = len(results) - len(failures)
        summary = (
            f"for {line.item_name} in {line.list_name}: "
            f"{successes} succeeded, {len(failures)} failed"
        )
        return ExecutionResult(success=True, value=results, content_summary=summary)

    @staticmethod
    def _maybe_inject_iter_hint(
        body: Line, prev_pipeline: list[str], prev_item_value: str
    ) -> Line:
        """If `body` is a `sub` and the previous iteration captured a
        successful pipeline, return a copy of the SubLine whose `.goal`
        has a short hint appended pointing at the prior iteration's
        code. Otherwise return `body` unchanged.

        The hint is concrete (the actual pipeline lines, with values
        substituted for the prior item) — cheap models do better with
        "last time we ran <code>" than with abstract advice."""
        if not prev_pipeline or not isinstance(body, SubLine):
            return body
        hint_lines = "\n".join(f"  {ln}" for ln in prev_pipeline)
        prev_label = _preview(Entity(value=prev_item_value)) if prev_item_value else ""
        header = (
            f"=== HINT FROM A PRIOR ITERATION (item={prev_label!r}) ==="
            if prev_label
            else "=== HINT FROM A PRIOR ITERATION ==="
        )
        suffix = (
            f"\n\n{header}\n"
            "A previous iteration of this loop succeeded with this code:\n"
            f"{hint_lines}\n"
            "Reuse the same retrieval pattern (queries, sources, "
            "extraction question) for the current item if it fits."
        )
        return replace(body, goal=body.goal + suffix)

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

    def _execute_sub(self, line: SubLine, scope: Scope) -> ExecutionResult:
        if not line.goal:
            return ExecutionResult(success=False, error="sub: empty goal")
        if scope.depth >= self.config.max_depth:
            return ExecutionResult(
                success=False, error=f"max_depth={self.config.max_depth} reached"
            )
        child_sub_cap = self.config.max_child_subs_per_depth.get(scope.depth)
        if child_sub_cap is not None and scope.child_sub_count >= child_sub_cap:
            return ExecutionResult(
                success=False,
                error=(
                    f"sub: this scope has already spawned {child_sub_cap} child "
                    f"sub(s) — its budget is exhausted. Inline the remaining "
                    f"work with primitives (web_search / fetch / sem_extract) "
                    f"and return."
                ),
            )
        scope.child_sub_count += 1
        instruction = self._substitute_with_static(line.goal, scope)
        # Child scopes start with an EMPTY symbol table — they cannot
        # see or reference any of the parent's bindings by name. The
        # ONLY way a parent value enters the child is via `${var}`
        # substitution INTO THE CHILD'S GOAL: the substitution is done
        # against the parent's symbol table (`_substitute_with_static`
        # above) before the child is spawned, so the child sees the
        # value inlined as text in its own goal but has no handle on
        # the parent's variable.
        #
        # The child still sees a line-headers-only snapshot of the
        # parent's history (no values, no fetched content, no child
        # histories) — enough to know what the parent has tried.
        child = Scope(
            goal=instruction,
            symbol_table=SymbolTable(),
            history=ExecutionHistory(),
            depth=scope.depth + 1,
            name=f"{scope.name}/{line.variable}",
            parent_history_lines=scope.history.lines_only_text(),
        )
        try:
            child_trace = self._run_scope(child)
        except MaxCallsExceeded as e:
            return ExecutionResult(
                success=False,
                error=f"sub exhausted max_calls: {e}",
            )
        except RepeatedFailure as e:
            return ExecutionResult(
                success=False,
                error=f"sub aborted: {e}",
            )
        except UnproductiveStreak as e:
            return ExecutionResult(
                success=False,
                error=f"sub stalled: {e}",
            )
        # Forfeit: child hit bare `return`, judging the task unsolvable.
        # Surface to the parent as a sub failure so it can pivot rather
        # than wire an empty answer into downstream work.
        if child_trace.forfeited:
            return ExecutionResult(
                success=False,
                error=f"sub forfeited (returned no answer) for: {instruction}",
            )
        # Hand the parent whatever shape the child actually returned —
        # the runtime tracks list-vs-scalar implicitly, so use the
        # shape-preserving `binding` unconditionally. Downstream
        # primitives / assertions can inspect the value to decide what
        # to do (index, iterate, fan out, etc.).
        result_value: Entity | list[Entity] = child_trace.binding
        if isinstance(result_value, Entity) and is_unknown(result_value.value):
            return ExecutionResult(
                success=False,
                error=f"sub returned UNKNOWN for: {instruction}",
            )
        if isinstance(result_value, list):
            preview = ", ".join(_preview(e) for e in result_value[:3])
            count = f"[{len(result_value)}] "
            summary = f"→ {count}{preview}"
        else:
            summary = f'→ "{_preview(result_value)}"'
        # Boundary: only the value + its provenance + a one-line
        # summary cross to the PARENT. The child's pipeline still
        # rides on `child_pipeline` for INTERNAL use by the runtime
        # (specifically: the for-loop iteration mechanism reads it
        # to surface a "prior iteration succeeded with this code"
        # hint into the next iteration's goal). It is NOT applied to
        # `Entity.pipeline` and is NOT visible to the parent's
        # codegen prompt or return-judge — the only consumer is the
        # for-loop wiring inside `_execute_for`.
        return ExecutionResult(
            success=True,
            value=result_value,
            content_summary=summary,
            child_pipeline=list(child_trace.pipeline),
        )

    def _execute_list_primitive(
        self, line: PrimitiveLine, scope: Scope
    ) -> ExecutionResult:
        """`var = list(a, b, xs[0], ...)` — bundle bound scalars into a list.

        Same shape as the old `[a, b, ...]` literal: every arg must be a
        bound variable reference (`ref`) or indexed list ref (`index`).
        String / int literals are rejected so each element carries
        provenance into the resulting list.
        """
        if not line.args:
            return ExecutionResult(
                success=False,
                error="list: at least one bound variable is required — "
                "`list()` with no args is not allowed.",
            )
        items: list[Entity] = []
        for arg in line.args:
            if arg.kind not in ("ref", "index"):
                return ExecutionResult(
                    success=False,
                    error=(
                        "list: every arg must be a bound variable name "
                        f"(`a`) or an indexed list ref (`xs[0]`). Got "
                        f"{arg.kind!r} arg {arg.value!r}."
                    ),
                )
            try:
                items.append(self._resolve_scalar_arg(arg, scope.symbol_table))
            except (KeyError, IndexError, TypeError) as e:
                return ExecutionResult(success=False, error=f"list: {e}")
        preview = ", ".join(_truncate_line(e.value, 40) for e in items[:3])
        suffix = f" …(+{len(items) - 3})" if len(items) > 3 else ""
        summary = f"bundled {len(items)} items: [{preview}{suffix}]"
        return ExecutionResult(success=True, value=items, content_summary=summary)

    def _resolve_scalar_arg(self, arg: Arg, st: SymbolTable) -> Entity:
        """Like `resolve_arg` but also consults the static pool, mirroring
        the lookup logic primitives use."""
        try:
            return st.resolve_arg(arg)
        except KeyError:
            if arg.kind == "ref":
                static_binding = self.static_pool.lookup(arg.value)
                if isinstance(static_binding, Entity):
                    return static_binding
            elif arg.kind == "index":
                static_binding = self.static_pool.lookup(arg.value)
                if isinstance(static_binding, list) and arg.index is not None:
                    if 0 <= arg.index < len(static_binding):
                        return static_binding[arg.index]
            raise

    def _execute_primitive(self, line: PrimitiveLine, scope: Scope) -> ExecutionResult:
        if line.function_name == "list":
            return self._execute_list_primitive(line, scope)
        if line.function_name == "sem_filter":
            return self._execute_sem_filter(line, scope)
        if line.function_name == "python":
            return self._execute_python_or_bash(line, scope, is_bash=False)
        if line.function_name == "bash":
            return self._execute_python_or_bash(line, scope, is_bash=True)
        if line.function_name in ("fetch", "wiki_fetch"):
            # `fetch` and `wiki_fetch` both flow through the multi-source
            # path — the surface lets one call fan over a list-typed
            # binding (web URLs / wiki article items) so a downstream
            # `sem_extract` can cross-check across sources in a single
            # LLM call. The multi handler dispatches per-item via
            # `line.function_name`, so the same loop drives both
            # primitives. If it returns None (unusual arg shapes the
            # parser doesn't emit today) we fall through to the
            # single-source backend.
            multi = self._maybe_execute_multi_fetch(line, scope)
            if multi is not None:
                return multi
        if line.function_name == "sem_extract":
            err = self._check_sem_extract_args(line)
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
        if line.function_name in ("fetch", "wiki_fetch"):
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
        if line.function_name in ("fetch", "wiki_fetch") and result.success:
            self._store_fetch_cache(resolved, result)
        if line.function_name == "sem_extract":
            self._emit_sem_extract_verdict(scope, resolved, result)
            if not result.success and result.error and "UNKNOWN" in result.error:
                self._record_extraction_failure(resolved)
        return result

    def _emit_sem_extract_verdict(
        self,
        scope: Scope,
        resolved: list[Entity],
        result: ExecutionResult,
    ) -> None:
        """Emit the verbatim-check verdict for a sem_extract call.

        sem_extract requires every answer to come with a verbatim
        excerpt from the source text; that check lives inside the
        primitive (`_find_matching_source`). This event surfaces the
        verdict in the trace so the user can see when an excerpt
        passed (the answer is grounded) vs. failed (the model
        fabricated or paraphrased)."""
        question = resolved[0].value if resolved else ""
        if result.success:
            value = result.value
            if isinstance(value, list):
                excerpts = [e.sources[0].passage if e.sources else "" for e in value]
            elif value is not None and value.sources:
                excerpts = [value.sources[0].passage]
            else:
                excerpts = []
            data = {
                "passed": True,
                "reason": "verbatim excerpt(s) verified against source text",
                "question": question,
                "excerpts": excerpts,
            }
        else:
            data = {
                "passed": False,
                "reason": (result.error or "").strip(),
                "question": question,
                "excerpts": [],
            }
        self.sink.emit(
            LogEvent(kind="sem_extract_verdict", depth=scope.depth, data=data)
        )

    _MULTI_FETCH_MAX = 5
    _MULTI_FETCH_MIN = 1

    def _maybe_execute_multi_fetch(
        self, line: PrimitiveLine, scope: Scope
    ) -> ExecutionResult | None:
        """Fan `fetch(list_var, ...)` (or `wiki_fetch(list_var, ...)`)
        over each item in the list.

        Both primitives share this loop — the only per-item difference
        is which single-source backend the PrimitiveSet dispatches to
        (`_fetch` for http(s) URLs, `_wiki_fetch` for `wiki://...`).

        Surface form: `fetch(my_urls, ...)` / `wiki_fetch(my_results,
        ...)` — first arg must be a list-typed binding, an indexed
        list ref, or an inline `list(a, b, ...)`. Inline `[a, b]`
        arrays were removed; build the list with `xs = list(a, b)`
        first if you need to splice individual refs.

        Scalar bindings get wrapped in a one-item list so the loop
        runs uniformly — single-source fetches still work, just
        without cross-source corroboration.

        Partial failures are TOLERATED: a per-source error is recorded
        in the content_summary and the source is omitted from the
        concatenated body, but the call still succeeds as long as at
        least one source fetched successfully. Only when EVERY source
        fails does the call hard-fail — at that point the LLM has no
        usable content and needs to pivot.
        """
        primitive = line.function_name
        if not line.args:
            return ExecutionResult(
                success=False,
                error=f"{primitive}: missing required URL list argument",
            )
        first = line.args[0]
        items: list[Entity]
        source_label: str
        if first.kind == "ref":
            binding = scope.symbol_table.lookup(first.value)
            if binding is None:
                binding = self.static_pool.lookup(first.value)
            if binding is None:
                return ExecutionResult(
                    success=False,
                    error=(
                        f"{primitive}: {first.value!r} is not bound — pass a "
                        f"scalar URL binding, a list-valued binding, or "
                        f"an inline `list(a, b, ...)`."
                    ),
                )
            if isinstance(binding, list):
                items = binding
            else:
                # Scalar binding — fetch accepts a single URL too. Wrap
                # in a list so the multi-source loop below treats it
                # uniformly.
                items = [binding]
            source_label = repr(first.value)
        elif first.kind == "index":
            try:
                items = [self._resolve_scalar_arg(first, scope.symbol_table)]
            except (KeyError, IndexError, TypeError) as e:
                return ExecutionResult(success=False, error=f"arg resolution: {e}")
            source_label = f"{first.value}[{first.index}]"
        elif first.kind == "list_call":
            # `fetch(list(a, b, ...))` — resolve each nested ref/index
            # to a scalar Entity inline, treat the bundle as the URL
            # list. Same shape rules apply (parser already enforced
            # ref/index only). Source-tracking still works because each
            # element keeps its own provenance.
            try:
                items = [
                    self._resolve_scalar_arg(elem, scope.symbol_table)
                    for elem in (first.nested_args or [])
                ]
            except (KeyError, IndexError, TypeError) as e:
                return ExecutionResult(success=False, error=f"arg resolution: {e}")
            source_label = "inline list(...)"
        else:
            return ExecutionResult(
                success=False,
                error=(
                    f"{primitive}: first arg must be a bound URL ref (scalar "
                    f"or list), an indexed list ref (`urls[0]`), or an inline "
                    f"`list(a, b, ...)`. Got {first.kind!r}."
                ),
            )
        if len(items) < self._MULTI_FETCH_MIN:
            return ExecutionResult(
                success=False,
                error=(
                    f"{primitive}: {source_label} resolved to an empty URL "
                    f"list. At least {self._MULTI_FETCH_MIN} URL is required."
                ),
            )
        if len(items) > self._MULTI_FETCH_MAX:
            return ExecutionResult(
                success=False,
                error=(
                    f"{primitive}: {source_label} has {len(items)} items — at "
                    f"most {self._MULTI_FETCH_MAX} are allowed (more sources "
                    f"make batched sem_extract unreliable). Trim the list to "
                    f"the top {self._MULTI_FETCH_MAX} URLs."
                ),
            )
        try:
            extras = self._resolve_args(line.args[1:], scope.symbol_table)
        except (KeyError, IndexError, TypeError) as e:
            return ExecutionResult(success=False, error=f"arg resolution: {e}")

        parts: list[str] = []
        seen: set[str] = set()
        merged_sources: list = []
        per_item_summaries: list[str] = []
        total_chars = 0
        success_count = 0
        failures: list[str] = []
        # `fetch` and `wiki_fetch` share this fan-out loop — the only
        # per-item difference is which single-source backend the
        # PrimitiveSet dispatches to.
        per_item_function = line.function_name
        for i, item_entity in enumerate(items, start=1):
            per_item_args = [item_entity, *extras]
            cached = self._lookup_fetch_cache(per_item_args)
            if cached is not None:
                result = cached
            else:
                try:
                    result = self.primitives.execute(per_item_function, per_item_args)
                except PrimitiveError as e:
                    msg = f"source {i}/{len(items)}: {e}"
                    failures.append(msg)
                    per_item_summaries.append(f"[{i}] FAILED — {e}")
                    continue
                if result.success:
                    self._store_fetch_cache(per_item_args, result)
            if not result.success:
                err = result.error or "unknown error"
                failures.append(f"source {i}/{len(items)}: {err}")
                per_item_summaries.append(f"[{i}] FAILED — {err}")
                continue
            body = result.value
            if not isinstance(body, Entity):
                failures.append(
                    f"source {i}/{len(items)}: fetch returned non-scalar value"
                )
                per_item_summaries.append(
                    f"[{i}] FAILED — non-scalar fetch result (this is a bug)"
                )
                continue
            success_count += 1
            parts.append(f"--- SOURCE {i} ---\n{body.value}")
            for s in body.sources:
                if s.source_id in seen:
                    continue
                seen.add(s.source_id)
                merged_sources.append(s)
            total_chars += len(body.value)
            summary_text = (result.content_summary or "").strip()
            if cached is not None:
                # Preserve the full cached marker so callers can see
                # `[cached]` + `replayed cached fetch for <url>`.
                indented = "\n      ".join(summary_text.splitlines())
                per_item_summaries.append(f"[{i}] {indented}")
            else:
                first_line = _first_nonempty_line(summary_text)
                per_item_summaries.append(f"[{i}] {first_line}")

        if success_count == 0:
            # Every source failed — there's no usable content to bind,
            # surface the combined errors so the LLM can pivot.
            return ExecutionResult(
                success=False,
                error=(
                    f"multi-fetch: all {len(items)} sources failed.\n"
                    + "\n".join(failures)
                ),
            )

        combined = "\n\n".join(parts)
        value = Entity(value=combined, sources=merged_sources)
        header = (
            f"multi-fetch: {success_count}/{len(items)} sources succeeded, "
            f"{total_chars:,} chars total"
        )
        summary = "\n".join([header, *per_item_summaries])
        return ExecutionResult(success=True, value=value, content_summary=summary)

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
        from .primitives import _extract_first_url, _extract_first_wiki_url

        text = resolved[0].value.strip()
        # http(s) first (the dominant case); fall back to `wiki://...`
        # so `wiki_fetch` shares the cache namespace transparently.
        url = _extract_first_url(text) or _extract_first_wiki_url(text)
        if not url:
            return None
        max_chars = 0
        if len(resolved) >= 2:
            try:
                max_chars = int(str(resolved[1].value).strip())
            except (TypeError, ValueError):
                max_chars = 0
        return (url, max_chars)

    def _extraction_key(self, resolved: list[Entity]) -> frozenset[str] | None:
        """Return the per-source key for the loop guard.

        Identifies the TEXT variable (arg 1) by its `source_ids`. The
        question is intentionally NOT part of the key — once a source
        has produced UNKNOWN N times, asking different questions of it
        is unlikely to recover, and the right move is to swap sources.
        """
        if len(resolved) != 2:
            return None
        text_entity = resolved[1]
        if text_entity.sources:
            return frozenset(s.source_id for s in text_entity.sources)
        return frozenset({f"hash:{hash(text_entity.value)}"})

    def _check_extraction_loop(self, resolved: list[Entity]) -> ExecutionResult | None:
        key = self._extraction_key(resolved)
        if key is None:
            return None
        count = self._unknown_extract_counts.get(key, 0)
        if count >= self._max_unknown_per_source:
            return ExecutionResult(
                success=False,
                error=(
                    f"sem_extract loop guard: this source has already "
                    f"returned UNKNOWN {count} times (across any number of "
                    f"questions). Stop retrying — the answer is not in "
                    f"this source. Pick a different URL from the search "
                    f"results, or rewrite the web_search query to surface "
                    f"different sources. "
                    f"source_ids={sorted(key)}"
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

    def _execute_python_or_bash(
        self, line: PrimitiveLine, scope: Scope, is_bash: bool
    ) -> ExecutionResult:
        name = "bash" if is_bash else "python"
        if not line.args or line.args[0].kind != "string":
            return ExecutionResult(
                success=False, error=f"{name}: first arg must be a string literal"
            )
        raw_code = line.args[0].value
        if not is_bash:
            # `python(...)` runs the string DIRECTLY as Python — there's
            # no shell layer underneath. Common LLM mistake: emitting a
            # shell wrapper (heredoc / `python -c` / shebang) that
            # would only make sense if a shell was about to interpret
            # it. Catch the most common shapes here so the LLM gets a
            # clear redirect instead of a generic Python SyntaxError.
            redirect = _detect_shell_wrapper_in_python_code(raw_code)
            if redirect is not None:
                return ExecutionResult(
                    success=False,
                    error=(
                        f"python: looks like a shell wrapper ({redirect}). "
                        f"`python(...)` runs the string AS PYTHON — there is "
                        f"no shell underneath. Drop the wrapper and pass "
                        f"the bare Python source: e.g. instead of "
                        f"`python(\"python - <<'PY'\\nimport x\\n...\\nPY\")`, "
                        f'write `python("import x\\n...")`. If you genuinely '
                        f"need a shell command (e.g. piping `curl` into "
                        f"`jq`), use `bash(...)` instead."
                    ),
                )
        try:
            clean_code, namespace, inherited = self._extract_template_refs(
                raw_code, scope.symbol_table, is_bash=is_bash
            )
        except PrimitiveError as e:
            return ExecutionResult(success=False, error=str(e))
        try:
            if is_bash:
                stdout, stderr = self.primitives.sandbox.run_bash(
                    clean_code, env=namespace
                )
            else:
                # Lazy-spawn the per-scope kernel on first python() call.
                # State persists across subsequent calls in this scope:
                # imports, def-ed functions, locally-bound variables.
                # The kernel is killed in `_run_scope`'s finally block.
                if scope.python_kernel is None:
                    scope.python_kernel = self.primitives.sandbox.make_python_kernel()
                stdout, stderr = scope.python_kernel.call(clean_code, injects=namespace)
        except PrimitiveError as e:
            return ExecutionResult(success=False, error=str(e))
        if not stdout.strip():
            # The script ran successfully (exit 0) but stdout was empty
            # or whitespace-only. This is NOT necessarily "the LLM
            # forgot `print(...)`" — `print('')`, joining an empty list
            # with newlines, or a filter rejecting every row all give
            # empty stdout. The earlier message was misleading. Surface
            # stderr (if any) and list the real causes so the LLM can
            # diagnose without immediately re-emitting the same script.
            stderr_blurb = (
                f" stderr was:\n{_truncate_line(stderr.strip(), 800)}"
                if stderr.strip()
                else " stderr was empty too."
            )
            return ExecutionResult(
                success=False,
                error=(
                    f"{name} ran successfully (exit 0) but printed nothing "
                    f"to stdout.{stderr_blurb}\nLikely causes: (1) you "
                    f"`print(...)`-ed an empty value (e.g. `'\\n'.join([])` "
                    f"on a list that ended up empty); (2) a filter / regex "
                    f"matched zero rows; (3) you forgot the `print(...)` "
                    f"at the end. Add a diagnostic print (e.g. "
                    f"`print('matched', len(rows))`) to localize the issue."
                ),
            )
        deduped = _dedupe_sources(inherited)
        # `python()` / `bash()` always bind raw stdout as a scalar.
        # The previous auto-list coercion (based on stdout shape
        # starting with `[`) was unpredictable — agents couldn't tell
        # whether `print('[a, b]')` would land as a list or a scalar.
        # Cleaner contract: always scalar; if the agent wants a list,
        # they parse stdout themselves (`json.loads(scalar)`) or keep
        # the structure inside the persistent kernel (Phase 4).
        value = bind_scalar(stdout, sources=deduped)
        summary = f"stdout ({len(stdout):,} chars):\n{_truncate_line(stdout, 500)}"
        # Surface stderr too when the script wrote to it (warnings,
        # informational logs). Don't fail the call — exit 0 + stdout
        # content already says "this worked", but the LLM might want
        # to see deprecation warnings or progress logs.
        if stderr.strip():
            summary += (
                f"\nstderr ({len(stderr):,} chars):\n{_truncate_line(stderr, 500)}"
            )
        return ExecutionResult(success=True, value=value, content_summary=summary)

    def _substitute_with_static(self, template: str, scope: Scope) -> str:
        def repl(match: re.Match[str]) -> str:
            name = match.group(1)
            idx_str = match.group(2)
            binding = scope.symbol_table.lookup(name)
            if binding is None:
                binding = self.static_pool.lookup(name)
            if binding is None:
                return match.group(0)
            if idx_str is not None:
                # `${name[i]}` — must resolve against a list-typed
                # binding. Out-of-range or scalar bindings fall back
                # to the literal `${name[i]}` so the agent gets a
                # clear "not substituted" signal in the rendered text.
                if not isinstance(binding, list):
                    return match.group(0)
                idx = int(idx_str)
                if idx < 0 or idx >= len(binding):
                    return match.group(0)
                return binding[idx].value
            if isinstance(binding, list):
                return ", ".join(e.value for e in binding)
            return binding.value

        return re.sub(
            r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?:\[(\d+)\])?\}", repl, template
        )

    def _extract_template_refs(
        self, code: str, st: SymbolTable, is_bash: bool
    ) -> tuple[str, dict[str, Any], list]:
        """Wire DSQL variables into a `python(...)` / `bash(...)` call.

        Python: every DSQL binding the script references by NAME (as a
        Python identifier) is injected as a local. Detection uses
        `ast.parse` to find `Name(Load)` nodes. In-string `${name}` is
        rejected with a clean redirect error — agents write `print(x)`,
        not `print('${x}')`.

        Bash: scalar DSQL bindings become env-var strings; list /
        structured bindings are written as JSON to a scratch file and
        the env var holds the file path. Bash uses its own `${var}`
        syntax to expand env vars, so we leave the script unchanged
        and just provision the env.

        Returns `(clean_code, namespace, inherited_sources)`. For
        Python `clean_code` is the original code (no rewriting needed
        — bare identifiers are how Python references things). For bash
        `clean_code` is also the original code.
        """
        namespace: dict[str, Any] = {}
        sources: list = []
        # Names the agent referenced via `${name}` (regex scan of the
        # source text). For BASH this is the explicit "inject this env
        # var" signal; for PYTHON it's used purely to detect in-string
        # rejection (see below).
        explicit_template_refs: list[str] = list(
            dict.fromkeys(re.findall(r"\$\{(\w+)\}", code))
        )

        if is_bash:
            # bash: only the names explicitly referenced via `${name}`
            # become env vars. Scalars → string; lists → JSON file
            # path. The script body is left unchanged.
            for name in explicit_template_refs:
                if name == "__scratch__":
                    namespace[name] = self.primitives.scratch_dir()
                    continue
                binding = st.lookup(name)
                if binding is None:
                    binding = self.static_pool.lookup(name)
                if binding is None:
                    raise PrimitiveError(f"unbound variable in template: ${{{name}}}")
                if isinstance(binding, list):
                    for entity in binding:
                        sources.extend(entity.sources)
                    json_path = self._write_bash_json_file(
                        name, [e.value for e in binding]
                    )
                    namespace[name] = json_path
                else:
                    sources.extend(binding.sources)
                    namespace[name] = binding.value
            return code, namespace, sources

        # Python path.
        # 1. Reject in-string `${name}` outright.
        in_string_names = _detect_in_string_template_refs(code)
        if in_string_names:
            offender = sorted(in_string_names)[0]
            raise PrimitiveError(
                f"python: `${{{offender}}}` inside a Python string "
                f"literal is not supported. DSQL variables are injected "
                f"as Python LOCALS — write `print({offender})`, not "
                f"`print('${{{offender}}}')`. If you need the value "
                f"as a literal in source code, use `repr({offender})` "
                f'or an f-string: `f"prefix {{{offender}}}"`.'
            )
        # 2. Out-of-string `${name}` is shorthand for the bare
        #    identifier `name` — rewrite to bare names so the
        #    rewritten body parses as plain Python. The agent can
        #    write either form; both end up referring to the local.
        clean_code = re.sub(r"\$\{(\w+)\}", r"\1", code)
        # 3. Detect which DSQL names the script actually references
        #    via `ast.parse`. Inject only those — keeps the namespace
        #    tight and provenance accurate. Names defined by the
        #    script itself (assignments, function args, comprehension
        #    vars) are excluded so a local `for url in urls:` doesn't
        #    double-count the DSQL `urls` against the loop variable.
        referenced_names = _python_referenced_names(clean_code)
        injected_names: list[str] = []
        for name in referenced_names:
            if name == "__scratch__":
                namespace[name] = self.primitives.scratch_dir()
                injected_names.append(name)
                continue
            binding = st.lookup(name)
            if binding is None:
                binding = self.static_pool.lookup(name)
            if binding is None:
                continue  # not a DSQL var; could be a Python builtin
            if isinstance(binding, list):
                for entity in binding:
                    sources.extend(entity.sources)
                namespace[name] = [e.value for e in binding]
            else:
                sources.extend(binding.sources)
                namespace[name] = binding.value
            injected_names.append(name)
        # Surface unbound `${name}` references explicitly even though
        # we no longer rewrite them — the agent still uses `${...}`
        # sometimes in transitional code, and a clean error is
        # better than an obscure NameError once injection runs.
        for name in explicit_template_refs:
            if name == "__scratch__" or name in namespace:
                continue
            if st.lookup(name) is None and self.static_pool.lookup(name) is None:
                raise PrimitiveError(f"unbound variable in template: ${{{name}}}")
        del injected_names  # available for future provenance work
        return clean_code, namespace, sources

    def _write_bash_json_file(self, name: str, value: Any) -> str:
        """Write `json.dumps(value)` to a uniquely-named file in the
        per-run scratch dir and return the path. Used for bash env vars
        that need to carry list / structured values."""
        import json as _json

        scratch = self.primitives.scratch_dir()
        # Unique-per-call filename — different calls with the same var
        # name get distinct paths, so `bash` scripts don't accidentally
        # clobber each other's files.
        path = os.path.join(scratch, f"_dsql_bash_{name}_{uuid.uuid4().hex[:8]}.json")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(_json.dumps(value, ensure_ascii=False))
        return path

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
        """Resolve sem_extract args, with two extra rules for the text arg:
        - if it is a `ref` to a list-typed binding, flatten the list into a
          single concatenated Entity (values joined with `--- ITEM N ---`
          dividers; sources merged).
        - if it is an inline `list(a, b, ...)` call, resolve each nested
          element to a scalar Entity and concatenate the same way.
        All other shapes fall through to the generic `_resolve_args` so
        behavior for scalar text is unchanged."""
        if len(args) != 2:
            return self._resolve_args(args, st)
        text_arg = args[1]
        if text_arg.kind == "list_call":
            items = [
                self._resolve_scalar_arg(elem, st)
                for elem in (text_arg.nested_args or [])
            ]
            question_entity = st.resolve_arg(args[0])
            return [question_entity, _concatenate_list_entities(items)]
        if text_arg.kind != "ref":
            return self._resolve_args(args, st)
        binding = st.lookup(text_arg.value)
        if binding is None:
            binding = self.static_pool.lookup(text_arg.value)
        if not isinstance(binding, list):
            return self._resolve_args(args, st)
        question_entity = st.resolve_arg(args[0])
        return [question_entity, _concatenate_list_entities(binding)]

    def _judge_return(
        self,
        scope: Scope,
        var: str,
        binding: Entity | list[Entity],
        pipeline: list[str],
    ) -> tuple[bool, str, str, str]:
        """Run sem_judge against the scope's goal to verify the returned
        value is supported by the code that ran in this scope.

        Evidence is the flat sequence of EVERY successful DSQL line
        the scope ran (not just those that fed the returned variable):
        the full procedural trace — which queries were searched,
        which sources fetched, which questions were asked of
        `sem_extract`, which subroutines were dispatched. Source
        passages and per-line outputs are deliberately NOT included;
        the code alone tells the judge whether the scope's work was
        targeted at the GOAL. The `pipeline` arg is accepted for
        caller-site stability but ignored — the judge wants the WHOLE
        scope's code, not just the lines tied to the returned var.

        Returns `(passed, reason, claim, evidence)`.
        """
        del pipeline  # superseded by scope.history-derived view below
        if isinstance(binding, list):
            value_text = "[" + ", ".join(e.value for e in binding) + "]"
        else:
            value_text = binding.value
        del var  # used only for the event payload at the call site
        claim = f"Question: {scope.goal}\nAnswer: {value_text}"
        # Judge-internal verification cache: if this exact (goal, answer)
        # pair was already accepted by a prior judge call in this run,
        # auto-pass without spending another LLM call. The agent has no
        # idea this exists — from its perspective, every return must
        # come with supporting evidence or it gets rejected. Keyed on
        # (goal, value_text) to keep cache hits goal-specific (an
        # answer that satisfied "find the band" must NOT auto-pass for
        # "find the drummer").
        cache_key = (scope.goal, value_text)
        if cache_key in self._verified_answers:
            return True, "previously verified", claim, ""
        history = getattr(scope, "history", None)
        successful_code: list[str] = []
        if history is not None:
            for entry in getattr(history, "entries", []):
                if entry.success:
                    successful_code.append(entry.line_repr)
        if not successful_code:
            return True, "no evidence available — judge skipped", claim, ""
        evidence_blocks: list[str] = [
            "=== SCOPE CODE (every successful line) ===\n"
            + "\n".join(successful_code)
        ]
        vars_block = self._vars_block_for_pipeline(successful_code, scope)
        if vars_block:
            evidence_blocks.append(vars_block)
        evidence = "\n\n".join(evidence_blocks)
        try:
            verdict_text = self.primitives.llm.return_judge(
                scope.goal, value_text, evidence, caller="return_judge"
            ).strip()
        except Exception as e:  # noqa: BLE001
            # Judge call failed (network, model, etc.) — let the return
            # through rather than punish the scope for a flaky external
            # call. Surface the reason so it shows in the trace.
            return True, f"judge call errored: {e}", claim, evidence
        if "not supported" in verdict_text.lower():
            return False, verdict_text, claim, evidence
        # Passed: cache so subsequent returns of the same answer for
        # the same goal short-circuit at the top of this method.
        self._verified_answers.add(cache_key)
        return True, verdict_text or "supported", claim, evidence

    @staticmethod
    def _vars_block_for_pipeline(
        pipeline: list[str], scope: Scope
    ) -> str:
        """Build a `=== VARIABLES ===` evidence block for the
        return-judge: the values of every variable that appears
        anywhere in `pipeline`. Sources are deliberately omitted —
        the judge gets the same value-only view the scope's codegen
        prompt sees, just filtered to the pipeline's variables."""
        st = getattr(scope, "symbol_table", None)
        snapshot = st.snapshot() if st is not None else {}
        if not snapshot:
            return ""
        text = "\n".join(pipeline)
        lines: list[str] = []
        for key, value in snapshot.items():
            # `key` is either `name` or `name[i]` (list expansion).
            base = key.split("[", 1)[0]
            if re.search(rf"\b{re.escape(base)}\b", text):
                clipped = value if len(value) <= 200 else value[:199] + "…"
                lines.append(f"- {key} = {clipped}")
        if not lines:
            return ""
        return "=== VARIABLES ===\n" + "\n".join(lines)

    def _execute_assert(self, line: AssertLine, scope: Scope) -> _AssertOutcome:
        """Evaluate a standalone `assert(<predicate>)` line. Never
        modifies the symbol table — caller is responsible for recording
        the success / failure entry."""
        if line.kind == "deterministic":
            result = evaluate_predicate(line.expression, None, scope.symbol_table)
            return _AssertOutcome(
                result.passed, result.reason, "deterministic", line.expression
            )
        # Semantic: substitute `${var}` references in the claim, then
        # call sem_judge with the substituted text as both claim and
        # evidence (the variable values are inlined directly into the
        # claim by substitution, so the LLM sees the values it needs
        # to judge the statement against).
        claim = scope.symbol_table.substitute(line.expression)
        judge_args = [
            Entity(value=claim, sources=[]),
            Entity(value=claim, sources=[]),
        ]
        verdict = self.primitives.execute("sem_judge", judge_args)
        verdict_entity = verdict.value
        text = verdict_entity.value if isinstance(verdict_entity, Entity) else ""
        if "not supported" in text.lower():
            return _AssertOutcome(False, text, "semantic", line.expression)
        return _AssertOutcome(True, text or "supported", "semantic", line.expression)

    def _finalize(self, line: ReturnLine, scope: Scope) -> ExecutionTrace | None:
        # Bare `return` (no variable) = forfeit: the scope judged the task
        # unsolvable and is handing the parent an empty trace instead of
        # fabricating an answer.
        if not line.variable:
            empty = Entity.unresolved()
            return ExecutionTrace(
                answer=empty,
                binding=empty,
                history=scope.history,
                symbol_table=scope.symbol_table,
                forfeited=True,
            )
        raw = scope.symbol_table.lookup(line.variable)
        binding: Entity | list[Entity]
        if raw is None:
            binding = Entity.unresolved()
            answer = Entity.unresolved()
        elif isinstance(raw, list):
            binding = raw
            answer = Entity(
                value=", ".join(e.value for e in raw),
                sources=[s for e in raw for s in e.sources],
            )
        else:
            binding = raw
            answer = raw
        pipeline = scope.var_graph.pipeline_for(line.variable)
        # Implicit return-judge: every non-forfeit, non-empty return is
        # checked against the scope's goal using the value's sources +
        # the pipeline as evidence. If sem_judge says "not supported",
        # the return is REJECTED — the failure is recorded in history,
        # the variable stays bound, and the scope keeps running so the
        # LLM can pivot (gather more evidence, return a different
        # variable, or eventually forfeit).
        if raw is not None and answer.is_nonempty():
            (
                verdict_passed,
                verdict_reason,
                judge_claim,
                judge_evidence,
            ) = self._judge_return(scope, line.variable, binding, pipeline)
            self.sink.emit(
                LogEvent(
                    kind="return_judge",
                    depth=scope.depth,
                    data={
                        "var": line.variable,
                        "passed": verdict_passed,
                        "reason": verdict_reason,
                        "claim": judge_claim,
                        "evidence": judge_evidence,
                    },
                )
            )
            if not verdict_passed:
                rejection_text = f"return rejected by judge: {verdict_reason}"
                scope.history.record_failure(
                    line,
                    rejection_text,
                    turn=scope.call_count,
                )
                self._note_repeat_failure(scope, line)
                self._note_error(scope, rejection_text)
                return None
        return ExecutionTrace(
            answer=answer,
            binding=binding,
            history=scope.history,
            symbol_table=scope.symbol_table,
            pipeline=pipeline,
        )


@dataclass
class _AssertOutcome:
    passed: bool
    reason: str
    assert_kind: str = ""
    expression: str = ""


def _input_vars(line: Line) -> list[str]:
    """Return the variable names this line READ, in source order, with
    duplicates dropped. Powers the per-scope variable graph: every name
    here becomes an input edge for `line.variable`. Static-pool reads
    are included by name (the backward walk simply terminates if the
    name has no producer in the local scope)."""
    seen: set[str] = set()
    out: list[str] = []

    def _add(name: str) -> None:
        if name and name not in seen:
            seen.add(name)
            out.append(name)

    if isinstance(line, AliasLine):
        _add(line.source_name)
        return out
    if isinstance(line, SubLine):
        for name in _TEMPLATE_RE.findall(line.goal):
            _add(name)
        return out
    if isinstance(line, ForLine):
        _add(line.list_name)
        # The body's bound name (`_for_body`) is the loop's per-iteration
        # output — NOT an input. The body's args may reference outside
        # vars, but the loop variable itself shadows in scope; we
        # surface only the iterated list and the body's other inputs.
        body = line.body
        if isinstance(body, PrimitiveLine):
            for arg in body.args:
                if arg.kind in ("ref", "index") and arg.value != line.item_name:
                    _add(arg.value)
        elif isinstance(body, SubLine):
            for name in _TEMPLATE_RE.findall(body.goal):
                if name != line.item_name:
                    _add(name)
        return out
    if isinstance(line, PrimitiveLine):
        for arg in line.args:
            if arg.kind in ("ref", "index"):
                _add(arg.value)
            elif arg.kind == "list_call":
                # Inline `list(...)` arg — recurse into nested ref/index
                # elements so each spliced variable becomes an input
                # edge for the surrounding primitive.
                for elem in arg.nested_args or []:
                    if elem.kind in ("ref", "index"):
                        _add(elem.value)
            elif arg.kind == "string":
                # `${var}` substitutions inside string args (e.g. inside
                # `python(...)` source) read those variables — count as
                # inputs.
                for name in _TEMPLATE_RE.findall(arg.value):
                    _add(name)
        return out
    return out


def _format_line(line: Line) -> str:
    if isinstance(line, SubLine):
        prefix = "static " if line.static else ""
        goal_repr = f'"{line.goal}"' if line.goal else '""'
        if line.variable == "_for_body":
            return f"{prefix}sub {goal_repr}"
        return f"{prefix}{line.variable} = sub {goal_repr}"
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
    if isinstance(line, ReturnLine):
        if not line.variable:
            return "return"
        return f"return {line.variable}"
    if isinstance(line, AssertLine):
        if line.kind == "semantic":
            return f'assert("{line.expression}")'
        return f"assert({line.expression})"
    if isinstance(line, ForLine):
        body = _format_line(line.body)
        # Strip the `_for_body = ` sentinel prefix so the rendered
        # form looks like a real for-loop, not an internal assignment.
        if body.startswith("_for_body = "):
            body = body[len("_for_body = ") :]
        prefix = "static " if line.static else ""
        return (
            f"{prefix}{line.variable} = "
            f"for {line.item_name} in {line.list_name}: {body}"
        )
    return repr(line)


# Matches `${name}` and `${name[<int>]}`. The optional integer index
# is non-capturing here — `_input_vars` only cares about the variable
# NAME for graph-edge purposes (whether the substitution is indexed
# or not, the bound name is the same input).
_TEMPLATE_RE = re.compile(r"\$\{(\w+)(?:\[\d+\])?\}")
_TEMPLATE_PLACEHOLDER_PREFIX = "_DSQLTPL_"


def _python_referenced_names(code: str) -> set[str]:
    """Return the set of identifier names the Python `code` reads
    from outside (i.e. NOT defined by the script itself).

    Used to decide which DSQL bindings to inject as Python locals.
    Walks `ast.parse(code)` once; collects:
      - Names defined locally (assignments, function defs, function
        args, for-loop targets, with-statement bindings, except
        clause `as`, comprehension targets, walrus assignments).
      - Names READ as `Name(Load)` anywhere.
    Returns `read - defined` — names the script consumes from outside.

    On parse error, returns an empty set; the actual run will surface
    a clearer SyntaxError from the subprocess.
    """
    import ast as _ast

    try:
        tree = _ast.parse(code)
    except SyntaxError:
        return set()

    defined: set[str] = set()
    read: set[str] = set()

    def _record_target(node: _ast.AST) -> None:
        # Assignment / for-target / with-target etc. may be a Name,
        # Tuple, List, Starred, Subscript, or Attribute. Only Name
        # nodes (and Names inside Tuple/List/Starred) bind.
        if isinstance(node, _ast.Name):
            defined.add(node.id)
        elif isinstance(node, (_ast.Tuple, _ast.List)):
            for elt in node.elts:
                _record_target(elt)
        elif isinstance(node, _ast.Starred):
            _record_target(node.value)

    for node in _ast.walk(tree):
        if isinstance(node, _ast.Name) and isinstance(node.ctx, _ast.Load):
            read.add(node.id)
        elif isinstance(node, _ast.Assign):
            for tgt in node.targets:
                _record_target(tgt)
        elif isinstance(node, (_ast.AugAssign, _ast.AnnAssign)):
            _record_target(node.target)
        elif isinstance(node, _ast.NamedExpr):  # walrus :=
            _record_target(node.target)
        elif isinstance(node, (_ast.For, _ast.AsyncFor)):
            _record_target(node.target)
        elif isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
            defined.add(node.name)
            for arg in (
                *node.args.args,
                *node.args.posonlyargs,
                *node.args.kwonlyargs,
            ):
                defined.add(arg.arg)
            if node.args.vararg:
                defined.add(node.args.vararg.arg)
            if node.args.kwarg:
                defined.add(node.args.kwarg.arg)
        elif isinstance(node, _ast.Lambda):
            for arg in (
                *node.args.args,
                *node.args.posonlyargs,
                *node.args.kwonlyargs,
            ):
                defined.add(arg.arg)
            if node.args.vararg:
                defined.add(node.args.vararg.arg)
            if node.args.kwarg:
                defined.add(node.args.kwarg.arg)
        elif isinstance(node, _ast.ClassDef):
            defined.add(node.name)
        elif isinstance(node, (_ast.Import, _ast.ImportFrom)):
            for alias in node.names:
                defined.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(node, (_ast.With, _ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _record_target(item.optional_vars)
        elif isinstance(node, _ast.ExceptHandler):
            if node.name:
                defined.add(node.name)
        elif isinstance(
            node, (_ast.ListComp, _ast.SetComp, _ast.DictComp, _ast.GeneratorExp)
        ):
            for gen in node.generators:
                _record_target(gen.target)

    return read - defined


def _detect_in_string_template_refs(code: str) -> set[str]:
    """Return the set of `${name}` references in `code` that appear
    INSIDE a Python string literal (single, double, or triple-quoted).

    DSQL injects DSQL variables as Python locals — in-string `${name}`
    is not supported. The caller raises a redirect error when this set
    is non-empty.

    Tokenize-based: rewrites `${name}` to a placeholder identifier so
    the code is syntactically valid for Python tokenization, then
    walks tokens and records which placeholder positions fell inside
    a STRING token. If tokenize fails (untokenizable code), returns
    the empty set — any genuine syntax errors will surface from the
    actual subprocess run, with a clearer message from Python itself.
    """
    matches = list(_TEMPLATE_RE.finditer(code))
    if not matches:
        return set()

    placeholders: list[tuple[str, str, int]] = []
    pieces: list[str] = []
    last = 0
    for i, m in enumerate(matches):
        ph = f"{_TEMPLATE_PLACEHOLDER_PREFIX}{i}_"
        pieces.append(code[last : m.start()])
        pieces.append(ph)
        placeholders.append((ph, m.group(1), len("".join(pieces)) - len(ph)))
        last = m.end()
    pieces.append(code[last:])
    placeholder_code = "".join(pieces)

    string_regions = _python_string_regions(placeholder_code)
    if string_regions is None:
        return set()

    in_string: set[str] = set()
    for ph, name, ph_pos in placeholders:
        for s_start, s_end, _q in string_regions:
            if s_start <= ph_pos < s_end:
                in_string.add(name)
                break
    return in_string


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
    except (_tk.TokenError, IndentationError, SyntaxError):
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


def _format_arg(arg: Arg) -> str:
    if arg.kind == "string":
        return f'"{arg.value}"'
    if arg.kind == "index":
        return f"{arg.value}[{arg.index}]"
    if arg.kind == "list_call":
        inner = ", ".join(_format_arg(e) for e in (arg.nested_args or []))
        return f"list({inner})"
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


# Patterns the LLM emits when it confuses `python(python_code)` with a
# shell layer. Each entry is (regex, human-readable name).
_SHELL_WRAPPER_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Heredoc: `python - <<'PY' ... PY` or `python3 <<EOF ... EOF`.
    (
        re.compile(r"<<\s*['\"]?[A-Za-z_][A-Za-z0-9_]*['\"]?"),
        "shell heredoc (`<<DELIM`)",
    ),
    # Shebang at the start: `#!/usr/bin/env python` etc.
    (re.compile(r"\A\s*#!"), "shebang (`#!...`)"),
    # First non-blank, non-comment line starts with a shell command
    # invoking python: `python ...`, `python3 ...`, `python -c ...`.
    # Handled separately below to avoid false-positives on Python
    # comments that *mention* `python`.
)


def _detect_shell_wrapper_in_python_code(code: str) -> str | None:
    """Return a short description of the shell-wrapper shape if `code`
    looks like a shell command rather than bare Python source — else
    None. Used by `_execute_python_or_bash` to redirect the LLM when it
    emits a heredoc / shebang / `python -c` wrapper inside `python(...)`.
    """
    for pattern, label in _SHELL_WRAPPER_PATTERNS:
        if pattern.search(code):
            return label
    # First non-blank line invoking the python interpreter directly.
    for line in code.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        first_word = stripped.split(None, 1)[0]
        if first_word in {"python", "python3", "python2"}:
            return f"shell invocation (`{first_word} ...`)"
        break
    return None


def _sources_text(binding: Binding) -> str:
    sources = _binding_sources(binding)
    if sources:
        return "\n\n".join(f"[{s.url}] {s.passage}" for s in sources)
    if isinstance(binding, Entity):
        return binding.value
    return "\n".join(e.value for e in binding)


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
