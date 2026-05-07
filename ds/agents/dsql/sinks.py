from __future__ import annotations

import os
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO


@dataclass
class LogEvent:
    kind: str
    depth: int = 0
    data: dict[str, Any] = field(default_factory=dict)


class LogSink(ABC):
    @abstractmethod
    def emit(self, event: LogEvent) -> None: ...

    def close(self) -> None:
        return None


class NullSink(LogSink):
    def emit(self, event: LogEvent) -> None:
        del event


class MultiSink(LogSink):
    def __init__(self, sinks: list[LogSink]) -> None:
        self.sinks = sinks

    def emit(self, event: LogEvent) -> None:
        for sink in self.sinks:
            sink.emit(event)

    def close(self) -> None:
        for sink in self.sinks:
            sink.close()


class StreamSink(LogSink):
    def __init__(
        self, stream: TextIO, indent: str = "    ", color: bool = False
    ) -> None:
        self.stream = stream
        self.indent = indent
        self.color = color

    def emit(self, event: LogEvent) -> None:
        text = format_event(event, self.indent, color=self.color)
        if text:
            self.stream.write(text + "\n")
            self.stream.flush()


class TerminalSink(StreamSink):
    def __init__(
        self,
        stream: TextIO | None = None,
        color: bool | None = None,
        indent: str = "    ",
    ) -> None:
        out = stream or sys.stderr
        super().__init__(
            stream=out,
            indent=indent,
            color=_should_color(out) if color is None else color,
        )
        self._emitted_any = False

    def emit(self, event: LogEvent) -> None:
        text = format_event(event, self.indent, color=self.color)
        if not text:
            return
        # No padding between scope boundaries — the indentation already
        # carries the structure (each event uses `event.depth` as its
        # indent level, so a scope's events all line up at the same
        # column and child scopes step in by one).
        self.stream.write(text + "\n")
        self.stream.flush()
        self._emitted_any = True


class FileSink(LogSink):
    def __init__(self, path: str | Path, indent: str = "    ") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: TextIO = open(self.path, "a", encoding="utf-8")
        self.indent = indent

    def emit(self, event: LogEvent) -> None:
        text = format_event(event, self.indent, color=False)
        if text:
            self._fh.write(text + "\n")
            self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:  # noqa: BLE001
            pass


RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[2m"
RED = "\x1b[31m"
GREEN = "\x1b[32m"
YELLOW = "\x1b[33m"
BLUE = "\x1b[34m"
MAGENTA = "\x1b[35m"
CYAN = "\x1b[36m"
GRAY = "\x1b[90m"
BRIGHT_GREEN = "\x1b[92m"
BRIGHT_YELLOW = "\x1b[93m"
BRIGHT_CYAN = "\x1b[96m"


def _should_color(stream: TextIO) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    try:
        return stream.isatty()
    except Exception:  # noqa: BLE001
        return False


def _paint(text: str, codes: str, color: bool) -> str:
    return f"{codes}{text}{RESET}" if color else text


def format_event(
    event: LogEvent, indent_unit: str = "    ", color: bool = False
) -> str:
    pad = indent_unit * event.depth
    kind = event.kind
    data = event.data

    if kind == "run_start":
        tag = _paint("[run]", BOLD + MAGENTA, color)
        return f"{tag} {data.get('question', '')}"

    if kind == "run_end":
        tag = _paint("[done]", BOLD + MAGENTA, color)
        answer = _shorten(data.get("answer", ""), 500)
        return f"{tag} {_paint(answer, BOLD, color)}"

    if kind == "scope_enter":
        name = data.get("name", "")
        goal = _shorten(data.get("goal", ""), 200)
        tag = _paint(f"[scope d={event.depth} {name}]", BOLD + CYAN, color)
        return f"{pad}{tag} {_paint('goal:', DIM, color)} {goal}"

    if kind == "scope_exit":
        preview = _shorten(data.get("preview", ""), 200)
        tag = _paint(f"[return d={event.depth}]", BOLD + CYAN, color)
        return f"{pad}{tag} {preview}"

    if kind == "scope_fail":
        tag = _paint(f"[scope-fail d={event.depth}]", BOLD + RED, color)
        return f"{pad}{tag} {data.get('reason', '')}"

    if kind == "turn":
        call_num = data.get("call_num", 0)
        max_calls = data.get("max_calls", 0)
        code = (data.get("code") or "").strip()
        header = _paint(
            f"[turn d={event.depth} call {call_num}/{max_calls}]",
            BOLD + YELLOW,
            color,
        )
        out: list[str] = [f"{pad}{header}"]
        for ln in code.splitlines() or ["(empty)"]:
            out.append(f"{pad}{indent_unit}{_highlight_dsql(ln, color)}")
        return "\n".join(out)

    if kind == "return_judge":
        # Implicit verdict on every `return <var>`. Passed → green tag,
        # failed → red marker plus the judge's reason. The claim and
        # evidence the judge saw are intentionally NOT logged here —
        # the verdict line is the only thing that lands in the trace.
        var = data.get("var", "?")
        passed = bool(data.get("passed", True))
        reason = (data.get("reason") or "").strip()
        if passed:
            tag = _paint(f"[verdict d={event.depth} {var} OK]", BOLD + GREEN, color)
        else:
            tag = _paint(f"[verdict d={event.depth} {var} REJECTED]", BOLD + RED, color)
        return f"{pad}{tag} {reason}"

    if kind == "sem_extract_verdict":
        # Verbatim-check verdict on every `sem_extract` call. Passed →
        # green tag, failed → red tag plus the primitive's error
        # message (the failure is recorded in scope history separately
        # via the [exec] error). The matched excerpts are printed dim
        # underneath so the user can see what the model committed to.
        passed = bool(data.get("passed", True))
        reason = (data.get("reason") or "").strip()
        question = (data.get("question") or "").strip()
        excerpts = data.get("excerpts") or []
        if passed:
            tag = _paint(f"[extract d={event.depth} OK]", BOLD + GREEN, color)
        else:
            tag = _paint(f"[extract d={event.depth} REJECTED]", BOLD + RED, color)
        out: list[str] = [f"{pad}{tag} {reason}"]
        if question:
            out.append(
                f"{pad}{indent_unit}{_paint('--- question ---', DIM + GRAY, color)}"
            )
            for ln in question.splitlines() or [""]:
                out.append(f"{pad}{indent_unit}{_paint(ln, DIM, color)}")
        if excerpts:
            out.append(
                f"{pad}{indent_unit}{_paint('--- excerpts ---', DIM + GRAY, color)}"
            )
            for ex in excerpts:
                for ln in (ex or "").splitlines() or [""]:
                    out.append(f"{pad}{indent_unit}{_paint(ln, DIM, color)}")
        return "\n".join(out)

    if kind == "pipeline_summary":
        # The flat DSQL code path that produced a sub's returned value,
        # printed dim under the parent's `[bind]` so the trace shows how
        # the answer was assembled inside the child scope.
        var = data.get("var", "?")
        pipeline = data.get("pipeline") or []
        tag = _paint(f"[pipeline d={event.depth} {var}]", BOLD + GRAY, color)
        out: list[str] = [f"{pad}{tag}"]
        for ln in pipeline or ["(empty)"]:
            out.append(f"{pad}{indent_unit}{_paint(ln, DIM, color)}")
        return "\n".join(out)

    if kind == "thought_turn":
        # Comments-only turn — the LLM emitted a thought without
        # executable lines. Surface the comment so the trace shows
        # what the model was reasoning about, but flag it visually as
        # "doesn't count against the budget".
        tag = _paint(f"[thought d={event.depth}]", BOLD + GRAY, color)
        code = (data.get("code") or "").strip()
        out: list[str] = [f"{pad}{tag} (no code — turn not counted)"]
        for ln in code.splitlines() or ["(empty)"]:
            out.append(f"{pad}{indent_unit}{_paint(ln, GRAY, color)}")
        return "\n".join(out)

    if kind == "gen_fail":
        tag = _paint(f"[gen-fail d={event.depth}]", BOLD + RED, color)
        return f"{pad}{tag} {data.get('reason', '')}"

    if kind == "parse_fail":
        tag = _paint(f"[parse-fail d={event.depth}]", BOLD + RED, color)
        error = data.get("error", "")
        code = data.get("code", "")
        out: list[str] = [f"{pad}{tag} {error}"]
        # Render the offending code verbatim — every line, no truncation,
        # so the user can see exactly what the LLM emitted.
        out.append(f"{pad}{indent_unit}{_paint('--- code ---', RED, color)}")
        for ln in code.splitlines() or ["(empty)"]:
            out.append(f"{pad}{indent_unit}{_highlight_dsql(ln, color)}")
        out.append(f"{pad}{indent_unit}{_paint('--- end ---', RED, color)}")
        return "\n".join(out)

    if kind == "code_gen_reject":
        reject_kind = data.get("kind", "?")
        tag = _paint(
            f"[code-gen-reject d={event.depth} {reject_kind}]", BOLD + RED, color
        )
        reason = data.get("reason", "")
        code = data.get("code", "")
        out = [f"{pad}{tag} {reason}"]
        out.append(f"{pad}{indent_unit}{_paint('--- code ---', RED, color)}")
        for ln in code.splitlines() or ["(empty)"]:
            out.append(f"{pad}{indent_unit}{_highlight_dsql(ln, color)}")
        out.append(f"{pad}{indent_unit}{_paint('--- end ---', RED, color)}")
        return "\n".join(out)

    if kind == "exec":
        tag = _paint("[exec]", BLUE, color)
        return f"{pad}{tag} {data.get('line', '')}"

    if kind == "result":
        # SUCCESSFUL results stay suppressed in the terminal — the
        # surrounding `[exec]` / `[bind]` lines already convey the
        # important shape, and `[code_gen_prompt]` shows the full LLM
        # input. JSON / file sinks still see the full event.
        #
        # FAILED results, however, MUST be visible: a failed primitive
        # (e.g. fetch on a dead URL) does NOT bind a variable — the
        # downstream code-gen sees the failure in EXECUTION SO FAR but
        # the user reading the terminal log used to see only an `[exec]`
        # line followed by silence, then a fresh turn that pivoted away.
        # Render `[fail]` with the error so the cause is visible.
        if data.get("success", True):
            return ""
        tag = _paint(f"[fail d={event.depth}]", BOLD + RED, color)
        error = (data.get("error") or "").rstrip()
        if not error:
            return f"{pad}{tag} (no error message)"
        lines = error.splitlines()
        out: list[str] = [f"{pad}{tag} {lines[0]}"]
        for ln in lines[1:]:
            out.append(f"{pad}{indent_unit}{ln}")
        return "\n".join(out)

    if kind == "code_gen_prompt":
        # Suppressed from terminal output. The event still emits with
        # both `prompt` (full LLM input) and `dynamic` (per-turn view)
        # so JSON / file sinks can capture it; the terminal stays
        # focused on execution events.
        return ""

    if kind == "bind":
        var = data.get("var", "")
        value = _shorten(data.get("value", ""), 160)
        sources = data.get("sources", 0)
        tag = _paint("[bind]", GREEN, color)
        var_s = _paint(var, BOLD, color)
        meta = _paint(f"(sources={sources})", DIM, color)
        return f"{pad}{tag} {var_s} = {value}  {meta}"

    if kind == "assert":
        passed = data.get("passed", False)
        akind = data.get("assert_kind", "")
        label = "pass" if passed else "FAIL"
        codes = BRIGHT_GREEN if passed else BOLD + RED
        tag = _paint(f"[assert {akind} {label}]", codes, color)
        expr = _shorten(data.get("expression", ""), 120)
        reason = data.get("reason", "")
        reason_suffix = f" {_paint('::', DIM, color)} {reason}" if reason else ""
        return f"{pad}{tag} {expr}{reason_suffix}"

    if kind == "static_bind":
        var = data.get("var", "")
        value = _shorten(data.get("value", ""), 120)
        comment = data.get("comment", "")
        tag = _paint("[static]", BOLD + MAGENTA, color)
        var_s = _paint(var, BOLD, color)
        meta = _paint(f"# {comment}", DIM, color) if comment else ""
        return f"{pad}{tag} {var_s} = {value}  {meta}"

    if kind == "llm_call":
        prompt_t = int(data.get("prompt_tokens", 0))
        completion_t = int(data.get("completion_tokens", 0))
        cost = float(data.get("cost", 0.0))
        total_cost = float(data.get("total_cost", 0.0))
        caller = data.get("caller", "?")
        model = data.get("model", "")
        call_num = data.get("call_num", 0)
        # Whole line dimmed — the LLM call telemetry is ambient and
        # shouldn't compete visually with execution events. The
        # `(Σ $...)` suffix is the running cumulative cost across
        # every LLM call this run has spent so far.
        line = (
            f"[llm] in={prompt_t:,} out={completion_t:,}  "
            f"${cost:.4f} (total ${total_cost:.4f})  "
            f"[call #{call_num} {caller}] {model}"
        )
        return f"{pad}{_paint(line, DIM, color)}"

    if kind == "assignment_fail":
        var = data.get("var", "?")
        line_repr = _shorten(data.get("line", ""), 120)
        reason = _shorten(data.get("reason", ""), 200)
        tag = _paint("[assign FAIL]", BOLD + RED, color)
        var_s = _paint(var, BOLD, color)
        line_s = _paint(line_repr, DIM, color)
        return f"{pad}{tag} {var_s}  {line_s}\n{pad}{indent_unit}{reason}"

    if kind == "cost_summary":
        calls = int(data.get("calls", 0))
        toks = int(data.get("total_tokens", 0))
        cost = float(data.get("total_cost", 0.0))
        tag = _paint("[cost]", BOLD + MAGENTA, color)
        return f"{tag} {calls} calls · {toks:,} tokens · ${cost:.4f}"

    return f"{pad}[{kind}] {data}"


def _shorten(text: Any, limit: int) -> str:
    s = str(text).replace("\n", " ").strip()
    if len(s) > limit:
        return s[:limit] + "…"
    return s


_DSQL_KEYWORDS = {"sub", "for", "in", "static", "return"}


def _highlight_dsql(line: str, color: bool) -> str:
    if not color or not line.strip():
        return line
    code, comment = _split_code_comment(line)
    out: list[str] = []
    i = 0
    while i < len(code):
        ch = code[i]
        if ch == '"':
            j = i + 1
            while j < len(code):
                if code[j] == "\\" and j + 1 < len(code):
                    j += 2
                    continue
                if code[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(_paint(code[i:j], GREEN, True))
            i = j
            continue
        if ch.isalpha() or ch == "_":
            j = i
            while j < len(code) and (code[j].isalnum() or code[j] == "_"):
                j += 1
            word = code[i:j]
            if word in _DSQL_KEYWORDS:
                out.append(_paint(word, BOLD + MAGENTA, True))
            else:
                out.append(_paint(word, BRIGHT_YELLOW, True))
            i = j
            continue
        if ch.isdigit():
            j = i
            while j < len(code) and code[j].isdigit():
                j += 1
            out.append(_paint(code[i:j], BRIGHT_CYAN, True))
            i = j
            continue
        out.append(ch)
        i += 1
    rendered_code = "".join(out)
    if comment:
        rendered_code += _paint(comment, DIM + GRAY, True)
    return rendered_code


def _split_code_comment(line: str) -> tuple[str, str]:
    in_string = False
    escape = False
    for i, ch in enumerate(line):
        if escape:
            escape = False
            continue
        if in_string:
            if ch == "\\":
                escape = True
                continue
            if ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
            continue
        if ch == "#":
            return line[:i], line[i:]
    return line, ""
