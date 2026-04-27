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
        self, stream: TextIO, indent: str = "  ", color: bool = False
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
        indent: str = "  ",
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
        # Pad scope boundaries with a blank line so each scope's events
        # read as a single block. Skip the leading blank before the very
        # first emitted event so the log doesn't start on a blank line.
        if event.kind in ("scope_enter", "scope_exit") and self._emitted_any:
            self.stream.write("\n")
        self.stream.write(text + "\n")
        self.stream.flush()
        self._emitted_any = True


class FileSink(LogSink):
    def __init__(self, path: str | Path, indent: str = "  ") -> None:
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


def format_event(event: LogEvent, indent_unit: str = "  ", color: bool = False) -> str:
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

    if kind == "gen_fail":
        tag = _paint(f"[gen-fail d={event.depth}]", BOLD + RED, color)
        return f"{pad}{tag} {data.get('reason', '')}"

    if kind == "exec":
        tag = _paint("[exec]", BLUE, color)
        return f"{pad}{tag} {data.get('line', '')}"

    if kind == "result":
        warning = data.get("warning") or ""
        if data.get("success") and warning:
            tag = _paint("[warn]", BOLD + YELLOW, color)
        elif data.get("success"):
            tag = _paint("[ok]", BRIGHT_GREEN, color)
        else:
            tag = _paint("[FAIL]", BOLD + RED, color)
        summary = data.get("summary") or ""
        err = data.get("error") or ""
        if err:
            suffix = f" {_paint(f'[{err}]', RED, color)}"
        elif warning:
            suffix = f" {_paint(f'[{warning}]', YELLOW, color)}"
        else:
            suffix = ""
        lines: list[str] = [f"{pad}  {tag}{suffix}"]
        if summary:
            for ln in summary.splitlines():
                lines.append(f"{pad}    {ln}")
        return "\n".join(lines)

    if kind == "bind":
        var = data.get("var", "")
        value = _shorten(data.get("value", ""), 160)
        sources = data.get("sources", 0)
        tag = _paint("[bind]", GREEN, color)
        var_s = _paint(var, BOLD, color)
        meta = _paint(f"(sources={sources})", DIM, color)
        return f"{pad}  {tag} {var_s} = {value}  {meta}"

    if kind == "assert":
        passed = data.get("passed", False)
        akind = data.get("assert_kind", "")
        label = "pass" if passed else "FAIL"
        codes = BRIGHT_GREEN if passed else BOLD + RED
        tag = _paint(f"[assert {akind} {label}]", codes, color)
        expr = _shorten(data.get("expression", ""), 120)
        reason = data.get("reason", "")
        reason_suffix = f" {_paint('::', DIM, color)} {reason}" if reason else ""
        return f"{pad}  {tag} {expr}{reason_suffix}"

    if kind == "static_bind":
        var = data.get("var", "")
        value = _shorten(data.get("value", ""), 120)
        comment = data.get("comment", "")
        tag = _paint("[static]", BOLD + MAGENTA, color)
        var_s = _paint(var, BOLD, color)
        meta = _paint(f"# {comment}", DIM, color) if comment else ""
        return f"{pad}  {tag} {var_s} = {value}  {meta}"

    if kind == "for_iter":
        index = int(data.get("index", 0))
        total = int(data.get("total", 0))
        item = _shorten(data.get("item", ""), 120)
        item_name = data.get("item_name", "")
        ok = bool(data.get("success"))
        status_tag = _paint("[ok]", BRIGHT_GREEN, color) if ok else _paint("[FAIL]", BOLD + RED, color)
        tag = _paint(f"[iter {index + 1}/{total}]", DIM + YELLOW, color)
        preview = data.get("summary") if ok else data.get("error")
        body = _shorten(preview or "", 200)
        return f"{pad}  {tag} {item_name}={item}  {status_tag} {body}"

    if kind == "llm_call":
        tag = _paint("[llm]", MAGENTA, color)
        prompt_t = int(data.get("prompt_tokens", 0))
        completion_t = int(data.get("completion_tokens", 0))
        cost = float(data.get("cost", 0.0))
        caller = data.get("caller", "?")
        model = data.get("model", "")
        call_num = data.get("call_num", 0)
        call_tag = _paint(f"[call #{call_num} {caller}]", DIM, color)
        model_tag = _paint(model, DIM, color)
        body = f"in={prompt_t:,} out={completion_t:,}  ${cost:.4f}"
        return f"{pad}{tag} {body}  {call_tag} {model_tag}"

    if kind == "assignment_fail":
        var = data.get("var", "?")
        line_repr = _shorten(data.get("line", ""), 120)
        reason = _shorten(data.get("reason", ""), 200)
        tag = _paint("[assign FAIL]", BOLD + RED, color)
        var_s = _paint(var, BOLD, color)
        line_s = _paint(line_repr, DIM, color)
        return f"{pad}  {tag} {var_s}  {line_s}\n{pad}    {reason}"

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
