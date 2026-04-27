from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator

from .ast_nodes import (
    AliasLine,
    Arg,
    Assert,
    ForLine,
    Line,
    PrimitiveLine,
    Program,
    ReturnLine,
    SubLine,
)


class ParseError(Exception):
    pass


_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


_STRING_ESCAPES: dict[str, str] = {
    "n": "\n",
    "t": "\t",
    "r": "\r",
    "b": "\b",
    "f": "\f",
    "v": "\v",
    "0": "\0",
    "\\": "\\",
    '"': '"',
    "'": "'",
    "/": "/",
}


@dataclass
class _Cursor:
    text: str
    pos: int = 0

    def peek(self, n: int = 1) -> str:
        return self.text[self.pos : self.pos + n]

    def advance(self, n: int = 1) -> str:
        chunk = self.text[self.pos : self.pos + n]
        self.pos += n
        return chunk

    def eof(self) -> bool:
        return self.pos >= len(self.text)

    def skip_ws(self) -> None:
        # Treat newlines as whitespace too so a logical statement can be
        # split across raw lines (e.g. a multi-line diversified `sub` call
        # or a primitive call whose args wrap). String contents are
        # consumed by `read_string`, which never calls skip_ws — so embedded
        # newlines inside strings stay intact.
        while not self.eof() and self.text[self.pos] in " \t\n\r":
            self.pos += 1

    def match(self, literal: str) -> bool:
        if self.text.startswith(literal, self.pos):
            self.pos += len(literal)
            return True
        return False

    def expect(self, literal: str) -> None:
        if not self.match(literal):
            raise ParseError(f"expected {literal!r} at position {self.pos}")

    def read_ident(self) -> str:
        m = _IDENT_RE.match(self.text, self.pos)
        if not m:
            raise ParseError(f"expected identifier at position {self.pos}")
        self.pos = m.end()
        return m.group(0)

    def read_string(self) -> str:
        if self.peek() != '"':
            raise ParseError(f"expected string at position {self.pos}")
        self.pos += 1
        out: list[str] = []
        while not self.eof():
            ch = self.text[self.pos]
            if ch == "\\" and self.pos + 1 < len(self.text):
                esc = self.text[self.pos + 1]
                if esc == "x" and self.pos + 3 < len(self.text):
                    hx = self.text[self.pos + 2 : self.pos + 4]
                    try:
                        out.append(chr(int(hx, 16)))
                        self.pos += 4
                        continue
                    except ValueError:
                        pass
                if esc == "u" and self.pos + 5 < len(self.text):
                    hx = self.text[self.pos + 2 : self.pos + 6]
                    try:
                        out.append(chr(int(hx, 16)))
                        self.pos += 6
                        continue
                    except ValueError:
                        pass
                out.append(_STRING_ESCAPES.get(esc, esc))
                self.pos += 2
                continue
            if ch == '"':
                self.pos += 1
                return "".join(out)
            out.append(ch)
            self.pos += 1
        raise ParseError("unterminated string")

    def read_int(self) -> int:
        m = re.match(r"-?\d+", self.text[self.pos :])
        if not m:
            raise ParseError(f"expected int at position {self.pos}")
        self.pos += m.end()
        return int(m.group(0))


class Parser:
    def parse(self, source: str) -> Program:
        logical = list(self._logical_lines(source))
        lines: list[Line] = []
        for line_num, raw, trailing_comment in logical:
            stripped = raw.strip()
            if not stripped or stripped.startswith("#"):
                continue
            lines.append(self._parse_line(stripped, line_num, trailing_comment))
        return Program(lines=lines)

    def _logical_lines(
        self, source: str
    ) -> Iterator[tuple[int, str, str | None]]:
        raw_lines = source.splitlines()
        i = 0
        buffer: list[str] = []
        trailing_comment: str | None = None
        first_line = 0
        while i < len(raw_lines):
            raw = raw_lines[i]
            stripped = raw.strip()
            if not stripped:
                if buffer:
                    yield first_line, " ".join(buffer), trailing_comment
                    buffer = []
                    trailing_comment = None
                i += 1
                continue
            if stripped.startswith("#"):
                if buffer:
                    yield first_line, " ".join(buffer), trailing_comment
                    buffer = []
                    trailing_comment = None
                i += 1
                continue
            piece, consumed = self._consume_across_strings(raw_lines, i)
            code_part, comment_on_line = _split_inline_comment(piece)
            stripped_piece = code_part.strip()
            if stripped_piece.startswith("@assert"):
                if not buffer:
                    raise ParseError(f"@assert without preceding line at {i + 1}")
                buffer.append(stripped_piece)
                if comment_on_line:
                    trailing_comment = comment_on_line
                i += consumed
                continue
            if buffer:
                yield first_line, " ".join(buffer), trailing_comment
                buffer = []
                trailing_comment = None
            buffer = [stripped_piece]
            trailing_comment = comment_on_line
            first_line = i + 1
            i += consumed
        if buffer:
            yield first_line, " ".join(buffer), trailing_comment

    def _consume_across_strings(
        self, raw_lines: list[str], start: int
    ) -> tuple[str, int]:
        """Glue raw lines together until the statement is complete.

        Two continuation rules:
          1. An open string forces consumption of more lines until closed.
          2. A trailing `,` outside any string indicates the statement
             continues on the next non-blank, non-comment line. This lets
             the LLM write multi-line forms like:
                 qual = sub "via A",
                            "via B",
                            "via C"
             or:
                 urls = web_search("query",
                                   5)
             without each continuation line being misparsed as its own
             statement.
        """
        parts = [raw_lines[start]]
        consumed = 1
        while True:
            text = "\n".join(parts)
            if _open_string_count(text) > 0:
                if start + consumed >= len(raw_lines):
                    raise ParseError(
                        f"unterminated string starting at line {start + 1}"
                    )
                parts.append(raw_lines[start + consumed])
                consumed += 1
                continue
            if not _ends_with_continuation_comma(text):
                break
            if start + consumed >= len(raw_lines):
                break  # nothing to glue; let the parser surface the issue
            next_raw = raw_lines[start + consumed]
            next_stripped = next_raw.strip()
            if not next_stripped or next_stripped.startswith("#"):
                # Blank or comment-only line ends continuation. The
                # downstream parser will report the dangling comma cleanly.
                break
            parts.append(next_raw)
            consumed += 1
        return "\n".join(parts), consumed

    def _parse_line(
        self, text: str, line_num: int, trailing_comment: str | None = None
    ) -> Line:
        cursor = _Cursor(text=text)
        cursor.skip_ws()
        if cursor.text.startswith("return", cursor.pos):
            cursor.advance(len("return"))
            cursor.skip_ws()
            try:
                var = cursor.read_ident()
            except ParseError as e:
                raise ParseError(
                    f"`return` at line {line_num} expects a single bound "
                    f"variable name (e.g. `return ans`), not a literal value "
                    f"or an expression. Got {text.strip()!r}"
                ) from e
            cursor.skip_ws()
            if not cursor.eof():
                raise ParseError(
                    f"`return` at line {line_num} expects ONLY a single "
                    f"variable name (e.g. `return ans`). Trailing content "
                    f"after the name is not allowed (got {text.strip()!r}). "
                    f"If the value lives across two words, bind it to a "
                    f"variable first via a primitive, then `return <var>`."
                )
            return ReturnLine(
                variable=var, line_number=line_num, comment=trailing_comment
            )
        is_static = False
        if self._peek_keyword(cursor, "static"):
            is_static = True
            cursor.advance(len("static"))
            cursor.skip_ws()
        try:
            var = cursor.read_ident()
        except ParseError as e:
            raise ParseError(
                _statement_start_error(text, line_num)
            ) from e
        cursor.skip_ws()
        is_list_typed = False
        if cursor.peek() == "[":
            cursor.advance(1)
            cursor.skip_ws()
            if cursor.peek() != "]":
                raise ParseError(
                    f"line {line_num}: list-typed declaration uses bare "
                    f"`[]` (e.g. `years[] = sem_extract(...)`); no integer "
                    f"or expression goes inside the brackets on the LHS."
                )
            cursor.advance(1)
            cursor.skip_ws()
            is_list_typed = True
        cursor.expect("=")
        cursor.skip_ws()
        if cursor.peek() == '"':
            raise ParseError(
                f"literal string assignment is not allowed at line {line_num} "
                f"({var!r}): every variable must come from `sub` or a primitive "
                f"(web_search, fetch, sem_extract, ...) so it carries sources"
            )
        if cursor.peek().isdigit() or (
            cursor.peek() == "-"
            and cursor.text[cursor.pos + 1 : cursor.pos + 2].isdigit()
        ):
            raise ParseError(
                f"literal numeric assignment is not allowed at line {line_num} "
                f"({var!r}): every variable must come from `sub` or a primitive"
            )
        if self._peek_keyword(cursor, "for"):
            line = self._parse_for(cursor, var, line_num)
        elif self._peek_keyword(cursor, "sub", allow_quote=True):
            cursor.advance(3)
            cursor.skip_ws()
            goals = self._parse_sub_goals(cursor)
            asserts = self._parse_asserts(cursor)
            line = SubLine(
                variable=var,
                goals=goals,
                asserts=asserts,
                line_number=line_num,
            )
        else:
            ident = cursor.read_ident()
            cursor.skip_ws()
            if cursor.peek() == "(":
                cursor.advance(1)
                args = self._parse_args(cursor)
                cursor.expect(")")
                asserts = self._parse_asserts(cursor)
                line = PrimitiveLine(
                    variable=var,
                    function_name=ident,
                    args=args,
                    asserts=asserts,
                    line_number=line_num,
                )
            elif cursor.peek() == "[":
                cursor.advance(1)
                cursor.skip_ws()
                idx = cursor.read_int()
                cursor.skip_ws()
                cursor.expect("]")
                asserts = self._parse_asserts(cursor)
                line = AliasLine(
                    variable=var,
                    source_name=ident,
                    source_index=idx,
                    asserts=asserts,
                    line_number=line_num,
                )
            else:
                asserts = self._parse_asserts(cursor)
                line = AliasLine(
                    variable=var,
                    source_name=ident,
                    source_index=None,
                    asserts=asserts,
                    line_number=line_num,
                )
        if is_static:
            if not trailing_comment:
                raise ParseError(
                    f"`static {var}` at line {line_num} requires a trailing "
                    f"`# ...` comment explaining why it is shared"
                )
            line.static = True
            line.comment = trailing_comment
        elif trailing_comment:
            line.comment = trailing_comment
        line.is_list_typed = is_list_typed
        return line

    @staticmethod
    def _peek_keyword(cursor: _Cursor, word: str, allow_quote: bool = False) -> bool:
        if not cursor.text.startswith(word, cursor.pos):
            return False
        follow = cursor.text[cursor.pos + len(word) : cursor.pos + len(word) + 1]
        if follow in (" ", "\t"):
            return True
        if allow_quote and follow == '"':
            return True
        return False

    def _parse_sub_goals(self, cursor: _Cursor) -> list[str]:
        """Read one or more comma-separated goal strings after `sub`.

        Single-goal: `sub "find X"`
        Diversified: `sub "find X via A", "find X via B", "find X via C"`
        """
        goals: list[str] = [cursor.read_string()]
        while True:
            cursor.skip_ws()
            if cursor.peek() != ",":
                break
            saved = cursor.pos
            cursor.advance(1)
            cursor.skip_ws()
            if cursor.peek() != '"':
                cursor.pos = saved
                break
            goals.append(cursor.read_string())
        return goals

    def _parse_for(self, cursor: _Cursor, var: str, line_num: int) -> ForLine:
        cursor.advance(3)
        cursor.skip_ws()
        item_name = cursor.read_ident()
        cursor.skip_ws()
        if not self._peek_keyword(cursor, "in"):
            raise ParseError(
                f"expected 'in' after 'for {item_name}' at line {line_num}"
            )
        cursor.advance(2)
        cursor.skip_ws()
        list_name = cursor.read_ident()
        cursor.skip_ws()
        cursor.expect(":")
        cursor.skip_ws()
        body = self._parse_call(cursor, line_num)
        asserts = self._parse_asserts(cursor)
        return ForLine(
            variable=var,
            item_name=item_name,
            list_name=list_name,
            body=body,
            asserts=asserts,
            line_number=line_num,
        )

    def _parse_call(self, cursor: _Cursor, line_num: int) -> "SubLine | PrimitiveLine":
        cursor.skip_ws()
        if self._peek_keyword(cursor, "sub", allow_quote=True):
            cursor.advance(3)
            cursor.skip_ws()
            instruction = cursor.read_string()
            return SubLine(
                variable="_for_body",
                goals=[instruction],
                asserts=[],
                line_number=line_num,
            )
        fn = cursor.read_ident()
        cursor.skip_ws()
        cursor.expect("(")
        args = self._parse_args(cursor)
        cursor.expect(")")
        return PrimitiveLine(
            variable="_for_body",
            function_name=fn,
            args=args,
            asserts=[],
            line_number=line_num,
        )

    def _parse_args(self, cursor: _Cursor) -> list[Arg]:
        args: list[Arg] = []
        cursor.skip_ws()
        if cursor.peek() == ")":
            return args
        while True:
            cursor.skip_ws()
            args.append(self._parse_arg(cursor))
            cursor.skip_ws()
            if cursor.peek() == ",":
                cursor.advance(1)
                continue
            break
        return args

    def _parse_arg(self, cursor: _Cursor) -> Arg:
        if cursor.peek() == '"':
            return Arg(kind="string", value=cursor.read_string())
        if self._peek_int(cursor):
            n = cursor.read_int()
            return Arg(kind="int", value=str(n))
        ident = cursor.read_ident()
        cursor.skip_ws()
        if cursor.peek() == "[":
            cursor.advance(1)
            cursor.skip_ws()
            idx = cursor.read_int()
            cursor.skip_ws()
            cursor.expect("]")
            return Arg(kind="index", value=ident, index=idx)
        return Arg(kind="ref", value=ident)

    @staticmethod
    def _peek_int(cursor: _Cursor) -> bool:
        ch = cursor.peek()
        if ch.isdigit():
            return True
        if ch == "-" and cursor.text[cursor.pos + 1 : cursor.pos + 2].isdigit():
            return True
        return False

    def _parse_asserts(self, cursor: _Cursor) -> list[Assert]:
        asserts: list[Assert] = []
        while True:
            cursor.skip_ws()
            if not cursor.text.startswith("@assert", cursor.pos):
                break
            cursor.advance(len("@assert"))
            cursor.skip_ws()
            cursor.expect("(")
            expr = self._read_balanced_expression(cursor)
            cursor.expect(")")
            kind = "semantic" if expr.lstrip().startswith('"') else "deterministic"
            value = self._unquote(expr) if kind == "semantic" else expr.strip()
            asserts.append(Assert(kind=kind, expression=value))
        return asserts

    def _read_balanced_expression(self, cursor: _Cursor) -> str:
        depth = 1
        out: list[str] = []
        while not cursor.eof():
            ch = cursor.peek()
            if ch == '"':
                quoted = cursor.read_string()
                out.append('"' + quoted.replace('"', '\\"') + '"')
                continue
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return "".join(out)
            out.append(ch)
            cursor.advance(1)
        raise ParseError("unterminated assert expression")

    @staticmethod
    def _unquote(expr: str) -> str:
        text = expr.strip()
        if text.startswith('"') and text.endswith('"'):
            return text[1:-1]
        return text


def _split_inline_comment(text: str) -> tuple[str, str | None]:
    in_string = False
    escape = False
    for i, ch in enumerate(text):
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
            return text[:i].rstrip(), text[i + 1 :].strip() or None
    return text, None


def _statement_start_error(text: str, line_num: int) -> str:
    snippet = text.strip()
    preview = snippet[:80] + ("…" if len(snippet) > 80 else "")
    first = snippet[:1]
    if first == '"':
        return (
            f"line {line_num} starts with a string literal: {preview!r}. "
            f"Every DSQL statement must begin with `<var> = <call>`, "
            f"`return <var>`, or `static <var> = <call>`. If you intended "
            f"this as a continuation of a multi-goal `sub`, put the entire "
            f"`sub \"a\", \"b\", \"c\"` on ONE line OR ensure the previous "
            f"line ends with a trailing `,` so the parser folds them."
        )
    if first == ",":
        return (
            f"line {line_num} starts with `,`: {preview!r}. The previous "
            f"line probably had no trailing comma, so the comma here is "
            f"orphaned. Either join the lines or remove the comma."
        )
    if first in "([":
        return (
            f"line {line_num} starts with {first!r}: {preview!r}. DSQL has "
            f"no bare expressions — every statement starts with an identifier."
        )
    return (
        f"line {line_num} doesn't start with a valid DSQL statement: "
        f"{preview!r}. Expected `<var> = <call>`, `return <var>`, or "
        f"`static <var> = <call>`."
    )


def _ends_with_continuation_comma(text: str) -> bool:
    """True iff `text`'s last non-whitespace, non-comment, out-of-string
    character is `,` — meaning the statement continues on the next line."""
    code, _comment = _split_inline_comment(text)
    stripped = code.rstrip()
    return stripped.endswith(",")


def _open_string_count(text: str) -> int:
    in_string = False
    escape = False
    for ch in text:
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
    return 1 if in_string else 0
