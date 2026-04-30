from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator

from .ast_nodes import (
    AliasLine,
    Arg,
    AssertLine,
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


# Python string-prefix letters (raw, bytes, formatted, unicode). The
# parser detects these followed by a quote so the redirect error can
# name the exact shape — `r'...'`, `f"..."`, `rb"..."`, etc.
_PY_STRING_PREFIXES = {"r", "b", "f", "u"}


def _detect_python_string_literal(text: str, pos: int) -> str | None:
    """Return a short label describing a Python-shaped string literal
    at `text[pos:]`, or None when the next token is something else.

    Catches:
      - bare triple-SINGLE-quotes (`'''...'''`) — DSQL uses double quotes.
      - single-letter Python prefixes (`r`, `b`, `f`, `u`) followed by
        a double or single quote (and triple variants).
      - two-letter combos (`rb`, `br`, `fr`, `rf`) followed by a quote.

    Bare `\"\"\"...\"\"\"` is NOT flagged: DSQL natively supports
    triple-double-quoted strings (handy when the content has embedded
    `\"` characters, e.g. nested phrases inside a `web_search` query).

    Used by `_parse_arg` to surface a clear redirect error before the
    identifier path catches the prefix as a name.
    """

    def _quote_at(p: int) -> str | None:
        if text.startswith("'''", p) or text.startswith('"""', p):
            return "triple-quoted"
        if p < len(text) and text[p] in ("'", '"'):
            return "single- or double-quoted"
        return None

    # Bare triple-SINGLE-quotes — Python-only form.
    if text.startswith("'''", pos):
        return "triple-single-quoted Python string (`'''...'''`)"
    # Two-letter prefix + quote.
    if (
        pos + 2 < len(text)
        and text[pos].lower() in _PY_STRING_PREFIXES
        and text[pos + 1].lower() in _PY_STRING_PREFIXES
        and text[pos].lower() != text[pos + 1].lower()
    ):
        kind = _quote_at(pos + 2)
        if kind is not None:
            return f"Python {text[pos:pos+2]!r}-prefixed {kind} string"
    # Single-letter prefix + quote.
    if (
        pos + 1 < len(text)
        and text[pos].lower() in _PY_STRING_PREFIXES
    ):
        kind = _quote_at(pos + 1)
        if kind is not None:
            return f"Python {text[pos]!r}-prefixed {kind} string"
    return None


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
        # Triple-double-quoted DSQL strings: `"""..."""`. Greedy — the
        # first `"""` after the opener closes. Embedded `"` and `""`
        # pass through as content, which is the whole point of this
        # form (e.g. `web_search("""find "term A" in "term B" """)`
        # without escaping every quote). No escape processing —
        # backslashes are literal.
        if self.text.startswith('"""', self.pos):
            self.pos += 3
            start = self.pos
            close = self.text.find('"""', self.pos)
            if close == -1:
                raise ParseError("unterminated triple-quoted string")
            value = self.text[start:close]
            self.pos = close + 3
            return value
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
                # The trailing-suffix `@assert(...)` form was removed.
                # Asserts are now standalone `assert(...)` statements.
                # The redirect below makes the LLM pivot quickly when
                # it falls back to the old syntax from training memory.
                raise ParseError(
                    f"line {i + 1}: `@assert(...)` suffix syntax has been "
                    f"removed. Use a standalone `assert(<predicate>)` line "
                    f"instead — e.g. `assert(len(urls) == 5)` on its own "
                    f"line. A failed standalone assert records the failure "
                    f"but leaves the previously-bound variable available "
                    f"for the next turn to use differently."
                )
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
        if self._peek_keyword(cursor, "return"):
            cursor.advance(len("return"))
            cursor.skip_ws()
            # Bare `return` (no variable) — forfeit the scope. The
            # interpreter hands the parent an empty/forfeited trace so the
            # parent treats this sub as failed rather than receiving a
            # fabricated answer.
            if cursor.eof():
                return ReturnLine(
                    variable="", line_number=line_num, comment=trailing_comment
                )
            try:
                var = cursor.read_ident()
            except ParseError as e:
                raise ParseError(
                    f"`return` at line {line_num} expects a single bound "
                    f"variable name (e.g. `return ans`), or bare `return` "
                    f"(no argument) to forfeit. Got {text.strip()!r}"
                ) from e
            cursor.skip_ws()
            if not cursor.eof():
                raise ParseError(
                    f"`return` at line {line_num} expects ONLY a single "
                    f"variable name (e.g. `return ans`) or bare `return` to "
                    f"forfeit. Trailing content after the name is not allowed "
                    f"(got {text.strip()!r}). If the value lives across two "
                    f"words, bind it to a variable first via a primitive, "
                    f"then `return <var>`."
                )
            return ReturnLine(
                variable=var, line_number=line_num, comment=trailing_comment
            )
        if self._peek_keyword(cursor, "assert", allow_paren=True):
            cursor.advance(len("assert"))
            cursor.skip_ws()
            cursor.expect("(")
            expression = self._read_balanced_expression(cursor)
            cursor.expect(")")
            cursor.skip_ws()
            if not cursor.eof():
                raise ParseError(
                    f"`assert(...)` at line {line_num} expects ONLY the "
                    f"predicate inside the parens (no trailing content). "
                    f"Got {text.strip()!r}."
                )
            kind = "semantic" if expression.lstrip().startswith('"') else "deterministic"
            value = self._unquote(expression) if kind == "semantic" else expression.strip()
            return AssertLine(
                expression=value,
                kind=kind,
                line_number=line_num,
                comment=trailing_comment,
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
        # `var[] = ...` LHS marker syntax has been removed. The runtime
        # tracks list-vs-scalar implicitly from the actual bound value.
        # Catch a stale `var[]` here with a redirect so the LLM rewrites.
        if cursor.peek() == "[":
            raise ParseError(
                f"line {line_num}: `{var}[]` LHS syntax has been removed. "
                f"Drop the `[]` — write `{var} = <call>`. The runtime tracks "
                f"list-vs-scalar implicitly from the value."
            )
        # Detect bare-call shapes like `web_search("q")` or `fetch(url)`
        # — the LLM forgot the `var = ` binding. DSQL requires every
        # call to bind a variable. Surface this with a clear redirect
        # before the cursor.expect("=") fires its generic "expected '='"
        # error, which doesn't tell the LLM what's actually wrong.
        if cursor.peek() == "(":
            raise ParseError(
                f"line {line_num}: missing variable binding — `{var}(...)` "
                f"is a bare call with no LHS. DSQL requires every call to "
                f"bind a variable: write `result = {var}(...)`. Even "
                f"one-shot scouting calls (e.g. `web_search`) need a "
                f"binding so the result lands in CURRENT VARIABLES."
            )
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
            goal = self._parse_sub_goal(cursor, var, line_num)
            line = SubLine(
                variable=var,
                goal=goal,
                line_number=line_num,
            )
        elif cursor.peek() == "[":
            raise ParseError(
                f"line {line_num}: array literal `[a, b, ...]` syntax has been "
                f"removed. Use the `list(...)` primitive instead: "
                f"`{var} = list(a, b, c)`."
            )
        else:
            ident = cursor.read_ident()
            cursor.skip_ws()
            if cursor.peek() == "(":
                cursor.advance(1)
                args = self._parse_args(cursor)
                cursor.expect(")")
                line = PrimitiveLine(
                    variable=var,
                    function_name=ident,
                    args=args,
                    line_number=line_num,
                )
            elif cursor.peek() == "[":
                cursor.advance(1)
                cursor.skip_ws()
                idx = cursor.read_int()
                cursor.skip_ws()
                cursor.expect("]")
                line = AliasLine(
                    variable=var,
                    source_name=ident,
                    source_index=idx,
                    line_number=line_num,
                )
            else:
                line = AliasLine(
                    variable=var,
                    source_name=ident,
                    source_index=None,
                    line_number=line_num,
                )
        cursor.skip_ws()
        if not cursor.eof():
            leftover = cursor.text[cursor.pos :].strip()
            if leftover.startswith("@assert"):
                raise ParseError(
                    f"line {line_num}: `@assert(...)` suffix syntax has been "
                    f"removed. Use a standalone `assert(<predicate>)` line "
                    f"instead — e.g. emit `assert(len(urls) == 5)` on its "
                    f"own line. A failed standalone assert records the "
                    f"failure but leaves the previously-bound variable "
                    f"available for the next turn to use differently."
                )
            raise ParseError(
                f"line {line_num}: trailing content after the statement: "
                f"{leftover!r}. Each DSQL statement is one logical line."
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
        return line

    @staticmethod
    def _peek_keyword(
        cursor: _Cursor,
        word: str,
        allow_quote: bool = False,
        allow_paren: bool = False,
    ) -> bool:
        if not cursor.text.startswith(word, cursor.pos):
            return False
        follow = cursor.text[cursor.pos + len(word) : cursor.pos + len(word) + 1]
        # Word boundary required: any whitespace counts (logical lines
        # may glue raw lines with `\n`). Without this check, identifiers
        # that START with a keyword (`returning_...`, `static_pool_...`,
        # `sub_results`) would be misparsed as keywords. End-of-text
        # also counts so a bare `return` (forfeit) is recognized.
        if follow == "" or follow in (" ", "\t", "\n", "\r"):
            return True
        if allow_quote and follow == '"':
            return True
        if allow_paren and follow == "(":
            return True
        return False

    def _parse_sub_goal(self, cursor: _Cursor, var: str, line_num: int) -> str:
        """Read the single goal string after `sub`.

        Multi-goal `sub` (the old diversified form `sub "a", "b"`) is
        rejected at parse time — diversification is now an explicit
        pattern: emit several single-goal `sub`s, then `merge(...)` their
        results when you're ready.
        """
        goal = cursor.read_string()
        cursor.skip_ws()
        if cursor.peek() == "," and cursor.text[cursor.pos + 1 : cursor.pos + 2].strip() in ('"', ""):
            # A trailing `"` after the comma is the legacy diversified
            # form. We catch it here with a clear redirect instead of
            # silently dropping branches.
            saved = cursor.pos
            cursor.advance(1)
            cursor.skip_ws()
            if cursor.peek() == '"':
                raise ParseError(
                    f"line {line_num}: multi-goal `sub` is no longer "
                    f"supported. Emit each path as its own single-goal "
                    f"`sub`, then merge: `r1 = sub \"...\"`, `r2 = sub "
                    f"\"...\"`, `{var} = merge(r1, r2)`."
                )
            cursor.pos = saved
        return goal

    def _parse_list_call_args(self, cursor: _Cursor) -> list[Arg]:
        """Parse the args of an inline `list(...)` arg. Same shape rules
        as a top-level `xs = list(...)` call: only `ref` / `index`
        elements are accepted; literals (`"foo"`, `42`) and nested
        `list(...)` are rejected so each element carries provenance into
        the surrounding primitive's input edges.
        """
        args: list[Arg] = []
        cursor.skip_ws()
        if cursor.peek() == ")":
            return args
        while True:
            cursor.skip_ws()
            if cursor.peek() == '"':
                raise ParseError(
                    f"position {cursor.pos}: inline `list(...)` rejects "
                    f"string literals — every element must be a bound "
                    f"variable name (`a`) or an indexed list ref (`xs[0]`)."
                )
            if self._peek_int(cursor):
                raise ParseError(
                    f"position {cursor.pos}: inline `list(...)` rejects "
                    f"numeric literals — every element must be a bound "
                    f"variable."
                )
            ident = cursor.read_ident()
            cursor.skip_ws()
            if cursor.peek() == "(":
                raise ParseError(
                    f"position {cursor.pos}: nested calls inside an "
                    f"inline `list(...)` are not allowed — bind the "
                    f"intermediate value first."
                )
            if cursor.peek() == "[":
                cursor.advance(1)
                cursor.skip_ws()
                idx = cursor.read_int()
                cursor.skip_ws()
                cursor.expect("]")
                args.append(Arg(kind="index", value=ident, index=idx))
            else:
                args.append(Arg(kind="ref", value=ident))
            cursor.skip_ws()
            if cursor.peek() == ",":
                cursor.advance(1)
                continue
            break
        return args

    def _parse_args(self, cursor: _Cursor) -> list[Arg]:
        args: list[Arg] = []
        cursor.skip_ws()
        if cursor.peek() == ")":
            return args
        while True:
            cursor.skip_ws()
            args.append(self._parse_arg(cursor))
            cursor.skip_ws()
            ch = cursor.peek()
            if ch == ",":
                cursor.advance(1)
                continue
            if ch == ")":
                break
            # Anything else after a successfully-parsed arg means the
            # LLM emitted prose without quotes — e.g.
            # `web_search(There is a MMORPG game...)`. The first word
            # parses as a `ref`, then we see another word-character.
            # A clear redirect saves the LLM a turn.
            if ch.isalpha() or ch == "_":
                snippet = cursor.text[cursor.pos : cursor.pos + 60].strip()
                raise ParseError(
                    f"unquoted prose in arg list at position {cursor.pos} "
                    f"(...{snippet!r}...): string arguments MUST be in "
                    f"double quotes — e.g. `web_search(\"my full query "
                    f"text\")`. The first arg of a primitive is parsed "
                    f"as a bare identifier (variable reference) when not "
                    f"quoted, and trailing words after the identifier "
                    f"are a syntax error."
                )
            break
        return args

    def _parse_for(self, cursor: _Cursor, var: str, line_num: int) -> ForLine:
        """`var = for x in xs: <call>`. Body is a single sub or
        primitive call. The loop variable `x` is bound in the scope's
        symbol table for each iteration; the body's bound result is
        collected into the per-iteration output (one item per
        successful iteration).
        """
        cursor.advance(3)  # consume "for"
        cursor.skip_ws()
        try:
            item_name = cursor.read_ident()
        except ParseError as e:
            raise ParseError(
                f"line {line_num}: `for` expects an identifier (the "
                f"loop variable). Form: `var = for x in xs: <call>`."
            ) from e
        cursor.skip_ws()
        if not self._peek_keyword(cursor, "in"):
            raise ParseError(
                f"line {line_num}: expected 'in' after `for {item_name}`. "
                f"Form: `var = for {item_name} in <list_var>: <call>`."
            )
        cursor.advance(2)  # consume "in"
        cursor.skip_ws()
        try:
            list_name = cursor.read_ident()
        except ParseError as e:
            raise ParseError(
                f"line {line_num}: `for {item_name} in <name>` — the "
                f"name after `in` must be a bound list-typed variable."
            ) from e
        cursor.skip_ws()
        cursor.expect(":")
        cursor.skip_ws()
        body = self._parse_for_body(cursor, line_num)
        return ForLine(
            variable=var,
            item_name=item_name,
            list_name=list_name,
            body=body,
            line_number=line_num,
        )

    def _parse_for_body(
        self, cursor: _Cursor, line_num: int
    ) -> "SubLine | PrimitiveLine":
        """Body of a for-loop: a single `sub "..."` or primitive call.
        The bound `variable` is the sentinel `_for_body` — the
        interpreter never writes it to the symbol table; per-iteration
        results flow through the for-line's own `variable`."""
        cursor.skip_ws()
        if self._peek_keyword(cursor, "sub", allow_quote=True):
            cursor.advance(3)
            cursor.skip_ws()
            goal = cursor.read_string()
            return SubLine(
                variable="_for_body", goal=goal, line_number=line_num
            )
        try:
            ident = cursor.read_ident()
        except ParseError as e:
            raise ParseError(
                f"line {line_num}: for-loop body must be a single "
                f"`sub \"...\"` or primitive call, e.g. `for u in urls: "
                f"fetch(u)` or `for c in countries: sub \"do something "
                f"with ${{c}}\"`."
            ) from e
        cursor.skip_ws()
        if cursor.peek() != "(":
            raise ParseError(
                f"line {line_num}: for-loop body `{ident}` must be a "
                f"primitive call (e.g. `{ident}(...)`)."
            )
        cursor.advance(1)
        args = self._parse_args(cursor)
        cursor.expect(")")
        return PrimitiveLine(
            variable="_for_body",
            function_name=ident,
            args=args,
            line_number=line_num,
        )

    def _parse_arg(self, cursor: _Cursor) -> Arg:
        if cursor.peek() == "[":
            # Inline array `fetch([a, b])` syntax has been removed. Bind
            # the list with the `list(...)` primitive on a prior line and
            # pass the binding by name.
            raise ParseError(
                f"position {cursor.pos}: inline array `[a, b, ...]` syntax "
                f"has been removed. Bind the list first via "
                f"`xs = list(a, b, ...)` and pass `xs` by name."
            )
        # Detect Python-shaped string literals BEFORE the identifier
        # path catches the `r` / `b` / `f` / `u` prefix as a name.
        # DSQL only supports double-quoted single-line strings; escape
        # newlines as `\n`, quotes as `\"`, backslashes as `\\`.
        py_string_kind = _detect_python_string_literal(
            cursor.text, cursor.pos
        )
        if py_string_kind is not None:
            raise ParseError(
                f"position {cursor.pos}: argument looks like a Python "
                f"string literal ({py_string_kind}). DSQL primitives "
                f"accept ONLY DOUBLE-QUOTED single-line strings — escape "
                f"newlines as `\\n`, double quotes as `\\\"`, backslashes "
                f"as `\\\\`. Rewrite e.g. `python(r'''import re\\nx=1''')` "
                f"as `python(\"import re\\nx=1\")`."
            )
        if cursor.peek() == "'":
            raise ParseError(
                f"position {cursor.pos}: single-quoted strings are not "
                f"supported. DSQL string literals MUST use double quotes "
                f"— rewrite `'...'` as `\"...\"`."
            )
        if cursor.peek() == '"':
            return Arg(kind="string", value=cursor.read_string())
        if self._peek_int(cursor):
            n = cursor.read_int()
            return Arg(kind="int", value=str(n))
        ident = cursor.read_ident()
        cursor.skip_ws()
        if cursor.peek() == "(" and ident == "list":
            # Inline `list(...)` arg: same shape rules as a top-level
            # `xs = list(...)` — only `ref` / `index` elements, no
            # literals, no further nesting. Lets the LLM splice
            # individual refs into a primitive's arg list without
            # having to bind a throwaway variable first
            # (`fetch(list(urls[0], urls[1]))`).
            cursor.advance(1)
            elements = self._parse_list_call_args(cursor)
            cursor.expect(")")
            return Arg(kind="list_call", value="list", nested_args=elements)
        if cursor.peek() == "[":
            cursor.advance(1)
            cursor.skip_ws()
            idx = cursor.read_int()
            cursor.skip_ws()
            cursor.expect("]")
            return Arg(kind="index", value=ident, index=idx)
        # `<ident>=` in an arg position is the LLM trying Python-style
        # keyword arguments (e.g. `web_search("q", k=10)`). DSQL is
        # positional-only — surface this with a clear redirect instead
        # of a downstream "expected ')'" message that doesn't tell the
        # LLM what's actually wrong.
        if cursor.peek() == "=" and cursor.text[cursor.pos + 1 : cursor.pos + 2] != "=":
            raise ParseError(
                f"keyword argument `{ident}=...` at position {cursor.pos} — "
                f"DSQL primitives take positional arguments only. Drop the "
                f"`{ident}=` and pass the value positionally (e.g. "
                f'`web_search("query", 10)` instead of `web_search("query", '
                f"k=10)`)."
            )
        return Arg(kind="ref", value=ident)

    @staticmethod
    def _peek_int(cursor: _Cursor) -> bool:
        ch = cursor.peek()
        if ch.isdigit():
            return True
        if ch == "-" and cursor.text[cursor.pos + 1 : cursor.pos + 2].isdigit():
            return True
        return False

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
    in_triple = False
    escape = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if escape:
            escape = False
            i += 1
            continue
        if in_triple:
            if text.startswith('"""', i):
                in_triple = False
                i += 3
                continue
            i += 1
            continue
        if in_string:
            if ch == "\\":
                escape = True
                i += 1
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if text.startswith('"""', i):
            in_triple = True
            i += 3
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue
        if ch == "#":
            return text[:i].rstrip(), text[i + 1 :].strip() or None
        i += 1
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
    in_triple = False
    escape = False
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if escape:
            escape = False
            i += 1
            continue
        if in_triple:
            if text.startswith('"""', i):
                in_triple = False
                i += 3
                continue
            i += 1
            continue
        if in_string:
            if ch == "\\":
                escape = True
                i += 1
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if text.startswith('"""', i):
            in_triple = True
            i += 3
            continue
        if ch == '"':
            in_string = True
        i += 1
    return 1 if (in_string or in_triple) else 0
