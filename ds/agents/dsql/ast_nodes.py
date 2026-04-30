from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Union


ArgKind = Literal["string", "ref", "index", "int", "list_call"]


@dataclass
class Arg:
    kind: ArgKind
    value: str
    index: int | None = None
    # Set when `kind == "list_call"` for inline `list(...)` args like
    # `fetch(list(urls[0], urls[1]))`. Each element is itself a `ref` or
    # `index` Arg — same shape rules as a top-level `xs = list(...)`.
    # Empty for every other arg kind.
    nested_args: list["Arg"] | None = None


@dataclass
class SubLine:
    variable: str
    goal: str = ""
    line_number: int = 0
    static: bool = False
    comment: str | None = None

    @property
    def instruction(self) -> str:
        return self.goal


@dataclass
class PrimitiveLine:
    variable: str
    function_name: str
    args: list[Arg] = field(default_factory=list)
    line_number: int = 0
    static: bool = False
    comment: str | None = None


@dataclass
class ReturnLine:
    variable: str
    line_number: int = 0
    comment: str | None = None


@dataclass
class AliasLine:
    variable: str
    source_name: str
    source_index: int | None = None
    line_number: int = 0
    static: bool = False
    comment: str | None = None


@dataclass
class ForLine:
    """`var = for x in xs: <call>` — fan a single primitive or sub
    over each element of a list-typed binding.

    Body is a `SubLine` or `PrimitiveLine` with `variable="_for_body"`
    (a sentinel — its bound result is collected into the per-iteration
    output, never written to the symbol table). The loop variable
    `item_name` is bound in the scope's symbol table for each iteration
    and restored / removed at the end so the loop doesn't leak its
    iteration var.

    Failed iterations are skipped (the for-line as a whole succeeds
    if AT LEAST one iteration produced a result; if every iteration
    failed, the for-line fails too).
    """

    variable: str
    item_name: str
    list_name: str
    body: "SubLine | PrimitiveLine"
    line_number: int = 0
    static: bool = False
    comment: str | None = None


@dataclass
class AssertLine:
    """`assert(<predicate>)` — standalone side-effect line. Evaluates
    the predicate against the current symbol table; never binds a
    variable. A failed assert records a `(FAIL)` history entry but
    leaves the symbol table untouched, so a previously-bound variable
    that fails an assertion (e.g. wrong format) remains available for
    the next turn to use differently.

    Predicate kinds:
      - "deterministic": evaluated by `predicates.evaluate` against
        the symbol table (e.g. `len(urls) == 5`, `urls.is_nonempty`).
      - "semantic": a quoted string with optional `${var}` references
        substituted in, then judged by `sem_judge` (claim + evidence).
    """

    expression: str
    kind: str  # "deterministic" | "semantic"
    line_number: int = 0
    comment: str | None = None


Line = Union[SubLine, PrimitiveLine, AliasLine, ReturnLine, AssertLine, ForLine]


@dataclass
class Program:
    lines: list[Line] = field(default_factory=list)

    def variables_defined(self) -> set[str]:
        out: set[str] = set()
        for line in self.lines:
            if isinstance(line, (SubLine, PrimitiveLine, AliasLine, ForLine)):
                out.add(line.variable)
        return out
