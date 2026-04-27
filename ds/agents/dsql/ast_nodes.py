from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Union


AssertKind = Literal["deterministic", "semantic"]
ArgKind = Literal["string", "ref", "index", "int"]


@dataclass
class Assert:
    kind: AssertKind
    expression: str


@dataclass
class Arg:
    kind: ArgKind
    value: str
    index: int | None = None


@dataclass
class SubLine:
    variable: str
    goals: list[str] = field(default_factory=list)
    asserts: list[Assert] = field(default_factory=list)
    line_number: int = 0
    static: bool = False
    comment: str | None = None
    is_list_typed: bool = False

    @property
    def instruction(self) -> str:
        if not self.goals:
            return ""
        return self.goals[0]

    @property
    def is_diversified(self) -> bool:
        return len(self.goals) > 1


@dataclass
class PrimitiveLine:
    variable: str
    function_name: str
    args: list[Arg] = field(default_factory=list)
    asserts: list[Assert] = field(default_factory=list)
    line_number: int = 0
    static: bool = False
    comment: str | None = None
    is_list_typed: bool = False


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
    asserts: list[Assert] = field(default_factory=list)
    line_number: int = 0
    static: bool = False
    comment: str | None = None
    is_list_typed: bool = False


@dataclass
class ForLine:
    variable: str
    item_name: str
    list_name: str
    body: "SubLine | PrimitiveLine"
    asserts: list[Assert] = field(default_factory=list)
    line_number: int = 0
    static: bool = False
    comment: str | None = None
    is_list_typed: bool = False


Line = Union[SubLine, PrimitiveLine, ForLine, AliasLine, ReturnLine]


@dataclass
class Program:
    lines: list[Line] = field(default_factory=list)

    def variables_defined(self) -> set[str]:
        out: set[str] = set()
        for line in self.lines:
            if isinstance(line, (SubLine, PrimitiveLine, ForLine, AliasLine)):
                out.add(line.variable)
        return out
