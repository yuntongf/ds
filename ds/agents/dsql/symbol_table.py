from __future__ import annotations

import re
from typing import Union

from .ast_nodes import Arg
from .types import Entity


Binding = Union[Entity, list[Entity]]


_INTERP_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class SymbolTable:
    def __init__(self) -> None:
        self._bindings: dict[str, Binding] = {}

    def bind(self, name: str, value: Binding) -> None:
        self._bindings[name] = value

    def lookup(self, name: str) -> Binding | None:
        return self._bindings.get(name)

    def is_bound(self, name: str) -> bool:
        return name in self._bindings

    def names(self) -> list[str]:
        return list(self._bindings.keys())

    def resolve_arg(self, arg: Arg) -> Entity:
        if arg.kind == "string":
            return Entity(value=self.substitute(arg.value), sources=[])
        if arg.kind == "int":
            return Entity(value=arg.value, sources=[])
        if arg.kind == "ref":
            binding = self._bindings.get(arg.value)
            if binding is None:
                raise KeyError(arg.value)
            if isinstance(binding, list):
                raise TypeError(
                    f"{arg.value!r} is a list; index it with {arg.value}[k] or "
                    f"use a list-accepting primitive (e.g. sem_filter)"
                )
            return binding
        if arg.kind == "index":
            binding = self._bindings.get(arg.value)
            if binding is None:
                raise KeyError(arg.value)
            if not isinstance(binding, list):
                raise TypeError(f"{arg.value!r} is not a list")
            assert arg.index is not None
            if arg.index < 0 or arg.index >= len(binding):
                raise IndexError(f"{arg.value}[{arg.index}] out of bounds")
            return binding[arg.index]
        raise ValueError(f"unknown arg kind: {arg.kind!r}")

    def substitute(self, template: str) -> str:
        def repl(match: re.Match[str]) -> str:
            binding = self._bindings.get(match.group(1))
            if binding is None:
                return match.group(0)
            if isinstance(binding, list):
                return ", ".join(item.value for item in binding)
            return binding.value

        return _INTERP_RE.sub(repl, template)

    def sources_snapshot(self) -> dict[str, list[str]]:
        """Per-variable list of unique source URLs, ordered by first appearance.

        For list-typed bindings, the union of every item's sources is
        returned (so the prompt can show "this list came from these N
        URLs" without listing per-item provenance). For scalars, just
        the bound Entity's sources. Empty list if the binding carries no
        sourced provenance (e.g. a literal-driven `exec` output).
        """
        out: dict[str, list[str]] = {}
        for name, binding in self._bindings.items():
            urls: list[str] = []
            seen: set[str] = set()
            entities = binding if isinstance(binding, list) else [binding]
            for entity in entities:
                for source in entity.sources:
                    if source.url and source.url not in seen:
                        seen.add(source.url)
                        urls.append(source.url)
            out[name] = urls
        return out

    def snapshot(self) -> dict[str, str]:
        out: dict[str, str] = {}
        for name, binding in self._bindings.items():
            if isinstance(binding, list):
                if not binding:
                    out[name] = "(empty list)"
                else:
                    # Short roster view: just enough for the LLM to know
                    # the shape and recognize the first couple of items.
                    # The full list (every URL/QUERY/SNIPPET) is in the
                    # scope's EXECUTION SO FAR section, so duplicating
                    # all items here would just inflate the prompt.
                    preview = ", ".join(item.value for item in binding[:3])
                    suffix = (
                        f" …(+{len(binding) - 3} more)"
                        if len(binding) > 3
                        else ""
                    )
                    out[name] = f"[{len(binding)} items] {preview}{suffix}"
            else:
                out[name] = binding.value
        return out

    def copy(self) -> "SymbolTable":
        clone = SymbolTable()
        clone._bindings = dict(self._bindings)
        return clone

    def source_overlap(self, var_a: str, var_b: str) -> set[str]:
        a, b = self._bindings.get(var_a), self._bindings.get(var_b)
        return _source_ids(a) & _source_ids(b)

    def all_sources_for(self, var: str) -> set[str]:
        return _source_ids(self._bindings.get(var))

    def independence_score(self, var: str) -> float:
        binding = self._bindings.get(var)
        if not isinstance(binding, list) or not binding:
            return 0.0
        seen: set[str] = set()
        independent = 0
        for entity in binding:
            ids = entity.source_ids()
            if not ids.issubset(seen):
                independent += 1
                seen |= ids
        return independent / len(binding)


def _source_ids(binding: Binding | None) -> set[str]:
    if binding is None:
        return set()
    if isinstance(binding, list):
        out: set[str] = set()
        for entity in binding:
            out |= entity.source_ids()
        return out
    return binding.source_ids()
