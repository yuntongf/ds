from __future__ import annotations

from dataclasses import dataclass
from typing import Union

from .types import Entity


Binding = Union[Entity, list[Entity]]


@dataclass
class StaticEntry:
    value: Binding
    comment: str
    scope_name: str


class StaticPool:
    def __init__(self) -> None:
        self._entries: dict[str, StaticEntry] = {}

    def bind(self, name: str, value: Binding, comment: str, scope_name: str = "") -> None:
        self._entries[name] = StaticEntry(
            value=value, comment=comment, scope_name=scope_name
        )

    def lookup(self, name: str) -> Binding | None:
        entry = self._entries.get(name)
        return entry.value if entry else None

    def entry(self, name: str) -> StaticEntry | None:
        return self._entries.get(name)

    def is_bound(self, name: str) -> bool:
        return name in self._entries

    def names(self) -> list[str]:
        return list(self._entries.keys())

    def snapshot(self) -> dict[str, tuple[str, str]]:
        out: dict[str, tuple[str, str]] = {}
        for name, entry in self._entries.items():
            value = entry.value
            if isinstance(value, list):
                preview = ", ".join(e.value for e in value[:3])
                if len(value) > 3:
                    preview += f" …(+{len(value) - 3})"
                out[name] = (f"[{len(value)} items] {preview}", entry.comment)
            else:
                out[name] = (value.value, entry.comment)
        return out
