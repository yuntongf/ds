from __future__ import annotations

import ast
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Union

from .types import Entity, Source


Binding = Union[Entity, list[Entity]]


class BindingError(Exception):
    pass


@dataclass
class BindingContext:
    raw: str
    sources: list[Source] = field(default_factory=list)
    per_item_sources: list[list[Source]] | None = None


class BindingHandler(ABC):
    @abstractmethod
    def matches(self, ctx: BindingContext) -> bool: ...

    @abstractmethod
    def parse(self, ctx: BindingContext) -> Binding: ...


class JSONListHandler(BindingHandler):
    def matches(self, ctx: BindingContext) -> bool:
        text = ctx.raw.strip()
        if not (text.startswith("[") and text.endswith("]")):
            return False
        return _decode_list(text) is not None

    def parse(self, ctx: BindingContext) -> Binding:
        text = ctx.raw.strip()
        decoded = _decode_list(text)
        if decoded is None:
            raise BindingError(f"list-shaped output did not decode: {text[:80]!r}")
        return _build_list(decoded, ctx.sources, ctx.per_item_sources)


class ScalarHandler(BindingHandler):
    def matches(self, ctx: BindingContext) -> bool:
        return True

    def parse(self, ctx: BindingContext) -> Binding:
        return Entity(value=_strip_quotes(ctx.raw), sources=list(ctx.sources))


class Binder:
    def __init__(self, handlers: list[BindingHandler] | None = None) -> None:
        self.handlers: list[BindingHandler] = handlers or [
            JSONListHandler(),
            ScalarHandler(),
        ]

    def bind(
        self,
        raw: str,
        sources: list[Source] | None = None,
        per_item_sources: list[list[Source]] | None = None,
    ) -> Binding:
        ctx = BindingContext(
            raw=raw,
            sources=list(sources or []),
            per_item_sources=per_item_sources,
        )
        for handler in self.handlers:
            if handler.matches(ctx):
                return handler.parse(ctx)
        raise BindingError(f"no handler matched for raw output: {raw!r}")


_default_binder = Binder()


def bind_auto(
    raw: str,
    sources: list[Source] | None = None,
    per_item_sources: list[list[Source]] | None = None,
) -> Binding:
    """List if the text is a valid JSON list, scalar otherwise.
    Never raises — tolerant of content that happens to start with `[`."""
    return _default_binder.bind(raw, sources=sources, per_item_sources=per_item_sources)


def bind_scalar(raw: str, sources: list[Source] | None = None) -> Entity:
    """Always a scalar Entity. Surrounding quotes stripped."""
    return Entity(value=_strip_quotes(raw), sources=list(sources or []))


def bind_list(
    raw: str,
    sources: list[Source] | None = None,
    per_item_sources: list[list[Source]] | None = None,
) -> list[Entity]:
    """Strict list binding. Raises BindingError on malformed list. Accepts
    JSON arrays AND Python repr lists (so `print(['a', 'b'])` from exec
    binds correctly)."""
    text = raw.strip()
    if not text.startswith("["):
        raise BindingError(f"bind_list: expected '[' at start, got {raw[:40]!r}")
    if not text.endswith("]"):
        raise BindingError(
            "bind_list: list output starts with '[' but has no matching ']'"
        )
    decoded = _decode_list(text)
    if decoded is None:
        raise BindingError(f"bind_list: not a valid JSON or Python list: {text[:80]!r}")
    return _build_list(decoded, list(sources or []), per_item_sources)


def _decode_list(text: str) -> list | None:
    """Decode a list-shaped string. Tries JSON first, then Python literal_eval
    (for `print([...])` output from exec which uses single quotes)."""
    try:
        decoded = json.loads(text)
        if isinstance(decoded, list):
            return decoded
    except (json.JSONDecodeError, ValueError):
        pass
    try:
        decoded = ast.literal_eval(text)
        if isinstance(decoded, list):
            return decoded
    except (SyntaxError, ValueError):
        pass
    return None


bind_value = bind_auto


def _build_list(
    decoded: list,
    sources: list[Source],
    per_item_sources: list[list[Source]] | None,
) -> list[Entity]:
    result: list[Entity] = []
    for i, item in enumerate(decoded):
        if per_item_sources and i < len(per_item_sources):
            item_sources = list(per_item_sources[i])
        else:
            item_sources = list(sources)
        result.append(Entity(value=_strip_quotes(str(item)), sources=item_sources))
    return result


def _strip_quotes(text: str) -> str:
    stripped = text.strip()
    if len(stripped) < 2:
        return text
    for quote in ('"', "'"):
        if stripped.startswith(quote) and stripped.endswith(quote):
            inner = stripped[1:-1]
            if quote not in inner or f"\\{quote}" in inner:
                return inner.replace(f"\\{quote}", quote)
            return inner
    return text
