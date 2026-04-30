from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from urllib.parse import urlparse, urlunparse


def canonicalize_url(url: str) -> str:
    try:
        parsed = urlparse(url)
    except ValueError:
        return url
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))


def hash_content(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]


def is_url(text: str) -> bool:
    return isinstance(text, str) and text.startswith(("http://", "https://"))


@dataclass(frozen=True)
class Source:
    source_id: str
    url: str
    passage: str
    query_used: str = ""
    retrieved_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    @staticmethod
    def from_url(url: str, passage: str, query_used: str = "") -> "Source":
        return Source(
            source_id=canonicalize_url(url),
            url=url,
            passage=passage,
            query_used=query_used,
        )

    @staticmethod
    def from_code(scheme: str, code: str, output: str) -> "Source":
        sid = f"{scheme}://{hash_content(code)}"
        return Source(source_id=sid, url=sid, passage=output, query_used=code)

    def same_origin(self, other: "Source") -> bool:
        return self.source_id == other.source_id

    def with_passage(self, passage: str) -> "Source":
        """Return a new Source carrying the same identity but a
        different `passage`. Used by `sem_extract` to narrow the
        passage to the verbatim excerpt that supported the answer."""
        return Source(
            source_id=self.source_id,
            url=self.url,
            passage=passage,
            query_used=self.query_used,
            retrieved_at=self.retrieved_at,
        )


@dataclass
class Entity:
    value: str
    sources: list[Source] = field(default_factory=list)
    # The flat sequence of DSQL lines that produced this binding, walked
    # back through the producing scope's variable graph and inlined
    # across `sub` boundaries. Populated at sub-return crossings — local
    # primitive bindings leave it empty (the scope's `var_graph` is the
    # authoritative source if you want the pipeline of an in-scope
    # variable; this field is the convenience copy that ships with
    # values returned from a child scope).
    pipeline: list[str] = field(default_factory=list)

    @staticmethod
    def unresolved() -> "Entity":
        return Entity(value="", sources=[])

    def source_ids(self) -> set[str]:
        return {s.source_id for s in self.sources}

    def has_sources(self) -> bool:
        return len(self.source_ids()) > 0

    def is_nonempty(self) -> bool:
        return bool(self.value.strip())

    def source_overlap(self, other: "Entity") -> set[str]:
        return self.source_ids() & other.source_ids()

    def as_text(self) -> str:
        return self.value


@dataclass
class ExecutionResult:
    success: bool
    value: Entity | list[Entity] | None = None
    error: str | None = None
    warning: str | None = None
    content_summary: str | None = None
    # The child scope's pipeline for the returned variable, set only by
    # `_execute_sub` when the child returned cleanly. Used by the parent
    # scope to populate the new edge's `sub_pipeline` so its own
    # pipeline walks can inline the child's code path. This is the ONLY
    # cross-scope channel that surfaces the child's work — there is
    # intentionally no `child_history` field; the parent doesn't need
    # to see the child's full trace, just the lines that produced the
    # returned value.
    child_pipeline: list[str] = field(default_factory=list)

    @property
    def entity(self) -> Entity | list[Entity] | None:
        return self.value


def merge_sources(*entities: Entity) -> list[Source]:
    seen: set[str] = set()
    out: list[Source] = []
    for entity in entities:
        for source in entity.sources:
            if source.source_id not in seen:
                seen.add(source.source_id)
                out.append(source)
    return out
