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


@dataclass
class Entity:
    value: str
    sources: list[Source] = field(default_factory=list)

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
    child_history: object | None = None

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
