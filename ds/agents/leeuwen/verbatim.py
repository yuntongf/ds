"""Verbatim-excerpt check for the ``extract`` primitive.

Ports the same algorithm dsql uses in ``sem_extract`` so cheap-model
extracts can't sneak fabricated answers through. Every successful extract
must come with an excerpt that's actually present in the source text;
this module decides what "actually present" means.

Two-layer match (in order, both case-insensitive after normalization):

1. Literal substring after whitespace-normalize + lowercase + punctuation-
   strip — handles HTML scraping noise (NBSPs, line breaks, smart quotes,
   em-dashes) without losing the wording.
2. Multi-block fuzzy: aggregate every contiguous matching block between
   the normalized excerpt and segment. Catches verbatim spans the model
   stitched together with ``...`` or other dropped material — punctuation
   normalization removes the marker, the gap becomes whitespace, and
   ``SequenceMatcher.get_matching_blocks`` finds the spans separately
   and sums them. Accept when qualifying blocks (each ≥
   ``_EXCERPT_MIN_BLOCK_FLOOR`` chars) cover at least
   ``_EXCERPT_COVERAGE`` of the excerpt.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

# Same constants dsql uses — proven against real failure traces; lower
# coverage admits fabrications, higher rejects valid splices.
_EXCERPT_LENIENT_CAP = 2_000
_EXCERPT_COVERAGE = 0.85
_EXCERPT_MIN_BLOCK_FLOOR = 16

_PUNCT_RE = re.compile(r"[^\w\s]+", re.UNICODE)
# Matches the source header line in three forms:
#   - dsql's bare `--- SOURCE N ---`
#   - leeuwen's `--- SOURCE N (url) ---`
#   - leeuwen's annotated `--- SOURCE N (url) [search: q] [snippet: s] ---`
# Annotations are arbitrary `[...]` blocks separated by whitespace; their
# contents must not contain `]` (the writer strips it). Keeping the
# header in the matched regex means it's NOT in the segment body —
# annotation text can't accidentally pass a verbatim check.
_SOURCE_HEADER_RE = re.compile(
    r"^---\s*SOURCE\s+(\d+)(?:\s*\([^)]*\))?(?:\s+\[[^\]]*\])*\s*---\s*$",
    re.MULTILINE,
)


def normalize_for_match(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace.

    Word characters and spaces are preserved; everything else (``.,;:!?'"
    ()[]/—…``) becomes whitespace and then gets collapsed. Stable shape
    for substring + fuzzy matching."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return " ".join(cleaned.split()).strip()


def is_excerpt_match(excerpt: str, segment: str) -> bool:
    """True if ``excerpt`` plausibly came from ``segment``."""
    norm_excerpt = normalize_for_match(excerpt)
    if not norm_excerpt:
        return False
    norm_segment = normalize_for_match(segment)
    if not norm_segment:
        return False
    if norm_excerpt in norm_segment:
        return True
    sm = SequenceMatcher(None, norm_excerpt, norm_segment, autojunk=False)
    blocks = sm.get_matching_blocks()  # always ends with a sentinel size=0
    qualifying = sum(
        b.size for b in blocks if b.size >= _EXCERPT_MIN_BLOCK_FLOOR
    )
    return qualifying >= int(len(norm_excerpt) * _EXCERPT_COVERAGE)


def split_source_segments(joined_text: str, source_urls: list[str]) -> list[tuple[str, str]]:
    """Pair each source URL with its segment of the joined text.

    leeuwen's ``Sources.joined`` writes ``--- SOURCE N (url) ---`` headers
    and concatenates bodies; this reverses that so the verbatim check can
    report which source the excerpt actually came from. Falls back to
    pairing every URL with the full text when the header count and URL
    count don't line up — fuzzy matching still finds the right span,
    just without precise per-source attribution."""
    if not source_urls:
        return [("", joined_text)]
    headers = list(_SOURCE_HEADER_RE.finditer(joined_text))
    if not headers or len(headers) != len(source_urls):
        return [(u, joined_text) for u in source_urls]
    out: list[tuple[str, str]] = []
    for i, m in enumerate(headers):
        start = m.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(joined_text)
        out.append((source_urls[i], joined_text[start:end]))
    return out


def find_matching_source(
    excerpt: str, segments: list[tuple[str, str]]
) -> str | None:
    """Return the URL of the segment that contains ``excerpt`` (or
    ``None``). When fallback-paired (every URL on the full text), the
    first URL wins — the URL list is ambient context only."""
    for url, segment in segments:
        if is_excerpt_match(excerpt, segment):
            return url
    return None


def cap_excerpt(excerpt: str) -> str:
    """Clip the excerpt before matching. Long quoted spans drift further
    from the source verbatim; the cap keeps the verifier sane and
    matches dsql's behavior."""
    if len(excerpt) > _EXCERPT_LENIENT_CAP:
        return excerpt[:_EXCERPT_LENIENT_CAP]
    return excerpt
