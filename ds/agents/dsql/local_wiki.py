"""Local Wikipedia search/fetch backend backed by a SQLite FTS5 index.

Vendored from monaco/bench/strategy_search/primitives/{fts5_wiki,wikipedia}.py
to avoid the cross-repo import. Only the disk-backed FTS5 corpus + dataclasses
are kept; the live MediaWiki API path was dropped (we always read from disk).

Built once via the upstream `build_fts5_index.py` and queried via
`FTS5WikiCorpus`. The `LocalWikipediaSearch` / `LocalWikipediaFetcher`
adapters at the bottom of this file conform to dsql's `SearchProvider`
/ `Fetcher` ABCs so the agent can swap retrieval backends without
caring about the Wikipedia layer.

URL convention for adapter results: `wiki://<title>` — synthetic, never
sent over the network. The fetcher recognizes this scheme and pulls
the page from the local DB; if the indexed page carries an upstream
`url` field, the adapter prefers that for display so traces show real
Wikipedia URLs while retrieval stays local.
"""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, unquote

from .primitives import Fetcher, PrimitiveError, SearchProvider, _FETCH_FULL_CAP


# ── Dataclasses (vendored from wikipedia.py) ────────────────────────────


@dataclass
class WikiSearchResult:
    title: str
    snippet: str
    page_id: int = 0


@dataclass
class WikiSection:
    title: str
    content: str
    level: int = 2


@dataclass
class WikiPage:
    title: str
    page_id: int
    sections: list[WikiSection] = field(default_factory=list)
    full_text: str = ""
    url: str = ""


# ── FTS5 corpus (vendored from fts5_wiki.py) ────────────────────────────


class FTS5WikiCorpus:
    """Wikipedia corpus backed by a SQLite FTS5 index.

    BM25-ranked search over all pages and sections.
    Disk-based — uses ~50 MB RAM regardless of corpus size.
    """

    def __init__(self, db_path: str | Path = "wiki_index.db") -> None:
        self._db_path = Path(db_path)
        self._local = threading.local()
        self._initialized = False

    def _get_conn(self) -> sqlite3.Connection:
        # Per-thread connection — SQLite connections can't be shared across threads
        conn = getattr(self._local, "conn", None)
        if conn is None:
            if not self._db_path.exists():
                raise FileNotFoundError(
                    f"FTS5 index not found at {self._db_path}. Build it first with "
                    f"monaco's `build_fts5_index.py` (see "
                    f"strategy_search/primitives/build_fts5_index.py)."
                )
            conn = sqlite3.connect(str(self._db_path))
            conn.row_factory = sqlite3.Row
            self._local.conn = conn

            # Print stats once on first connection — useful confirmation
            # that the right DB is loaded; later threads stay quiet.
            if not self._initialized:
                self._initialized = True
                page_count = conn.execute("SELECT COUNT(*) FROM pages").fetchone()[0]
                section_count = conn.execute(
                    "SELECT COUNT(*) FROM sections"
                ).fetchone()[0]
                sys.stderr.write(
                    f"[FTS5 WIKI] Opened {self._db_path}: "
                    f"{page_count:,} pages, {section_count:,} sections\n"
                )
        return conn

    def search(self, query: str, limit: int = 10) -> list[WikiSearchResult]:
        """BM25-ranked search over sections, deduplicated by page.

        Uses the sections_fts index (fast) and groups results by page
        title, keeping the best-scoring section's snippet for each page.
        Never raises — returns empty list on any FTS5 error.
        """
        conn = self._get_conn()

        safe_query = _fts5_escape(query)
        if not safe_query:
            return []

        try:
            rows = conn.execute(
                "SELECT page_title, content, rank "
                "FROM sections_fts "
                "WHERE sections_fts MATCH ? "
                "ORDER BY rank "
                "LIMIT ?",
                (safe_query, limit * 5),
            ).fetchall()
        except sqlite3.Error:
            return []

        seen_titles: set[str] = set()
        results: list[WikiSearchResult] = []
        for row in rows:
            title = row["page_title"]
            if title in seen_titles:
                continue
            seen_titles.add(title)
            snippet = row["content"][:200] if row["content"] else ""
            results.append(WikiSearchResult(title=title, snippet=snippet, page_id=0))
            if len(results) >= limit:
                break

        return results

    def fetch_page(self, title: str) -> WikiPage:
        """Fetch a page by exact title (case-insensitive). Falls back to a
        single-result search when the title isn't an exact match."""
        conn = self._get_conn()

        row = conn.execute(
            "SELECT title, full_text, url, sections_json "
            "FROM pages WHERE title = ? COLLATE NOCASE",
            (title,),
        ).fetchone()

        if row is None:
            results = self.search(title, limit=1)
            if results:
                return self.fetch_page(results[0].title)
            return WikiPage(title=title, page_id=0)

        sections: list[WikiSection] = []
        try:
            sec_data = json.loads(row["sections_json"]) if row["sections_json"] else []
            sections = [
                WikiSection(
                    title=s.get("title", ""),
                    content=s.get("content", ""),
                    level=s.get("level", 2),
                )
                for s in sec_data
            ]
        except (json.JSONDecodeError, TypeError):
            pass

        return WikiPage(
            title=row["title"],
            page_id=0,
            sections=sections,
            full_text=row["full_text"] or "",
            url=row["url"] or "",
        )

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn:
            conn.close()
            self._local.conn = None


_FTS5_RESERVED = {"and", "or", "not", "near"}

# Common English stopwords — dropped before FTS5 matching so BM25 scores
# reflect content-term overlap instead of being skewed by ubiquitous
# function words. Keep this list close to the upstream version so query
# behavior matches monaco_bench's evaluation runs.
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "as", "into", "through", "during",
    "before", "after", "above", "below", "between", "out", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when",
    "where", "why", "how", "all", "each", "every", "both", "few", "more",
    "most", "other", "some", "such", "no", "only", "own", "same", "so",
    "than", "too", "very", "just", "about", "up", "its", "it", "he", "she",
    "they", "them", "their", "this", "that", "these", "those", "what",
    "which", "who", "whom", "whose", "i", "me", "my", "we", "our", "you",
    "your",
}


def _fts5_escape(query: str) -> str:
    """Escape a query for FTS5 OR matching with BM25 ranking.

    OR semantics let BM25 score by term frequency — sections matching
    more terms rank higher, but a section doesn't need ALL terms to
    appear. Stopwords drop out so scores reflect content overlap.
    """
    cleaned = re.sub(r"[^\w\s]", " ", query)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return ""
    words = [
        w for w in cleaned.split()
        if w.lower() not in _FTS5_RESERVED and w.lower() not in _STOPWORDS
    ]
    if not words:
        words = [w for w in cleaned.split() if w.upper() not in _FTS5_RESERVED]
    if not words:
        return ""
    return " OR ".join(words)


# ── dsql adapters ───────────────────────────────────────────────────────


# Synthetic URL scheme for results that come from the local index. Never
# sent over the network; the fetcher routes `wiki://<title>` straight to
# `FTS5WikiCorpus.fetch_page(title)`. Title is percent-encoded so spaces
# and special chars survive a round-trip through the agent's `${urls[0]}`
# substitutions and through the DSQL parser's URL handling.
_WIKI_URL_SCHEME = "wiki://"


def _make_wiki_url(title: str) -> str:
    return _WIKI_URL_SCHEME + quote(title, safe="")


def _parse_wiki_url(url: str) -> str | None:
    if not url.startswith(_WIKI_URL_SCHEME):
        return None
    return unquote(url[len(_WIKI_URL_SCHEME):])


class LocalWikipediaSearch(SearchProvider):
    """`SearchProvider` over a local FTS5 Wikipedia index.

    Returns dsql-shaped result dicts (`title`, `url`, `snippet`). The
    `url` is a synthetic `wiki://<title>` so the LLM never sees an
    http address it cannot fetch — `LocalWikipediaFetcher` recognizes
    the scheme and pulls from the same DB.
    """

    def __init__(self, db_path: str | Path, corpus: FTS5WikiCorpus | None = None) -> None:
        self._corpus = corpus or FTS5WikiCorpus(db_path)

    @property
    def corpus(self) -> FTS5WikiCorpus:
        return self._corpus

    def search(self, query: str, k: int = 8) -> list[dict[str, str]]:
        results = self._corpus.search(query, limit=k)
        out: list[dict[str, str]] = []
        for r in results:
            out.append(
                {
                    "title": r.title,
                    "url": _make_wiki_url(r.title),
                    "snippet": r.snippet,
                }
            )
        return out


class LocalWikipediaFetcher(Fetcher):
    """`Fetcher` for `wiki://<title>` URLs produced by
    `LocalWikipediaSearch`.

    Only handles the `wiki://` scheme — http(s) URLs raise so the agent
    cannot accidentally reach the live web during a local-corpus eval
    (that would compromise the benchmark's "fixed snapshot" property).
    Pages are returned as `full_text` truncated to `max_chars`; if the
    indexed page carries an upstream Wikipedia URL it's prepended for
    trace readability.
    """

    def __init__(self, db_path: str | Path, corpus: FTS5WikiCorpus | None = None) -> None:
        self._corpus = corpus or FTS5WikiCorpus(db_path)

    @property
    def corpus(self) -> FTS5WikiCorpus:
        return self._corpus

    def fetch(self, url: str, max_chars: int = _FETCH_FULL_CAP) -> str:
        title = _parse_wiki_url(url)
        if title is None:
            raise PrimitiveError(
                f"local-wiki fetch: only `wiki://<title>` URLs are supported "
                f"(got {url!r}). Live web fetches are disabled when the local "
                f"Wikipedia backend is active — this protects benchmark "
                f"integrity by keeping retrieval inside the fixed snapshot."
            )
        page = self._corpus.fetch_page(title)
        if not page.full_text.strip():
            raise PrimitiveError(
                f"local-wiki fetch: no page bound to title {title!r} in the "
                f"local index. Either the title was misspelled or the page "
                f"isn't in this snapshot."
            )
        body = page.full_text[:max_chars]
        # Surface the canonical upstream URL when available so the
        # trace / source attribution shows a real Wikipedia link instead
        # of the synthetic `wiki://...` form.
        prelude = (
            f"WIKIPEDIA: {page.url}\n" if page.url else f"LOCAL WIKIPEDIA: {title}\n"
        )
        return prelude + body


__all__ = [
    "FTS5WikiCorpus",
    "LocalWikipediaFetcher",
    "LocalWikipediaSearch",
    "WikiPage",
    "WikiSearchResult",
    "WikiSection",
]
