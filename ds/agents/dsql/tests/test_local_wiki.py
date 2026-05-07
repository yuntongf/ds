"""Tests for the local Wikipedia FTS5 backend + dsql adapters."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from ds.agents.dsql.local_wiki import (
    FTS5WikiCorpus,
    LocalWikipediaFetcher,
    LocalWikipediaSearch,
    _make_wiki_url,
    _parse_wiki_url,
)
from ds.agents.dsql.primitives import PrimitiveError


def _build_test_db(path: Path, pages: list[dict]) -> None:
    """Materialize a tiny FTS5 index with the same schema the upstream
    `build_fts5_index.py` produces. Each `pages[i]` has keys:
    `title`, `full_text`, `url`, `sections` (list of {title, content, level}).
    """
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(str(path))
    try:
        conn.executescript(
            """
            CREATE TABLE pages (
                page_id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                full_text TEXT NOT NULL,
                url TEXT,
                sections_json TEXT
            );
            CREATE UNIQUE INDEX idx_pages_title ON pages(title);

            CREATE TABLE sections (
                section_id INTEGER PRIMARY KEY AUTOINCREMENT,
                page_id INTEGER NOT NULL,
                page_title TEXT NOT NULL,
                section_title TEXT NOT NULL,
                section_level INTEGER DEFAULT 2,
                content TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE sections_fts USING fts5(
                page_title, section_title, content,
                content=sections, content_rowid=section_id,
                tokenize='porter unicode61'
            );

            CREATE TRIGGER sections_ai AFTER INSERT ON sections BEGIN
                INSERT INTO sections_fts(rowid, page_title, section_title, content)
                VALUES (new.section_id, new.page_title, new.section_title, new.content);
            END;
            """
        )
        for page in pages:
            cursor = conn.execute(
                "INSERT INTO pages (title, full_text, url, sections_json) "
                "VALUES (?, ?, ?, ?)",
                (
                    page["title"],
                    page["full_text"],
                    page.get("url", ""),
                    json.dumps(page.get("sections", [])),
                ),
            )
            page_id = cursor.lastrowid
            for sec in page.get("sections", []):
                conn.execute(
                    "INSERT INTO sections (page_id, page_title, section_title, "
                    "section_level, content) VALUES (?, ?, ?, ?, ?)",
                    (
                        page_id,
                        page["title"],
                        sec.get("title", ""),
                        sec.get("level", 2),
                        sec.get("content", ""),
                    ),
                )
        conn.commit()
    finally:
        conn.close()


@pytest.fixture
def wiki_db(tmp_path: Path) -> Path:
    db = tmp_path / "wiki.db"
    _build_test_db(
        db,
        pages=[
            {
                "title": "Iceland",
                "full_text": (
                    "Iceland is a Nordic island country in the North Atlantic. "
                    "Its capital is Reykjavik. Iceland consistently ranks at the "
                    "top of the Global Peace Index, with one of the lowest crime "
                    "rates in the world."
                ),
                "url": "https://en.wikipedia.org/wiki/Iceland",
                "sections": [
                    {
                        "title": "Geography",
                        "level": 2,
                        "content": (
                            "Iceland is a Nordic island country in the North "
                            "Atlantic. Its capital is Reykjavik."
                        ),
                    },
                    {
                        "title": "Crime",
                        "level": 2,
                        "content": (
                            "Iceland has one of the lowest crime rates in the "
                            "world. The Global Peace Index ranks Iceland first."
                        ),
                    },
                ],
            },
            {
                "title": "Reykjavik",
                "full_text": (
                    "Reykjavik is the capital and largest city of Iceland. "
                    "It is located on the southwestern coast."
                ),
                "url": "https://en.wikipedia.org/wiki/Reykjavik",
                "sections": [
                    {
                        "title": "Overview",
                        "level": 2,
                        "content": "Reykjavik is the capital of Iceland.",
                    }
                ],
            },
        ],
    )
    return db


# ── Adapter contracts ────────────────────────────────────────────────────


def test_local_wiki_search_returns_dsql_shaped_results(wiki_db: Path) -> None:
    """`LocalWikipediaSearch.search` must return the same dict shape
    the dsql `SearchProvider` ABC requires (`title`, `url`, `snippet`),
    with synthetic `wiki://<title>` URLs that the matching fetcher can
    later round-trip back to a page."""
    search = LocalWikipediaSearch(wiki_db)
    results = search.search("Iceland crime", k=5)

    assert results, "BM25 should find at least one match for 'Iceland crime'"
    first = results[0]
    assert set(first.keys()) == {"title", "url", "snippet"}
    assert first["title"] == "Iceland"
    assert first["url"] == "wiki://Iceland"
    assert "crime" in first["snippet"].lower()


def test_local_wiki_search_dedupes_by_page(wiki_db: Path) -> None:
    """A page with multiple matching sections should still surface as a
    single search result — the FTS5 backend de-dupes by title."""
    search = LocalWikipediaSearch(wiki_db)
    results = search.search("Iceland", k=10)
    titles = [r["title"] for r in results]
    assert titles.count("Iceland") == 1


def test_local_wiki_fetch_round_trips_search_url(wiki_db: Path) -> None:
    """The URL emitted by `LocalWikipediaSearch` must be directly
    fetchable by `LocalWikipediaFetcher` — proves the synthetic URL
    convention is internally consistent."""
    corpus = FTS5WikiCorpus(wiki_db)
    search = LocalWikipediaSearch(wiki_db, corpus=corpus)
    fetcher = LocalWikipediaFetcher(wiki_db, corpus=corpus)
    [hit] = search.search("Reykjavik capital Iceland", k=1)

    body = fetcher.fetch(hit["url"])
    assert "Reykjavik" in body
    # Trace prelude prefers the canonical Wikipedia URL when the index
    # carries one — keeps source-of-record visible to the user/judge.
    assert "https://en.wikipedia.org/wiki/Reykjavik" in body


def test_local_wiki_fetch_rejects_http_urls(wiki_db: Path) -> None:
    """Live web fetches are *blocked* under local-wiki mode — that
    closes the loop for snapshot-grounded benchmarks (MoNaCo) where a
    rogue http fetch would compromise the eval."""
    fetcher = LocalWikipediaFetcher(wiki_db)
    with pytest.raises(PrimitiveError, match="only `wiki://"):
        fetcher.fetch("https://en.wikipedia.org/wiki/Iceland")


def test_local_wiki_fetch_unknown_title_errors(wiki_db: Path) -> None:
    """An unknown title should hard-fail rather than silently return
    empty content — empty bodies would burn a downstream `sem_extract`
    on placeholder text."""
    fetcher = LocalWikipediaFetcher(wiki_db)
    with pytest.raises(PrimitiveError, match="no page bound to title"):
        fetcher.fetch("wiki://NoSuchPage12345")


def test_local_wiki_search_handles_empty_and_punctuation_queries(
    wiki_db: Path,
) -> None:
    """An empty (or punctuation-only) query must return `[]`, not
    raise — `_fts5_escape` is the gate."""
    search = LocalWikipediaSearch(wiki_db)
    assert search.search("", k=5) == []
    assert search.search("!!!", k=5) == []


def test_local_wiki_search_returns_empty_when_no_terms_match(
    wiki_db: Path,
) -> None:
    """A query whose tokens don't appear in the corpus surfaces no
    results — confirms BM25 isn't matching empty / fallback queries
    against arbitrary documents."""
    search = LocalWikipediaSearch(wiki_db)
    assert search.search("xyzzqxyzzq notawordhere", k=5) == []


def test_local_wiki_url_helpers_round_trip() -> None:
    """Titles with spaces / unicode round-trip through the
    percent-encoded synthetic URL scheme."""
    title = "São Paulo (city)"
    url = _make_wiki_url(title)
    assert url.startswith("wiki://")
    assert _parse_wiki_url(url) == title
    # Non-`wiki://` URLs are not parseable as wiki.
    assert _parse_wiki_url("https://en.wikipedia.org/wiki/Foo") is None


# ── DsqlAgent wiring ─────────────────────────────────────────────────────


def test_dsql_agent_uses_local_wiki_when_wiki_index_db_set(
    wiki_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When `wiki_index_db=` is passed, `DsqlAgent.setup` must wire
    `LocalWikipediaSearch` / `LocalWikipediaFetcher` into the
    `PrimitiveSet` instead of the Firecrawl defaults — the whole
    point of the per-benchmark hook."""
    from ds.agents.dsql.agent import DsqlAgent
    from ds.agents.dsql.interfaces.llm import CallableLLM

    # Avoid hitting the LLM during setup.
    stub = CallableLLM(
        ask_fn=lambda q, d: "",
        generate_fn=lambda p: "",
        judge_fn=lambda c, e: "",
    )
    agent = DsqlAgent(quiet=True, llm=stub, wiki_index_db=str(wiki_db))
    agent.setup()
    assert agent._interpreter is not None
    primitives = agent._interpreter.primitives
    assert isinstance(primitives.search, LocalWikipediaSearch)
    assert isinstance(primitives.fetcher, LocalWikipediaFetcher)


def test_dsql_agent_picks_up_wiki_index_db_from_env(
    wiki_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`DSQL_WIKI_INDEX_DB` is the env-var fallback for the constructor
    field. Useful for one-off runs without touching the agent kwargs."""
    from ds.agents.dsql.agent import DsqlAgent
    from ds.agents.dsql.interfaces.llm import CallableLLM

    stub = CallableLLM(
        ask_fn=lambda q, d: "",
        generate_fn=lambda p: "",
        judge_fn=lambda c, e: "",
    )
    monkeypatch.setenv("DSQL_WIKI_INDEX_DB", str(wiki_db))
    agent = DsqlAgent(quiet=True, llm=stub)
    agent.setup()
    assert agent._interpreter is not None
    assert isinstance(agent._interpreter.primitives.search, LocalWikipediaSearch)
    assert isinstance(agent._interpreter.primitives.fetcher, LocalWikipediaFetcher)


def test_dsql_agent_explicit_search_overrides_wiki_index_db(
    wiki_db: Path,
) -> None:
    """An explicit `search=` injection still beats local-wiki — gives
    test fixtures and custom wiring an escape hatch."""
    from ds.agents.dsql.agent import DsqlAgent
    from ds.agents.dsql.interfaces.llm import CallableLLM
    from ds.agents.dsql.primitives import MockSearchProvider

    stub = CallableLLM(
        ask_fn=lambda q, d: "",
        generate_fn=lambda p: "",
        judge_fn=lambda c, e: "",
    )
    mock_search = MockSearchProvider()
    agent = DsqlAgent(
        quiet=True,
        llm=stub,
        wiki_index_db=str(wiki_db),
        search=mock_search,
    )
    agent.setup()
    assert agent._interpreter is not None
    assert agent._interpreter.primitives.search is mock_search
    # Fetcher still gets local-wiki because it wasn't explicitly set.
    assert isinstance(agent._interpreter.primitives.fetcher, LocalWikipediaFetcher)


# ── wiki_search / wiki_fetch primitives ──────────────────────────────────


def _make_primitive_set(wiki_db: Path):
    """Build a minimal `PrimitiveSet` wired to the local-wiki backend
    so we can exercise `_wiki_search` / `_wiki_fetch` end-to-end against
    a tmp_path SQLite index. The LLM is a CallableLLM stub — never
    invoked by these deterministic primitives, but the constructor
    requires one."""
    from ds.agents.dsql.interfaces.llm import CallableLLM
    from ds.agents.dsql.primitives import PrimitiveSet

    stub = CallableLLM(
        ask_fn=lambda q, d: "",
        generate_fn=lambda p: "",
        judge_fn=lambda c, e: "",
    )
    corpus = FTS5WikiCorpus(wiki_db)
    return PrimitiveSet(
        llm=stub,
        search=LocalWikipediaSearch(wiki_db, corpus=corpus),
        fetcher=LocalWikipediaFetcher(wiki_db, corpus=corpus),
    )


def test_wiki_search_surfaces_title_in_each_result_block(wiki_db: Path) -> None:
    """`wiki_search` items must lead with `TITLE: ...` — the article
    title is the natural identifier the LLM uses to reason about which
    page to read next, and it's what `wiki_fetch` keys on. A list of
    dsql Entities comes back, each whose value is the formatted block."""
    from ds.agents.dsql.types import Entity

    ps = _make_primitive_set(wiki_db)
    result = ps.execute("wiki_search", [Entity(value="Iceland crime")])
    assert result.success, result.error
    items = result.value
    assert isinstance(items, list) and items, "expected list-typed binding"
    first = items[0].value
    assert first.startswith("TITLE: Iceland\n"), first
    assert "URL: wiki://Iceland\n" in first
    assert "SNIPPET:" in first


def test_wiki_search_zero_hits_is_an_assignment_failure(wiki_db: Path) -> None:
    """A query that misses the corpus surfaces a `wiki_search: 0
    results` error so the assignment-checker drops it as feedback,
    rather than binding an empty list and silently propagating."""
    from ds.agents.dsql.types import Entity

    ps = _make_primitive_set(wiki_db)
    result = ps.execute(
        "wiki_search", [Entity(value="xyzzqxyzzq totallynotaword")]
    )
    assert not result.success
    assert "0 results" in (result.error or "")


def test_wiki_fetch_accepts_wiki_search_result_block(wiki_db: Path) -> None:
    """`wiki_fetch` per-item input is the formatted block from
    `wiki_search` — it must extract the `wiki://...` URL out of the
    `URL: wiki://Iceland` line and resolve the page body. The output
    string carries the original block as a prelude so the source
    attribution survives downstream."""
    from ds.agents.dsql.types import Entity

    ps = _make_primitive_set(wiki_db)
    block = (
        "TITLE: Iceland\n"
        "URL: wiki://Iceland\n"
        'SEARCH QUERY: "Iceland crime"\n'
        'SNIPPET: "Iceland has one of the lowest crime rates."\n'
    )
    result = ps.execute("wiki_fetch", [Entity(value=block)])
    assert result.success, result.error
    body = result.value.value
    assert "TITLE: Iceland" in body  # prelude preserved
    assert "FETCHED CONTENT:" in body
    assert "Reykjavik" in body  # actual page content


def test_wiki_fetch_accepts_a_bare_title(wiki_db: Path) -> None:
    """A bare title is auto-encoded into a `wiki://...` URL — handy
    when the agent already has a title in hand from earlier reasoning
    (e.g. a `sub` returned an article name)."""
    from ds.agents.dsql.types import Entity

    ps = _make_primitive_set(wiki_db)
    result = ps.execute("wiki_fetch", [Entity(value="Reykjavik")])
    assert result.success, result.error
    assert "Reykjavik is the capital" in result.value.value


def test_wiki_fetch_rejects_http_urls_with_clear_redirect(wiki_db: Path) -> None:
    """Calling `wiki_fetch` with an http(s) URL in local-wiki mode
    should fail loudly, not silently fall through. The error must
    point the LLM at the right surface (title or `wiki://` URL)."""
    from ds.agents.dsql.types import Entity

    ps = _make_primitive_set(wiki_db)
    with pytest.raises(PrimitiveError, match="http\\(s\\) URLs are not allowed"):
        ps.execute(
            "wiki_fetch", [Entity(value="https://en.wikipedia.org/wiki/Iceland")]
        )


def test_primitive_set_is_local_wiki_flag(wiki_db: Path) -> None:
    """`PrimitiveSet.is_local_wiki()` is the signal the codegen prompt
    reads to swap `web_search` / `fetch` out for `wiki_search` /
    `wiki_fetch`. It must be True only when the search backend is
    actually `LocalWikipediaSearch`."""
    from ds.agents.dsql.primitives import MockSearchProvider, PrimitiveSet
    from ds.agents.dsql.interfaces.llm import CallableLLM

    stub = CallableLLM(
        ask_fn=lambda q, d: "",
        generate_fn=lambda p: "",
        judge_fn=lambda c, e: "",
    )
    local = _make_primitive_set(wiki_db)
    assert local.is_local_wiki() is True

    web = PrimitiveSet(llm=stub, search=MockSearchProvider())
    assert web.is_local_wiki() is False


# ── Codegen tools swap ───────────────────────────────────────────────────


def test_render_tools_keeps_web_primitives_when_not_local_wiki() -> None:
    """When `local_wiki_mode=False`, the LLM still sees `web_search` /
    `fetch` — confirms the swap is gated, not unconditional."""
    from ds.agents.dsql.code_generator import _LAYERS, _render_tools

    rendered = _render_tools(_LAYERS[1], local_wiki_mode=False)
    assert "web_search(" in rendered
    assert "fetch(urls" in rendered
    assert "wiki_search(" not in rendered
    assert "wiki_fetch(" not in rendered


def test_render_tools_swaps_web_for_wiki_in_local_wiki_mode() -> None:
    """When `local_wiki_mode=True`, `web_search` / `fetch` are HIDDEN
    and `wiki_search` / `wiki_fetch` take their place — preventing
    the LLM from issuing a primitive that would route through Firecrawl
    when no Firecrawl client is wired in."""
    from ds.agents.dsql.code_generator import _LAYERS, _render_tools

    rendered = _render_tools(_LAYERS[1], local_wiki_mode=True)
    assert "wiki_search(query" in rendered
    assert "wiki_fetch(items" in rendered
    assert "web_search(" not in rendered
    # `fetch(urls` is the head of the live-web primitive's doc line —
    # checking on that specific prefix avoids a false positive against
    # `wiki_fetch(items, max=...)`.
    assert "fetch(urls, max=" not in rendered


def test_local_wiki_mode_propagates_into_codegen_prompt(wiki_db: Path) -> None:
    """End-to-end: when the interpreter is wired to a local-wiki
    PrimitiveSet, `GenerationContext.local_wiki_mode` must surface as
    True so the codegen prompt picks up the wiki primitives. This is
    the "the LLM only ever sees wiki_search/wiki_fetch on MoNaCo runs"
    contract."""
    from ds.agents.dsql.code_generator import (
        GenerationContext,
        _build_layer_section,
    )

    ps = _make_primitive_set(wiki_db)
    assert ps.is_local_wiki() is True
    ctx = GenerationContext(
        goal="test",
        variables={},
        depth=2,
        local_wiki_mode=ps.is_local_wiki(),
    )
    section = _build_layer_section(ctx)
    assert "wiki_search(" in section
    assert "wiki_fetch(" in section
    assert "web_search(" not in section
