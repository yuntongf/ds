from __future__ import annotations

from ds.agents.dsql.interfaces.llm import CallableLLM
from ds.agents.dsql.primitives import (
    MockSearchProvider,
    PrimitiveError,
    PrimitiveSet,
    run_sem_filter,
)
from ds.agents.dsql.types import Entity, Source


def _llm(ask_fn=None, gen_fn=None, judge_fn=None):
    return CallableLLM(
        ask_fn=ask_fn or (lambda q, d: "ANS"),
        generate_fn=gen_fn or (lambda p: "gen"),
        judge_fn=judge_fn or (lambda c, e: "supported"),
    )


def test_fetch_is_a_primitive():
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    assert ps.is_primitive("fetch")
    assert "fetch" in ps.DETERMINISTIC


def test_pack_is_a_deterministic_primitive():
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    assert ps.is_primitive("pack")
    assert "pack" in ps.DETERMINISTIC
    assert "pack" not in ps.SEMANTIC


def test_download_is_a_deterministic_primitive():
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    assert ps.is_primitive("download")
    assert "download" in ps.DETERMINISTIC
    assert "download" not in ps.SEMANTIC


class _StubDownloader:
    def __init__(self, bytes_by_url: dict[str, bytes], ctype: str = "text/plain") -> None:
        self.bytes_by_url = bytes_by_url
        self.ctype = ctype
        self.calls: list[str] = []

    def download(self, url: str, max_bytes: int = 100 * 1024 * 1024):
        del max_bytes
        self.calls.append(url)
        if url not in self.bytes_by_url:
            from ds.agents.dsql.primitives import PrimitiveError
            raise PrimitiveError(f"download HTTP 404: {url}")
        return self.bytes_by_url[url], self.ctype


def test_download_binds_file_path_as_value_and_writes_bytes_to_scratch():
    """`download` binds the absolute file path AS the value (so `exec`
    can use the variable directly: `open('${file}')` or
    `pdfplumber.open('${file}')`). The bytes never enter the LLM's
    context. Metadata (URL, byte count, content type) lives in the
    content_summary, not in the bound value."""
    payload = b"col_a,col_b\n1,2\n3,4\n"
    downloader = _StubDownloader(
        {"https://data.test/series.csv": payload}, ctype="text/csv"
    )
    ps = PrimitiveSet(
        llm=_llm(), search=MockSearchProvider(), downloader=downloader
    )
    try:
        result = ps.execute(
            "download", [Entity(value="https://data.test/series.csv")]
        )
        assert result.success
        # Bound value IS the file path — nothing else.
        path = result.value.value
        assert path.endswith("/series.csv")
        assert "DOWNLOADED:" not in path
        assert "PATH:" not in path
        assert "col_a,col_b" not in path  # bytes never enter the value
        # File actually exists on disk with the right bytes.
        with open(path, "rb") as fh:
            assert fh.read() == payload
        # Source URL is preserved.
        assert result.value.sources[0].url == "https://data.test/series.csv"
        # Metadata appears in content_summary instead.
        summary = result.content_summary or ""
        assert "https://data.test/series.csv" in summary
        assert f"{len(payload):,}" in summary or str(len(payload)) in summary
        assert "text/csv" in summary
    finally:
        ps.cleanup_scratch()


def test_download_uses_suggested_filename_and_sanitizes_basename():
    downloader = _StubDownloader({"https://x.test/raw": b"data"})
    ps = PrimitiveSet(
        llm=_llm(), search=MockSearchProvider(), downloader=downloader
    )
    try:
        result = ps.execute(
            "download",
            [Entity(value="https://x.test/raw"),
             Entity(value="../../../escape.csv")],  # path traversal attempt
        )
        assert result.success
        path = result.value.value
        # Path traversal stripped — final basename is just `escape.csv`.
        assert path.endswith("/escape.csv")
        assert "../" not in path
    finally:
        ps.cleanup_scratch()


def test_download_rejects_input_without_a_url():
    from ds.agents.dsql.primitives import PrimitiveError

    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        try:
            ps.execute("download", [Entity(value="no http url here")])
        except PrimitiveError as e:
            assert "no http(s) URL" in str(e)
            return
        raise AssertionError("expected PrimitiveError")
    finally:
        ps.cleanup_scratch()


def test_cleanup_scratch_is_idempotent_and_removes_directory():
    import os as _os

    downloader = _StubDownloader({"https://x.test/a": b"x"})
    ps = PrimitiveSet(
        llm=_llm(), search=MockSearchProvider(), downloader=downloader
    )
    ps.execute("download", [Entity(value="https://x.test/a")])
    scratch = ps._scratch_dir  # type: ignore[attr-defined]
    assert scratch is not None
    assert _os.path.isdir(scratch)
    ps.cleanup_scratch()
    assert not _os.path.exists(scratch)
    # Idempotent — second cleanup is a no-op, no exception.
    ps.cleanup_scratch()


def test_pack_bundles_entities_and_preserves_per_item_sources():
    """`pack(a, b, c)` returns a list[Entity] where each item carries the
    sources of the original variable. No source merging across items —
    parent indexing (`bundle[0]`) gets back the original sourced scalar."""
    a = Entity(value="A", sources=[Source.from_url("https://a", "snip A")])
    b = Entity(value="B", sources=[Source.from_url("https://b", "snip B")])
    c = Entity(value="C", sources=[Source.from_url("https://c", "snip C")])
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    result = ps.execute("pack", [a, b, c])
    assert result.success
    assert isinstance(result.value, list)
    assert [e.value for e in result.value] == ["A", "B", "C"]
    # Each item kept its own source; no cross-contamination.
    assert result.value[0].sources[0].url == "https://a"
    assert result.value[1].sources[0].url == "https://b"
    assert result.value[2].sources[0].url == "https://c"
    assert "packed 3 items" in (result.content_summary or "")


def test_pack_with_zero_args_is_a_hard_error():
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        ps.execute("pack", [])
    except PrimitiveError as e:
        assert "at least one variable" in str(e)
        return
    raise AssertionError("expected PrimitiveError for empty pack")


class _MemoryFetcher:
    def __init__(self, pages: dict[str, str]) -> None:
        self.pages = pages
        self.seen: list[str] = []

    def fetch(self, url: str, max_chars: int = 20000) -> str:
        self.seen.append(url)
        return self.pages.get(url, "")


def test_fetch_primitive_returns_entity_with_url_source():
    fetcher = _MemoryFetcher({"https://a.test": "hello body"})
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider(), fetcher=fetcher)
    result = ps.execute("fetch", [Entity(value="https://a.test")])
    assert result.success
    assert "URL: https://a.test" in result.value.value
    assert "FETCHED CONTENT:" in result.value.value
    assert "hello body" in result.value.value
    assert result.value.sources[0].url == "https://a.test"
    assert fetcher.seen == ["https://a.test"]


def test_fetch_primitive_rejects_input_with_no_url():
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        ps.execute("fetch", [Entity(value="file:///etc/passwd")])
    except PrimitiveError:
        return
    raise AssertionError("expected PrimitiveError")


def test_fetch_max_chars_is_passed_through():
    captured: dict[str, int] = {}

    class _CappingFetcher:
        def fetch(self, url: str, max_chars: int = 999_999) -> str:
            captured["max_chars"] = max_chars
            return "x" * max_chars

    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider(), fetcher=_CappingFetcher())
    result = ps.execute(
        "fetch", [Entity(value="https://a.test"), Entity(value="3000")]
    )
    assert result.success
    assert captured["max_chars"] == 3000


def test_fetch_extracts_first_url_from_text():
    fetcher = _MemoryFetcher({"https://found.test/page": "body"})
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider(), fetcher=fetcher)
    text = "The canonical page is https://found.test/page. Also see https://other.test."
    result = ps.execute("fetch", [Entity(value=text)])
    assert result.success
    # When the input is loose prose (no URL/QUERY/SNIPPET headers), fetch
    # normalizes the prelude to the extracted URL alone — the bound value
    # always carries clean URL → FETCHED CONTENT lineage.
    assert "URL: https://found.test/page" in result.value.value
    assert "FETCHED CONTENT:" in result.value.value
    assert "body" in result.value.value
    assert fetcher.seen == ["https://found.test/page"]
    assert "extracted URL from input" in (result.content_summary or "")


def test_fetch_strips_trailing_punctuation_from_extracted_url():
    fetcher = _MemoryFetcher({"https://pnt.test/page": "body"})
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider(), fetcher=fetcher)
    result = ps.execute(
        "fetch", [Entity(value="Go to https://pnt.test/page, you'll see it.")]
    )
    assert result.success
    assert fetcher.seen == ["https://pnt.test/page"]


def test_fetch_keeps_balanced_parens_in_url():
    """Wikipedia-style URLs (e.g. .../AJJ_(band)) must NOT lose their
    closing paren — it's part of the URL, not sentence punctuation."""
    url = "https://en.wikipedia.org/wiki/AJJ_(band)"
    fetcher = _MemoryFetcher({url: "wiki body"})
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider(), fetcher=fetcher)
    # Bare URL.
    result = ps.execute("fetch", [Entity(value=url)])
    assert result.success
    assert fetcher.seen[-1] == url
    # URL embedded in prose with trailing sentence period.
    result = ps.execute(
        "fetch", [Entity(value=f"See {url}. The article covers their history.")]
    )
    assert result.success
    assert fetcher.seen[-1] == url
    # URL piped from a web_search item (URL/QUERY/SNIPPET headers).
    item = (
        f"URL: {url}\n"
        "QUERY: AJJ band wikipedia\n"
        "SNIPPET: In 2016 the band changed its name."
    )
    result = ps.execute("fetch", [Entity(value=item)])
    assert result.success
    assert fetcher.seen[-1] == url


def test_fetch_strips_unbalanced_trailing_paren():
    """A trailing ')' that has no matching '(' inside the URL is sentence
    punctuation, not part of the URL — drop it."""
    fetcher = _MemoryFetcher({"https://example.test/path": "body"})
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider(), fetcher=fetcher)
    result = ps.execute(
        "fetch", [Entity(value="(see https://example.test/path)")]
    )
    assert result.success
    assert fetcher.seen[-1] == "https://example.test/path"


def test_fetch_rejects_pdf_url_with_download_directive():
    """A `.pdf` URL must be REJECTED by `fetch` with a clear directive to
    use `download` + `exec` instead. The fetcher itself must NOT be
    called — bytes never come down the wire on this path."""
    from ds.agents.dsql.primitives import PrimitiveError

    class _NeverFetcher:
        def __init__(self):
            self.calls = 0

        def fetch(self, url, max_chars=999_999):
            del url, max_chars
            self.calls += 1
            return "should-not-be-called"

    fetcher = _NeverFetcher()
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider(), fetcher=fetcher)
    try:
        ps.execute("fetch", [Entity(value="https://example.test/report.pdf")])
    except PrimitiveError as e:
        msg = str(e)
        assert "refusing to fetch a PDF" in msg
        assert "download" in msg and "exec" in msg
        assert "pdfplumber" in msg or "pypdf" in msg
        assert fetcher.calls == 0
        return
    raise AssertionError("expected PrimitiveError for .pdf URL")


def test_fetch_rejects_uppercase_pdf_extension():
    """Detection is case-insensitive — `.PDF` blocks the same as `.pdf`."""
    from ds.agents.dsql.primitives import PrimitiveError

    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        ps.execute("fetch", [Entity(value="https://example.test/REPORT.PDF")])
    except PrimitiveError as e:
        assert "refusing to fetch a PDF" in str(e)
        return
    raise AssertionError("expected PrimitiveError for .PDF URL")


def test_fetch_rejects_pdf_url_with_query_string():
    """The check inspects the URL PATH — query strings (e.g.
    `?download=true`) don't disguise a `.pdf` ending."""
    from ds.agents.dsql.primitives import PrimitiveError

    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        ps.execute(
            "fetch",
            [Entity(value="https://example.test/report.pdf?download=true")],
        )
    except PrimitiveError as e:
        assert "refusing to fetch a PDF" in str(e)
        return
    raise AssertionError("expected PrimitiveError for .pdf URL with query")


def test_fetch_does_not_reject_url_with_pdf_in_query_only():
    """Mirror image of the above: a non-`.pdf` path that mentions `.pdf`
    in the query MUST NOT trigger the rejection."""
    fetcher = _MemoryFetcher({"https://example.test/page": "html body"})
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider(), fetcher=fetcher)
    result = ps.execute(
        "fetch", [Entity(value="https://example.test/page?source=foo.pdf")]
    )
    assert result.success


def test_fetch_preserves_web_search_lineage():
    """When fetch consumes a web_search item (URL/QUERY/SNIPPET headers),
    the headers flow through unchanged and FETCHED CONTENT is appended,
    so the bound value carries the full URL → QUERY → SNIPPET → CONTENT
    lineage."""
    fetcher = _MemoryFetcher({"https://a.test": "body text"})
    search = MockSearchProvider(
        fixtures={
            "best band": [
                {"title": "t", "url": "https://a.test", "snippet": "the snippet"}
            ]
        }
    )
    ps = PrimitiveSet(llm=_llm(), search=search, fetcher=fetcher)
    search_result = ps.execute("web_search", [Entity(value="best band")])
    assert search_result.success
    assert isinstance(search_result.value, list)
    item = search_result.value[0]
    fetch_result = ps.execute("fetch", [item])
    assert fetch_result.success
    text = fetch_result.value.value
    assert "URL: https://a.test" in text
    assert "QUERY: best band" in text
    assert "SNIPPET: the snippet" in text
    assert "FETCHED CONTENT:" in text
    assert "body text" in text
    # Field order is fixed: URL → QUERY → SNIPPET → FETCHED CONTENT.
    assert (
        text.index("URL:")
        < text.index("QUERY:")
        < text.index("SNIPPET:")
        < text.index("FETCHED CONTENT:")
    )


def test_fetch_primitive_empty_body_returns_warning_not_error():
    """Empty body is a recoverable signal: bind a value with the error in
    the FETCHED CONTENT field and surface a warning. Downstream
    statements in the same batch can keep running."""
    fetcher = _MemoryFetcher({"https://a.test": ""})
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider(), fetcher=fetcher)
    result = ps.execute("fetch", [Entity(value="https://a.test")])
    assert result.success
    assert result.warning is not None
    assert "empty body" in result.warning
    text = result.value.value
    assert "URL: https://a.test" in text
    assert "FETCHED CONTENT:" in text
    assert "ERROR: empty body" in text


def test_fetch_primitive_fetcher_error_returns_warning_not_failure():
    """When the underlying fetcher raises (e.g. firecrawl 'site not
    supported'), `fetch` returns a successful warning result so
    batched downstream statements still run."""

    class _ExplodingFetcher:
        def fetch(self, url: str, max_chars: int = 999_999) -> str:
            del url, max_chars
            raise PrimitiveError(
                "firecrawl fetch failed: Website Not Supported"
            )

    ps = PrimitiveSet(
        llm=_llm(), search=MockSearchProvider(), fetcher=_ExplodingFetcher()
    )
    result = ps.execute("fetch", [Entity(value="https://tiktok.com/x")])
    assert result.success
    assert result.warning is not None
    assert "Website Not Supported" in result.warning
    text = result.value.value
    assert "URL: https://tiktok.com/x" in text
    assert "FETCHED CONTENT:" in text
    assert "ERROR: firecrawl fetch failed" in text


def test_fetch_argument_shape_errors_remain_hard_failures():
    """Argument-shape errors (no URL, bad max_chars) are PROGRAMMER
    mistakes, not recoverable runtime conditions — they must still
    raise so the LLM gets a clear FAIL, not a misleading WARN."""
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        ps.execute("fetch", [Entity(value="no url here at all")])
    except PrimitiveError:
        pass
    else:
        raise AssertionError("expected PrimitiveError for missing URL")

    try:
        ps.execute(
            "fetch",
            [Entity(value="https://a.test"), Entity(value="-1")],
        )
    except PrimitiveError:
        pass
    else:
        raise AssertionError("expected PrimitiveError for non-positive max_chars")


def test_web_search_entity_value_contains_url_query_and_snippet():
    search = MockSearchProvider(
        fixtures={
            "q": [
                {"title": "t0", "url": "https://a", "snippet": "hello alpha"},
                {"title": "t1", "url": "https://b", "snippet": "hello bravo"},
            ]
        }
    )
    ps = PrimitiveSet(llm=_llm(), search=search)
    result = ps.execute("web_search", [Entity(value="q")])
    assert result.success
    assert isinstance(result.value, list)
    first = result.value[0]
    assert first.value == "URL: https://a\nQUERY: q\nSNIPPET: hello alpha"
    assert first.sources[0].url == "https://a"
    assert first.sources[0].passage == "hello alpha"
    assert "hello alpha" in (result.content_summary or "")


def test_web_search_respects_k_arg():
    captured: dict[str, int] = {}

    class _S(MockSearchProvider):
        def search(self, query: str, k: int = 8):
            del query
            captured["k"] = k
            return [{"title": "t", "url": f"https://u/{i}", "snippet": f"s{i}"} for i in range(k)]

    ps = PrimitiveSet(llm=_llm(), search=_S())
    result = ps.execute("web_search", [Entity(value="q"), Entity(value="3")])
    assert captured["k"] == 3
    assert len(result.value) == 3


class _RecordingSearch(MockSearchProvider):
    """Search stub that records the effective query, returns a fixed
    set of results regardless of the query (so we can prove client-side
    filtering works even when the backend ignores `site:` operators)."""

    def __init__(self, results: list[dict[str, str]]) -> None:
        super().__init__()
        self._results = results
        self.last_query: str | None = None
        self.last_k: int | None = None

    def search(self, query: str, k: int = 8):
        self.last_query = query
        self.last_k = k
        return list(self._results)[:k]


def test_web_search_excludes_listed_domains_client_side():
    """`exclude=` drops results from the listed domains and any
    subdomains, even if the backend ignores the appended `-site:` operators."""
    results = [
        {"title": "a", "url": "https://www.tiktok.com/discover/owen", "snippet": "s1"},
        {"title": "b", "url": "https://www.instagram.com/p/abc", "snippet": "s2"},
        {"title": "c", "url": "https://en.wikipedia.org/wiki/Owen", "snippet": "s3"},
        {"title": "d", "url": "https://genius.com/owen-evans", "snippet": "s4"},
    ]
    search = _RecordingSearch(results)
    ps = PrimitiveSet(llm=_llm(), search=search)
    result = ps.execute(
        "web_search",
        [
            Entity(value="owen evans songs"),
            Entity(value="2"),
            Entity(value="exclude=tiktok.com,instagram.com"),
        ],
    )
    assert result.success
    urls = [_first_url(e.value) for e in result.value]
    # Both excluded domains (and subdomains) gone.
    assert all("tiktok.com" not in u for u in urls)
    assert all("instagram.com" not in u for u in urls)
    # Wikipedia + Genius survive, capped at k=2.
    assert len(urls) == 2
    # Operators were folded into the query for backends that respect them.
    assert search.last_query is not None
    assert "-site:tiktok.com" in search.last_query
    assert "-site:instagram.com" in search.last_query
    # Filter is mentioned in the content summary.
    assert "exclude=tiktok.com,instagram.com" in (result.content_summary or "")


def test_web_search_includes_only_listed_domains():
    results = [
        {"title": "a", "url": "https://en.wikipedia.org/wiki/X", "snippet": "s1"},
        {"title": "b", "url": "https://www.tiktok.com/x", "snippet": "s2"},
        {"title": "c", "url": "https://nytimes.com/x", "snippet": "s3"},
        {"title": "d", "url": "https://random.test/x", "snippet": "s4"},
    ]
    search = _RecordingSearch(results)
    ps = PrimitiveSet(llm=_llm(), search=search)
    result = ps.execute(
        "web_search",
        [
            Entity(value="topic"),
            Entity(value="5"),
            Entity(value="include=wikipedia.org,nytimes.com"),
        ],
    )
    assert result.success
    urls = [_first_url(e.value) for e in result.value]
    assert all(("wikipedia.org" in u) or ("nytimes.com" in u) for u in urls)
    assert len(urls) == 2
    # The augmented query carries `(site:wikipedia.org OR site:nytimes.com)`.
    assert search.last_query is not None
    assert "site:wikipedia.org" in search.last_query
    assert "site:nytimes.com" in search.last_query


def test_web_search_filter_args_can_appear_in_either_order():
    results = [
        {"title": "a", "url": "https://en.wikipedia.org/wiki/X", "snippet": "s1"},
        {"title": "b", "url": "https://www.tiktok.com/x", "snippet": "s2"},
    ]
    search = _RecordingSearch(results)
    ps = PrimitiveSet(llm=_llm(), search=search)
    result = ps.execute(
        "web_search",
        [
            Entity(value="topic"),
            Entity(value="5"),
            Entity(value="exclude=tiktok.com"),
            Entity(value="include=wikipedia.org"),
        ],
    )
    assert result.success
    urls = [_first_url(e.value) for e in result.value]
    assert urls == ["https://en.wikipedia.org/wiki/X"]


def test_web_search_rejects_unknown_extra_arg():
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        ps.execute(
            "web_search",
            [Entity(value="q"), Entity(value="3"), Entity(value="extra=foo")],
        )
    except PrimitiveError as e:
        assert "include=" in str(e) and "exclude=" in str(e)
        return
    raise AssertionError("expected PrimitiveError for unknown filter arg")


def test_web_search_rejects_empty_filter_list():
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        ps.execute(
            "web_search",
            [Entity(value="q"), Entity(value="3"), Entity(value="exclude=")],
        )
    except PrimitiveError as e:
        assert "at least one domain" in str(e)
        return
    raise AssertionError("expected PrimitiveError for empty filter")


def test_web_search_zero_results_is_failure():
    """An empty result set is not silent success — it's a hard error so
    the LLM rewrites the query instead of binding an empty `urls` list
    and quietly chaining off it."""
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())  # no fixtures
    result = ps.execute("web_search", [Entity(value="nothing matches this")])
    assert not result.success
    assert result.error is not None
    assert "0 results" in result.error
    assert "different query" in result.error


def test_web_search_zero_results_after_filters_hints_at_filter_loosening():
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    result = ps.execute(
        "web_search",
        [
            Entity(value="q"),
            Entity(value="3"),
            Entity(value="exclude=tiktok.com"),
        ],
    )
    assert not result.success
    assert result.error is not None
    assert "0 results" in result.error
    assert "exclude=tiktok.com" in result.error
    # Hint mentions both filter knobs the LLM can twist.
    assert "include=" in result.error or "exclude=" in result.error


def test_sem_filter_zero_kept_is_failure():
    items = [
        Entity(value="alpha", sources=[Source.from_url("https://a", "x")]),
        Entity(value="beta", sources=[Source.from_url("https://b", "x")]),
    ]
    ps = PrimitiveSet(
        llm=_llm(gen_fn=lambda p: "no"),  # nothing matches
        search=MockSearchProvider(),
    )
    result = run_sem_filter(ps, items, "starts with zzz")
    assert not result.success
    assert result.error is not None
    assert "kept 0/2" in result.error


def test_sem_compare_empty_answer_is_failure():
    a = Entity(value="A", sources=[Source.from_url("https://a", "x")])
    b = Entity(value="B", sources=[Source.from_url("https://b", "x")])
    ps = PrimitiveSet(
        llm=_llm(gen_fn=lambda p: "  "),  # whitespace-only
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_compare", [a, b, Entity(value="which is bigger?")])
    assert not result.success
    assert result.error is not None
    assert "sem_compare" in result.error


def test_sem_classify_empty_label_is_failure():
    text = Entity(value="some text", sources=[Source.from_url("https://a", "x")])
    cats = Entity(value="cat1, cat2")
    ps = PrimitiveSet(
        llm=_llm(gen_fn=lambda p: ""),
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_classify", [text, cats])
    assert not result.success
    assert result.error is not None
    assert "sem_classify" in result.error


def test_sem_summarize_empty_summary_is_failure():
    text = Entity(value="some text", sources=[Source.from_url("https://a", "x")])
    ps = PrimitiveSet(
        llm=_llm(gen_fn=lambda p: ""),
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_summarize", [text])
    assert not result.success
    assert result.error is not None
    assert "sem_summarize" in result.error


def _first_url(text: str) -> str:
    """Pull the URL out of the URL/QUERY/SNIPPET block produced by
    web_search, for assertion convenience."""
    for line in text.splitlines():
        if line.startswith("URL: "):
            return line[len("URL: "):]
    return ""


def test_sem_extract_scalar_binds_to_entity():
    src = Source.from_url("https://p.test", "snippet")
    text_entity = Entity(value="page body", sources=[src])
    ps = PrimitiveSet(
        llm=_llm(ask_fn=lambda q, d: "Andrew Jackson Jihad"),
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_extract", [Entity(value="Who?"), text_entity])
    assert result.success
    assert isinstance(result.value, Entity)
    assert result.value.value == "Andrew Jackson Jihad"


def test_sem_extract_json_list_answer_binds_to_list():
    src = Source.from_url("https://p.test", "snippet")
    text_entity = Entity(value="document text", sources=[src])
    ps = PrimitiveSet(
        llm=_llm(ask_fn=lambda q, d: '["Song A", "Song B"]'),
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_extract", [Entity(value="two songs?"), text_entity])
    assert result.success
    assert isinstance(result.value, list)
    assert [e.value for e in result.value] == ["Song A", "Song B"]
    # Both items inherit the text_entity's sources
    for e in result.value:
        assert e.sources[0].url == "https://p.test"


def test_sem_extract_malformed_list_falls_back_to_scalar():
    # bind_auto is lenient: if the LLM returns something that LOOKS like a list
    # but isn't valid JSON, we keep it as a scalar value instead of erroring.
    src = Source.from_url("https://p.test", "s")
    text_entity = Entity(value="doc", sources=[src])
    ps = PrimitiveSet(
        llm=_llm(ask_fn=lambda q, d: '["unclosed'),
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_extract", [Entity(value="q?"), text_entity])
    assert result.success
    assert isinstance(result.value, Entity)
    assert result.value.value == '["unclosed'


def test_clean_html_uses_trafilatura_when_available(monkeypatch):
    from ds.agents.dsql import primitives as P

    captured: dict[str, object] = {}

    class _FakeTraf:
        @staticmethod
        def extract(html, include_tables=False, favor_recall=False):
            captured["called"] = True
            captured["html"] = html
            captured["include_tables"] = include_tables
            captured["favor_recall"] = favor_recall
            # Long enough to clear the > 200 length gate
            return "Main content extracted by trafilatura. " * 10

    monkeypatch.setitem(__import__("sys").modules, "trafilatura", _FakeTraf)
    cleaned = P._clean_html(
        "<html><body><nav>nav</nav><main>article body</main></body></html>"
    )
    assert captured.get("called") is True
    assert "Main content extracted by trafilatura" in cleaned


def test_clean_html_falls_back_when_trafilatura_returns_short(monkeypatch):
    from ds.agents.dsql import primitives as P

    class _FakeTraf:
        @staticmethod
        def extract(html, **kw):
            return "short"  # below the 200-char threshold → fallback

    monkeypatch.setitem(__import__("sys").modules, "trafilatura", _FakeTraf)
    html = (
        "<html><body><nav>nav junk</nav><main>"
        + "real article body. " * 30
        + "</main></body></html>"
    )
    cleaned = P._clean_html(html)
    assert "real article body" in cleaned
    # Strip pipeline still drops the nav block via the broader regex
    assert "nav junk" not in cleaned


def test_clean_html_falls_back_when_trafilatura_missing(monkeypatch):
    from ds.agents.dsql import primitives as P

    monkeypatch.setitem(__import__("sys").modules, "trafilatura", None)
    cleaned = P._clean_html("<p>visible body text only here</p>")
    assert "visible body text only here" in cleaned


def test_fetch_content_starting_with_bracket_is_scalar():
    # Markdown like "[Best Of Phoenix](https://…) …" must NOT trigger list parsing.
    fetcher = _MemoryFetcher({"https://md.test": "[Link](https://x) stuff here"})
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider(), fetcher=fetcher)
    result = ps.execute("fetch", [Entity(value="https://md.test")])
    assert result.success
    assert isinstance(result.value, Entity)
    assert "[Link](https://x) stuff here" in result.value.value


def test_web_search_per_item_sources_preserved_through_binding():
    search = MockSearchProvider(
        fixtures={
            "q": [
                {"title": "a", "url": "https://a", "snippet": "snip a"},
                {"title": "b", "url": "https://b", "snippet": "snip b"},
            ]
        }
    )
    ps = PrimitiveSet(llm=_llm(), search=search)
    result = ps.execute("web_search", [Entity(value="q")])
    assert result.success
    assert isinstance(result.value, list)
    # Each item carries just its own URL's source (no cross-contamination)
    assert result.value[0].sources[0].url == "https://a"
    assert len(result.value[0].sources) == 1
    assert result.value[1].sources[0].url == "https://b"
    assert len(result.value[1].sources) == 1


def test_sem_extract_treats_second_arg_as_pure_text():
    seen_docs: list[list[str]] = []

    def ask(q: str, docs: list[str]) -> str:
        del q
        seen_docs.append(list(docs))
        return "Andrew Jackson Jihad"

    src = Source.from_url("https://pnt.test/page", "snippet about AJJ")
    text_entity = Entity(
        value="BEST HOLY LOCAL BAND. Andrew Jackson Jihad. Whether the Jihad…",
        sources=[src],
    )
    ps = PrimitiveSet(llm=_llm(ask_fn=ask), search=MockSearchProvider())
    result = ps.execute("sem_extract", [Entity(value="Who won?"), text_entity])
    assert result.success
    assert result.value.value == "Andrew Jackson Jihad"
    assert seen_docs[0] == [text_entity.value]
    assert result.value.sources[0].url == "https://pnt.test/page"


def test_sem_extract_does_not_fetch_urls():
    seen_docs: list[list[str]] = []

    def ask(q: str, docs: list[str]) -> str:
        del q
        seen_docs.append(list(docs))
        return "some answer"

    src = Source.from_url("https://pnt.test/page", "snippet")
    url_entity = Entity(value="https://pnt.test/page", sources=[src])
    ps = PrimitiveSet(llm=_llm(ask_fn=ask), search=MockSearchProvider())
    result = ps.execute("sem_extract", [Entity(value="Q?"), url_entity])
    assert result.success
    assert seen_docs[0] == ["https://pnt.test/page"]


def test_sem_extract_empty_text_is_primitive_error():
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        ps.execute("sem_extract", [Entity(value="Q?"), Entity(value="   ")])
    except PrimitiveError:
        return
    raise AssertionError("expected PrimitiveError for empty text")


def test_sem_extract_unknown_fails_with_concise_message():
    src = Source.from_url("https://x.test", "s")
    text_entity = Entity(value="some irrelevant content here", sources=[src])
    ps = PrimitiveSet(
        llm=_llm(ask_fn=lambda q, d: "UNKNOWN"),
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_extract", [Entity(value="Q?"), text_entity])
    assert not result.success
    assert result.error == "sem_extract: UNKNOWN"


def test_sem_extract_rejects_wrong_arity():
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        ps.execute("sem_extract", [Entity(value="Q?")])
    except PrimitiveError:
        return
    raise AssertionError("expected PrimitiveError")


def test_sem_filter_via_helper_keeps_matching_items():
    items = [
        Entity(value="alpha item", sources=[Source.from_url("https://a", "alpha")]),
        Entity(value="beta item", sources=[Source.from_url("https://b", "beta")]),
    ]

    def gen(prompt: str) -> str:
        return "yes" if "ITEM: alpha item" in prompt else "no"

    ps = PrimitiveSet(llm=_llm(gen_fn=gen), search=MockSearchProvider())
    result = run_sem_filter(ps, items, "starts with alpha")
    assert result.success
    assert [e.value for e in result.value] == ["alpha item"]


def test_exec_sandbox_has_no_sandbox_helpers():
    from ds.agents.dsql.primitives import SubprocessSandbox
    sandbox = SubprocessSandbox()
    output = sandbox.run_python("print('fetch' in globals())", timeout=5)
    assert "False" in output
