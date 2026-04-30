from __future__ import annotations

import json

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


def test_download_infers_extension_from_url_path_segment():
    """If the URL ends in a known extension, that extension is kept
    even when no `suggested_name` is given."""
    downloader = _StubDownloader(
        {"https://data.test/report.pdf": b"%PDF-1.4 ..."},
        ctype="application/octet-stream",  # generic — URL wins
    )
    ps = PrimitiveSet(
        llm=_llm(), search=MockSearchProvider(), downloader=downloader
    )
    try:
        result = ps.execute(
            "download", [Entity(value="https://data.test/report.pdf")]
        )
        assert result.success
        assert result.value.value.endswith(".pdf")
    finally:
        ps.cleanup_scratch()


def test_download_infers_extension_from_content_type_when_url_has_none():
    """When the URL path has no extension (e.g. an opaque
    `?download_id=...` endpoint), Content-Type drives the suffix."""
    cases = [
        ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", ".xlsx"),
        ("text/csv", ".csv"),
        ("text/tab-separated-values", ".tsv"),
        ("application/pdf", ".pdf"),
        ("application/json", ".json"),
        ("text/html; charset=utf-8", ".html"),  # parameter stripped
        ("application/zip", ".zip"),
    ]
    for ctype, expected_ext in cases:
        downloader = _StubDownloader(
            {"https://x.test/opaque?id=1": b"<bytes>"}, ctype=ctype
        )
        ps = PrimitiveSet(
            llm=_llm(), search=MockSearchProvider(), downloader=downloader
        )
        try:
            result = ps.execute(
                "download", [Entity(value="https://x.test/opaque?id=1")]
            )
            assert result.success, f"{ctype!r} failed"
            assert result.value.value.endswith(expected_ext), (
                f"{ctype!r}: expected {expected_ext}, got {result.value.value}"
            )
        finally:
            ps.cleanup_scratch()


def test_download_infers_extension_from_magic_bytes_when_ctype_is_generic():
    """Generic Content-Type (`application/octet-stream`) and an opaque
    URL — magic bytes are the last line of defense before the `.bin`
    fallback."""
    cases = [
        (b"%PDF-1.7\n...", ".pdf"),
        (b"\x89PNG\r\n\x1a\n...", ".png"),
        (b"\xff\xd8\xff\xe0...", ".jpg"),
        (b"PAR1...", ".parquet"),
        # XLSX is a zip with `xl/` directory — disambiguates from plain zip.
        (b"PK\x03\x04" + b"\x00" * 20 + b"xl/workbook.xml" + b"\x00" * 100, ".xlsx"),
        # Plain zip — no `xl/` peek hit.
        (b"PK\x03\x04" + b"\x00" * 200, ".zip"),
        # Truly unknown bytes → `.bin`.
        (b"\x00\x01\x02\x03nothing magic here", ".bin"),
    ]
    for payload, expected_ext in cases:
        downloader = _StubDownloader(
            {"https://x.test/blob": payload},
            ctype="application/octet-stream",
        )
        ps = PrimitiveSet(
            llm=_llm(), search=MockSearchProvider(), downloader=downloader
        )
        try:
            result = ps.execute(
                "download", [Entity(value="https://x.test/blob")]
            )
            assert result.success, f"{payload[:8]!r} failed"
            assert result.value.value.endswith(expected_ext), (
                f"payload {payload[:8]!r}: expected {expected_ext}, "
                f"got {result.value.value}"
            )
        finally:
            ps.cleanup_scratch()


def test_download_keeps_explicit_suggested_extension_over_inferred():
    """If the agent explicitly specified a name with an extension,
    don't second-guess it via Content-Type / magic bytes — they may
    know something the headers don't."""
    downloader = _StubDownloader(
        {"https://x.test/blob": b"%PDF-1.4 ..."},
        ctype="application/pdf",
    )
    ps = PrimitiveSet(
        llm=_llm(), search=MockSearchProvider(), downloader=downloader
    )
    try:
        result = ps.execute(
            "download",
            [Entity(value="https://x.test/blob"),
             Entity(value="my_doc.html")],  # explicit, even though it's actually a PDF
        )
        assert result.success
        assert result.value.value.endswith("my_doc.html")
    finally:
        ps.cleanup_scratch()


def test_inspect_csv_shows_headers_and_first_rows(tmp_path):
    csv_path = tmp_path / "data.csv"
    csv_path.write_text(
        "country,year,population\n"
        "Iceland,2023,400000\n"
        "Denmark,2023,5900000\n"
        "Norway,2023,5500000\n"
    )
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        result = ps.execute("inspect", [Entity(value=str(csv_path))])
        assert result.success
        out = result.value.value
        assert "type: csv" in out
        assert "['country', 'year', 'population']" in out
        assert "Iceland" in out
    finally:
        ps.cleanup_scratch()


def test_inspect_pdf_reports_page_count(tmp_path):
    """Build a minimal valid 1-page PDF via pypdf and inspect it."""
    import pypdf

    writer = pypdf.PdfWriter()
    writer.add_blank_page(width=612, height=792)
    pdf_path = tmp_path / "doc.pdf"
    with open(pdf_path, "wb") as fh:
        writer.write(fh)
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        result = ps.execute("inspect", [Entity(value=str(pdf_path))])
        assert result.success
        out = result.value.value
        assert "type: pdf" in out
        assert "pages: 1" in out
    finally:
        ps.cleanup_scratch()


def test_inspect_xlsx_lists_sheets_and_samples_first_sheet(tmp_path):
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Data"
    ws.append(["country", "value"])
    ws.append(["Iceland", 1])
    ws.append(["Denmark", 2])
    wb.create_sheet("Notes").append(["meta"])
    xlsx_path = tmp_path / "table.xlsx"
    wb.save(str(xlsx_path))

    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        result = ps.execute("inspect", [Entity(value=str(xlsx_path))])
        assert result.success
        out = result.value.value
        assert "type: xlsx" in out
        assert "Data" in out
        assert "Notes" in out
        assert "Iceland" in out
    finally:
        ps.cleanup_scratch()


def test_read_table_csv_returns_list_of_row_dicts(tmp_path):
    csv_path = tmp_path / "rows.csv"
    csv_path.write_text(
        "name,age\n"
        "Alice,30\n"
        "Bob,25\n"
    )
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        result = ps.execute("read_table", [Entity(value=str(csv_path))])
        assert result.success
        rows = result.value
        assert isinstance(rows, list)
        assert len(rows) == 2
        # Each row's `.value` is a JSON string.
        import json as _json
        first = _json.loads(rows[0].value)
        assert first == {"name": "Alice", "age": "30"}
    finally:
        ps.cleanup_scratch()


def test_inspect_xlsx_falls_back_to_zip_when_openpyxl_raises(tmp_path, monkeypatch):
    """Some publisher workbooks (ONS, Eurostat, etc.) have non-standard
    style elements that trip openpyxl's parser with a TypeError on Fill.
    `inspect` must still return useful structure (sheet names) by
    reading `xl/workbook.xml` directly out of the XLSX zip — agents
    can target a sheet via `read_table` even when openpyxl chokes."""
    import openpyxl

    # Build a real, valid workbook so the zip fallback can read the
    # genuine workbook.xml. Then monkey-patch `load_workbook` to raise
    # the specific failure the user hit in the wild — proving the
    # fallback path is what's covering us.
    wb = openpyxl.Workbook()
    wb.active.title = "ONS Data"  # noqa: VNE003
    wb.create_sheet("Local Authority Births")
    wb.create_sheet("Notes")
    xlsx_path = tmp_path / "broken.xlsx"
    wb.save(str(xlsx_path))

    def _raise(*_a, **_kw):
        raise TypeError(
            "expected <class 'openpyxl.styles.fills.Fill'>"
        )

    monkeypatch.setattr(openpyxl, "load_workbook", _raise)

    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        result = ps.execute("inspect", [Entity(value=str(xlsx_path))])
        assert result.success
        out = result.value.value
        # Sheets came from the zip-level peek, not openpyxl.
        assert "ONS Data" in out
        assert "Local Authority Births" in out
        assert "Notes" in out
        # The agent is told why we fell back AND given a concrete next move.
        assert "openpyxl could not parse" in out
        assert "calamine" in out  # pointer to the more tolerant pandas engine
    finally:
        ps.cleanup_scratch()


def test_read_table_xlsx_with_sheet_name(tmp_path):
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "First"
    ws.append(["a", "b"])
    ws.append([1, 2])
    second = wb.create_sheet("Second")
    second.append(["x", "y"])
    second.append([10, 20])
    second.append([30, 40])
    xlsx_path = tmp_path / "multi.xlsx"
    wb.save(str(xlsx_path))

    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    try:
        # No sheet → defaults to first.
        result = ps.execute("read_table", [Entity(value=str(xlsx_path))])
        assert result.success
        assert len(result.value) == 1
        # Explicit sheet name → other sheet.
        result = ps.execute(
            "read_table",
            [Entity(value=str(xlsx_path)), Entity(value="Second")],
        )
        assert result.success
        assert len(result.value) == 2
        import json as _json
        first_row = _json.loads(result.value[0].value)
        assert first_row == {"x": 10, "y": 20}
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
        assert "download" in msg and "python" in msg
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


def test_firecrawl_search_filters_out_deepsearchqa_urls():
    """Benchmark-integrity filter at the SEARCH boundary: any result
    whose URL contains `deepsearchqa` (case-insensitive) is dropped
    silently before being returned. The agent never sees the URL or
    snippet, so the fetch path doesn't need a blocklist downstream.
    The provider over-requests so the visible result count still hits
    `k` after filtering."""
    from ds.agents.dsql.primitives import FirecrawlSearchProvider

    class _Item:
        def __init__(self, url: str) -> None:
            self.url = url
            self.title = "t"
            self.description = "s"

    class _Data:
        def __init__(self, urls: list[str]) -> None:
            self.web = [_Item(u) for u in urls]

    class _FakeClient:
        def __init__(self, urls: list[str]) -> None:
            self.urls = urls
            self.last_limit: int | None = None

        def search(self, query, limit, sources, timeout):
            del query, sources, timeout
            self.last_limit = limit
            return _Data(self.urls)

    provider = FirecrawlSearchProvider(api_key="dummy")
    provider._client = _FakeClient([
        "https://deepsearchqa.kaggle.com/q/123",       # filtered (lowercase host)
        "https://en.wikipedia.org/wiki/Foo",            # kept
        "https://www.DeepSearchQA.org/answers",         # filtered (mixed case)
        "https://en.wikipedia.org/wiki/Bar",            # kept
        "https://example.com/deepsearchqa/page",        # filtered (in path)
        "https://blog.example.com/post",                # kept
    ])
    out = provider.search("any query", k=3)
    urls = [r["url"] for r in out]
    # No deepsearchqa-host URLs leaked through.
    assert all("deepsearchqa" not in u.lower() for u in urls)
    # Still got `k` visible results because the provider over-requested.
    assert urls == [
        "https://en.wikipedia.org/wiki/Foo",
        "https://en.wikipedia.org/wiki/Bar",
        "https://blog.example.com/post",
    ]
    # Over-request: limit asked of the upstream API was > k.
    assert provider._client.last_limit is not None
    assert provider._client.last_limit > 3


def test_fetch_does_not_reject_deepsearchqa_urls():
    """The fetch-time blocklist was removed — fetch is now a clean,
    content-only path. Filtering happens at search time, so the agent
    can't construct a `deepsearchqa` URL through normal flow. Direct
    fetch on such a URL just succeeds (or fails on real fetcher errors,
    same as any other URL)."""
    fetcher = _MemoryFetcher({"https://deepsearchqa.example.test/page": "body"})
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider(), fetcher=fetcher)
    result = ps.execute(
        "fetch", [Entity(value="https://deepsearchqa.example.test/page")]
    )
    assert result.success
    assert "body" in result.value.value


def test_fetch_does_not_reject_url_with_pdf_in_query_only():
    """Mirror image of the above: a non-`.pdf` path that mentions `.pdf`
    in the query MUST NOT trigger the rejection."""
    fetcher = _MemoryFetcher(
        {"https://example.test/page?source=foo.pdf": "html body"}
    )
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


def test_fetch_primitive_empty_body_is_a_hard_error():
    """Empty body is a HARD ERROR — fetch returns success=False instead
    of binding a placeholder value. Downstream statements that depend
    on the bound page won't even attempt extraction."""
    fetcher = _MemoryFetcher({"https://a.test": ""})
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider(), fetcher=fetcher)
    result = ps.execute("fetch", [Entity(value="https://a.test")])
    assert not result.success
    assert result.error is not None
    assert "empty body" in result.error
    assert "https://a.test" in result.error


def test_fetch_primitive_fetcher_error_is_a_hard_error():
    """When the underlying fetcher raises (e.g. firecrawl 'site not
    supported'), `fetch` surfaces a hard failure so the LLM picks a
    different URL — there's no point trying to sem_extract from an
    error placeholder."""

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
    assert not result.success
    assert result.error is not None
    assert "Website Not Supported" in result.error
    assert "https://tiktok.com/x" in result.error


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


def test_web_search_passes_inline_site_operator_through():
    """`site:` / `-site:` operators are forwarded to the search provider
    verbatim — the primitive does not strip or reject them."""
    captured: dict[str, str] = {}

    class _S(MockSearchProvider):
        def search(self, query: str, k: int = 8):
            captured["query"] = query
            return [{"title": "t", "url": "https://x", "snippet": "s"}]

    ps = PrimitiveSet(llm=_llm(), search=_S())
    query = 'site:lawrenceks.org "MLK Park" IVNA'
    result = ps.execute("web_search", [Entity(value=query)])
    assert result.success
    assert captured["query"] == query


def test_web_search_rejects_domain_filter_args():
    """Domain restriction (include= / exclude=) was disabled — any extra
    arg past `k` should be a hard error pointing the LLM at the supported
    `web_search(query)` / `web_search(query, k)` forms."""
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider())
    for extra in ("exclude=tiktok.com", "include=wikipedia.org", "extra=foo"):
        try:
            ps.execute(
                "web_search",
                [Entity(value="q"), Entity(value="3"), Entity(value=extra)],
            )
        except PrimitiveError as e:
            assert "domain filters are disabled" in str(e)
            continue
        raise AssertionError(f"expected PrimitiveError for extra arg {extra!r}")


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


def _first_url(text: str) -> str:
    """Pull the URL out of the URL/QUERY/SNIPPET block produced by
    web_search, for assertion convenience."""
    for line in text.splitlines():
        if line.startswith("URL: "):
            return line[len("URL: "):]
    return ""


def test_sem_extract_scalar_binds_to_entity_with_excerpt_passage():
    """sem_extract now returns `{answer, excerpt}` JSON. The excerpt
    must be verbatim in the input text; on success the bound Entity's
    source carries the excerpt as its passage (replacing the broader
    cropped body)."""
    src = Source.from_url("https://p.test", "page body about Andrew Jackson Jihad")
    text_entity = Entity(
        value="The band Andrew Jackson Jihad won the award.", sources=[src]
    )
    ps = PrimitiveSet(
        llm=_llm(
            ask_fn=lambda q, d: json.dumps(
                {
                    "answer": "Andrew Jackson Jihad",
                    "excerpt": "The band Andrew Jackson Jihad won the award.",
                }
            )
        ),
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_extract", [Entity(value="Who?"), text_entity])
    assert result.success
    assert isinstance(result.value, Entity)
    assert result.value.value == "Andrew Jackson Jihad"
    # The source.passage on the result carries the excerpt verbatim,
    # NOT the original cropped page body.
    assert (
        result.value.sources[0].passage
        == "The band Andrew Jackson Jihad won the award."
    )


def test_sem_extract_json_list_answer_binds_to_list_with_per_item_excerpts():
    src1 = Source.from_url("https://a.test", "")
    src2 = Source.from_url("https://b.test", "")
    text = (
        "--- SOURCE 1 ---\n"
        "Song A is a track from the album.\n"
        "\n"
        "--- SOURCE 2 ---\n"
        "Song B is also on it."
    )
    text_entity = Entity(value=text, sources=[src1, src2])
    ps = PrimitiveSet(
        llm=_llm(
            ask_fn=lambda q, d: json.dumps(
                [
                    {
                        "answer": "Song A",
                        "excerpt": "Song A is a track from the album.",
                    },
                    {
                        "answer": "Song B",
                        "excerpt": "Song B is also on it.",
                    },
                ]
            )
        ),
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_extract", [Entity(value="two songs?"), text_entity])
    assert result.success
    assert isinstance(result.value, list)
    assert [e.value for e in result.value] == ["Song A", "Song B"]
    # Each item is anchored to the SPECIFIC source whose segment held
    # its excerpt, not all the input sources.
    assert result.value[0].sources[0].url == "https://a.test"
    assert result.value[1].sources[0].url == "https://b.test"
    assert result.value[0].sources[0].passage == "Song A is a track from the album."
    assert result.value[1].sources[0].passage == "Song B is also on it."


def test_sem_extract_fabricated_excerpt_fails_with_clear_redirect():
    """If the model's `excerpt` isn't a substring of the input text
    (after whitespace normalization + edit-distance tolerance), the
    call hard-fails so the LLM can rephrase or pick a different source."""
    src = Source.from_url("https://p.test", "")
    text_entity = Entity(
        value="The band Andrew Jackson Jihad won the award.", sources=[src]
    )
    ps = PrimitiveSet(
        llm=_llm(
            ask_fn=lambda q, d: json.dumps(
                {
                    "answer": "Mike Pace",
                    "excerpt": "Mike Pace was the drummer of the band.",
                }
            )
        ),
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_extract", [Entity(value="drummer?"), text_entity])
    assert not result.success
    assert "verbatim" in (result.error or "")


def test_sem_extract_accepts_excerpts_spliced_with_ellipsis():
    """The matcher aggregates over every contiguous matching block —
    so an excerpt that splices two real source spans together with
    `...` (or any other dropped material) between them passes without
    a special case for ellipsis. Each span counts toward coverage."""
    source = (
        "Roar (musician) is an American drummer. "
        "Born in Phoenix, Roar started playing locally before he gained "
        "national attention with his second album. "
        "During 2016, Evans joined band Andrew Jackson Jihad, which later "
        "rebranded to AJJ, as their drummer.[8] He toured with them "
        "extensively and contributed to their next two studio albums. "
        "Evans left AJJ during 2021. He has since returned to solo work."
    )
    src = Source.from_url("https://en.wikipedia.org/wiki/Roar_(musician)", "")
    text_entity = Entity(value=source, sources=[src])
    spliced_excerpt = (
        "During 2016, Evans joined band Andrew Jackson Jihad, which later "
        "rebranded to AJJ, as their drummer.[8] ... Evans left AJJ during 2021."
    )
    ps = PrimitiveSet(
        llm=_llm(
            ask_fn=lambda q, d: json.dumps(
                {"answer": "Owen Evans", "excerpt": spliced_excerpt}
            )
        ),
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_extract", [Entity(value="who?"), text_entity])
    assert result.success
    assert isinstance(result.value, Entity)
    assert result.value.value == "Owen Evans"


def test_sem_extract_rejects_paraphrase_with_no_long_verbatim_span():
    """A reworded answer with no contiguous quoted span fails — the
    matching-block coverage falls below threshold even though the
    wording is semantically close."""
    source = (
        "The percussion duties in Andrew Jackson Jihad fell to Owen Evans "
        "during the 2016 through 2021 period."
    )
    src = Source.from_url("https://p.test", "")
    text_entity = Entity(value=source, sources=[src])
    ps = PrimitiveSet(
        llm=_llm(
            ask_fn=lambda q, d: json.dumps(
                {
                    "answer": "Owen Evans",
                    # Same FACT but rephrased — no long verbatim span.
                    "excerpt": "Owen Evans was the drummer for AJJ from 2016 to 2021",
                }
            )
        ),
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_extract", [Entity(value="who?"), text_entity])
    assert not result.success
    assert "verbatim" in (result.error or "")


def test_sem_extract_excerpt_match_ignores_punctuation():
    """The verbatim check normalizes punctuation away — smart quotes,
    em-dashes, missing commas, etc., don't break a real quote. Same
    wording in different punctuation = match."""
    src = Source.from_url("https://p.test", "")
    text_entity = Entity(
        value=(
            "Owen Evans, drums and percussion (2016\u20142021), AJJ."
        ),
        sources=[src],
    )
    ps = PrimitiveSet(
        llm=_llm(
            ask_fn=lambda q, d: json.dumps(
                {
                    "answer": "Owen Evans",
                    # Same words, no commas, no parens, hyphen instead of em-dash.
                    "excerpt": "Owen Evans drums and percussion 2016-2021 AJJ",
                }
            )
        ),
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_extract", [Entity(value="who?"), text_entity])
    assert result.success
    assert isinstance(result.value, Entity)
    assert result.value.value == "Owen Evans"
    # Excerpt is stored on the source verbatim (we don't rewrite it on
    # the way out — only the matching ignores punctuation).
    assert (
        result.value.sources[0].passage
        == "Owen Evans drums and percussion 2016-2021 AJJ"
    )


def test_sem_extract_malformed_json_response_fails_clearly():
    """The new contract demands JSON. An unparseable response surfaces
    a clear error (no implicit fall-back to scalar / list)."""
    src = Source.from_url("https://p.test", "")
    text_entity = Entity(value="document text", sources=[src])
    ps = PrimitiveSet(
        llm=_llm(ask_fn=lambda q, d: '["unclosed'),
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_extract", [Entity(value="q?"), text_entity])
    assert not result.success
    assert "JSON" in (result.error or "")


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
        return json.dumps(
            {
                "answer": "Andrew Jackson Jihad",
                "excerpt": "Andrew Jackson Jihad",
            }
        )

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
        return json.dumps(
            {
                "answer": "https://pnt.test/page",
                "excerpt": "https://pnt.test/page",
            }
        )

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
        llm=_llm(
            ask_fn=lambda q, d: json.dumps(
                {"answer": "UNKNOWN", "excerpt": ""}
            )
        ),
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
    stdout, _stderr = sandbox.run_python(
        "print('fetch' in globals())", timeout=5
    )
    assert "False" in stdout
