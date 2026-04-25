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
    assert "ARGUMENT:" in result.value.value
    assert "https://a.test" in result.value.value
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
    # Argument string is preserved in the fetched value, and so is the body.
    assert text in result.value.value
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


def test_fetch_primitive_empty_body_is_error():
    fetcher = _MemoryFetcher({"https://a.test": ""})
    ps = PrimitiveSet(llm=_llm(), search=MockSearchProvider(), fetcher=fetcher)
    try:
        ps.execute("fetch", [Entity(value="https://a.test")])
    except PrimitiveError:
        return
    raise AssertionError("expected PrimitiveError")


def test_web_search_entity_value_contains_url_and_snippet():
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
    assert first.value == "https://a\nhello alpha"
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


def test_sem_extract_unknown_fails_with_text_preview():
    src = Source.from_url("https://x.test", "s")
    text_entity = Entity(value="some irrelevant content here", sources=[src])
    ps = PrimitiveSet(
        llm=_llm(ask_fn=lambda q, d: "UNKNOWN"),
        search=MockSearchProvider(),
    )
    result = ps.execute("sem_extract", [Entity(value="Q?"), text_entity])
    assert not result.success
    assert result.error is not None
    assert "UNKNOWN" in result.error
    assert "some irrelevant content" in result.error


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
