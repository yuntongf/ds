"""Tests for the trace primitives — search/fetch/extract behavior using
fakes that exercise lineage, budget enforcement, and UNKNOWN handling."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ds.agents.leeuwen.budget import Budget
from ds.agents.leeuwen.llm import LLMClient
from ds.agents.leeuwen.primitives import UNKNOWN, PrimitiveSet, Sources
from ds.agents.leeuwen.trace import trace


# ── Fakes ──


class FakeSearch:
    def __init__(self, results=None):
        self.results = results or [
            {"title": "Wikipedia: Pluto", "url": "https://en.wikipedia.org/wiki/Pluto",
             "snippet": "Pluto is a dwarf planet in the Kuiper belt."},
        ]
        self.calls = []

    def search(self, query, k=8):
        self.calls.append((query, k))
        return self.results[:k]


class FakeFetcher:
    def __init__(self, body="The body of the page."):
        self.body = body
        self.calls = []

    def fetch(self, url, max_chars=20000):
        self.calls.append(url)
        return self.body[:max_chars]


@dataclass
class _FakeMessage:
    content: str = ""
    tool_calls: Any = None


@dataclass
class _FakeChoice:
    message: _FakeMessage


@dataclass
class _FakeResp:
    choices: list


class ScriptedLLM(LLMClient):
    """Returns scripted responses in order for chat() and embed()."""

    def __init__(self, replies=None, embeddings=None):
        self.replies = list(replies or [])
        self.embeddings = list(embeddings or [])
        self.calls = []

    def chat(self, messages, **kw):
        self.calls.append((messages, kw))
        text = self.replies.pop(0) if self.replies else ""
        return _FakeResp(choices=[_FakeChoice(message=_FakeMessage(content=text))])

    def embed(self, texts, **kw):
        return self.embeddings.pop(0) if self.embeddings else [[0.0] for _ in texts]


# ── Sources ──


def test_sources_joined_includes_dividers():
    s = Sources(items=[{"url": "a", "body": "x"}, {"url": "b", "body": "y"}])
    j = s.joined()
    assert "--- SOURCE 0 (a) ---" in j and "--- SOURCE 1 (b) ---" in j


def test_sources_joined_puts_query_in_header_and_snippet_in_body():
    """The search query goes in the HEADER (non-quotable metadata).
    The search snippet goes in the SEGMENT BODY under a `[snippet]:`
    label so the verbatim check can match against it."""
    s = Sources(
        items=[
            {
                "url": "https://wiki/pluto",
                "body": "Pluto is a dwarf planet.",
                "search_query": "pluto dwarf planet",
                "search_snippet": "Pluto is a dwarf planet in the Kuiper belt.",
            }
        ]
    )
    j = s.joined()
    # Header: search query annotation only.
    assert "[search: pluto dwarf planet]" in j
    # Body: snippet under its label, then the page body under `[body]:`.
    assert "[snippet]: Pluto is a dwarf planet in the Kuiper belt." in j
    assert "[body]:\nPluto is a dwarf planet." in j


def test_sources_joined_omits_annotations_when_absent():
    s = Sources(items=[{"url": "u", "body": "b"}])
    j = s.joined()
    assert j == "--- SOURCE 0 (u) ---\nb"  # no snippet ⇒ no labels, no annotations


def test_sources_joined_strips_close_bracket_from_search_query():
    """A `]` in the search query would break the header regex's
    annotation matcher. The writer strips it."""
    s = Sources(
        items=[
            {
                "url": "u",
                "body": "b",
                "search_query": "what is [foo] really",
            }
        ]
    )
    j = s.joined()
    assert "[search: what is [foo really]" in j


def test_search_snippet_is_verbatim_matchable():
    """The snippet now lives in the segment body, so a verbatim quote
    that comes from the snippet (and is NOT in the fetched body) must
    pass the verbatim check."""
    from ds.agents.leeuwen.verbatim import (
        find_matching_source,
        split_source_segments,
    )

    s = Sources(
        items=[
            {
                "url": "https://wiki/pluto",
                "body": "Pluto - Wikipedia. Jump to content. Search.",
                "search_query": "pluto dwarf planet",
                # The snippet contains the answer; the body does not.
                "search_snippet": "Pluto is a dwarf planet in the Kuiper belt.",
            }
        ]
    )
    joined = s.joined()
    segs = split_source_segments(joined, ["https://wiki/pluto"])
    # Quote drawn from the snippet — verbatim check should accept it.
    assert (
        find_matching_source("Pluto is a dwarf planet in the Kuiper belt.", segs)
        == "https://wiki/pluto"
    )


def test_sources_truthiness_and_urls():
    assert not Sources()
    s = Sources(items=[{"url": "u", "body": "b"}])
    assert s.urls() == ["u"] and bool(s)


# ── Primitives smoke ──


def _bundle(llm=None):
    return PrimitiveSet(
        llm=llm or ScriptedLLM(),
        search_provider=FakeSearch(),
        fetcher=FakeFetcher(),
    )


def test_search_records_call_and_consumes_budget():
    p = _bundle()
    bud = Budget(max_searches=1)
    bound = p.bind(budget=bud)
    with trace() as tr:
        results = bound.search("pluto")
    assert results and results[0]["url"].startswith("https://")
    assert tr.calls[0].fn == "search"
    assert bud.searches_used == 1
    # Second search should be denied by the budget.
    with trace():
        more = bound.search("again")
    assert more == []


def test_fetch_accepts_search_result_dicts_and_propagates_metadata():
    """`_fetch` now accepts search-result dicts directly and copies
    title / snippet / search_query onto each Source item — no separate
    trace-walk needed. Bare URL strings still work but produce a
    Source with no metadata."""
    p = _bundle()
    bound = p.bind(budget=Budget(max_fetches=2))
    items = [
        {
            "url": "https://wiki/pluto",
            "title": "Pluto - Wikipedia",
            "snippet": "Pluto is a dwarf planet in the Kuiper belt.",
            "search_query": "pluto dwarf planet",
        },
        # Bare URL — no metadata available.
        "https://example.com/typed-by-hand",
    ]
    sources = bound.fetch(items)
    assert len(sources) == 2
    # First item: dict input ⇒ metadata propagated.
    assert sources.items[0]["url"] == "https://wiki/pluto"
    assert sources.items[0]["search_query"] == "pluto dwarf planet"
    assert sources.items[0]["search_title"] == "Pluto - Wikipedia"
    assert "Kuiper belt" in sources.items[0]["search_snippet"]
    # Second item: bare URL ⇒ no search metadata.
    assert sources.items[1]["url"] == "https://example.com/typed-by-hand"
    assert "search_query" not in sources.items[1]


def test_search_stamps_query_on_each_result():
    """`_search` adds `search_query=<query>` to each result so
    downstream `fetch` can pull it without walking the trace."""
    p = _bundle()
    bound = p.bind(budget=Budget(max_searches=1))
    results = bound.search("pluto dwarf planet")
    assert results
    for r in results:
        assert r.get("search_query") == "pluto dwarf planet"


def test_fetch_returns_sources_with_lineage_to_search():
    p = _bundle()
    bound = p.bind(budget=Budget(max_searches=2, max_fetches=2))
    with trace() as tr:
        results = bound.search("x")
        urls = [r["url"] for r in results]
        # `urls` is a fresh list, so lineage flows only via the call
        # sequence (we passed it as an arg), not via id().
        sources = bound.fetch(urls)
    assert isinstance(sources, Sources) and len(sources) == 1
    assert tr.calls[-1].fn == "fetch"


def test_extract_with_no_sources_returns_unknown():
    p = _bundle()
    bound = p.bind(budget=Budget())
    out = bound.extract(Sources(), "anything")
    assert out is UNKNOWN


def test_extract_returns_string_without_schema():
    # Contract: the LLM must respond with `{"answer": ..., "excerpt": ...}`,
    # the excerpt is verified verbatim against the source. There is NO
    # post-verbatim semantic judge — the verbatim guarantee is purely
    # anti-hallucination, and whether the excerpt actually answers the
    # question is the synthesizer's call to make later.
    llm = ScriptedLLM(
        replies=['{"answer": "Pluto", "excerpt": "Pluto is a dwarf planet."}']
    )
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    src = Sources(items=[{"url": "u", "body": "Pluto is a dwarf planet."}])
    out = bound.extract(src, "Which dwarf planet is in the Kuiper belt?")
    assert out == "Pluto"
    # The verified excerpt is exposed for the proposer/commit layer.
    assert bound.last_excerpt == "Pluto is a dwarf planet."
    # Only one LLM call — no second semantic-check call.
    assert len(llm.replies) == 0


def test_extract_unknown_marker_is_recognized():
    llm = ScriptedLLM(replies=["UNKNOWN"])
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    src = Sources(items=[{"url": "u", "body": "Pluto is a dwarf planet."}])
    out = bound.extract(src, "Mass of Earth?")
    assert out is UNKNOWN


def test_extract_with_schema_parses_json():
    # Schema responses must still wrap their value in `{"answer": ...,
    # "excerpt": ...}` — the schema applies to the `answer` field.
    llm = ScriptedLLM(
        replies=[
            '{"answer": {"name": "Pluto", "type": "dwarf planet"}, '
            '"excerpt": "Pluto is a dwarf planet."}',
        ]
    )
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    src = Sources(items=[{"url": "u", "body": "Pluto is a dwarf planet."}])
    out = bound.extract(src, "...", schema={"type": "object"})
    assert out == {"name": "Pluto", "type": "dwarf planet"}


def test_extract_accepts_dsql_style_unknown_marker():
    """Cheap models prompted with the ported dsql prompt will sometimes
    emit `{"answer": "UNKNOWN", "excerpt": ""}` instead of the
    `{"unknown": true}` we ask for. Both must be treated as no-answer."""
    llm = ScriptedLLM(replies=['{"answer": "UNKNOWN", "excerpt": ""}'])
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    src = Sources(items=[{"url": "u", "body": "Pluto is a dwarf planet."}])
    out = bound.extract(src, "Atomic mass of plutonium?")
    assert out is UNKNOWN
    # No excerpt-not-verbatim error — this is the explicit no-answer
    # path, not a verbatim-check failure.
    assert bound.last_extract_error == ""


def test_extract_with_schema_unknown_marker():
    llm = ScriptedLLM(replies=['{"unknown": true}'])
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    src = Sources(items=[{"url": "u", "body": "..."}])
    out = bound.extract(src, "...", schema={"type": "object"})
    assert out is UNKNOWN


def test_extract_returns_value_when_excerpt_off_topic_but_verbatim():
    """No semantic check on the excerpt: the verbatim guarantee is
    purely anti-hallucination. An off-topic-but-verbatim quote still
    surfaces the answer; whether it actually answers the question is
    the synthesizer's call to make at the merged-DAG layer."""
    llm = ScriptedLLM(
        replies=[
            # Excerpt IS in the source, but it's about classification
            # not mass. Under the old semantic-check regime this would
            # have been rejected; now it passes through.
            '{"answer": "1.303 × 10^22 kg", '
            '"excerpt": "Pluto is a dwarf planet in the Kuiper belt."}',
        ]
    )
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    src = Sources(
        items=[{"url": "u", "body": "Pluto is a dwarf planet in the Kuiper belt."}]
    )
    out = bound.extract(src, "What is the mass of Pluto?")
    # The answer flows through; the excerpt was verbatim so the
    # anti-hallucination contract is satisfied.
    assert out == "1.303 × 10^22 kg"
    assert bound.last_excerpt == "Pluto is a dwarf planet in the Kuiper belt."


def test_extract_rejects_non_verbatim_excerpt_as_unknown():
    """Verbatim check: when the excerpt isn't actually in the source, the
    extract must fail (return UNKNOWN) and surface a reason. This is the
    main fabrication-defense the dsql port adds."""
    llm = ScriptedLLM(
        replies=['{"answer": "Pluto", "excerpt": "Pluto is a giant planet."}']
    )
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    # Source doesn't say "giant planet" — model paraphrased.
    src = Sources(items=[{"url": "u", "body": "Pluto is a dwarf planet."}])
    out = bound.extract(src, "What kind of planet is Pluto?")
    assert out is UNKNOWN
    assert "verbatim" in bound.last_extract_error.lower()


def test_extract_requires_excerpt_field():
    llm = ScriptedLLM(replies=['{"answer": "Pluto"}'])  # no excerpt
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    src = Sources(items=[{"url": "u", "body": "Pluto is a dwarf planet."}])
    out = bound.extract(src, "What is Pluto?")
    assert out is UNKNOWN
    assert "excerpt" in bound.last_extract_error.lower()


def test_extract_records_matched_source_url():
    llm = ScriptedLLM(
        replies=[
            '{"answer": "Charon", "excerpt": "Charon is its largest moon."}',
            '{"verdict": "supported", "reason": "ok"}',
        ]
    )
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    src = Sources(
        items=[
            {"url": "https://wiki/pluto", "body": "Pluto is a dwarf planet."},
            {"url": "https://wiki/charon", "body": "Charon is its largest moon."},
        ]
    )
    out = bound.extract(src, "What is Pluto's largest moon?")
    assert out == "Charon"
    assert bound.last_excerpt_source == "https://wiki/charon"


# ── fetch_extract (combined primitive) ──


def test_fetch_extract_fetches_then_extracts_in_one_call():
    """fetch_extract pulls page bodies AND runs an extract — the agent
    sees one call instead of fetch + extract."""
    llm = ScriptedLLM(
        replies=['{"answer": "dwarf planet", "excerpt": "Pluto is a dwarf planet."}']
    )
    fetcher = FakeFetcher(body="Pluto is a dwarf planet.")
    p = PrimitiveSet(llm=llm, search_provider=FakeSearch(), fetcher=fetcher)
    bound = p.bind(budget=Budget())
    out = bound.fetch_extract(
        ["https://wiki/pluto"], "What kind of planet is Pluto?"
    )
    assert out == "dwarf planet"
    assert bound.last_excerpt == "Pluto is a dwarf planet."
    assert bound.last_excerpt_source == "https://wiki/pluto"
    assert fetcher.calls == ["https://wiki/pluto"]


def test_fetch_extract_caches_per_url_across_calls():
    """A second fetch_extract on the same URL — even with a different
    prompt — should NOT re-hit the network. The cache is keyed by URL
    string and lives on the bound primitive."""
    llm = ScriptedLLM(
        replies=[
            '{"answer": "dwarf planet", "excerpt": "Pluto is a dwarf planet in the Kuiper belt."}',
            '{"answer": "Kuiper belt", "excerpt": "Pluto is a dwarf planet in the Kuiper belt."}',
        ]
    )
    fetcher = FakeFetcher(body="Pluto is a dwarf planet in the Kuiper belt.")
    p = PrimitiveSet(llm=llm, search_provider=FakeSearch(), fetcher=fetcher)
    bound = p.bind(budget=Budget())
    a = bound.fetch_extract(["https://wiki/pluto"], "What kind of planet?")
    b = bound.fetch_extract(["https://wiki/pluto"], "Where does it live?")
    assert a == "dwarf planet"
    assert b == "Kuiper belt"
    # Network was hit exactly ONCE despite two fetch_extract calls.
    assert fetcher.calls == ["https://wiki/pluto"]


def test_fetch_extract_does_not_cache_failed_fetches():
    """A network error must NOT poison the cache — a retry can succeed."""

    class FlakeyFetcher:
        def __init__(self):
            self.calls = 0

        def fetch(self, url, max_chars=20000):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("transient")
            return "Pluto is a dwarf planet."

    llm = ScriptedLLM(
        replies=[
            # First call: error-body source — extract still calls the
            # LLM (the SOURCE header makes doc_text non-empty), the
            # excerpt fails verbatim, returns UNKNOWN. Reply consumed
            # but discarded.
            '{"answer": "x", "excerpt": "fabricated"}',
            # Second call: cache was NOT poisoned, so the fetcher is
            # retried; the new body satisfies the verbatim check.
            '{"answer": "dwarf planet", "excerpt": "Pluto is a dwarf planet."}',
        ]
    )
    fetcher = FlakeyFetcher()
    p = PrimitiveSet(llm=llm, search_provider=FakeSearch(), fetcher=fetcher)
    bound = p.bind(budget=Budget())
    first = bound.fetch_extract(["https://wiki/pluto"], "Q?")
    assert first is UNKNOWN
    second = bound.fetch_extract(["https://wiki/pluto"], "Q?")
    assert second == "dwarf planet"
    # Fetcher was hit twice — the failed fetch wasn't cached, so the
    # retry actually went through to the network.
    assert fetcher.calls == 2


def test_fetch_extract_skips_unhashable_url_items():
    """The LLM occasionally passes urls of the wrong shape (e.g. a list-
    of-lists, or a None). Those entries must be skipped silently rather
    than raising TypeError on the cache lookup — UNKNOWN is the right
    "try something else" signal, never an unhandled exception."""
    fetcher = FakeFetcher()
    p = PrimitiveSet(
        llm=ScriptedLLM(replies=[]), search_provider=FakeSearch(), fetcher=fetcher
    )
    bound = p.bind(budget=Budget())
    # Pass a list containing items of unexpected shapes mixed with one
    # malformed dict (no `url` key). Result: nothing is fetchable; the
    # LLM is never invoked; we get UNKNOWN cleanly.
    out = bound.fetch_extract(
        [["nested-list-bad-shape"], None, {"no_url_field": "x"}],
        "Q?",
    )
    assert out is UNKNOWN
    assert fetcher.calls == []


# ── python (safe-eval) primitive ──


def test_python_arithmetic():
    p = _bundle()
    bound = p.bind(budget=Budget())
    assert bound.python("3 + 5 * 2") == 13
    assert bound.python("(2023 - 2021) * 100") == 200
    assert bound.python("round(3.14159, 2)") == 3.14


def test_python_aggregates_over_lists():
    p = _bundle()
    bound = p.bind(budget=Budget())
    assert bound.python("sum([3, 5, 7, 11])") == 26
    assert bound.python("max([2014, 2016, 2018, 2012])") == 2018
    assert bound.python("min([2014, 2016, 2018, 2012])") == 2012
    assert bound.python("len(['a', 'b', 'c'])") == 3
    assert bound.python(
        "sorted(['Iceland', 'Sweden', 'Ireland'])"
    ) == ["Iceland", "Ireland", "Sweden"]


def test_python_math_and_statistics_modules_available():
    p = _bundle()
    bound = p.bind(budget=Budget())
    assert bound.python("math.sqrt(16)") == 4.0
    assert bound.python("statistics.median([10, 20, 30, 40, 50])") == 30


def test_python_comprehensions_allowed():
    """List / set / dict comprehensions are pure expressions and
    routinely useful for filtering committed values."""
    p = _bundle()
    bound = p.bind(budget=Budget())
    out = bound.python(
        "[x for x in [3, -1, 7, -2, 4] if x > 0]"
    )
    assert out == [3, 7, 4]


def test_python_rejects_statements():
    p = _bundle()
    bound = p.bind(budget=Budget())
    # `import` and assignment are statements, not expressions — caught
    # at the ast.parse(mode="eval") layer.
    import pytest
    with pytest.raises(ValueError, match="not a valid expression"):
        bound.python("import os")
    with pytest.raises(ValueError, match="not a valid expression"):
        bound.python("x = 5")


def test_python_rejects_dunder_attribute_access():
    """Block the classic `().__class__.__base__.__subclasses__()`
    escape route through restricted builtins."""
    p = _bundle()
    bound = p.bind(budget=Budget())
    import pytest
    with pytest.raises(ValueError, match="dunder"):
        bound.python("().__class__")


def test_python_rejects_calls_to_unsafe_builtins():
    """`open`, `exec`, `eval`, etc. are not in the whitelist — calling
    them raises NameError inside the restricted globals, which our
    wrapper surfaces as a ValueError runtime error."""
    p = _bundle()
    bound = p.bind(budget=Budget())
    import pytest
    with pytest.raises(ValueError, match="runtime error"):
        bound.python("open('/etc/passwd')")


def test_python_caps_expression_complexity():
    """A pathologically nested expression is rejected pre-eval."""
    p = _bundle()
    bound = p.bind(budget=Budget())
    # 300+ nodes — way over the 200 cap.
    expr = "+".join(["1"] * 300)
    import pytest
    with pytest.raises(ValueError, match="too complex"):
        bound.python(expr)


def test_python_empty_expression_errors():
    p = _bundle()
    bound = p.bind(budget=Budget())
    import pytest
    with pytest.raises(ValueError, match="empty"):
        bound.python("")


# ── commit (return_judge) primitive ──


def test_commit_returns_supported_verdict():
    llm = ScriptedLLM(
        replies=['{"verdict": "supported", "reason": "answer matches the question"}']
    )
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    out = bound.commit(
        question="What is Pluto?",
        answer="dwarf planet",
        evidence="[search] q='pluto'\n[fetch] 1 source\n[extract] 'dwarf planet'",
    )
    assert out["verdict"] == "supported"
    assert out["answer"] == "dwarf planet"  # echoed back


def test_commit_returns_not_supported_with_reason():
    llm = ScriptedLLM(
        replies=[
            '{"verdict": "not supported", "reason": "search targeted a different entity"}'
        ]
    )
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    out = bound.commit(
        question="What is Pluto?",
        answer="Mars",
        evidence="(empty)",
    )
    assert out["verdict"] == "not supported"
    assert "different entity" in out["reason"]


def test_commit_handles_non_json_judge_reply():
    llm = ScriptedLLM(replies=["not even json"])
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    out = bound.commit(
        question="anything?", answer="x", evidence=""
    )
    # Failure-safe default: treat malformed verdicts as `not supported`
    # so the proposer doesn't accidentally finish on a corrupted reply.
    assert out["verdict"] == "not supported"


def test_commit_hard_fails_when_evidence_excerpt_empty():
    """An empty evidence_excerpt list rejects BEFORE the LLM call —
    no scripted reply consumed because the judge never runs."""
    llm = ScriptedLLM(replies=[])  # no replies needed; LLM must NOT be called
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    out = bound.commit(
        question="Q?",
        answer="A",
        evidence="(some trace)",
        evidence_excerpts=[],
        evidence_pool={"https://x": ["some snippet text"]},
    )
    assert out["verdict"] == "not supported"
    assert "evidence_excerpt is empty" in out["reason"]


def test_commit_hard_fails_when_excerpt_not_in_pool():
    """A non-verbatim excerpt rejects without invoking the LLM."""
    llm = ScriptedLLM(replies=[])
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    out = bound.commit(
        question="What is Pluto?",
        answer="dwarf planet",
        evidence="(trace)",
        evidence_excerpts=["fabricated quote not in any source"],
        evidence_pool={"https://wiki/pluto": ["Pluto is a dwarf planet"]},
    )
    assert out["verdict"] == "not supported"
    assert "not verbatim" in out["reason"]


def test_commit_passes_verbatim_check_and_invokes_judge():
    """When every excerpt matches a pool entry, the LLM judge runs and
    its verdict is what the caller sees."""
    llm = ScriptedLLM(
        replies=['{"verdict": "supported", "reason": "matches"}']
    )
    p = _bundle(llm=llm)
    bound = p.bind(budget=Budget())
    out = bound.commit(
        question="What is Pluto?",
        answer="dwarf planet",
        evidence="(trace)",
        evidence_excerpts=["Pluto is a dwarf planet"],
        evidence_pool={
            "https://wiki/pluto": ["Pluto is a dwarf planet in the Kuiper belt."]
        },
    )
    assert out["verdict"] == "supported"


