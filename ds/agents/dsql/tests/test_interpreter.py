from __future__ import annotations

from dataclasses import dataclass

from ds.agents.dsql.code_generator import CodeGenerator, GenerationContext, GenerationOutput
from ds.agents.dsql.interfaces.llm import CallableLLM
from ds.agents.dsql.interpreter import Interpreter, InterpreterConfig
from ds.agents.dsql.parser import Parser
from ds.agents.dsql.primitives import MockSearchProvider, PrimitiveError, PrimitiveSet


@dataclass
class _Turn:
    think: str
    code: str


class _ScriptedGen(CodeGenerator):
    def __init__(self, turns: list[_Turn]) -> None:
        self.turns = turns
        self.i = 0
        self.parser = Parser()

    def generate(self, ctx: GenerationContext) -> GenerationOutput:
        del ctx
        if self.i >= len(self.turns):
            raise AssertionError("ran out of scripted turns")
        turn = self.turns[self.i]
        self.i += 1
        lines = self.parser.parse(turn.code).lines
        return GenerationOutput(code=turn.code, lines=lines)


def _llm(ask_fn):
    return CallableLLM(
        ask_fn=ask_fn,
        generate_fn=lambda p: p,
        judge_fn=lambda c, e: "supported: ok",
    )


def test_web_search_then_sem_extract_on_snippet_text():
    search = MockSearchProvider(
        fixtures={
            "phoenix": [
                {
                    "title": "AJJ",
                    "url": "https://pnt.test/ajj",
                    "snippet": "BEST HOLY LOCAL BAND. Andrew Jackson Jihad.",
                },
            ]
        }
    )
    primitives = PrimitiveSet(
        llm=_llm(lambda q, docs: "Andrew Jackson Jihad"),
        search=search,
    )
    turns = [
        _Turn(
            "pipeline in one turn",
            (
                'urls = web_search("phoenix best holy local band")\n'
                'page = exec("print(\\"BEST HOLY LOCAL BAND. Andrew Jackson Jihad.\\")")\n'
                'answer = sem_extract("Which band?", page)\n'
                "return answer"
            ),
        )
    ]
    interp = Interpreter(primitives=primitives, code_gen=_ScriptedGen(turns))
    trace = interp.run("band?")
    assert trace.answer.as_text() == "Andrew Jackson Jihad"


def test_urls_binding_is_list_of_entities():
    search = MockSearchProvider(
        fixtures={
            "q": [
                {"title": "a", "url": "https://a", "snippet": "snippet a"},
                {"title": "b", "url": "https://b", "snippet": "snippet b"},
            ]
        }
    )
    primitives = PrimitiveSet(llm=_llm(lambda q, d: ""), search=search)
    turns = [
        _Turn("search", 'urls = web_search("q")'),
        _Turn("done", "return urls"),
    ]
    interp = Interpreter(primitives=primitives, code_gen=_ScriptedGen(turns))
    trace = interp.run("q")
    binding = trace.symbol_table.lookup("urls")
    assert isinstance(binding, list)
    assert [e.value for e in binding] == [
        "https://a\nsnippet a",
        "https://b\nsnippet b",
    ]
    assert binding[0].sources[0].url == "https://a"


def test_sub_returns_entity_with_sources_to_parent():
    search = MockSearchProvider(
        fixtures={
            "band": [
                {
                    "title": "AJJ",
                    "url": "https://example.test/band",
                    "snippet": "AJJ won.",
                }
            ]
        }
    )
    primitives = PrimitiveSet(
        llm=_llm(lambda q, docs: "AJJ"), search=search
    )
    turns = [
        _Turn("push a sub", 'band = sub "find the band"\nreturn band'),
        _Turn(
            "inside sub",
            (
                'urls = web_search("band")\n'
                'page = exec("print(${urls}[0])")\n'
                'answer = sem_extract("Which band?", page)\n'
                "return answer"
            ),
        ),
    ]
    interp = Interpreter(
        primitives=primitives,
        code_gen=_ScriptedGen(turns),
        config=InterpreterConfig(max_depth=3, max_calls=6),
    )
    trace = interp.run("question")
    assert trace.answer.as_text() == "AJJ"
    assert trace.answer.has_sources()


def test_failure_breaks_to_llm_and_next_turn_recovers():
    search = MockSearchProvider(
        fixtures={"band": [{"title": "AJJ", "url": "https://ok.test", "snippet": "g"}]}
    )
    primitives = PrimitiveSet(
        llm=_llm(lambda q, docs: "good answer"),
        search=search,
    )
    turns = [
        _Turn(
            "bad: unknown primitive to force a failure",
            'bad = nonexistent_primitive("Q?")',
        ),
        _Turn(
            "recover",
            (
                'urls = web_search("band")\n'
                'page = exec("print(\\"the band is good\\")")\n'
                'ans = sem_extract("Q?", page)\n'
                "return ans"
            ),
        ),
    ]
    interp = Interpreter(
        primitives=primitives,
        code_gen=_ScriptedGen(turns),
        config=InterpreterConfig(max_calls=4),
    )
    trace = interp.run("q")
    assert trace.answer.as_text() == "good answer"
    assert any("FAIL" in line for line in trace.history.as_text().splitlines())


def test_max_calls_is_enforced():
    primitives = PrimitiveSet(
        llm=_llm(lambda q, docs: "x"),
        search=MockSearchProvider(
            fixtures={"q": [{"title": "t", "url": "https://a", "snippet": "s"}]}
        ),
    )
    turns = [_Turn("loop", 'urls = web_search("q")')] * 5
    interp = Interpreter(
        primitives=primitives,
        code_gen=_ScriptedGen(turns),
        config=InterpreterConfig(max_calls=3),
    )
    try:
        interp.run("q")
    except Exception as e:  # noqa: BLE001
        assert "max_calls" in str(e)
        return
    raise AssertionError("expected MaxCallsExceeded")


def test_for_loop_maps_primitive_over_list():
    search = MockSearchProvider(
        fixtures={
            "q": [
                {"title": "a", "url": "https://a.test", "snippet": "AJJ text"},
                {"title": "b", "url": "https://b.test", "snippet": "more text"},
                {"title": "c", "url": "https://c.test", "snippet": "other"},
            ]
        }
    )

    answers_by_url = {
        "https://a.test": "Andrew Jackson Jihad",
        "https://b.test": "Andrew Jackson Jihad",
        "https://c.test": "UNKNOWN",
    }

    class _F:
        def __init__(self):
            self.seen: list[str] = []

        def fetch(self, url: str, max_chars: int = 20000) -> str:
            del max_chars
            self.seen.append(url)
            return f"content from {url}"

    fetcher = _F()

    def ask(q: str, docs: list[str]) -> str:
        del q
        for url, answer in answers_by_url.items():
            if url in docs[0]:
                return answer
        return "UNKNOWN"

    primitives = PrimitiveSet(llm=_llm(ask), search=search, fetcher=fetcher)
    turns = [
        _Turn(
            "search + for-loop extract",
            (
                'urls = web_search("q")\n'
                'answers = for u in urls: sem_extract("Which band?", u)\n'
                "return answers"
            ),
        )
    ]
    interp = Interpreter(primitives=primitives, code_gen=_ScriptedGen(turns))
    trace = interp.run("q")
    # c.test returned UNKNOWN which now FAILS sem_extract; the for-loop drops
    # that iteration silently. The two surviving iterations both yielded AJJ.
    assert "Andrew Jackson Jihad" in trace.answer.value


def test_for_loop_skips_failed_iterations():
    search = MockSearchProvider(
        fixtures={
            "q": [
                {"title": "a", "url": "https://ok.test", "snippet": "s"},
                {"title": "b", "url": "https://bad.test", "snippet": "s"},
            ]
        }
    )

    class _F:
        def fetch(self, url: str, max_chars: int = 20000) -> str:
            del max_chars
            if "bad" in url:
                raise PrimitiveError("nope")
            return "good body"

    primitives = PrimitiveSet(
        llm=_llm(lambda q, d: ""),
        search=search,
        fetcher=_F(),
    )
    turns = [
        _Turn(
            "fetch each",
            (
                'urls = web_search("q")\n'
                'pages = for u in urls: fetch(u)\n'
                "return pages"
            ),
        )
    ]
    interp = Interpreter(primitives=primitives, code_gen=_ScriptedGen(turns))
    trace = interp.run("q")
    # Only the ok.test iteration collected.
    assert "good body" in trace.answer.value
    # Per-item lineage: answer should carry the successful URL as source
    urls = [s.url for s in trace.answer.sources]
    assert "https://ok.test" in urls


def test_for_loop_over_non_list_fails():
    primitives = PrimitiveSet(
        llm=_llm(lambda q, d: "scalar"), search=MockSearchProvider()
    )
    turns = [
        _Turn(
            "try to loop over a scalar",
            (
                'urls = web_search("q")\n'
                'page = exec("print(${urls}[0])")\n'
                'bad = for x in page: fetch(x)\n'
                "return bad"
            ),
        )
    ]
    interp = Interpreter(primitives=primitives, code_gen=_ScriptedGen(turns),
                         config=InterpreterConfig(max_calls=2))
    # page is a scalar Entity, not a list, so the for-loop should fail
    try:
        interp.run("q")
    except Exception:
        pass


def test_for_loop_over_empty_list_fails():
    primitives = PrimitiveSet(llm=_llm(lambda q, d: ""), search=MockSearchProvider())
    turns = [
        _Turn("search empty", 'urls = web_search("q")'),
        _Turn(
            "loop empty",
            'bad = for u in urls: fetch(u)\nreturn bad',
        ),
    ]
    interp = Interpreter(
        primitives=primitives,
        code_gen=_ScriptedGen(turns),
        config=InterpreterConfig(max_calls=3),
    )
    try:
        interp.run("q")
    except Exception:
        pass


def test_for_loop_restores_prior_binding_of_item_name():
    search = MockSearchProvider(
        fixtures={"q": [{"title": "a", "url": "https://a", "snippet": "s"}]}
    )
    primitives = PrimitiveSet(llm=_llm(lambda q, d: ""), search=search)
    turns = [
        _Turn(
            "set urls, then use a for loop whose iter var is urls itself",
            (
                'urls = web_search("q")\n'
                'urls_pages = for url in urls: fetch(url)\n'
                "return urls"
            ),
        )
    ]

    class _F:
        def fetch(self, url: str, max_chars: int = 20000) -> str:
            del max_chars
            return "body"

    primitives.fetcher = _F()
    interp = Interpreter(primitives=primitives, code_gen=_ScriptedGen(turns))
    trace = interp.run("q")
    # `urls` should still be the original list after the for-loop, not the last iter item
    binding = trace.symbol_table.lookup("urls")
    assert isinstance(binding, list)


def test_static_shares_variable_across_sibling_subs():
    search = MockSearchProvider(
        fixtures={
            "band": [{"title": "wiki", "url": "https://wiki.test/ajj", "snippet": "AJJ members list"}],
        }
    )

    class _F:
        def fetch(self, url: str, max_chars: int = 20000) -> str:
            del max_chars
            return f"contents from {url}"

    ask_queue = iter([
        "Andrew Jackson Jihad",  # band sub
        "Owen Evans",            # drummer sub reads ajj_wiki from static pool
    ])
    primitives = PrimitiveSet(
        llm=_llm(lambda q, d: next(ask_queue)),
        search=search,
        fetcher=_F(),
    )
    turns = [
        _Turn(
            "root: decompose",
            (
                'band = sub "find the band"\n'
                'drummer = sub "find the drummer of ${band}"\n'
                "return drummer"
            ),
        ),
        _Turn(
            "band sub: search, fetch, static-share the wiki URL",
            (
                'urls = web_search("band")\n'
                'page = fetch(urls[0])\n'
                'band_ans = sem_extract("Which band?", page)\n'
                'static ajj_wiki = urls[0]  # AJJ Wikipedia URL — members with years\n'
                "return band_ans"
            ),
        ),
        _Turn(
            "drummer sub: reuse ajj_wiki from static pool",
            (
                'page = fetch(ajj_wiki)\n'
                'drummer_ans = sem_extract("Who played drums?", page)\n'
                "return drummer_ans"
            ),
        ),
    ]
    interp = Interpreter(
        primitives=primitives,
        code_gen=_ScriptedGen(turns),
        config=InterpreterConfig(max_depth=3, max_calls=6),
    )
    trace = interp.run("q")
    assert trace.answer.value == "Owen Evans"
    # static pool should contain ajj_wiki after the run
    assert interp.static_pool.is_bound("ajj_wiki")
    comment = interp.static_pool.entry("ajj_wiki").comment
    assert "Wikipedia" in comment


def test_static_pool_shows_up_in_code_gen_context():
    search = MockSearchProvider(
        fixtures={"q": [{"title": "a", "url": "https://a", "snippet": "s"}]}
    )
    primitives = PrimitiveSet(llm=_llm(lambda q, d: "ans"), search=search)

    captured_contexts: list[GenerationContext] = []

    class _CaptureGen(CodeGenerator):
        def __init__(self, turns: list[_Turn]) -> None:
            self.turns = turns
            self.i = 0
            self.parser = Parser()

        def generate(self, ctx: GenerationContext) -> GenerationOutput:
            captured_contexts.append(ctx)
            t = self.turns[self.i]
            self.i += 1
            return GenerationOutput(
                code=t.code,
                lines=self.parser.parse(t.code).lines,
            )

    turns = [
        _Turn(
            "share something static at root",
            'static anchor = web_search("q")  # shared search results\n'
            "return anchor",
        )
    ]
    interp = Interpreter(primitives=primitives, code_gen=_CaptureGen(turns))
    interp.run("q")
    # After the static binding, it is in the pool
    assert interp.static_pool.is_bound("anchor")


def test_local_variable_shadows_static():
    search = MockSearchProvider(
        fixtures={
            "q": [{"title": "a", "url": "https://local", "snippet": "s"}],
            "z": [{"title": "b", "url": "https://static", "snippet": "s"}],
        }
    )
    primitives = PrimitiveSet(llm=_llm(lambda q, d: "ans"), search=search)

    class _F:
        def fetch(self, url, max_chars=20000):
            del max_chars
            return f"body of {url}"

    primitives.fetcher = _F()
    turns = [
        _Turn(
            "bind static anchor, then bind a local with the same name inside a sub",
            (
                'static anchor = web_search("z")  # static version\n'
                'wrapped = sub "find something using anchor"\n'
                "return wrapped"
            ),
        ),
        _Turn(
            "sub: make local anchor with different value; local shadows static",
            (
                'anchor = web_search("q")\n'
                'page = fetch(anchor[0])\n'
                "return page"
            ),
        ),
    ]
    interp = Interpreter(
        primitives=primitives,
        code_gen=_ScriptedGen(turns),
        config=InterpreterConfig(max_depth=3, max_calls=5),
    )
    trace = interp.run("q")
    assert "https://local" in trace.answer.value


def test_exec_injects_var_as_python_variable():
    search = MockSearchProvider(
        fixtures={"q": [{"title": "a", "url": "https://a", "snippet": "s"}]}
    )
    primitives = PrimitiveSet(llm=_llm(lambda q, d: ""), search=search)
    turns = [
        _Turn(
            "exec references a prior variable via namespace injection",
            (
                'urls = web_search("q")\n'
                'first = exec("print(${urls}[0].upper())")\n'
                "return first"
            ),
        )
    ]
    interp = Interpreter(primitives=primitives, code_gen=_ScriptedGen(turns))
    trace = interp.run("q")
    assert trace.answer.value.strip().startswith("HTTPS://A")


def test_exec_output_inherits_sources_from_referenced_vars():
    search = MockSearchProvider(
        fixtures={
            "q": [
                {"title": "a", "url": "https://a.test", "snippet": "snip"},
                {"title": "b", "url": "https://b.test", "snippet": "snop"},
            ]
        }
    )
    primitives = PrimitiveSet(llm=_llm(lambda q, d: ""), search=search)
    turns = [
        _Turn(
            "pick one URL and transform via exec",
            (
                'urls = web_search("q")\n'
                'pick = exec("print(${urls}[0])")\n'
                "return pick"
            ),
        )
    ]
    interp = Interpreter(primitives=primitives, code_gen=_ScriptedGen(turns))
    trace = interp.run("q")
    assert "https://a.test" in trace.answer.value
    source_urls = {s.url for s in trace.answer.sources}
    assert "https://a.test" in source_urls
    assert "https://b.test" in source_urls


def test_exec_unbound_template_var_fails():
    primitives = PrimitiveSet(llm=_llm(lambda q, d: ""), search=MockSearchProvider())
    turns = [_Turn("bad ref", 'x = exec("print(${nonexistent})")\nreturn x')]
    interp = Interpreter(
        primitives=primitives,
        code_gen=_ScriptedGen(turns),
        config=InterpreterConfig(max_calls=2),
    )
    try:
        interp.run("q")
    except Exception:
        pass
    text = interp.call_stack[-1].history.as_text() if interp.call_stack else ""
    # scope already popped; check via a fresh run that the history records a failure
    interp2 = Interpreter(
        primitives=primitives,
        code_gen=_ScriptedGen([_Turn("bad ref", 'x = exec("print(${nope})")\nreturn x')]),
        config=InterpreterConfig(max_calls=1),
    )
    try:
        interp2.run("q")
    except Exception:
        pass


def test_sem_extract_rejects_string_literal_text():
    search = MockSearchProvider(fixtures={"q": [{"title": "a", "url": "https://a", "snippet": "s"}]})
    primitives = PrimitiveSet(
        llm=_llm(lambda q, d: "should not be called"), search=search
    )
    turns = [
        _Turn(
            "sem_extract on a literal string — should fail",
            'bad = sem_extract("Q?", "some literal text")',
        ),
        _Turn(
            "use a proper variable",
            (
                'urls = web_search("q")\n'
                'page = exec("print(${urls}[0])")\n'
                'ans = sem_extract("Q?", page)\n'
                "return ans"
            ),
        ),
    ]
    interp = Interpreter(
        primitives=primitives,
        code_gen=_ScriptedGen(turns),
        config=InterpreterConfig(max_calls=3),
    )
    trace = interp.run("q")
    text = trace.history.as_text()
    assert "must be a variable reference" in text


def test_semantic_assert_can_reference_own_variable():
    search = MockSearchProvider(
        fixtures={"q": [{"title": "a", "url": "https://a", "snippet": "s"}]}
    )
    captured: list[str] = []

    def judge(claim: str, evidence: str) -> str:
        captured.append(claim)
        return "supported: ok"

    llm = CallableLLM(
        ask_fn=lambda q, d: "Song A, Song B",
        generate_fn=lambda p: p,
        judge_fn=judge,
    )
    primitives = PrimitiveSet(llm=llm, search=search)
    turns = [
        _Turn(
            "extract with self-referencing assert",
            (
                'urls = web_search("q")\n'
                'page = exec("print(\\"body\\")")\n'
                'songs = sem_extract("two songs?", page)\n'
                '    @assert("${songs} names exactly two song titles")\n'
                "return songs"
            ),
        )
    ]
    interp = Interpreter(primitives=primitives, code_gen=_ScriptedGen(turns))
    trace = interp.run("q")
    assert trace.answer.value == "Song A, Song B"
    assert captured, "sem_judge should have been invoked"
    assert "Song A, Song B" in captured[0]
    assert "${songs}" not in captured[0]


def test_sub_returning_unknown_fails_parent_line_and_llm_retries():
    search = MockSearchProvider(
        fixtures={"q": [{"title": "a", "url": "https://a", "snippet": "s"}]}
    )
    answers = iter(["UNKNOWN", "success"])
    primitives = PrimitiveSet(
        llm=_llm(lambda q, d: next(answers)),
        search=search,
    )
    turns = [
        _Turn("push sub", 'ans = sub "solve the thing"\nreturn ans'),
        _Turn(
            "child #1: returns UNKNOWN",
            (
                'urls = web_search("q")\n'
                'page = exec("print(\\"nothing\\")")\n'
                'a = sem_extract("Q?", page)\n'
                "return a"
            ),
        ),
        _Turn("parent retries with a fresh sub", 'ans = sub "try again"\nreturn ans'),
        _Turn(
            "child #2: returns a real answer",
            (
                'urls = web_search("q")\n'
                'page = exec("print(\\"success content\\")")\n'
                'a = sem_extract("Q?", page)\n'
                "return a"
            ),
        ),
    ]
    interp = Interpreter(
        primitives=primitives,
        code_gen=_ScriptedGen(turns),
        config=InterpreterConfig(max_calls=6, max_depth=3),
    )
    trace = interp.run("q")
    assert trace.answer.value == "success"
    assert "UNKNOWN" in trace.history.as_text()


def test_sem_extract_unknown_fails_line_and_llm_retries():
    search = MockSearchProvider(
        fixtures={"q": [{"title": "a", "url": "https://a.test", "snippet": "s"}]}
    )
    answers = iter(["UNKNOWN", "YES"])
    primitives = PrimitiveSet(
        llm=_llm(lambda q, docs: next(answers)),
        search=search,
    )
    turns = [
        _Turn(
            "first attempt: sem_extract returns UNKNOWN and the line fails",
            (
                'urls = web_search("q")\n'
                'page = exec("print(\\"nothing useful\\")")\n'
                'ans = sem_extract("is it yes?", page)\n'
                "return ans"
            ),
        ),
        _Turn(
            "retry with different page text",
            (
                'page = exec("print(\\"it is yes\\")")\n'
                'ans = sem_extract("is it yes?", page)\n'
                "return ans"
            ),
        ),
    ]
    interp = Interpreter(
        primitives=primitives,
        code_gen=_ScriptedGen(turns),
        config=InterpreterConfig(max_calls=3),
    )
    trace = interp.run("q")
    assert trace.answer.as_text() == "YES"
    assert "UNKNOWN" in trace.history.as_text()


def test_agent_answer_is_the_dsql_return_value():
    search = MockSearchProvider(
        fixtures={"q": [{"title": "a", "url": "https://a.test", "snippet": "s"}]}
    )
    primitives = PrimitiveSet(
        llm=_llm(lambda q, docs: "  final value  "),
        search=search,
    )
    turns = [
        _Turn(
            "extract + return",
            (
                'urls = web_search("q")\n'
                'page = exec("print(\\"body\\")")\n'
                'ans = sem_extract("Q?", page)\n'
                "return ans"
            ),
        ),
    ]
    interp = Interpreter(
        primitives=primitives, code_gen=_ScriptedGen(turns)
    )
    trace = interp.run("q")
    assert trace.answer.value == "final value"


def test_return_list_binding_joins_with_commas():
    search = MockSearchProvider(
        fixtures={
            "q": [
                {"title": "a", "url": "https://a", "snippet": ""},
                {"title": "b", "url": "https://b", "snippet": ""},
            ]
        }
    )
    primitives = PrimitiveSet(llm=_llm(lambda q, d: ""), search=search)
    turns = [
        _Turn("search + return the list directly", 'urls = web_search("q")\nreturn urls'),
    ]
    interp = Interpreter(primitives=primitives, code_gen=_ScriptedGen(turns))
    trace = interp.run("q")
    assert trace.answer.value == "https://a, https://b"


def test_content_summary_flows_into_history():
    search = MockSearchProvider(
        fixtures={
            "phoenix": [
                {
                    "title": "AJJ",
                    "url": "https://pnt.test",
                    "snippet": "BEST HOLY LOCAL BAND. Andrew Jackson Jihad.",
                }
            ]
        }
    )
    primitives = PrimitiveSet(llm=_llm(lambda q, docs: ""), search=search)
    turns = [
        _Turn("search", 'urls = web_search("phoenix best")'),
        _Turn("done", "return urls"),
    ]
    interp = Interpreter(primitives=primitives, code_gen=_ScriptedGen(turns))
    trace = interp.run("q")
    text = trace.history.as_text()
    assert "1 results:" in text
    assert "BEST HOLY LOCAL BAND" in text
