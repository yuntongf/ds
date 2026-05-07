from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from ds.agent import Agent, AgentResult

from .code_generator import CodeGenerator, LLMCodeGenerator
from .cost import CostTracker
from .interfaces.llm import LiteLLMClient, LLMInterface, resolve_model
from .interpreter import Interpreter, InterpreterConfig
from .primitives import (
    Downloader,
    Fetcher,
    FirecrawlFetcher,
    FirecrawlSearchProvider,
    HttpDownloader,
    HttpFetcher,
    MockSearchProvider,
    PrimitiveSet,
    Sandbox,
    SearchProvider,
    SubprocessSandbox,
)
from .sinks import FileSink, LogEvent, LogSink, MultiSink, NullSink, TerminalSink


@dataclass
class DsqlAgent(Agent):
    name: str = "dsql"
    llm: LLMInterface | None = None
    search: SearchProvider | None = None
    fetcher: Fetcher | None = None
    downloader: Downloader | None = None
    sandbox: Sandbox | None = None
    code_generator: CodeGenerator | None = None
    config: InterpreterConfig = field(default_factory=InterpreterConfig)
    model: str | None = None
    code_gen_model: str | None = None
    semantic_model: str | None = None
    # Path to a SQLite FTS5 Wikipedia index (built via monaco's
    # `build_fts5_index.py`). When set, dsql swaps Firecrawl out for
    # a local-only retrieval backend: search reads the index, fetch
    # only resolves `wiki://<title>` URLs and rejects http(s) — closes
    # the loop on benchmarks like MoNaCo where the eval is grounded
    # in a fixed Wikipedia snapshot. Falls back to the
    # `DSQL_WIKI_INDEX_DB` env var; both `None` => Firecrawl as today.
    # Explicit `search=` / `fetcher=` injection still wins over both.
    wiki_index_db: str | None = None
    sinks: list[LogSink] | None = None
    log_file: str | None = None
    quiet: bool = False

    def __post_init__(self) -> None:
        self._interpreter: Interpreter | None = None
        self._sink: LogSink | None = None
        self._cost_tracker: CostTracker | None = None

    def setup(self) -> None:
        self._sink = self._resolve_sink()
        self._cost_tracker = CostTracker()
        # If a single LLM was injected (tests, custom wiring), use it for
        # both roles. Otherwise build two clients — code-gen and semantic —
        # so each role can resolve its own model from .env via
        # `DSQL_CODE_GEN_MODEL` / `DSQL_SEMANTIC_MODEL`, falling back to
        # `DSQL_MODEL` (or the constructor `model`) when role-specific
        # isn't set.
        if self.llm is not None:
            code_gen_llm = self.llm
            semantic_llm = self.llm
        else:
            code_gen_llm = LiteLLMClient(
                model=resolve_model(self.code_gen_model or self.model, role="code_gen"),
                cost_tracker=self._cost_tracker,
                on_call=self._emit_llm_call,
            )
            semantic_llm = LiteLLMClient(
                model=resolve_model(self.semantic_model or self.model, role="semantic"),
                cost_tracker=self._cost_tracker,
                on_call=self._emit_llm_call,
            )
        search, fetcher = self._resolve_search_and_fetcher()
        downloader = self.downloader or HttpDownloader()
        sandbox = self.sandbox or SubprocessSandbox()
        primitives = PrimitiveSet(
            llm=semantic_llm,
            search=search,
            fetcher=fetcher,
            sandbox=sandbox,
            downloader=downloader,
        )
        code_gen = self.code_generator or LLMCodeGenerator(llm=code_gen_llm)

        config = InterpreterConfig(
            # Default caps applied to any scope whose depth isn't in the dict.
            max_calls=30,
            max_lines_per_turn=0,
            # Per-depth overrides. Keys are INTERPRETER depths:
            #   1 = d=0 Decomposer    (LLM entry; plans hops, dispatches subs)
            #   2 = d=1 Executor      (joint-first; falls back to sub/for_loop)
            #   3 = d=2 Sub-Executor  (terminal; primitives only, no `sub`)
            max_calls_per_depth={1: 10, 2: 20, 3: 20},
            # Decomposer (depth 1) gets a generous cap because it
            # emits the WHOLE plan in one turn — every hop's `sub` plus
            # local composition lines and the final `return`. Mid-
            # Executor (depth 2) needs slack to emit a joint-source
            # attempt AND, on a separate turn, a fan-out plan when the
            # joint path fails. Sub-Executor (depth 3) is leaf — just
            # primitives, so the same tight cap as the old Executor.
            max_lines_per_turn_per_depth={1: 12, 2: 8, 3: 5},
            max_depth=3,  # allows sub at depth ≤ 2; blocks at depth 3
            # Per-scope cap on `sub` fan-out, keyed by interpreter
            # depth. Empty = no cap; both spawning depths (1, 2) can
            # fan out freely up to their turn budgets. Wire a cap here
            # if a layer starts over-spawning, e.g. `{1: 6, 2: 6}`.
            max_child_subs_per_depth={},
            max_consecutive_repeat_failures=2,
            # Inside-scope rendering: only the last N non-comment
            # entries show their output (search snippets / fetched
            # bodies / exec stdout). Older successful entries show
            # code only — keeps prompts bounded as the scope grows.
            # Failed entries always show their error regardless.
            history_verbose_window=3,
        )

        self._interpreter = Interpreter(
            primitives=primitives,
            code_gen=code_gen,
            config=config,
            sink=self._sink,
            cost_tracker=self._cost_tracker,
        )

    def _resolve_search_and_fetcher(self) -> tuple[SearchProvider, Fetcher]:
        """Pick the retrieval backend.

        Resolution order, applied independently to `search` and `fetcher`:
          1. Explicit `self.search` / `self.fetcher` — wins outright (test
             fixtures, custom wiring).
          2. Local Wikipedia, when `self.wiki_index_db` or
             `DSQL_WIKI_INDEX_DB` points at a built FTS5 index — used for
             snapshot-grounded benchmarks (MoNaCo) where live web access
             would compromise the eval.
          3. The `_default_search` / `_default_fetcher` factories
             (Firecrawl when its API key is set, mock/http otherwise).

        Search and fetcher share ONE `FTS5WikiCorpus` instance so the
        SQLite connection pool isn't duplicated and the open-DB banner
        only fires once per `setup`.
        """
        wiki_db = self.wiki_index_db or os.environ.get("DSQL_WIKI_INDEX_DB")
        local_corpus = None
        if wiki_db and (self.search is None or self.fetcher is None):
            from .local_wiki import FTS5WikiCorpus
            local_corpus = FTS5WikiCorpus(wiki_db)
        if self.search is not None:
            search: SearchProvider = self.search
        elif local_corpus is not None:
            from .local_wiki import LocalWikipediaSearch
            search = LocalWikipediaSearch(wiki_db, corpus=local_corpus)
        else:
            search = _default_search()
        if self.fetcher is not None:
            fetcher: Fetcher = self.fetcher
        elif local_corpus is not None:
            from .local_wiki import LocalWikipediaFetcher
            fetcher = LocalWikipediaFetcher(wiki_db, corpus=local_corpus)
        else:
            fetcher = _default_fetcher()
        return search, fetcher

    def _emit_llm_call(self, info: dict) -> None:
        if self._sink is not None:
            self._sink.emit(LogEvent(kind="llm_call", data=info))

    def teardown(self) -> None:
        if self._sink is not None:
            self._sink.close()

    def _resolve_sink(self) -> LogSink:
        if self.sinks:
            return MultiSink(list(self.sinks))
        if self.quiet and not self.log_file:
            return NullSink()
        active: list[LogSink] = []
        if not self.quiet:
            active.append(TerminalSink())
        if self.log_file:
            active.append(FileSink(self.log_file))
        if not active:
            return NullSink()
        if len(active) == 1:
            return active[0]
        return MultiSink(active)

    def answer(self, question: str, **_: Any) -> AgentResult:
        if self._interpreter is None:
            self.setup()
        assert self._interpreter is not None
        t0 = time.time()
        trace = self._interpreter.run(question)
        latency = time.time() - t0
        metadata = {
            "latency": latency,
            "history": trace.history.to_json(),
            "sources": [s.url for s in trace.answer.sources],
        }
        if self._cost_tracker is not None:
            metadata["cost"] = self._cost_tracker.summary()
        return AgentResult(answer=trace.answer.as_text().strip(), metadata=metadata)


def _default_search() -> SearchProvider:
    if os.environ.get("FIRECRAWL_API_KEY"):
        return FirecrawlSearchProvider()
    return MockSearchProvider()


def _default_fetcher() -> Fetcher:
    if os.environ.get("FIRECRAWL_API_KEY"):
        return FirecrawlFetcher()
    return HttpFetcher()
