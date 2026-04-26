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
        search = self.search or _default_search()
        fetcher = self.fetcher or _default_fetcher()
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
        self._interpreter = Interpreter(
            primitives=primitives,
            code_gen=code_gen,
            config=self.config,
            sink=self._sink,
            cost_tracker=self._cost_tracker,
        )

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
