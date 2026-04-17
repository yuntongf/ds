"""Acquisition Backend — outside-world I/O and structured extraction.

Search/fetch/scrape live here. Each op produces (Fact, Source, confidence)
triples that the execution layer asserts to the belief store. The LLM never
sees raw payloads — handles stay inside the backend.

Three pieces are user-replaceable:
- `SearchProvider`        — pluggable search backend
- `Fetcher`               — fetches URLs to text
- `Extractor`             — turns raw content + schema into typed facts

The defaults are deliberately minimal; swap them by injecting alternatives into
`DefaultAcquisitionBackend`.
"""

from __future__ import annotations

import json
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from .llm import LLMClient
from .types import ExtractedFact, Fact, Source, ToolDescription


# --- Search providers -----------------------------------------------------

@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


class SearchProvider(ABC):
    @abstractmethod
    def search(self, query: str, k: int = 8) -> list[SearchResult]: ...

    def cost(self) -> float:
        return 0.01


class MockSearchProvider(SearchProvider):
    """Returns canned results from a query->results map. Falls back to a stub."""

    def __init__(self, fixtures: dict[str, list[SearchResult]] | None = None) -> None:
        self.fixtures = fixtures or {}
        self.calls: list[str] = []

    def search(self, query: str, k: int = 8) -> list[SearchResult]:
        self.calls.append(query)
        for needle, results in self.fixtures.items():
            if needle.lower() in query.lower():
                return results[:k]
        return [
            SearchResult(
                title=f"Stub result for {query!r}",
                url=f"https://example.test/?q={query.replace(' ', '+')}",
                snippet=f"No real search configured. Query was: {query}",
            )
        ]

    def cost(self) -> float:
        return 0.0


class DuckDuckGoSearchProvider(SearchProvider):
    """Free web search via the ddgs package. No API key needed.

    Install: pip install ddgs
    """

    def __init__(self, region: str = "wt-wt", safesearch: str = "moderate") -> None:
        self.region = region
        self.safesearch = safesearch

    def search(self, query: str, k: int = 8) -> list[SearchResult]:
        from ddgs import DDGS
        results: list[SearchResult] = []
        for r in DDGS().text(query, region=self.region, safesearch=self.safesearch, max_results=k):
            results.append(
                SearchResult(
                    title=r.get("title", ""),
                    url=r.get("href", ""),
                    snippet=r.get("body", ""),
                )
            )
        return results

    def cost(self) -> float:
        return 0.0


class GeminiSearchProvider(SearchProvider):
    """Uses Gemini's Google-Search grounding to surface real URLs.

    The grounding metadata is inspected for `grounding_chunks` (URL+title pairs).
    Snippets come from the model's reply text, sliced near each citation.
    """

    def __init__(self, model: str = "gemini-2.5-flash", api_key: str | None = None) -> None:
        self.model = model
        self._api_key = api_key
        self._client: Any = None

    def _ensure_client(self) -> None:
        if self._client is None:
            from google import genai
            from ds.config import get_google_ais_key
            self._client = genai.Client(api_key=get_google_ais_key(self._api_key))

    def search(self, query: str, k: int = 8) -> list[SearchResult]:
        from google.genai.types import GenerateContentConfig, GoogleSearch, Tool
        self._ensure_client()
        prompt = f"Find authoritative web sources for: {query}\n\nList key facts and cite URLs."
        resp = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=GenerateContentConfig(tools=[Tool(google_search=GoogleSearch())]),
        )
        text = resp.text or ""
        results: list[SearchResult] = []
        try:
            chunks = resp.candidates[0].grounding_metadata.grounding_chunks or []
        except (AttributeError, IndexError, TypeError):
            chunks = []
        for ch in chunks[:k]:
            try:
                web = ch.web
                results.append(
                    SearchResult(
                        title=getattr(web, "title", "") or "",
                        url=getattr(web, "uri", "") or "",
                        snippet=text[:500],
                    )
                )
            except AttributeError:
                continue
        if not results:
            results = [SearchResult(title=f"Gemini summary for {query}", url="", snippet=text[:1000])]
        return results

    def cost(self) -> float:
        return 0.02


# --- Fetcher --------------------------------------------------------------

class Fetcher(ABC):
    @abstractmethod
    def fetch(self, url: str, max_chars: int = 20000) -> str: ...

    def cost(self) -> float:
        return 0.002


class HttpFetcher(Fetcher):
    """Stdlib-only HTTP fetcher with naive HTML→text. No JS, no scraping libs."""

    def __init__(self, timeout: float = 10.0, user_agent: str = "ds-bench/0.1 (+research)") -> None:
        self.timeout = timeout
        self.user_agent = user_agent

    def fetch(self, url: str, max_chars: int = 20000) -> str:
        if not url or not url.startswith(("http://", "https://")):
            return ""
        from urllib.error import URLError
        from urllib.request import Request, urlopen
        req = Request(url, headers={"User-Agent": self.user_agent})
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read(max_chars * 4).decode("utf-8", errors="ignore")
        except (URLError, TimeoutError, ValueError, OSError) as e:
            return f"[fetch_error] {e}"
        return _strip_html(raw)[:max_chars]


def _strip_html(raw: str) -> str:
    import re
    text = re.sub(r"<script[\s\S]*?</script>", " ", raw, flags=re.IGNORECASE)
    text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# --- Extractor ------------------------------------------------------------

class Extractor(ABC):
    """Turns raw content + a predicate schema into ExtractedFacts."""

    @abstractmethod
    def extract(
        self,
        content: str,
        url: str,
        schema: dict[str, Any],
    ) -> list[ExtractedFact]: ...


@dataclass
class LLMExtractor(Extractor):
    """One LLM call per (content, schema) pair. Asks for JSON facts."""

    llm: LLMClient
    max_tokens: int = 1500

    def extract(self, content: str, url: str, schema: dict[str, Any]) -> list[ExtractedFact]:
        if not content or content.startswith("[fetch_error]"):
            return []
        predicates_desc = _format_predicates(schema)
        system = (
            "You extract structured facts from text. Return JSON only, no prose. "
            "Each fact must use one of the declared predicates and reference only "
            "entities supported by the text."
        )
        user = (
            f"PREDICATES:\n{predicates_desc}\n\n"
            f"SOURCE URL: {url}\n\n"
            f"CONTENT:\n{content[:8000]}\n\n"
            'Return a JSON object: {"facts": [{"predicate": str, "args": [...], '
            '"confidence": 0..1, "rationale": str}, ...]}. Confidence: 0.9 if '
            "stated explicitly, 0.6 if inferred from context, 0.3 if uncertain. "
            "Return an empty list if no facts found."
        )
        try:
            parsed, _ = self.llm.complete_json(system, user, max_tokens=self.max_tokens)
        except (ValueError, json.JSONDecodeError):
            return []
        out: list[ExtractedFact] = []
        for raw in parsed.get("facts", []) if isinstance(parsed, dict) else []:
            try:
                pred = raw["predicate"]
                args = tuple(raw["args"])
                conf = float(raw.get("confidence", 0.5))
            except (KeyError, TypeError, ValueError):
                continue
            if pred not in schema:
                continue
            expected_arity = len(schema[pred].get("arg_types", []))
            if expected_arity and len(args) != expected_arity:
                continue
            out.append(
                ExtractedFact(
                    fact=Fact(predicate=pred, args=args),
                    confidence=conf,
                    rationale=raw.get("rationale", ""),
                )
            )
        return out


def _format_predicates(schema: dict[str, Any]) -> str:
    lines = []
    for name, spec in schema.items():
        types = spec.get("arg_types", [])
        descr = spec.get("description", "")
        sig = ", ".join(types) if types else f"... ({spec.get('arity', '?')} args)"
        lines.append(f"- {name}({sig})  — {descr}")
    return "\n".join(lines)


# --- Backend interface ----------------------------------------------------

@dataclass
class OpResult:
    output_handle: str
    extracted_facts: list[tuple[Fact, Source, float]] = field(default_factory=list)
    cost_incurred: float = 0.0
    errors: list[str] = field(default_factory=list)
    summary: str = ""


class AcquisitionBackend(ABC):
    @abstractmethod
    def available_tools(self) -> list[ToolDescription]: ...

    @abstractmethod
    def estimate_cost(self, op_type: str, args: dict[str, Any]) -> float: ...

    @abstractmethod
    def run_search(self, query: str, k: int = 8) -> OpResult: ...

    @abstractmethod
    def run_fetch(self, url: str) -> OpResult: ...

    @abstractmethod
    def run_scrape(
        self,
        results_handle: str,
        schema: dict[str, Any],
        top_k: int = 3,
    ) -> OpResult: ...

    @abstractmethod
    def get_handle(self, handle_id: str) -> Any: ...


class DefaultAcquisitionBackend(AcquisitionBackend):
    """Wires together a SearchProvider, a Fetcher, and an Extractor."""

    def __init__(
        self,
        search: SearchProvider,
        fetcher: Fetcher,
        extractor: Extractor,
    ) -> None:
        self.search = search
        self.fetcher = fetcher
        self.extractor = extractor
        self._handles: dict[str, Any] = {}

    def get_handle(self, handle_id: str) -> Any:
        return self._handles.get(handle_id)

    def _store(self, value: Any) -> str:
        hid = uuid.uuid4().hex
        self._handles[hid] = value
        return hid

    def available_tools(self) -> list[ToolDescription]:
        return [
            ToolDescription(
                name="search",
                summary="Web search. Returns a handle to a list of (title, url, snippet).",
                args_schema={"query": "str", "k": "int (default 8)"},
                returns="Handle[list[SearchResult]]",
                estimated_cost=self.search.cost(),
            ),
            ToolDescription(
                name="fetch",
                summary="Fetch one URL to plain text.",
                args_schema={"url": "str"},
                returns="Handle[str]",
                estimated_cost=self.fetcher.cost(),
            ),
            ToolDescription(
                name="scrape",
                summary=(
                    "Fetch top-k URLs from a search-result handle and extract "
                    "facts matching the declared predicate schema."
                ),
                args_schema={
                    "results_handle": "Handle[list[SearchResult]] (e.g. $op1)",
                    "top_k": "int (default 3)",
                },
                returns="list[ExtractedFact]",
                estimated_cost=0.05,
            ),
        ]

    def estimate_cost(self, op_type: str, args: dict[str, Any]) -> float:
        # Backend-only costs (search APIs, HTTP fetches). LLM costs (extractor,
        # planner, init, synthesis) are tracked on the LLMClient and charged by
        # the orchestrator separately.
        if op_type == "search":
            return self.search.cost()
        if op_type == "fetch":
            return self.fetcher.cost()
        if op_type == "scrape":
            top_k = int(args.get("top_k", 3))
            return self.fetcher.cost() * top_k
        return 0.0

    # --- ops ---

    def run_search(self, query: str, k: int = 8) -> OpResult:
        results = self.search.search(query, k=k)
        handle = self._store(results)
        cost = self.search.cost()
        summary = f"search({query!r}) → {len(results)} results"
        return OpResult(output_handle=handle, cost_incurred=cost, summary=summary)

    def run_fetch(self, url: str) -> OpResult:
        text = self.fetcher.fetch(url)
        handle = self._store({"url": url, "text": text})
        cost = self.fetcher.cost()
        summary = f"fetch({url}) → {len(text)} chars"
        errors = ["fetch_error"] if text.startswith("[fetch_error]") else []
        return OpResult(output_handle=handle, cost_incurred=cost, errors=errors, summary=summary)

    def run_scrape(
        self,
        results_handle: str,
        schema: dict[str, Any],
        top_k: int = 3,
    ) -> OpResult:
        ts = time.time()
        results = self._handles.get(results_handle)
        if not isinstance(results, list):
            return OpResult(
                output_handle=self._store([]),
                errors=[f"bad results_handle {results_handle}"],
                summary="scrape failed: invalid handle",
            )
        extracted: list[tuple[Fact, Source, float]] = []
        cost = 0.0
        urls_used: list[str] = []
        errors: list[str] = []
        for r in results[:top_k]:
            url = getattr(r, "url", None) or (r.get("url") if isinstance(r, dict) else None)
            if not url:
                continue
            urls_used.append(url)
            text = self.fetcher.fetch(url)
            cost += self.fetcher.cost()
            if text.startswith("[fetch_error]"):
                errors.append(f"fetch_error {url}")
                continue
            facts = self.extractor.extract(text, url, schema)
            for f in facts:
                src = Source.make("scrape", ts, url=url, predicate=f.fact.predicate)
                extracted.append((f.fact, src, f.confidence))
        handle = self._store({"urls": urls_used, "facts": [f for f, _, _ in extracted]})
        summary = f"scrape({len(urls_used)} urls) → {len(extracted)} facts"
        return OpResult(
            output_handle=handle,
            extracted_facts=extracted,
            cost_incurred=cost,
            errors=errors,
            summary=summary,
        )
