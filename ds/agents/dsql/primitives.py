from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from .binding import BindingError, bind_auto, bind_list, bind_scalar
from .interfaces.llm import LLMInterface, is_unknown
from .types import Entity, ExecutionResult, Source, merge_sources


class PrimitiveError(Exception):
    pass


DETERMINISTIC: set[str] = {"web_search", "fetch", "exec", "bash"}
SEMANTIC: set[str] = {
    "sem_extract",
    "sem_compare",
    "sem_classify",
    "sem_summarize",
    "sem_judge",
    "sem_filter",
}
ALL_PRIMITIVES: set[str] = DETERMINISTIC | SEMANTIC


class SearchProvider(ABC):
    @abstractmethod
    def search(self, query: str, k: int = 8) -> list[dict[str, str]]: ...


class FirecrawlSearchProvider(SearchProvider):
    def __init__(
        self,
        api_key: str | None = None,
        sources: tuple[str, ...] = ("web",),
        timeout_ms: int = 30000,
    ) -> None:
        self._api_key = api_key
        self.sources = list(sources)
        self.timeout_ms = timeout_ms
        self._client: Any = None

    def _ensure_client(self) -> None:
        if self._client is None:
            from firecrawl import Firecrawl

            key = self._api_key or os.environ.get("FIRECRAWL_API_KEY")
            if not key:
                raise PrimitiveError("FIRECRAWL_API_KEY is not set")
            self._client = Firecrawl(api_key=key)

    def search(self, query: str, k: int = 8) -> list[dict[str, str]]:
        self._ensure_client()
        data = self._client.search(
            query, limit=k, sources=self.sources, timeout=self.timeout_ms
        )
        items = getattr(data, "web", None) or []
        out: list[dict[str, str]] = []
        for item in items:
            url = getattr(item, "url", "") or ""
            if not url:
                continue
            title = getattr(item, "title", "") or ""
            snippet = (
                getattr(item, "description", None)
                or getattr(item, "snippet", None)
                or getattr(item, "markdown", None)
                or ""
            )
            out.append({"title": title, "url": url, "snippet": str(snippet)})
        return out


class MockSearchProvider(SearchProvider):
    def __init__(self, fixtures: dict[str, list[dict[str, str]]] | None = None) -> None:
        self.fixtures = fixtures or {}
        self.calls: list[str] = []

    def search(self, query: str, k: int = 8) -> list[dict[str, str]]:
        self.calls.append(query)
        for needle, results in self.fixtures.items():
            if needle.lower() in query.lower():
                return results[:k]
        return []


_FETCH_FULL_CAP = 200_000  # hard safety cap


class Fetcher(ABC):
    @abstractmethod
    def fetch(self, url: str, max_chars: int = _FETCH_FULL_CAP) -> str: ...


class HttpFetcher(Fetcher):
    def __init__(
        self,
        timeout: float = 15.0,
        user_agent: str = "Mozilla/5.0 (compatible; dsql/0.1)",
    ) -> None:
        self.timeout = timeout
        self.user_agent = user_agent

    def fetch(self, url: str, max_chars: int = _FETCH_FULL_CAP) -> str:
        if not url.startswith(("http://", "https://")):
            raise PrimitiveError(f"fetch: URL must be http(s), got {url!r}")
        from urllib.error import HTTPError, URLError
        from urllib.request import Request, urlopen

        req = Request(url, headers={"User-Agent": self.user_agent})
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                ctype = (resp.headers.get("content-type") or "").lower()
                raw = resp.read(max_chars * 6)
        except HTTPError as e:
            raise PrimitiveError(f"fetch HTTP {e.code}: {url}") from e
        except (URLError, TimeoutError, ValueError, OSError) as e:
            raise PrimitiveError(f"fetch failed: {e}") from e
        is_pdf = (
            raw[:4] == b"%PDF"
            or "application/pdf" in ctype
            or url.lower().endswith(".pdf")
        )
        if is_pdf:
            return _pdf_to_text(raw)[:max_chars]
        html = raw.decode("utf-8", errors="ignore")
        cleaned = _clean_html(html)
        return cleaned[:max_chars]


class FirecrawlFetcher(Fetcher):
    def __init__(
        self,
        api_key: str | None = None,
        timeout_ms: int = 30000,
        only_main_content: bool = False,
    ) -> None:
        self._api_key = api_key
        self.timeout_ms = timeout_ms
        self.only_main_content = only_main_content
        self._client: Any = None

    def _ensure_client(self) -> None:
        if self._client is None:
            from firecrawl import Firecrawl

            key = self._api_key or os.environ.get("FIRECRAWL_API_KEY")
            if not key:
                raise PrimitiveError("FIRECRAWL_API_KEY is not set")
            self._client = Firecrawl(api_key=key)

    def fetch(self, url: str, max_chars: int = _FETCH_FULL_CAP) -> str:
        if not url.startswith(("http://", "https://")):
            return ""
        self._ensure_client()
        try:
            doc = self._client.scrape(
                url,
                formats=["markdown"],
                only_main_content=self.only_main_content,
                timeout=self.timeout_ms,
            )
        except Exception as e:  # noqa: BLE001
            raise PrimitiveError(f"firecrawl fetch failed: {e}") from e
        text = getattr(doc, "markdown", None) or getattr(doc, "text", None) or ""
        return str(text)[:max_chars]


class Sandbox(ABC):
    @abstractmethod
    def run_python(
        self, code: str, namespace: dict[str, Any] | None = None, timeout: float = 30.0
    ) -> str: ...

    @abstractmethod
    def run_bash(
        self, command: str, env: dict[str, str] | None = None, timeout: float = 10.0
    ) -> str: ...


class SubprocessSandbox(Sandbox):
    def run_python(
        self, code: str, namespace: dict[str, Any] | None = None, timeout: float = 30.0
    ) -> str:
        prelude_parts: list[str] = []
        if namespace:
            for name, value in namespace.items():
                prelude_parts.append(f"{name} = {value!r}")
        prelude = "\n".join(prelude_parts)
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as fp:
            if prelude:
                fp.write(prelude)
                fp.write("\n")
            fp.write(code)
            path = fp.name
        try:
            result = subprocess.run(
                [sys.executable, path],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            raise PrimitiveError(f"exec timed out after {timeout}s") from e
        if result.returncode != 0:
            raise PrimitiveError(f"exec failed: {result.stderr.strip()}")
        return result.stdout

    def run_bash(
        self, command: str, env: dict[str, str] | None = None, timeout: float = 10.0
    ) -> str:
        sub_env = dict(os.environ)
        if env:
            for name, value in env.items():
                sub_env[name] = (
                    " ".join(str(v) for v in value)
                    if isinstance(value, list)
                    else str(value)
                )
        try:
            result = subprocess.run(
                ["bash", "-c", command],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=sub_env,
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            raise PrimitiveError(f"bash timed out after {timeout}s") from e
        if result.returncode != 0:
            raise PrimitiveError(f"bash failed: {result.stderr.strip()}")
        return result.stdout


def _strip_html(raw: str) -> str:
    text = re.sub(
        r"<(?:script|style|nav|footer|header|aside)[\s\S]*?</(?:script|style|nav|footer|header|aside)>",
        " ",
        raw,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _clean_html(raw: str) -> str:
    cleaned = _trafilatura_extract(raw)
    if cleaned and len(cleaned) > 200:
        return cleaned
    return _strip_html(raw)


def _trafilatura_extract(html: str) -> str | None:
    try:
        import trafilatura
    except ImportError:
        return None
    try:
        return trafilatura.extract(
            html,
            include_tables=True,
            favor_recall=True,
        )
    except Exception:  # noqa: BLE001
        return None


def _pdf_to_text(data: bytes) -> str:
    try:
        from io import BytesIO

        from pypdf import PdfReader
    except ImportError as e:
        raise PrimitiveError("PDF detected but pypdf is not installed") from e
    try:
        reader = PdfReader(BytesIO(data))
    except Exception as e:  # noqa: BLE001
        raise PrimitiveError(f"PDF parse failed: {e}") from e
    parts: list[str] = []
    for page in reader.pages:
        try:
            parts.append(page.extract_text() or "")
        except Exception:  # noqa: BLE001
            continue
    text = "\n\n".join(parts).strip()
    if not text:
        raise PrimitiveError("PDF parsed but yielded no text")
    return text


@dataclass
class _Args:
    entities: list[Entity]


class PrimitiveSet:
    DETERMINISTIC = DETERMINISTIC
    SEMANTIC = SEMANTIC
    ALL = ALL_PRIMITIVES

    def __init__(
        self,
        llm: LLMInterface,
        search: SearchProvider | None = None,
        fetcher: Fetcher | None = None,
        sandbox: Sandbox | None = None,
    ) -> None:
        self.llm = llm
        self.search = search or MockSearchProvider()
        self.fetcher = fetcher or HttpFetcher()
        self.sandbox = sandbox or SubprocessSandbox()

    def is_primitive(self, name: str) -> bool:
        return name in ALL_PRIMITIVES

    def is_semantic(self, name: str) -> bool:
        return name in SEMANTIC

    def execute(self, name: str, args: list[Entity]) -> ExecutionResult:
        handler = getattr(self, f"_{name}", None)
        if handler is None:
            raise PrimitiveError(f"unknown primitive: {name}")
        return handler(args)

    def _web_search(self, args: list[Entity]) -> ExecutionResult:
        query = _arg_string(args, 0, "web_search")
        k = _optional_int(args, 1, default=8, name="web_search.k")
        if k <= 0:
            raise PrimitiveError(f"web_search: k must be positive, got {k}")
        results = self.search.search(query, k=k)
        item_strings: list[str] = []
        per_item_sources: list[list[Source]] = []
        summary_lines: list[str] = []
        for i, r in enumerate(results):
            url = r.get("url") or ""
            if not url:
                continue
            snippet = (r.get("snippet") or "").strip()
            item = f"{url}\n{snippet}" if snippet else url
            item_strings.append(item)
            per_item_sources.append([Source.from_url(url, snippet, query_used=query)])
            summary_lines.append(f"[{i}] {url}\n    {_truncate(snippet, 220)}")
        raw = json.dumps(item_strings, ensure_ascii=False)
        value = _bind_list_or_error(raw, per_item_sources=per_item_sources)
        summary = (
            f"{len(item_strings)} results:\n" + "\n".join(summary_lines)
            if item_strings
            else f"0 results for {query!r}"
        )
        return ExecutionResult(success=True, value=value, content_summary=summary)

    def _fetch(self, args: list[Entity]) -> ExecutionResult:
        if len(args) < 1 or len(args) > 2:
            raise PrimitiveError(
                "fetch requires (url_or_text) or (url_or_text, max_chars)"
            )
        raw = args[0].value.strip()
        max_chars = _optional_int(
            args, 1, default=_FETCH_FULL_CAP, name="fetch.max_chars"
        )
        if max_chars <= 0:
            raise PrimitiveError(f"fetch: max_chars must be positive, got {max_chars}")
        url = _extract_first_url(raw)
        if not url:
            raise PrimitiveError(
                f"fetch: no http(s) URL found in input (first 80 chars: {raw[:80]!r})"
            )
        content = self.fetcher.fetch(url, max_chars=max_chars)
        if not content.strip():
            raise PrimitiveError(f"fetch: empty body from {url}")
        combined = f"ARGUMENT:\n{raw}\n\nFETCHED CONTENT FROM {url}:\n{content}"
        source = Source.from_url(url, content[:4000], query_used="fetch")
        value = bind_scalar(combined, sources=[source])
        preview = _truncate(content, 500)
        header = f"fetched {len(content):,} chars from {url}"
        if url != raw:
            header += f"\n(extracted URL from input: {_truncate(raw, 120)})"
        summary = f"{header}\n{preview}"
        return ExecutionResult(success=True, value=value, content_summary=summary)

    def _sem_extract(self, args: list[Entity]) -> ExecutionResult:
        if len(args) != 2:
            raise PrimitiveError("sem_extract requires exactly (question, text)")
        question = args[0].value
        text_entity = args[1]
        text = text_entity.value
        if not text.strip():
            raise PrimitiveError(
                "sem_extract: empty text. Pass a variable that holds readable "
                "content (a search result, a fetched page, a prior extraction)."
            )
        answer = self.llm.ask(question, [text], caller="sem_extract").strip()
        if is_unknown(answer):
            preview = _truncate(text, 400)
            return ExecutionResult(
                success=False,
                error=(
                    f"sem_extract: UNKNOWN — the text did not contain the answer "
                    f"to {question!r}. text preview: {preview}"
                ),
            )
        value = bind_auto(answer, sources=list(text_entity.sources))
        if isinstance(value, list):
            summary = f"→ list[{len(value)}] " + ", ".join(
                f'"{_truncate(e.value, 80)}"' for e in value[:3]
            )
        else:
            grounding = _find_grounding(answer, text)
            summary = f'→ "{answer}"'
            if grounding:
                summary += f"\n   grounded in: …{_truncate(grounding, 300)}…"
        return ExecutionResult(success=True, value=value, content_summary=summary)

    def _sem_compare(self, args: list[Entity]) -> ExecutionResult:
        if len(args) != 3:
            raise PrimitiveError("sem_compare requires (a, b, criteria)")
        a, b, criteria = args[0].value, args[1].value, args[2].value
        prompt = (
            f"Compare A and B against the CRITERIA. Reply concisely — just the result. "
            f"If the comparison cannot be made, reply with exactly 'UNKNOWN'.\n"
            f"A: {a}\nB: {b}\nCRITERIA: {criteria}"
        )
        answer = self.llm.generate(prompt, caller="sem_compare").strip()
        value = bind_auto(answer, sources=merge_sources(args[0], args[1]))
        return ExecutionResult(
            success=True, value=value, content_summary=f'→ "{answer}"'
        )

    def _sem_classify(self, args: list[Entity]) -> ExecutionResult:
        if len(args) != 2:
            raise PrimitiveError("sem_classify requires (text, categories)")
        text, categories = args[0].value, args[1].value
        prompt = (
            f"Classify the TEXT into exactly one of the CATEGORIES. "
            f"Reply only with the label, or 'UNKNOWN' if none fit.\n"
            f"CATEGORIES: {categories}\nTEXT: {text}"
        )
        label = self.llm.generate(prompt, caller="sem_classify").strip()
        value = bind_auto(label, sources=list(args[0].sources))
        return ExecutionResult(
            success=True, value=value, content_summary=f'→ "{label}"'
        )

    def _sem_summarize(self, args: list[Entity]) -> ExecutionResult:
        if len(args) != 1:
            raise PrimitiveError("sem_summarize requires (text)")
        text = args[0].value
        if not text.strip():
            raise PrimitiveError("sem_summarize: empty input")
        summary_text = self.llm.generate(
            f"Summarize the TEXT in 3-4 sentences.\nTEXT:\n{text}",
            caller="sem_summarize",
        ).strip()
        value = bind_auto(summary_text, sources=list(args[0].sources))
        return ExecutionResult(
            success=True, value=value, content_summary=_truncate(summary_text, 400)
        )

    def _sem_judge(self, args: list[Entity]) -> ExecutionResult:
        if len(args) != 2:
            raise PrimitiveError("sem_judge requires (claim, evidence)")
        claim_text, evidence = args[0].value, args[1].value
        verdict = self.llm.judge(claim_text, evidence, caller="sem_judge").strip()
        value = bind_auto(verdict, sources=list(args[1].sources))
        return ExecutionResult(success=True, value=value, content_summary=verdict)

    def _sem_filter(self, args: list[Entity]) -> ExecutionResult:
        raise PrimitiveError(
            "sem_filter takes a list-typed variable as the first argument; "
            "call it via the interpreter, which passes the list explicitly"
        )


def run_sem_filter(
    primitives: "PrimitiveSet", items: list[Entity], criteria: str
) -> ExecutionResult:
    kept_values: list[str] = []
    per_item_sources: list[list[Source]] = []
    for item in items:
        prompt = (
            f"Does the ITEM match the CRITERIA? Reply 'yes' or 'no'.\n"
            f"ITEM: {item.value}\nCRITERIA: {criteria}"
        )
        verdict = primitives.llm.generate(prompt, caller="sem_filter").strip().lower()
        if verdict.startswith("yes"):
            kept_values.append(item.value)
            per_item_sources.append(list(item.sources))
    raw = json.dumps(kept_values, ensure_ascii=False)
    try:
        value = bind_list(raw, per_item_sources=per_item_sources)
    except BindingError as e:
        return ExecutionResult(success=False, error=f"sem_filter binding: {e}")
    summary = f"kept {len(kept_values)}/{len(items)} items"
    return ExecutionResult(success=True, value=value, content_summary=summary)


def _arg_string(args: list[Entity], idx: int, name: str) -> str:
    if idx >= len(args):
        raise PrimitiveError(f"{name} missing arg {idx}")
    return args[idx].value


def _optional_int(args: list[Entity], idx: int, default: int, name: str) -> int:
    if idx >= len(args):
        return default
    try:
        return int(args[idx].value.strip())
    except (AttributeError, TypeError, ValueError) as e:
        raise PrimitiveError(f"{name}: expected int, got {args[idx].value!r}") from e


def _truncate(text: str, limit: int) -> str:
    clean = str(text).replace("\n", " ").strip()
    if len(clean) <= limit:
        return clean
    return clean[:limit] + "…"


_URL_RE = re.compile(r'https?://[^\s\'"<>)\]}]+')
_URL_TRAILING = ".,;:!?)"


def _extract_first_url(text: str) -> str | None:
    match = _URL_RE.search(text)
    if not match:
        return None
    return match.group(0).rstrip(_URL_TRAILING)


def _bind_list_or_error(
    raw: str,
    sources: list[Source] | None = None,
    per_item_sources: list[list[Source]] | None = None,
) -> list[Entity]:
    try:
        return bind_list(raw, sources=sources, per_item_sources=per_item_sources)
    except BindingError as e:
        raise PrimitiveError(f"binding syntax error: {e}") from e


def _find_grounding(answer: str, document: str) -> str:
    needle = answer.strip().lower()
    if not needle or len(needle) > 200:
        return ""
    idx = document.lower().find(needle)
    if idx == -1:
        return ""
    start = max(0, idx - 80)
    end = min(len(document), idx + len(answer) + 80)
    return document[start:end]
