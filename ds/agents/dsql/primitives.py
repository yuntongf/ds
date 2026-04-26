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


DETERMINISTIC: set[str] = {
    "web_search",
    "fetch",
    "download",
    "exec",
    "bash",
    "pack",
}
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


_DOWNLOAD_MAX_BYTES = 100 * 1024 * 1024  # 100 MB hard cap per call


class Downloader(ABC):
    """Saves a URL's bytes verbatim to disk and returns (data, content_type).

    Distinct from `Fetcher`, which returns text-rendered content. `Downloader`
    is for files the LLM should NEVER see in its context (XLSX, PDF, parquet,
    large CSVs) — `exec` reads them by path instead."""

    @abstractmethod
    def download(
        self, url: str, max_bytes: int = _DOWNLOAD_MAX_BYTES
    ) -> tuple[bytes, str]: ...


class HttpDownloader(Downloader):
    def __init__(
        self,
        timeout: float = 60.0,
        user_agent: str = "Mozilla/5.0 (compatible; dsql/0.1)",
    ) -> None:
        self.timeout = timeout
        self.user_agent = user_agent

    def download(
        self, url: str, max_bytes: int = _DOWNLOAD_MAX_BYTES
    ) -> tuple[bytes, str]:
        if not url.startswith(("http://", "https://")):
            raise PrimitiveError(
                f"download: URL must be http(s), got {url!r}"
            )
        from urllib.error import HTTPError, URLError
        from urllib.request import Request, urlopen

        req = Request(url, headers={"User-Agent": self.user_agent})
        try:
            with urlopen(req, timeout=self.timeout) as resp:
                ctype = (resp.headers.get("content-type") or "").lower()
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = resp.read(64 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise PrimitiveError(
                            f"download: response exceeds max_bytes "
                            f"({max_bytes:,}); aborting"
                        )
                    chunks.append(chunk)
        except HTTPError as e:
            raise PrimitiveError(f"download HTTP {e.code}: {url}") from e
        except (URLError, TimeoutError, ValueError, OSError) as e:
            raise PrimitiveError(f"download failed: {e}") from e
        return b"".join(chunks), ctype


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
        downloader: Downloader | None = None,
    ) -> None:
        self.llm = llm
        self.search = search or MockSearchProvider()
        self.fetcher = fetcher or HttpFetcher()
        self.sandbox = sandbox or SubprocessSandbox()
        self.downloader = downloader or HttpDownloader()
        # Lazy per-PrimitiveSet scratch directory. Created on first
        # `download()` (or first `${__scratch__}` template lookup);
        # the interpreter calls `cleanup_scratch()` at the end of `run`.
        self._scratch_dir: str | None = None

    def scratch_dir(self) -> str:
        if self._scratch_dir is None:
            self._scratch_dir = tempfile.mkdtemp(prefix="dsql-scratch-")
        return self._scratch_dir

    def cleanup_scratch(self) -> None:
        if self._scratch_dir is not None:
            import shutil

            shutil.rmtree(self._scratch_dir, ignore_errors=True)
            self._scratch_dir = None

    def is_primitive(self, name: str) -> bool:
        return name in ALL_PRIMITIVES

    def is_semantic(self, name: str) -> bool:
        return name in SEMANTIC

    def execute(self, name: str, args: list[Entity]) -> ExecutionResult:
        handler = getattr(self, f"_{name}", None)
        if handler is None:
            raise PrimitiveError(f"unknown primitive: {name}")
        return handler(args)

    def _pack(self, args: list[Entity]) -> ExecutionResult:
        if not args:
            raise PrimitiveError(
                "pack: needs at least one variable — `pack(a)` or "
                "`pack(a, b, c, ...)`"
            )
        # Each arg is already a resolved Entity (refs get looked up in
        # the symbol table by `_resolve_args` before reaching this
        # handler). If a member was a list-typed binding, resolve_arg
        # raised earlier with a clear error pointing the LLM to indexing.
        items = list(args)
        preview = ", ".join(_truncate(e.value, 40) for e in items[:3])
        suffix = f" …(+{len(items) - 3})" if len(items) > 3 else ""
        summary = f"packed {len(items)} items: [{preview}{suffix}]"
        return ExecutionResult(success=True, value=items, content_summary=summary)

    def _web_search(self, args: list[Entity]) -> ExecutionResult:
        query = _arg_string(args, 0, "web_search")
        k = _optional_int(args, 1, default=10, name="web_search.k")
        if k <= 0:
            raise PrimitiveError(f"web_search: k must be positive, got {k}")
        include, exclude = _parse_domain_filters(args[2:])
        # Fold filters into the query as `site:` / `-site:` operators so
        # search backends that respect them (Google et al.) can return
        # filtered results directly. Then enforce client-side as a safety
        # net for backends that ignore the operators.
        effective_query = _augment_query_with_filters(query, include, exclude)
        # Over-fetch when we'll filter client-side, so a small `k` doesn't
        # collapse to zero after dropping unwanted domains.
        fetch_k = k * 3 if exclude or include else k
        results = self.search.search(effective_query, k=fetch_k)
        results = _apply_domain_filters(results, include, exclude)[:k]
        item_strings: list[str] = []
        per_item_sources: list[list[Source]] = []
        summary_lines: list[str] = []
        for i, r in enumerate(results):
            url = r.get("url") or ""
            if not url:
                continue
            snippet = (r.get("snippet") or "").strip()
            item = f"URL: {url}\nQUERY: {query}\nSNIPPET: {snippet}"
            item_strings.append(item)
            per_item_sources.append([Source.from_url(url, snippet, query_used=query)])
            summary_lines.append(f"[{i}] {url}\n    {_truncate(snippet, 220)}")
        filter_note = ""
        if include:
            filter_note += f"  include={','.join(include)}"
        if exclude:
            filter_note += f"  exclude={','.join(exclude)}"
        if not item_strings:
            hint = (
                " — try a different query"
                + (" (broaden include= or drop exclude= domains)" if (include or exclude) else "")
            )
            return ExecutionResult(
                success=False,
                error=f"web_search: 0 results for {query!r}{filter_note}{hint}",
            )
        raw = json.dumps(item_strings, ensure_ascii=False)
        value = _bind_list_or_error(raw, per_item_sources=per_item_sources)
        summary = (
            f"{len(item_strings)} results{filter_note}:\n" + "\n".join(summary_lines)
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
        if _is_pdf_url(url):
            raise PrimitiveError(
                f"fetch: refusing to fetch a PDF ({url}). PDFs read "
                "better via `download` + `exec`: the bytes stay in the "
                "sandbox (don't bloat your context), and `exec` can use "
                "pdfplumber / pypdf to pull tables and structured data, "
                "or just open the file as plain text. Use this pattern "
                "instead:\n"
                f'  file = download("{url}")  # save the PDF to scratch\n'
                "  text = exec(\"import pdfplumber, glob; "
                "doc = pdfplumber.open(glob.glob(${__scratch__}+'/*.pdf')[0]); "
                "print('\\n'.join(p.extract_text() or '' for p in doc.pages))\")"
            )
        # Fetcher / empty-body errors are RECOVERABLE: bind the input
        # lineage with the error message in the CONTENT field, return a
        # warning instead of a failure so any batched downstream
        # statements still run and the scope's repeat-failure tracker
        # doesn't trip. Argument-shape errors above remain hard failures.
        try:
            content = self.fetcher.fetch(url, max_chars=max_chars)
        except PrimitiveError as e:
            return self._fetch_warning(raw, url, str(e))
        if not content.strip():
            return self._fetch_warning(raw, url, f"empty body from {url}")
        # Preserve the input verbatim so any URL / QUERY / SNIPPET headers
        # piped from web_search flow through unchanged, then append the
        # fetched body. A bare-URL input simply yields URL + body.
        prelude = raw if raw.startswith("URL:") else f"URL: {url}"
        combined = f"{prelude}\nFETCHED CONTENT:\n{content}"
        source = Source.from_url(url, content[:4000], query_used="fetch")
        value = bind_scalar(combined, sources=[source])
        preview = _truncate(content, 500)
        header = f"fetched {len(content):,} chars from {url}"
        if url != raw and not raw.startswith("URL:"):
            header += f"\n(extracted URL from input: {_truncate(raw, 120)})"
        summary = f"{header}\n{preview}"
        return ExecutionResult(success=True, value=value, content_summary=summary)

    def _fetch_warning(self, raw: str, url: str, message: str) -> ExecutionResult:
        prelude = raw if raw.startswith("URL:") else f"URL: {url}"
        combined = f"{prelude}\nFETCHED CONTENT:\nERROR: {message}"
        source = Source.from_url(url, "", query_used="fetch")
        value = bind_scalar(combined, sources=[source])
        warning = f"fetch warning for {url}: {message}"
        summary = (
            f"{warning}\n"
            f"(value bound with the error in the CONTENT field; downstream "
            f"statements still run, but sem_extract on this page will "
            f"likely return UNKNOWN — pick a different URL or "
            f"`web_search(..., \"exclude=<domain>\")` to avoid the source.)"
        )
        return ExecutionResult(
            success=True, value=value, warning=warning, content_summary=summary
        )

    def _download(self, args: list[Entity]) -> ExecutionResult:
        if len(args) < 1 or len(args) > 2:
            raise PrimitiveError(
                "download requires (url) or (url, suggested_name)"
            )
        raw = args[0].value.strip()
        suggested_name = args[1].value.strip() if len(args) > 1 else ""
        url = _extract_first_url(raw)
        if not url:
            raise PrimitiveError(
                f"download: no http(s) URL found in input "
                f"(first 80 chars: {raw[:80]!r})"
            )
        # Sanitize filename: basename only (no path traversal), fall back
        # to URL's last path segment, then to "downloaded".
        candidate = suggested_name or _last_path_segment(url) or "downloaded"
        candidate = os.path.basename(candidate.strip()) or "downloaded"
        try:
            data, ctype = self.downloader.download(url)
        except PrimitiveError:
            raise
        target_dir = self.scratch_dir()
        target = _unique_target_path(target_dir, candidate)
        with open(target, "wb") as fh:
            fh.write(data)
        # The bound VALUE is just the file path — that's what `exec`
        # actually needs (`open(${file})` or `pdfplumber.open(${file})`).
        # The metadata (URL, byte count, content type) lives in the
        # content_summary so the LLM can see it in EXECUTION SO FAR
        # without it polluting the variable.
        source = Source.from_url(url, "", query_used="download")
        value = bind_scalar(target, sources=[source])
        summary = (
            f"downloaded {len(data):,} bytes from {url}\n"
            f"saved to: {target}\n"
            f"content type: {ctype}\n"
            f"(use this variable directly as the file path in `exec`, e.g. "
            f"`exec(\"import pdfplumber; doc = pdfplumber.open('${{var}}'); "
            f"print(doc.pages[0].extract_text())\")`)"
        )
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
            return ExecutionResult(
                success=False,
                error="sem_extract: UNKNOWN",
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
        if not answer or is_unknown(answer):
            return ExecutionResult(
                success=False,
                error="sem_compare: empty or UNKNOWN answer",
            )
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
        if not label or is_unknown(label):
            return ExecutionResult(
                success=False,
                error="sem_classify: empty or UNKNOWN label",
            )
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
        if not summary_text:
            return ExecutionResult(
                success=False,
                error="sem_summarize: empty summary",
            )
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
    if not kept_values:
        return ExecutionResult(
            success=False,
            error=(
                f"sem_filter: kept 0/{len(items)} items — criteria "
                f"{criteria!r} matched nothing. Loosen the criteria or "
                f"start from a different list."
            ),
        )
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


_FILTER_RE = re.compile(r"^\s*(include|exclude)\s*=\s*(.*?)\s*$", re.IGNORECASE)


def _parse_domain_filters(extra_args: list[Entity]) -> tuple[list[str], list[str]]:
    """Parse trailing `include=...` / `exclude=...` filter args for
    `web_search`. Each value is a comma-separated list of domains. Order
    among the filter args is irrelevant; either or both may be omitted.
    Unknown extras are a hard error so typos don't pass silently."""
    include: list[str] = []
    exclude: list[str] = []
    for arg in extra_args:
        spec = arg.value
        m = _FILTER_RE.match(spec)
        if not m:
            raise PrimitiveError(
                f"web_search: unrecognized extra arg {spec!r}. Expected "
                f'"include=domain1.com,domain2.com" or '
                f'"exclude=domain1.com,domain2.com".'
            )
        kind = m.group(1).lower()
        domains = [d.strip().lower() for d in m.group(2).split(",") if d.strip()]
        if not domains:
            raise PrimitiveError(
                f"web_search: {kind}= requires at least one domain"
            )
        bucket = include if kind == "include" else exclude
        bucket.extend(domains)
    return include, exclude


def _augment_query_with_filters(
    query: str, include: list[str], exclude: list[str]
) -> str:
    parts = [query]
    if include:
        # `(site:a.com OR site:b.com)` — most search engines parse this.
        parts.append("(" + " OR ".join(f"site:{d}" for d in include) + ")")
    parts.extend(f"-site:{d}" for d in exclude)
    return " ".join(parts)


def _apply_domain_filters(
    results: list[dict[str, str]], include: list[str], exclude: list[str]
) -> list[dict[str, str]]:
    if not include and not exclude:
        return results
    kept: list[dict[str, str]] = []
    for r in results:
        url = r.get("url") or ""
        host = _host_of(url)
        if not host:
            continue
        if exclude and any(_host_matches(host, d) for d in exclude):
            continue
        if include and not any(_host_matches(host, d) for d in include):
            continue
        kept.append(r)
    return kept


def _host_of(url: str) -> str:
    from urllib.parse import urlparse

    try:
        return (urlparse(url).hostname or "").lower()
    except ValueError:
        return ""


def _host_matches(host: str, domain: str) -> bool:
    """`host` matches `domain` if it equals it or is a subdomain of it.
    Case-insensitive. `www.` is NOT stripped — `www.example.com` matches
    `example.com` via the subdomain rule."""
    host = host.lower()
    domain = domain.lower().lstrip(".")
    return host == domain or host.endswith("." + domain)


def _last_path_segment(url: str) -> str:
    from urllib.parse import urlparse

    try:
        path = urlparse(url).path
    except ValueError:
        return ""
    return path.rstrip("/").rsplit("/", 1)[-1]


def _unique_target_path(directory: str, name: str) -> str:
    """Return a path that doesn't already exist under `directory`. If
    `name` collides, append `-1`, `-2`, ... before the extension."""
    base = os.path.join(directory, name)
    if not os.path.exists(base):
        return base
    stem, ext = os.path.splitext(name)
    for i in range(1, 1000):
        candidate = os.path.join(directory, f"{stem}-{i}{ext}")
        if not os.path.exists(candidate):
            return candidate
    raise PrimitiveError(
        f"download: too many name collisions for {name!r} in {directory}"
    )


def _truncate(text: str, limit: int) -> str:
    clean = str(text).replace("\n", " ").strip()
    if len(clean) <= limit:
        return clean
    return clean[:limit] + "…"


_URL_RE = re.compile(r'https?://[^\s\'"<>\]}]+')
_URL_TRAILING = ".,;:!?"


def _extract_first_url(text: str) -> str | None:
    match = _URL_RE.search(text)
    if not match:
        return None
    return _balance_url_parens(match.group(0)).rstrip(_URL_TRAILING)


def _is_pdf_url(url: str) -> bool:
    """True if `url`'s path component ends in `.pdf` (case-insensitive).
    Inspects the path so query strings (`?download=true`) don't fool
    the check."""
    from urllib.parse import urlparse

    try:
        path = urlparse(url).path
    except ValueError:
        return False
    return path.lower().endswith(".pdf")


def _balance_url_parens(url: str) -> str:
    """Trim a trailing unbalanced ')' from a URL while keeping internal
    balanced ones (e.g. Wikipedia '..._(band)'). The first ')' that has no
    matching unconsumed '(' before it is treated as sentence punctuation
    and ends the URL there."""
    depth = 0
    for i, ch in enumerate(url):
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                return url[:i]
            depth -= 1
    return url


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
