from __future__ import annotations

import ast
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
from .types import Entity, ExecutionResult, Source


class PrimitiveError(Exception):
    pass


DETERMINISTIC: set[str] = {
    "web_search",
    "fetch",
    "wiki_search",
    "wiki_fetch",
    "download",
    "python",
    "bash",
    "inspect",
    "read_table",
}
SEMANTIC: set[str] = {
    "sem_extract",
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
        # Over-request to absorb post-filter losses: we drop benchmark-host
        # results (URLs containing `deepsearchqa`) silently before returning
        # so the agent never sees them in snippets, and consequently never
        # tries to fetch them. Capping the over-request at 2x avoids a
        # huge call when the API would happily return more.
        request_limit = min(max(k * 2, k), 50)
        data = self._client.search(
            query,
            limit=request_limit,
            sources=self.sources,
            timeout=self.timeout_ms,
        )
        items = getattr(data, "web", None) or []
        out: list[dict[str, str]] = []
        for item in items:
            url = getattr(item, "url", "") or ""
            if not url:
                continue
            if _SEARCH_URL_FILTER.search(url):
                # Benchmark integrity: hide host-of-record results from
                # the agent entirely. Filtering at the search boundary
                # (rather than later, at fetch time) means the agent
                # neither sees the URL/snippet nor gets a clue from a
                # downstream fetch failure.
                continue
            if _is_pdf_url(url):
                # PDFs are filtered out at the search boundary too —
                # the executor doesn't have a clean path through them
                # (`fetch` rejects PDFs by design; `download` + `python`
                # works but is a slow / brittle detour). Hiding PDF
                # URLs entirely means the agent never wastes a turn
                # picking one and never has to be told to skip it.
                continue
            title = getattr(item, "title", "") or ""
            snippet = (
                getattr(item, "description", None)
                or getattr(item, "snippet", None)
                or getattr(item, "markdown", None)
                or ""
            )
            out.append({"title": title, "url": url, "snippet": str(snippet)})
            if len(out) >= k:
                break
        return out


# Search-time URL filter — case-insensitive substring match. Drops
# results whose URL contains the benchmark's own host so the agent
# never sees them. Filtering at the search boundary (instead of at
# fetch time) means the agent has no way to learn about the URL,
# which removes the need for a fetch-time blocklist downstream.
_SEARCH_URL_FILTER = re.compile(r"deepsearchqa", re.IGNORECASE)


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


# Default char cap when the LLM doesn't specify `max` on a fetch. Smaller
# than the historical 200K so each fetch produces a manageable text blob —
# most pages have the answer in the first ~10K, and the LLM can still
# request more explicitly via `fetch(url, 80000)` when a long page is
# clearly needed. Reducing this is the single biggest knob for cutting
# `sem_extract` token cost on fetch-heavy traces.
_FETCH_FULL_CAP = 40_000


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
    large CSVs) — `python` reads them by path instead."""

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
            raise PrimitiveError(f"download: URL must be http(s), got {url!r}")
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
    """Sandboxed code execution. Implementations return `(stdout, stderr)`
    so the caller can surface stderr even when the script exits 0 — useful
    when the script ran successfully but printed nothing to stdout
    (`print('')`, a filter rejecting all rows, etc.) and stderr carries
    the diagnostic the LLM needs to pivot."""

    @abstractmethod
    def run_python(
        self, code: str, namespace: dict[str, Any] | None = None, timeout: float = 30.0
    ) -> tuple[str, str]: ...

    @abstractmethod
    def run_bash(
        self, command: str, env: dict[str, str] | None = None, timeout: float = 10.0
    ) -> tuple[str, str]: ...

    @abstractmethod
    def make_python_kernel(self) -> "PythonKernel":
        """Spawn a fresh persistent Python kernel. The interpreter lazily
        creates one per `Scope`; the kernel survives across `python(...)`
        calls so imports, defined functions, and locally-bound variables
        carry over. Killed when the scope tears down."""


class PythonKernel(ABC):
    """A persistent Python execution context. State (imports, defined
    functions, local variables) survives across `call()` invocations.
    Trust model is the same as `SubprocessSandbox.run_python`: the
    process runs without isolation. A failed `call()` (script raises)
    leaves the namespace intact — REPL semantics, agents iterate."""

    @abstractmethod
    def call(
        self,
        code: str,
        injects: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> tuple[str, str]:
        """Execute `code` in the kernel's persistent namespace,
        injecting `injects` as locals before exec. Returns
        `(stdout, stderr)` on success. Raises `PrimitiveError` on
        timeout, kernel death, or script-level exception (with the
        traceback in the error message)."""

    @abstractmethod
    def close(self) -> None:
        """Tear down the kernel process. Idempotent."""


class SubprocessSandbox(Sandbox):
    def run_python(
        self, code: str, namespace: dict[str, Any] | None = None, timeout: float = 30.0
    ) -> tuple[str, str]:
        prelude_parts: list[str] = []
        if namespace:
            # JSON-encode the whole namespace dict so the prelude is
            # uniform regardless of value type (strings / numbers /
            # lists / dicts). The subprocess parses it back and
            # extracts each name. Avoids the `repr()` divergences
            # (Python `True` vs JSON `true`, tuple-vs-list, etc.) and
            # keeps the prelude small even for big values.
            ns_json = json.dumps(namespace, ensure_ascii=False)
            prelude_parts.append("import json as _dsql_json")
            prelude_parts.append(f"_dsql_locals = _dsql_json.loads({ns_json!r})")
            for name in namespace:
                prelude_parts.append(f"{name} = _dsql_locals[{name!r}]")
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
            raise PrimitiveError(f"python timed out after {timeout}s") from e
        if result.returncode != 0:
            raise PrimitiveError(f"python failed: {result.stderr.strip()}")
        return result.stdout, result.stderr

    def run_bash(
        self, command: str, env: dict[str, str] | None = None, timeout: float = 10.0
    ) -> tuple[str, str]:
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
        return result.stdout, result.stderr

    def make_python_kernel(self) -> "PythonKernel":
        return SubprocessKernel()


# Bootstrap script that runs in the kernel subprocess. Reads
# `{"code": "...", "injects": {...}}` JSON requests line-by-line from
# stdin; writes `{"ok": bool, "stdout": "...", "stderr": "..."}`
# responses line-by-line to stdout. Stdout/stderr from the executed
# code are captured separately; the subprocess's actual stderr is used
# only for fatal kernel-level errors (so the parent can distinguish
# script-level exceptions from a dead kernel).
_KERNEL_BOOTSTRAP = r"""
import sys, json, io, traceback, contextlib

_globals = {"__name__": "__dsql_python__", "__builtins__": __builtins__}

while True:
    try:
        line = sys.stdin.readline()
    except KeyboardInterrupt:
        break
    if not line:
        break
    req = json.loads(line)
    code = req.get("code", "")
    injects = req.get("injects", {})
    _globals.update(injects)
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    ok = True
    exc_text = ""
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        try:
            exec(compile(code, "<dsql-python>", "exec"), _globals)
        except SystemExit:
            # Don't let a stray sys.exit() kill the kernel.
            ok = False
            exc_text = traceback.format_exc()
        except BaseException:
            ok = False
            exc_text = traceback.format_exc()
    _globals["__last_exc__"] = exc_text or None
    resp = {
        "ok": ok,
        "stdout": out_buf.getvalue(),
        "stderr": err_buf.getvalue() + (("\n" + exc_text) if exc_text else ""),
    }
    sys.__stdout__.write(json.dumps(resp) + "\n")
    sys.__stdout__.flush()
"""


class SubprocessKernel(PythonKernel):
    """Persistent Python kernel backed by a `python -u -c <bootstrap>`
    subprocess. State persists across calls — REPL semantics."""

    def __init__(self) -> None:
        self._proc: subprocess.Popen[str] | None = subprocess.Popen(
            [sys.executable, "-u", "-c", _KERNEL_BOOTSTRAP],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def call(
        self,
        code: str,
        injects: dict[str, Any] | None = None,
        timeout: float = 30.0,
    ) -> tuple[str, str]:
        if self._proc is None or self._proc.poll() is not None:
            raise PrimitiveError("python kernel is not running")
        request = json.dumps(
            {"code": code, "injects": injects or {}}, ensure_ascii=False
        )
        try:
            assert self._proc.stdin is not None
            self._proc.stdin.write(request + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise PrimitiveError(f"python kernel pipe closed: {e}") from e

        # Per-call timeout via `select` on the kernel's stdout. On
        # timeout we kill the whole kernel — there's no clean way to
        # interrupt a single in-flight `exec()` and recover the
        # namespace, so a runaway script invalidates the scope's
        # kernel. Subsequent `python(...)` calls in this scope will
        # fail with "kernel is not running"; the LLM has to live
        # without the persistent state for the rest of the scope.
        import select

        assert self._proc.stdout is not None
        ready, _, _ = select.select([self._proc.stdout], [], [], timeout)
        if not ready:
            self._proc.kill()
            raise PrimitiveError(f"python timed out after {timeout}s")
        line = self._proc.stdout.readline()
        if not line:
            err = ""
            if self._proc.stderr is not None:
                err = self._proc.stderr.read() or ""
            raise PrimitiveError(
                f"python kernel died unexpectedly: {err.strip() or 'no stderr'}"
            )
        try:
            resp = json.loads(line)
        except json.JSONDecodeError as e:
            raise PrimitiveError(
                f"python kernel produced malformed response: {e}"
            ) from e
        if not resp.get("ok"):
            raise PrimitiveError(f"python failed: {resp.get('stderr', '').strip()}")
        return resp.get("stdout", ""), resp.get("stderr", "")

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)
        except (OSError, ValueError):
            pass
        finally:
            self._proc = None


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

    def is_local_wiki(self) -> bool:
        """True when the search backend is the local Wikipedia FTS5
        corpus. Surfaced to the codegen prompt so the LLM is offered
        `wiki_search` / `wiki_fetch` instead of `web_search` / `fetch`
        — the live-web primitives can't reach the local index, and the
        local primitives can't reach the live web, so showing both at
        once just invites mode confusion."""
        from .local_wiki import LocalWikipediaSearch

        return isinstance(self.search, LocalWikipediaSearch)

    def execute(self, name: str, args: list[Entity]) -> ExecutionResult:
        handler = getattr(self, f"_{name}", None)
        if handler is None:
            raise PrimitiveError(f"unknown primitive: {name}")
        return handler(args)

    def _web_search(self, args: list[Entity]) -> ExecutionResult:
        query = _arg_string(args, 0, "web_search")
        k = _optional_int(args, 1, default=5, name="web_search.k")
        if k <= 0:
            raise PrimitiveError(f"web_search: k must be positive, got {k}")
        if len(args) > 2:
            raise PrimitiveError(
                "web_search: domain filters are disabled — call "
                "`web_search(query)` or `web_search(query, k)` only."
            )
        results = self.search.search(query, k=k)
        item_strings: list[str] = []
        per_item_sources: list[list[Source]] = []
        summary_lines: list[str] = []
        for i, r in enumerate(results):
            url = r.get("url") or ""
            if not url:
                continue
            snippet = (r.get("snippet") or "").strip()
            item = f'SOURCE URL: {url}  SEARCH QUERY: "{query}"   SEARCH RESULT SNIPPET (extracted from the source by a trusted search engine): "{snippet}"\n'
            item_strings.append(item)
            per_item_sources.append([Source.from_url(url, snippet, query_used=query)])
            summary_lines.append(f"[{i}] {url}\n    {_truncate(snippet, 220)}")
        if not item_strings:
            return ExecutionResult(
                success=False,
                error=f"web_search: 0 results for {query!r} — try a different query",
            )
        raw = json.dumps(item_strings, ensure_ascii=False)
        value = _bind_list_or_error(raw, per_item_sources=per_item_sources)
        summary = f"{len(item_strings)} results:\n" + "\n".join(summary_lines)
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
                "better via `download` + `python` (pdfplumber for tables, "
                "`open(...).read()` for plain prose). If this is a short "
                "prose-heavy PDF and you just want the text, use "
                f'`download("{url}")` then `python("import pypdf; '
                "print('\\n'.join(p.extract_text() or '' for p in "
                "pypdf.PdfReader('${var}').pages))\")` to get the text "
                "into a variable for `sem_extract`."
            )
        # A failed fetch is a HARD ERROR — there's no usable content to
        # bind, and any downstream `sem_extract` would just burn an LLM
        # call on whatever placeholder we'd emit. Surface the underlying
        # message so the LLM can pivot (different URL, different query).
        try:
            content = self.fetcher.fetch(url, max_chars=max_chars)
        except PrimitiveError as e:
            return ExecutionResult(success=False, error=f"fetch failed for {url}: {e}")
        if not content.strip():
            return ExecutionResult(
                success=False,
                error=(
                    f"fetch: empty body from {url} — pick a different URL "
                    f"from the search results."
                ),
            )
        # Preserve the input verbatim so any URL / QUERY / SNIPPET headers
        # piped from web_search flow through unchanged, then append the
        # fetched body. A bare-URL input simply yields URL + body.
        prelude = raw if raw.startswith("SOURCE URL:") else f"URL: {url}"
        combined = f"{prelude}\nFETCHED CONTENT:\n{content}"
        source = Source.from_url(url, content[:4000], query_used="fetch")
        value = bind_scalar(combined, sources=[source])
        preview = _truncate(content, 500)
        header = f"fetched {len(content):,} chars from {url}"
        if url != raw and not raw.startswith("URL:"):
            header += f"\n(extracted URL from input: {_truncate(raw, 120)})"
        summary = f"{header}\n{preview}"
        return ExecutionResult(success=True, value=value, content_summary=summary)

    def _wiki_search(self, args: list[Entity]) -> ExecutionResult:
        """`wiki_search(query, k=5)` over the local Wikipedia FTS5 index.

        The result item format diverges from `web_search` in one key way:
        the article TITLE is surfaced first, BEFORE the URL. Titles are
        the natural identifier for `wiki_fetch`, and the LLM reasons
        about which page to read next more reliably from the title than
        from a synthetic `wiki://...` slug. The URL is still emitted so
        downstream `wiki_fetch(results)` (multi-source fan) keeps the
        same shape as the `fetch(urls)` flow."""
        query = _arg_string(args, 0, "wiki_search")
        k = _optional_int(args, 1, default=5, name="wiki_search.k")
        if k <= 0:
            raise PrimitiveError(f"wiki_search: k must be positive, got {k}")
        if len(args) > 2:
            raise PrimitiveError(
                "wiki_search: only `wiki_search(query)` or "
                "`wiki_search(query, k)` are supported."
            )
        results = self.search.search(query, k=k)
        item_strings: list[str] = []
        per_item_sources: list[list[Source]] = []
        summary_lines: list[str] = []
        for i, r in enumerate(results):
            title = (r.get("title") or "").strip()
            url = (r.get("url") or "").strip()
            snippet = (r.get("snippet") or "").strip()
            if not title or not url:
                continue
            item = (
                f"TITLE: {title}\n"
                f"URL: {url}\n"
                f'SEARCH QUERY: "{query}"\n'
                f'SNIPPET: "{snippet}"\n'
            )
            item_strings.append(item)
            per_item_sources.append([Source.from_url(url, snippet, query_used=query)])
            summary_lines.append(f"[{i}] {title} — {_truncate(snippet, 180)}")
        if not item_strings:
            return ExecutionResult(
                success=False,
                error=(
                    f"wiki_search: 0 results for {query!r} — try a different "
                    f"phrasing (use proper-noun anchors over generic terms; "
                    f"BM25 over a Wikipedia snapshot rewards specificity)."
                ),
            )
        raw = json.dumps(item_strings, ensure_ascii=False)
        value = _bind_list_or_error(raw, per_item_sources=per_item_sources)
        summary = f"{len(item_strings)} articles:\n" + "\n".join(summary_lines)
        return ExecutionResult(success=True, value=value, content_summary=summary)

    def _wiki_fetch(self, args: list[Entity]) -> ExecutionResult:
        """Single-article fetch backend for the local Wikipedia index.

        The interpreter's multi-fetch path fans this over a list-typed
        binding (a `wiki_search` result list) just like it does for
        `fetch`, so the LLM-facing shape is unchanged: pass the
        list-typed result and get back a concatenated body with
        `--- SOURCE N ---` dividers ready for `sem_extract`.

        Per-item input shapes accepted:
          - a `wiki_search` result block (`TITLE: ... URL: wiki://... ...`)
          - a bare `wiki://<title>` URL
          - a bare article title (e.g. `"Iceland"`) — encoded into a
            `wiki://...` URL on the fly so `LocalWikipediaFetcher` can
            resolve it. Skipping the URL prefix is convenient when the
            agent already has a title in hand from earlier reasoning.
        """
        if len(args) < 1 or len(args) > 2:
            raise PrimitiveError(
                "wiki_fetch requires (title_or_item) or (title_or_item, max_chars)"
            )
        raw = args[0].value.strip()
        max_chars = _optional_int(
            args, 1, default=_FETCH_FULL_CAP, name="wiki_fetch.max_chars"
        )
        if max_chars <= 0:
            raise PrimitiveError(
                f"wiki_fetch: max_chars must be positive, got {max_chars}"
            )
        url = _extract_first_wiki_url(raw)
        if url is None:
            # Bare-title path. Reject http(s) up front: under local-wiki
            # mode the fetcher refuses live URLs anyway, but failing here
            # gives the LLM a clearer "use a title or a wiki:// URL"
            # message than a `LocalWikipediaFetcher` rejection downstream.
            if _extract_first_url(raw) is not None:
                raise PrimitiveError(
                    f"wiki_fetch: http(s) URLs are not allowed in "
                    f"local-wiki mode. Pass an article title or a "
                    f"`wiki://<title>` URL (got input starting "
                    f"with: {raw[:80]!r})."
                )
            from .local_wiki import _make_wiki_url

            title = raw
            url = _make_wiki_url(title)
        try:
            content = self.fetcher.fetch(url, max_chars=max_chars)
        except PrimitiveError as e:
            return ExecutionResult(
                success=False, error=f"wiki_fetch failed for {url}: {e}"
            )
        if not content.strip():
            return ExecutionResult(
                success=False,
                error=(
                    f"wiki_fetch: empty body from {url} — pick a different "
                    f"article from the search results."
                ),
            )
        prelude = raw if raw.startswith("TITLE:") else f"URL: {url}"
        combined = f"{prelude}\nFETCHED CONTENT:\n{content}"
        source = Source.from_url(url, content[:4000], query_used="wiki_fetch")
        value = bind_scalar(combined, sources=[source])
        preview = _truncate(content, 500)
        header = f"wiki_fetch {len(content):,} chars from {url}"
        summary = f"{header}\n{preview}"
        return ExecutionResult(success=True, value=value, content_summary=summary)

    def _download(self, args: list[Entity]) -> ExecutionResult:
        if len(args) < 1 or len(args) > 2:
            raise PrimitiveError("download requires (url) or (url, suggested_name)")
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
        # Append an extension if `candidate` doesn't already have one —
        # `pdfplumber` / `openpyxl` / `pandas` all dispatch on suffix,
        # so a `.bin` suffix forces the agent into manual file-type
        # detection. Inference order: URL path → Content-Type → magic
        # bytes → `.bin` (fallback only if everything else fails).
        if not os.path.splitext(candidate)[1]:
            candidate += _infer_extension(url, ctype, data)
        target_dir = self.scratch_dir()
        target = _unique_target_path(target_dir, candidate)
        with open(target, "wb") as fh:
            fh.write(data)
        # The bound VALUE is just the file path — that's what `python`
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
            f"(use this variable directly as the file path in `python`, e.g. "
            f"`python(\"import pdfplumber; doc = pdfplumber.open('${{var}}'); "
            f'print(doc.pages[0].extract_text())")`)'
        )
        return ExecutionResult(success=True, value=value, content_summary=summary)

    def _inspect(self, args: list[Entity]) -> ExecutionResult:
        """Structured peek at a file: type, size, format-specific
        sample (sheets / headers / page count / first rows). Cheap
        — safe to call before deciding whether `read_table(...)` or
        a `python(...)` analysis is needed."""
        if len(args) != 1:
            raise PrimitiveError("inspect requires (path)")
        path = args[0].value.strip()
        if not os.path.exists(path):
            raise PrimitiveError(f"inspect: file not found: {path}")
        size = os.path.getsize(path)
        size_str = _format_size(size)
        with open(path, "rb") as fh:
            head = fh.read(4096)
        ext = os.path.splitext(path)[1].lower() or _infer_extension("", "", head)
        kind = ext.lstrip(".") or "unknown"
        body = _inspect_body(path, kind, size, head)
        summary = f"path: {path}\ntype: {kind}\nsize: {size_str}\n{body}"
        sources = list(args[0].sources)
        value = bind_scalar(summary, sources=sources)
        return ExecutionResult(success=True, value=value, content_summary=summary)

    def _read_table(self, args: list[Entity]) -> ExecutionResult:
        """Return rows of a tabular file as a list — each item is a
        JSON-encoded row dict. Works for XLSX (with optional sheet),
        CSV, TSV, and Parquet. Use inside `python()` via
        `for row in rows: ...` (each row is a JSON string the agent
        parses once with `json.loads`)."""
        if not 1 <= len(args) <= 3:
            raise PrimitiveError(
                "read_table requires (path) or (path, sheet) or (path, sheet, range)"
            )
        path = args[0].value.strip()
        if not os.path.exists(path):
            raise PrimitiveError(f"read_table: file not found: {path}")
        sheet_arg = args[1].value.strip() if len(args) >= 2 else ""
        range_arg = args[2].value.strip() if len(args) >= 3 else ""
        ext = os.path.splitext(path)[1].lower()
        try:
            rows = _read_table_rows(path, ext, sheet_arg, range_arg)
        except PrimitiveError:
            raise
        except Exception as e:  # noqa: BLE001
            raise PrimitiveError(f"read_table failed on {path!r}: {e}") from e
        if not rows:
            return ExecutionResult(
                success=False,
                error=f"read_table: no rows in {path!r} (sheet={sheet_arg!r})",
            )
        sources = list(args[0].sources)
        rendered = [json.dumps(row, ensure_ascii=False) for row in rows]
        value = bind_list(json.dumps(rendered), sources=sources)
        cols = list(rows[0].keys()) if rows else []
        summary = (
            f"read {len(rows)} rows from {path}"
            + (f" (sheet {sheet_arg!r})" if sheet_arg else "")
            + (f" range {range_arg}" if range_arg else "")
            + f"\ncolumns: {cols}"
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
        raw = self.llm.ask(question, [text], caller="sem_extract").strip()
        try:
            pairs = _parse_extraction_response(raw)
        except _ExtractionParseError as e:
            return ExecutionResult(
                success=False,
                error=(
                    f"sem_extract: model output did not parse as the "
                    f"expected JSON shape ({e}). Raw response: {raw[:300]!r}"
                ),
            )
        if not pairs:
            return ExecutionResult(
                success=False,
                error="sem_extract: model returned an empty response.",
            )
        if all(is_unknown(a) for a, _ in pairs):
            return ExecutionResult(success=False, error="sem_extract: UNKNOWN")
        # Source segments — for multi-fetch values the body is structured
        # as `--- SOURCE N ---\n<body>` and `text_entity.sources` holds
        # the corresponding Source objects in order. For single-source
        # text, the whole `text` is the only segment.
        segments = _split_source_segments(text, text_entity.sources)
        item_entities: list[Entity] = []
        kept_answers: list[str] = []
        kept_excerpts: list[str] = []
        for answer, excerpt in pairs:
            if is_unknown(answer) or not answer.strip():
                # UNKNOWN (or empty) answers short-circuit IMMEDIATELY
                # — no verbatim check, no extract_judge call. Running
                # the semantic judge on an UNKNOWN is just wasted
                # tokens; there's nothing to support. The rest of the
                # list still ships if any non-UNKNOWN items survive.
                continue
            if not excerpt.strip():
                return ExecutionResult(
                    success=False,
                    error=(
                        f"sem_extract: answer {answer!r} has no excerpt — "
                        f"every answer must come with a verbatim quote "
                        f"from the source."
                    ),
                )
            matched = _find_matching_source(excerpt, segments)
            if matched is None:
                return ExecutionResult(
                    success=False,
                    error=(
                        f"sem_extract: excerpt is not verbatim in the "
                        f"input text — the model either fabricated or "
                        f"paraphrased.\n"
                        f"  [answer]: {answer!r}\n"
                        f"  [excerpt]: {_truncate(excerpt, 400)!r}\n"
                        f"  [hint]: rewrite the question so the model "
                        f"can quote a literal span from the source, or "
                        f"point at a different source."
                    ),
                )
            src = matched.with_passage(excerpt)
            item_entities.append(Entity(value=answer, sources=[src]))
            kept_answers.append(answer)
            kept_excerpts.append(excerpt)
        if not item_entities:
            return ExecutionResult(success=False, error="sem_extract: UNKNOWN")
        # Semantic check — verbatim matched every kept item, but that
        # doesn't tell us whether the excerpts actually answer the
        # question. ONE generic `sem_judge` call evaluates the whole
        # batch: claim = (question, answers[]); evidence = excerpts[].
        # Lets the judge see the full picture in one shot (e.g. for a
        # "two songs" question, both items are in front of the judge
        # at once) and catches off-topic or mismatched pairs.
        claim = (
            "Q: "
            + question
            + "\n"
            + "\n".join(f"[{i + 1}] {a}" for i, a in enumerate(kept_answers))
        )
        evidence = "\n\n".join(f"[{i + 1}] {e}" for i, e in enumerate(kept_excerpts))
        verdict = self.llm.judge(claim, evidence, caller="sem_extract").strip()
        if "not supported" in verdict.lower():
            preview_pairs = "\n".join(
                f"  [{i + 1}] {a!r} :: {_truncate(e, 200)!r}"
                for i, (a, e) in enumerate(zip(kept_answers, kept_excerpts))
            )
            return ExecutionResult(
                success=False,
                error=(
                    f"sem_extract: excerpts are verbatim but the "
                    f"collection does not support the answers as an "
                    f"extraction for the question.\n"
                    f"  [question]: {_truncate(question, 200)!r}\n"
                    f"  [pairs]:\n{preview_pairs}\n"
                    f"  [judge]: {verdict}\n"
                    f"  [hint]: re-extract from more specific passages "
                    f"that directly state the answers, or point at a "
                    f"different source."
                ),
            )
        value: Entity | list[Entity]
        if len(pairs) == 1 and len(item_entities) == 1:
            value = item_entities[0]
            summary = f'→ "{value.value}"\n   excerpt: {_truncate(value.sources[0].passage, 300)!r}'
        else:
            value = item_entities
            preview = ", ".join(f'"{_truncate(e.value, 60)}"' for e in value[:3])
            summary = f"→ list[{len(value)}] {preview}"
        return ExecutionResult(success=True, value=value, content_summary=summary)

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


def _last_path_segment(url: str) -> str:
    from urllib.parse import urlparse

    try:
        path = urlparse(url).path
    except ValueError:
        return ""
    return path.rstrip("/").rsplit("/", 1)[-1]


# Extensions we recognize on URL path segments. If the URL already ends
# in one of these, we keep it; otherwise we infer from Content-Type or
# magic bytes. Limited to the formats the agent actually consumes via
# `python` / `inspect` / `read_table`.
_KNOWN_EXTENSIONS = frozenset(
    {
        ".xlsx",
        ".xls",
        ".csv",
        ".tsv",
        ".pdf",
        ".json",
        ".jsonl",
        ".html",
        ".htm",
        ".zip",
        ".parquet",
        ".png",
        ".jpg",
        ".jpeg",
        ".txt",
        ".xml",
        ".md",
    }
)


# Maps lowercased Content-Type leaf to extension. Wildcard entries with
# trailing keywords are matched via substring on the right-hand side
# below — kept simple instead of a generic mime-type lib.
_CTYPE_TO_EXT: dict[str, str] = {
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": ".xlsx",
    "application/vnd.ms-excel": ".xls",
    "text/csv": ".csv",
    "text/tab-separated-values": ".tsv",
    "application/pdf": ".pdf",
    "application/json": ".json",
    "application/x-ndjson": ".jsonl",
    "text/html": ".html",
    "application/zip": ".zip",
    "application/x-parquet": ".parquet",
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "text/plain": ".txt",
    "application/xml": ".xml",
    "text/xml": ".xml",
    "text/markdown": ".md",
}


def _format_size(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return (
                f"{n:.0f} {unit}"
                if unit == "B"
                else f"{n / 1:.1f} {unit}".replace(".0 ", " ")
            )
        n //= 1024
    return f"{n} TB"


def _inspect_body(path: str, kind: str, size: int, head: bytes) -> str:
    """Format-specific body lines for `inspect`. Caller has already
    rendered path / type / size; this returns the format-specific
    sample (sheet list, headers, page count, etc.)."""
    del size  # already rendered by caller; here for future use

    if kind in ("xlsx", "xls"):
        return _inspect_xlsx(path)
    if kind in ("csv", "tsv"):
        return _inspect_csv(path, "\t" if kind == "tsv" else ",")
    if kind == "pdf":
        return _inspect_pdf(path)
    if kind in ("json", "jsonl"):
        return _inspect_json(path, lines=(kind == "jsonl"))
    if kind == "parquet":
        return _inspect_parquet(path)
    # Unknown — show hexdump of first 64 bytes.
    hexes = " ".join(f"{b:02x}" for b in head[:64])
    return f"first bytes (hex): {hexes}"


def _inspect_xlsx(path: str) -> str:
    try:
        import openpyxl  # type: ignore[import]
    except ImportError as e:
        raise PrimitiveError(f"inspect: openpyxl not installed: {e}") from e
    try:
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception as e:  # noqa: BLE001
        # openpyxl is fragile against non-standard styles (common in
        # publisher workbooks like ONS / Eurostat / OECD): a malformed
        # Fill / Font element raises TypeError before sheet
        # enumeration. XLSX is a zip; fall back to listing sheets via
        # `xl/workbook.xml` directly so the agent at least sees the
        # structure and can target a specific sheet via `read_table`.
        return _inspect_xlsx_zip_fallback(path, openpyxl_error=str(e))
    try:
        lines: list[str] = ["sheets:"]
        sheet_summaries: list[tuple[str, int, int]] = []
        for name in wb.sheetnames:
            ws = wb[name]
            rows = ws.max_row or 0
            cols = ws.max_column or 0
            lines.append(f"  - {name} ({rows} rows × {cols} cols)")
            sheet_summaries.append((name, rows, cols))
        if sheet_summaries:
            first_name = sheet_summaries[0][0]
            ws = wb[first_name]
            sample_rows: list[list[str]] = []
            try:
                for row in ws.iter_rows(min_row=1, max_row=5, values_only=True):
                    sample_rows.append(["" if v is None else str(v) for v in row])
            except Exception as e:  # noqa: BLE001
                # Sheet enumeration succeeded but row iteration tripped
                # on something. Surface what we have and explain.
                lines.append(f"(could not sample first sheet {first_name!r}: {e})")
            if sample_rows:
                lines.append(
                    f"sample (sheet {first_name!r}, first {len(sample_rows)} rows):"
                )
                for r in sample_rows:
                    lines.append("  " + " | ".join(r))
        return "\n".join(lines)
    finally:
        wb.close()


def _inspect_xlsx_zip_fallback(path: str, openpyxl_error: str) -> str:
    """When openpyxl can't parse the workbook (usually a non-standard
    style element), enumerate sheets by reading `xl/workbook.xml`
    directly out of the zip. No row sampling — the agent has to call
    `read_table(path, sheet=N)` (which retries with calamine if
    available) for actual rows."""
    import xml.etree.ElementTree as _ET
    import zipfile

    try:
        with zipfile.ZipFile(path) as zf:
            with zf.open("xl/workbook.xml") as fh:
                root = _ET.parse(fh).getroot()
    except (zipfile.BadZipFile, KeyError, _ET.ParseError) as e:
        return (
            f"(failed to parse XLSX: openpyxl error: "
            f"{_truncate(openpyxl_error, 200)}; "
            f"zip fallback also failed: {e})"
        )
    # The sheets element is namespaced; match suffix-only.
    sheet_names: list[str] = []
    for elem in root.iter():
        tag = elem.tag.rsplit("}", 1)[-1]
        if tag == "sheet":
            name = elem.attrib.get("name")
            if name:
                sheet_names.append(name)
    if not sheet_names:
        return f"(no sheets found in workbook.xml; openpyxl error: {_truncate(openpyxl_error, 200)})"
    lines = [
        "(openpyxl could not parse workbook styles — falling back to zip peek)",
        f"openpyxl error: {_truncate(openpyxl_error, 200)}",
        "sheets:",
    ]
    for n in sheet_names:
        lines.append(f"  - {n}")
    lines.append(
        "(no row sample available via fallback. Use "
        '`read_table(path, sheet="<name>")` to read rows; if that also '
        'fails, try `python("import pandas as pd; '
        "df = pd.read_excel(path, sheet_name='<name>', engine='calamine'); "
        'print(df.head().to_string())")` — the calamine engine is more '
        "tolerant of non-standard styles.)"
    )
    return "\n".join(lines)


def _inspect_csv(path: str, delim: str) -> str:
    import csv as _csv

    rows: list[list[str]] = []
    headers: list[str] = []
    with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = _csv.reader(fh, delimiter=delim)
        for i, row in enumerate(reader):
            if i == 0:
                headers = row
            rows.append(row)
            if i >= 5:
                break
    if not rows:
        return "(empty file)"
    lines = [f"columns ({len(headers)}): {headers}"]
    if len(rows) > 1:
        lines.append("sample (first 5 data rows):")
        for r in rows[1:6]:
            lines.append("  " + " | ".join(r))
    return "\n".join(lines)


def _inspect_pdf(path: str) -> str:
    try:
        import pypdf  # type: ignore[import]
    except ImportError as e:
        raise PrimitiveError(f"inspect: pypdf not installed: {e}") from e
    reader = pypdf.PdfReader(path)
    page_count = len(reader.pages)
    first_page_text = ""
    if page_count:
        try:
            first_page_text = (reader.pages[0].extract_text() or "")[:1000]
        except Exception:  # noqa: BLE001
            first_page_text = "(failed to extract first page)"
    return f"pages: {page_count}\nfirst page (first 1000 chars):\n{first_page_text}"


def _inspect_json(path: str, lines: bool) -> str:
    if lines:
        # JSONL: count lines + sample first 3.
        sample: list[str] = []
        total = 0
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for i, ln in enumerate(fh):
                total += 1
                if i < 3:
                    sample.append(ln.rstrip())
        return f"records: {total}\nfirst 3:\n" + "\n".join(sample)
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        try:
            data = json.load(fh)
        except json.JSONDecodeError as e:
            return f"(invalid JSON: {e})"
    if isinstance(data, dict):
        keys = list(data.keys())
        return f"top-level: dict with {len(keys)} keys: {keys[:20]}"
    if isinstance(data, list):
        return f"top-level: list of {len(data)}"
    return f"top-level: {type(data).__name__} = {str(data)[:200]}"


def _inspect_parquet(path: str) -> str:
    try:
        import pyarrow.parquet as _pq  # type: ignore[import]
    except ImportError as e:
        raise PrimitiveError(f"inspect: pyarrow not installed: {e}") from e
    md = _pq.read_metadata(path)
    schema = md.schema
    cols = [schema.column(i).name for i in range(schema.num_columns)]
    return f"rows: {md.num_rows}\ncolumns ({len(cols)}): {cols}"


def _read_table_rows(path: str, ext: str, sheet: str, range_str: str) -> list[dict]:
    """Read a tabular file as a list of row dicts. XLSX / CSV / TSV /
    Parquet supported. Sheet / range optional (XLSX only)."""
    if ext in (".xlsx", ".xls"):
        try:
            import openpyxl  # type: ignore[import]
        except ImportError as e:
            raise PrimitiveError(f"read_table: openpyxl not installed: {e}") from e
        try:
            wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        except Exception as e:  # noqa: BLE001
            # openpyxl can't parse workbook (style element issue
            # common in ONS / Eurostat publisher files). Fall back
            # to pandas with the calamine engine, which is far more
            # tolerant of non-standard styles.
            return _read_xlsx_via_pandas_fallback(path, sheet, openpyxl_error=str(e))
        try:
            if sheet:
                if sheet.isdigit():
                    ws = wb.worksheets[int(sheet)]
                else:
                    ws = wb[sheet]
            else:
                ws = wb.worksheets[0]
            iterator = (
                ws[range_str].__iter__()
                if range_str
                else ws.iter_rows(values_only=True)
            )
            rows_iter = []
            for r in iterator:
                if range_str:
                    rows_iter.append(tuple(c.value for c in r))
                else:
                    rows_iter.append(r)
            if not rows_iter:
                return []
            headers = [str(v) if v is not None else "" for v in rows_iter[0]]
            out: list[dict] = []
            for r in rows_iter[1:]:
                out.append(
                    {
                        headers[i] if i < len(headers) else f"col{i}": (
                            "" if v is None else _to_jsonable(v)
                        )
                        for i, v in enumerate(r)
                    }
                )
            return out
        finally:
            wb.close()
    if ext in (".csv", ".tsv"):
        import csv as _csv

        delim = "\t" if ext == ".tsv" else ","
        with open(path, "r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = _csv.DictReader(fh, delimiter=delim)
            return list(reader)
    if ext == ".parquet":
        try:
            import pyarrow.parquet as _pq  # type: ignore[import]
        except ImportError as e:
            raise PrimitiveError(f"read_table: pyarrow not installed: {e}") from e
        return _pq.read_table(path).to_pylist()
    raise PrimitiveError(
        f"read_table: unsupported extension {ext!r} for {path}. "
        f"Supported: .xlsx, .csv, .tsv, .parquet."
    )


def _read_xlsx_via_pandas_fallback(
    path: str, sheet: str, openpyxl_error: str
) -> list[dict]:
    """Read an XLSX via pandas when openpyxl can't parse it. Tries
    calamine first (most tolerant of non-standard styles), falls back
    to default pandas engine, finally surfaces a clean error pointing
    the agent at `python` if neither works."""
    try:
        import pandas as _pd  # type: ignore[import]
    except ImportError as e:
        raise PrimitiveError(
            f"read_table: openpyxl failed parsing the workbook "
            f"({openpyxl_error}); pandas not installed for fallback: {e}"
        ) from e

    sheet_arg: Any = 0
    if sheet:
        sheet_arg = int(sheet) if sheet.isdigit() else sheet

    last_err: Exception | None = None
    for engine in ("calamine", "openpyxl"):
        try:
            df = _pd.read_excel(path, sheet_name=sheet_arg, engine=engine)
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue
        # Coerce timestamps / NaN / numpy scalars before JSON.
        records = df.where(_pd.notnull(df), None).to_dict(orient="records")
        return [{k: _to_jsonable(v) for k, v in row.items()} for row in records]
    raise PrimitiveError(
        f"read_table: openpyxl failed ({_truncate(openpyxl_error, 200)}); "
        f"pandas fallback also failed (last engine error: {last_err}). "
        f"Try `python(\"import pandas as pd; df = pd.read_excel('{path}', "
        f"sheet_name='{sheet or 0}', engine='calamine'); print(df.head().to_string())\")` "
        f"directly to surface the underlying error."
    )


def _to_jsonable(value: Any) -> Any:
    """Coerce non-jsonable cell values (datetimes, Decimals, etc.) to
    strings so JSON serialization doesn't choke."""
    import datetime as _dt
    import decimal as _dec

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (_dt.date, _dt.datetime, _dt.time)):
        return value.isoformat()
    if isinstance(value, _dec.Decimal):
        return str(value)
    return str(value)


def _infer_extension(url: str, ctype: str, head_bytes: bytes) -> str:
    """Pick a file extension based on URL path → Content-Type → magic
    bytes → ``.bin``. Always returns a leading-dot extension."""
    # 1. URL path segment with a known extension wins.
    segment = _last_path_segment(url)
    if segment:
        _, segment_ext = os.path.splitext(segment)
        if segment_ext.lower() in _KNOWN_EXTENSIONS:
            return segment_ext.lower()
    # 2. Content-Type lookup. Strip parameters like `; charset=utf-8`.
    ctype_main = (ctype or "").split(";", 1)[0].strip().lower()
    if ctype_main in _CTYPE_TO_EXT:
        return _CTYPE_TO_EXT[ctype_main]
    # 3. Magic bytes — short list of formats the agent commonly sees.
    head = head_bytes[:16]
    if head.startswith(b"%PDF"):
        return ".pdf"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if head.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if head.startswith(b"PAR1"):
        return ".parquet"
    if head.startswith(b"PK\x03\x04"):
        # Either a generic zip or an XLSX (zip with `xl/` directory).
        # Peek at the central directory to disambiguate without
        # extracting; cheap and correct on well-formed XLSX.
        if b"xl/" in head_bytes[:4096]:
            return ".xlsx"
        return ".zip"
    # 4. Fallback.
    return ".bin"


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


# ---- sem_extract excerpt validation -------------------------------------


class _ExtractionParseError(Exception):
    pass


_SOURCE_HEADER_RE = re.compile(r"^---\s*SOURCE\s+(\d+)\s*---\s*$", re.MULTILINE)
_EXCERPT_LENIENT_CAP = 2000  # generous; extreme excerpts get clipped before matching
# Multi-block matching tolerance:
#   - At least `_EXCERPT_COVERAGE` fraction of the (normalized) excerpt
#     must be covered by qualifying matching blocks against the source.
#   - Each contributing block must be at least `_EXCERPT_MIN_BLOCK_FLOOR`
#     chars (after normalization) so a long fabrication can't pass by
#     accumulating many short common phrases.
# Together these catch verbatim spans that the model spliced together
# with `...` (or any other dropped material) without needing a regex
# for ellipsis: punctuation normalization removes the marker, the gap
# becomes whitespace, and `get_matching_blocks` finds the two real
# spans separately and sums them.
_EXCERPT_COVERAGE = 0.85
_EXCERPT_MIN_BLOCK_FLOOR = 16


_EXTRACTION_FENCE_RE = re.compile(
    r"```(?:json)?\s*\n?(.*?)```", re.DOTALL | re.IGNORECASE
)


def _first_json_blob(text: str) -> object | None:
    """Scan `text` for the first valid JSON object or array, ignoring
    leading or trailing prose. Returns the parsed value or None."""
    decoder = json.JSONDecoder()
    for i in range(len(text)):
        if text[i] not in "[{":
            continue
        try:
            value, _ = decoder.raw_decode(text, i)
        except json.JSONDecodeError:
            continue
        return value
    return None


def _parse_extraction_response(raw: str) -> list[tuple[str, str]]:
    """Parse the JSON response from `LLMInterface.ask`. Accepts either a
    single `{"answer": ..., "excerpt": ...}` object or a list of them.
    Returns a list of (answer, excerpt) tuples — single-answer responses
    yield a one-element list.

    Robust to common LLM quirks: code fences (``` ... ```), surrounding
    prose (`Here is the answer: [...]`), single-quoted Python-repr
    style (`[{'answer': 'x'}]`), and trailing commas. Falls through to
    an error only when no recognizable structure is found."""
    text = raw.strip()
    parsed: object | None = None

    # 1) Try the body of a fenced ```...``` block first — most reliable
    # when the LLM is well-behaved.
    fence = _EXTRACTION_FENCE_RE.search(text)
    if fence:
        candidate = fence.group(1).strip()
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            parsed = _first_json_blob(candidate)
            if parsed is None:
                try:
                    parsed = ast.literal_eval(candidate)
                except (ValueError, SyntaxError):
                    parsed = None

    # 2) Strict JSON on the whole text.
    if parsed is None:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            pass

    # 3) First JSON-shaped blob anywhere in the text — handles prose
    # before/after the JSON.
    if parsed is None:
        parsed = _first_json_blob(text)

    # 4) Last resort: Python literal — handles single-quoted strings,
    # trailing commas in lists, etc. (`ast.literal_eval` is safe; it
    # only accepts literals, not arbitrary expressions.)
    if parsed is None:
        try:
            parsed = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            raise _ExtractionParseError(
                f"not valid JSON or Python literal: {text[:200]!r}"
            )

    if isinstance(parsed, dict):
        items: list[Any] = [parsed]
    elif isinstance(parsed, list):
        items = list(parsed)
    else:
        raise _ExtractionParseError(
            f"top-level JSON must be an object or array, got {type(parsed).__name__}"
        )

    # Recovery #1 — single dict whose `answer` field is itself a
    # stringified list of `{answer, excerpt}` items. Models do this
    # when they're confused about the outer shape: they pack the
    # actual list into `answer` and leave `excerpt` empty. Unwrap.
    if len(items) == 1 and isinstance(items[0], dict):
        nested = _try_unwrap_answer_list(items[0])
        if nested is not None:
            items = nested

    # Recovery #2 — list whose elements are dict-like but were
    # serialized as strings (each string parses back to a dict with
    # `answer`/`excerpt`). Re-parse string elements in place.
    rebuilt: list[Any] = []
    for item in items:
        if isinstance(item, str):
            sub = _try_parse_dict(item)
            if sub is not None:
                rebuilt.append(sub)
                continue
        rebuilt.append(item)
    items = rebuilt

    out: list[tuple[str, str]] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise _ExtractionParseError(
                f"item {i} is not an object (got {type(item).__name__})"
            )
        if "answer" not in item:
            raise _ExtractionParseError(f"item {i} missing required key 'answer'")
        answer_raw = item.get("answer", "")
        # Recovery #3 — `answer` field is itself a dict (model nested
        # the {answer, excerpt} shape inside answer). Promote the
        # inner answer; carry the inner excerpt forward only when the
        # outer one is empty.
        if isinstance(answer_raw, dict) and "answer" in answer_raw:
            inner = answer_raw
            answer = str(inner.get("answer", "")).strip()
            excerpt = str(item.get("excerpt", "")).strip()
            if not excerpt:
                excerpt = str(inner.get("excerpt", "")).strip()
        else:
            answer = str(answer_raw).strip()
            excerpt = str(item.get("excerpt", "")).strip()
        if len(excerpt) > _EXCERPT_LENIENT_CAP:
            excerpt = excerpt[:_EXCERPT_LENIENT_CAP]
        out.append((answer, excerpt))
    return out


def _try_parse_dict(text: str) -> dict | None:
    """Attempt to parse `text` as a JSON object or Python-literal
    dict. Returns None if `text` doesn't yield a dict (or doesn't
    parse at all). Used by the extraction recovery paths that
    unwrap stringified `{answer, excerpt}` payloads."""
    s = text.strip()
    if not (s.startswith("{") and s.endswith("}")):
        return None
    try:
        v = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        try:
            v = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            return None
    return v if isinstance(v, dict) else None


def _try_unwrap_answer_list(item: dict) -> list | None:
    """If `item` is a single `{answer, excerpt}` whose `answer` is a
    stringified list of `{answer, excerpt}` items (and the outer
    `excerpt` is missing/empty), return the unwrapped inner list.
    Otherwise return None.

    Catches the failure mode where a model packs a multi-item
    extraction into a single object's `answer` field instead of
    emitting a top-level array."""
    raw = item.get("answer", "")
    if not isinstance(raw, str):
        return None
    if (item.get("excerpt") or "").strip():
        return None  # outer excerpt set — trust the single-item shape
    s = raw.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    try:
        inner = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        try:
            inner = ast.literal_eval(s)
        except (ValueError, SyntaxError):
            return None
    if not isinstance(inner, list) or not inner:
        return None
    if not all(isinstance(e, dict) and "answer" in e for e in inner):
        return None
    return inner


def _split_source_segments(
    text: str, sources: list[Source]
) -> list[tuple[Source, str]]:
    """Pair each `Source` with the segment of `text` it produced.

    For multi-fetch values, `text` is structured as
    `--- SOURCE 1 ---\\n<body1>\\n\\n--- SOURCE 2 ---\\n<body2>` etc., and
    `sources` contains one Source per segment in order.

    For single-source values (one fetch, one web_search item, a prior
    sem_extract output), the whole `text` is the only segment.

    When the marker count and source count don't line up (e.g. `text`
    came from a transformation we don't model), each source is paired
    with the full text — fuzzy matching will still find the excerpt in
    whichever segment actually contains it.
    """
    if not sources:
        # No upstream provenance — synthesize one anchored to the text
        # content itself so excerpt matching can still anchor and the
        # result can carry a source-of-record.
        return [(Source.from_code("text", text[:200], text), text)]
    headers = list(_SOURCE_HEADER_RE.finditer(text))
    if not headers or len(headers) != len(sources):
        return [(src, text) for src in sources]
    segments: list[tuple[Source, str]] = []
    for i, m in enumerate(headers):
        start = m.end()
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        segments.append((sources[i], text[start:end]))
    return segments


_PUNCT_RE = re.compile(r"[^\w\s]+", re.UNICODE)


def _normalize_for_match(text: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace. Produces a
    stable shape for substring / fuzzy matching — the goal is to make
    the excerpt check tolerant of HTML scraping noise (NBSP, smart
    quotes, hyphens, parentheses) without losing the actual wording.
    Word characters and spaces are preserved; everything else
    (`.,;:!?'"\\(\\)\\[\\]/—…`) becomes whitespace and then gets
    collapsed."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return " ".join(cleaned.split()).strip()


def _is_excerpt_match(excerpt: str, segment: str) -> bool:
    """Return True if `excerpt` plausibly came from `segment`.

    Two layers:
      1. literal substring after whitespace-normalize + lowercase +
         punctuation-strip — the common case (handles HTML scraping
         noise: NBSPs, line breaks, double-spaces, smart quotes,
         em-dashes, etc.).
      2. multi-block fuzzy: aggregate over every contiguous matching
         block between the normalized excerpt and segment. Blocks are
         monotonic in both strings (`SequenceMatcher.get_matching_blocks`
         guarantees order), so this catches verbatim spans the model
         spliced together with `...` or other dropped material — the
         excerpt is reconstructible as a concatenation of real source
         spans. Accept when the qualifying blocks (each at least
         `_EXCERPT_MIN_BLOCK_FLOOR` chars) cover at least
         `_EXCERPT_COVERAGE` of the excerpt.
    """
    norm_excerpt = _normalize_for_match(excerpt)
    if not norm_excerpt:
        return False
    norm_segment = _normalize_for_match(segment)
    if not norm_segment:
        return False
    if norm_excerpt in norm_segment:
        return True
    from difflib import SequenceMatcher

    sm = SequenceMatcher(None, norm_excerpt, norm_segment, autojunk=False)
    blocks = sm.get_matching_blocks()  # always ends with a sentinel size=0
    qualifying_total = sum(b.size for b in blocks if b.size >= _EXCERPT_MIN_BLOCK_FLOOR)
    return qualifying_total >= int(len(norm_excerpt) * _EXCERPT_COVERAGE)


def _find_matching_source(
    excerpt: str, segments: list[tuple[Source, str]]
) -> Source | None:
    """Return the Source whose segment contains `excerpt` under
    whitespace-normalized matching with edit-distance tolerance.
    None when no segment matches — caller surfaces a clear failure."""
    for src, segment in segments:
        if _is_excerpt_match(excerpt, segment):
            return src
    return None


_URL_RE = re.compile(r'https?://[^\s\'"<>\]}]+')
_WIKI_URL_RE = re.compile(r'wiki://[^\s\'"<>\]}]+')
_URL_TRAILING = ".,;:!?"


def _extract_first_url(text: str) -> str | None:
    match = _URL_RE.search(text)
    if not match:
        return None
    return _balance_url_parens(match.group(0)).rstrip(_URL_TRAILING)


def _extract_first_wiki_url(text: str) -> str | None:
    """Synthetic-URL counterpart to `_extract_first_url`. Picks the
    first `wiki://<title>` from a `wiki_search` result block (or a
    bare ref) so the multi-fetch path in `wiki_fetch` can route
    through the local backend without re-implementing item parsing."""
    match = _WIKI_URL_RE.search(text)
    if not match:
        return None
    return match.group(0).rstrip(_URL_TRAILING)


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
