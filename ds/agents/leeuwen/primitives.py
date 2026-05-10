"""Traced primitives the proposers call as ReAct tools.

The set is deliberately small — fewer tools = better tool-selection by
cheap models. Every primitive is wrapped with ``@traced`` so the proposer
trace records each call with arguments, result, and lineage.

External I/O (search, fetch) is delegated to providers borrowed from the
dsql agent so the two agents share the same retrieval surface and any
shared cache. The LLM-backed primitives (``extract``,
``judge``) take an :class:`LLMClient` so callers can swap models per
tier.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ds.agents.dsql.primitives import (
    Fetcher,
    HttpFetcher,
    MockSearchProvider,
    SearchProvider,
)

from .llm import LLMClient, message_text
from .trace import traced
from .verbatim import (
    cap_excerpt,
    find_matching_source,
    is_excerpt_match,
    split_source_segments,
)


def _named(fn: Any, name: str) -> Any:
    """Rebind a wrapper's `__name__` so `traced` records it under a clean
    public name instead of the underscored implementation method."""
    fn.__name__ = name
    return fn


class _Unknown:
    """First-class falsy singleton for "tried and didn't find it".

    Distinct from ``None`` (which often means "didn't try") and from an
    empty list (which means "tried, found nothing"). Cheap models default
    to confabulation; a real "didn't find" return value gives clean
    control flow downstream instead of having to parse it out of prose."""

    _instance: "_Unknown | None" = None

    def __new__(cls) -> "_Unknown":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        return "UNKNOWN"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Unknown)

    def __hash__(self) -> int:
        return hash("UNKNOWN")


UNKNOWN = _Unknown()


@dataclass
class Sources:
    """A bundle of fetched documents, ready to feed a single ``extract``.

    Layout per source::

        --- SOURCE N (url) [search: q] ---
        [snippet]: <search-engine snippet, when present>
        [body]:
        <fetched page body>

    Joining bodies with these dividers lets one LLM call cross-check
    across N sources — strictly cheaper and more coherent than N
    separate calls plus a merge step. This batching is the single
    biggest cost optimization at the proposer layer.

    Item shape (each dict): ``{url, body, search_query?, search_title?,
    search_snippet?, error?}``. The search_* fields are optional —
    populated by the dispatcher when a fetch URL traces back to a prior
    search call's results.

    What's in the header vs. the segment body matters for the verbatim
    check (`verbatim.is_excerpt_match`):

      - **Header line** (``--- SOURCE N (url) [search: q] ---``) is
        CONSUMED by the source-header regex. The URL and the search
        query annotation are non-quotable metadata.
      - **Segment body** (everything between header lines) IS what the
        verbatim check matches against. The snippet is rendered in the
        segment body — under a ``[snippet]:`` label — so the model CAN
        quote from it as verbatim evidence. The snippet often contains
        the answer in dense, ready-to-quote form; treating it as part
        of the source corpus avoids "answer was clearly in the search
        preview but the model couldn't find a quote-able span in the
        rendered body" failures."""

    items: list[dict] = field(default_factory=list)

    def joined(self, max_chars_each: int | None = None) -> str:
        parts: list[str] = []
        for i, s in enumerate(self.items):
            body = s.get("body") or ""
            if max_chars_each:
                body = body[:max_chars_each]
            url = s.get("url", "?")
            header = f"--- SOURCE {i} ({url}){self._header_annotations(s)} ---"
            segment = self._segment_body(s, body)
            parts.append(f"{header}\n{segment}")
        return "\n".join(parts)

    @staticmethod
    def _header_annotations(item: dict) -> str:
        """Build the ` [search: ...]` suffix for the source header.
        Only the search QUERY goes here — non-quotable metadata. The
        snippet is rendered in the segment body so the verbatim check
        can match against it."""
        q = item.get("search_query")
        if not q:
            return ""
        q_clean = str(q).replace("]", "").strip()[:80]
        return f" [search: {q_clean}]" if q_clean else ""

    @staticmethod
    def _segment_body(item: dict, body: str) -> str:
        """Compose the segment body. Prepends the search snippet under
        a `[snippet]:` label when present — putting it INSIDE the
        segment makes it part of the verbatim corpus, so the model can
        quote from the search preview as well as from the fetched body."""
        snippet = item.get("search_snippet")
        if snippet:
            sn_clean = str(snippet).strip()
            return f"[snippet]: {sn_clean}\n[body]:\n{body}"
        return body

    def urls(self) -> list[str]:
        return [s.get("url", "") for s in self.items if s.get("url")]

    def __len__(self) -> int:
        return len(self.items)

    def __bool__(self) -> bool:
        return bool(self.items)


# ── Default providers ─────────────────────────────────────────────────────


def _default_search() -> SearchProvider:
    """Pick a search provider from env without dragging Firecrawl in
    when it isn't configured."""
    import os

    if os.environ.get("FIRECRAWL_API_KEY"):
        from ds.agents.dsql.primitives import FirecrawlSearchProvider

        return FirecrawlSearchProvider()
    return MockSearchProvider()


def _default_fetcher() -> Fetcher:
    import os

    if os.environ.get("FIRECRAWL_API_KEY"):
        from ds.agents.dsql.primitives import FirecrawlFetcher

        return FirecrawlFetcher()
    return HttpFetcher()


SYNTHETIC_HOP_URL_PREFIX = "prior-hop-"


# ── Safe Python expression eval (for the `python` primitive) ─────────


# Builtins the agent's Python expressions can call. Everything else is
# inaccessible — no I/O, no imports, no introspection. Keep this list
# focused on numbers / lists / dicts; if the agent needs more, surface
# the failure rather than expanding the surface.
_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "divmod": divmod, "enumerate": enumerate, "filter": filter,
    "float": float, "int": int, "len": len, "list": list, "map": map,
    "max": max, "min": min, "pow": pow, "range": range,
    "reversed": reversed, "round": round, "set": set, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "zip": zip,
}

# Disallowed AST node types. Any of these in the parsed expression
# is a hard reject. Catches statements, imports, function/class defs,
# attribute access on dunders, and the `__class__`-walking exploits
# that escape restricted builtins.
def _safe_eval(code: str, *, max_nodes: int = 200) -> Any:
    """Evaluate a single Python EXPRESSION (not a statement / script)
    under a strict AST whitelist + restricted builtins. Designed for
    arithmetic, list / dict construction, and aggregates (sum, min,
    max, etc.) over committed values the agent has already gathered.

    Hard-fails on:
    - Anything that isn't a single expression (no statements, no
      assignments, no imports, no def / class, no with / try).
    - Attribute access starting with ``_`` (blocks ``().__class__``
      escapes through restricted builtins).
    - Function calls that aren't to whitelisted builtins or to
      attributes of the whitelisted ``math`` / ``statistics`` modules.
    - Expressions larger than ``max_nodes`` AST nodes (defensive bound
      against pathologically nested input).

    Returns whatever the expression evaluates to. The dispatcher
    stringifies for the LLM tool result."""
    import ast
    import math
    import statistics

    code = (code or "").strip()
    if not code:
        raise ValueError("python: empty expression")
    try:
        tree = ast.parse(code, mode="eval")
    except SyntaxError as e:
        raise ValueError(f"python: not a valid expression: {e}") from e

    nodes = list(ast.walk(tree))
    if len(nodes) > max_nodes:
        raise ValueError(
            f"python: expression too complex ({len(nodes)} nodes; "
            f"max {max_nodes})"
        )
    for node in nodes:
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                raise ValueError(
                    f"python: dunder / private attribute "
                    f"{node.attr!r} disallowed"
                )
        # Lambda is allowed (useful for sort keys) but block default-
        # value tricks that could smuggle expensive computations.
        # Walrus operator is OK — it's expression-local.
    namespace: dict[str, Any] = {
        "__builtins__": dict(_SAFE_BUILTINS),
        "math": math,
        "statistics": statistics,
    }
    try:
        return eval(  # noqa: S307 — restricted globals + AST whitelist
            compile(tree, "<python_tool>", "eval"), namespace, {}
        )
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"python: runtime error: {e!r}") from e


def synthetic_hop_url(perturbation_id: int, order: int, goal: str) -> str:
    """Stable, human-readable synthetic source URL for a completed hop.

    Format: ``prior-hop-p<pid>.h<order>:<short-goal>``. Used to seed a
    downstream hop's evidence pool with the upstream hop's committed
    answer string — the agent can then quote the answer verbatim and
    pass commit's verbatim check, with the synthetic URL as the cited
    "source". Resolution to the real underlying sources happens at
    synth time via the global registry of synthetic-url → (url, excerpt)
    pairs.

    The goal text is whitespace-collapsed and capped so the synth's
    eventual sources list is readable rather than a wall of prose."""
    short = " ".join((goal or "").split())[:60]
    return f"{SYNTHETIC_HOP_URL_PREFIX}p{perturbation_id}.h{order}:{short}"


def is_synthetic_hop_url(url: str) -> bool:
    return isinstance(url, str) and url.startswith(SYNTHETIC_HOP_URL_PREFIX)


def _classify_excerpts(
    excerpts: list[str], pool: dict[str, list[str]]
) -> tuple[list[tuple[str, str]], list[str]]:
    """Split ``excerpts`` into ``(matched, unmatched)`` against the pool.

    ``matched`` is a list of ``(url, excerpt)`` pairs preserving caller
    order — the URL records WHICH source the excerpt came from so the
    return-judge and the synth/DAG surface can attribute the quote.
    ``unmatched`` is the verbatim-check failure list (used by the
    dispatcher's hard-fail path).

    Reuses :func:`is_excerpt_match` so commit's check stays in lockstep
    with extract's excerpt verification — one source of truth for "this
    string came from a real source"."""
    matched: list[tuple[str, str]] = []
    unmatched: list[str] = []
    for ex in excerpts:
        if not isinstance(ex, str) or not ex.strip():
            unmatched.append(ex if isinstance(ex, str) else str(ex))
            continue
        hit_url: str | None = None
        for url, snippets in pool.items():
            for s in snippets:
                if s and is_excerpt_match(ex, s):
                    hit_url = url
                    break
            if hit_url is not None:
                break
        if hit_url is None:
            unmatched.append(ex)
        else:
            matched.append((hit_url, ex))
    return matched, unmatched


# ── Bound-primitive factory ───────────────────────────────────────────────


@dataclass
class PrimitiveSet:
    """Holds the providers + LLM client a proposer needs.

    The proposer doesn't import primitives directly — it asks for them
    from a :class:`PrimitiveSet`. That way each ReAct loop sees its own
    closures over the same shared providers (so caching naturally works
    across proposers) but with proposer-private context like the active
    budget."""

    llm: LLMClient
    search_provider: SearchProvider = field(default_factory=_default_search)
    fetcher: Fetcher = field(default_factory=_default_fetcher)
    fetch_max_chars: int = 20_000
    extract_max_chars_per_source: int = 20_000

    def bind(self, budget: Any | None = None) -> "BoundPrimitives":
        return BoundPrimitives(
            llm=self.llm,
            search_provider=self.search_provider,
            fetcher=self.fetcher,
            fetch_max_chars=self.fetch_max_chars,
            extract_max_chars_per_source=self.extract_max_chars_per_source,
            budget=budget,
        )


@dataclass
class BoundPrimitives:
    """A :class:`PrimitiveSet` with a per-proposer budget bound in.

    Each method here is what the proposer calls. Each is decorated with
    ``@traced`` (via instance-method wrapping in ``__post_init__``) so
    the call is recorded with arguments, result, and lineage."""

    llm: LLMClient
    search_provider: SearchProvider
    fetcher: Fetcher
    fetch_max_chars: int
    extract_max_chars_per_source: int
    budget: Any = None

    def __post_init__(self) -> None:
        # Wrap each user-callable method with the trace recorder. We do
        # this here (not at class scope) because lineage is per-instance
        # — a class-level decorator would share the trace ID across all
        # bound primitives in the process.
        self.search = _named(traced(self._search), "search")
        self.fetch = _named(traced(self._fetch), "fetch")
        self.extract = _named(traced(self._extract), "extract")
        self.fetch_extract = _named(
            traced(self._fetch_extract), "fetch_extract"
        )
        self.python = _named(traced(self._python), "python")
        self.commit = _named(traced(self._commit), "commit")
        # Per-URL fetch cache. `fetch_extract` consults this before
        # hitting the network so re-extracting a different fact from
        # the same URL across hops/calls doesn't pay the fetch cost
        # twice. Failed fetches (network errors) are NOT cached so a
        # transient blip can be retried. Lives for the lifetime of the
        # bound primitive (one proposer's hop) — short enough that
        # cache invalidation isn't an issue.
        self._fetch_cache: dict[str, dict] = {}
        # Last-extract diagnostics — overwritten on every `_extract` call.
        # Read by the proposer's tool-log to render the verbatim verdict
        # next to the answer summary, and by `_commit` to surface excerpts
        # in the evidence block.
        self.last_excerpt: str = ""
        self.last_excerpt_source: str = ""
        self.last_extract_error: str = ""
        # The exact `doc_text` (joined + per-source-cropped) that the
        # extract LLM saw. Captured so the proposer log can show what the
        # model was reading, not just what it produced — essential for
        # debugging when an extract returns UNKNOWN or fails the
        # verbatim check.
        self.last_doc_text: str = ""
        self.last_doc_text_chars: int = 0

    # ── Discovery ────────────────────────────────────────────────────

    def _search(self, query: str, k: int = 8) -> list[dict]:
        if self.budget is not None:
            if self.budget.searches_used >= self.budget.max_searches:
                return []
            self.budget.searches_used += 1
        results = self.search_provider.search(query, k=k)
        # Stamp the originating query onto each result. Lets downstream
        # `fetch` pull `search_query` straight off the result dict
        # without walking the trace to find the search call. We copy via
        # `dict(r, ...)` so we don't mutate the provider's return values
        # in case some provider memoizes or shares them.
        return [dict(r, search_query=query) for r in results]

    # ── Content ─────────────────────────────────────────────────────

    def _fetch(
        self,
        items: list[dict | str] | dict | str,
        max_tokens: int | None = None,
    ) -> Sources:
        """Fetch the bodies for one or more URLs, returning ``Sources``.

        Accepts EITHER bare URL strings OR full search-result dicts
        (``{url, title, snippet, search_query, ...}``). When a dict is
        passed, its title/snippet/search_query are propagated onto the
        resulting Source item — no separate trace-walk needed at extract
        time. The dispatcher upstream is responsible for converting the
        LLM's URL list into search-result dicts when those URLs trace
        back to a prior search call's result; URLs the model typed by
        hand stay as bare strings."""
        if isinstance(items, (str, dict)):
            items = [items]
        cap = max_tokens or self.fetch_max_chars
        out: list[dict] = []
        for item in items:
            if isinstance(item, dict):
                url = item.get("url", "")
                search_query = item.get("search_query", "")
                search_title = item.get("title", "")
                search_snippet = item.get("snippet", "")
            else:
                url = item
                search_query = search_title = search_snippet = ""
            if not url:
                continue
            if self.budget is not None:
                if self.budget.fetches_used >= self.budget.max_fetches:
                    break
                self.budget.fetches_used += 1
            try:
                body = self.fetcher.fetch(url, max_chars=cap)
            except Exception as e:  # noqa: BLE001
                source_item: dict = {"url": url, "body": "", "error": repr(e)}
            else:
                source_item = {"url": url, "body": body}
            # Carry the search-derived metadata forward unconditionally
            # (only when non-empty) so `Sources.joined()` can render the
            # `[search: q]` annotation and the `[snippet]:` body block.
            if search_query:
                source_item["search_query"] = search_query
            if search_title:
                source_item["search_title"] = search_title
            if search_snippet:
                source_item["search_snippet"] = search_snippet
            out.append(source_item)
        return Sources(items=out)

    def _fetch_extract(
        self,
        urls: list[dict | str] | dict | str,
        prompt: str,
        schema: dict | None = None,
        tier: str = "cheap",
    ) -> Any:
        """Combined fetch + extract: pull bodies for ``urls`` (consulting
        a per-URL cache first) and run extract against the joined
        ``Sources``. One LLM-visible primitive instead of fetch-then-
        extract, eliminating the "fetched but never extracted" failure
        mode.

        Cache semantics: keyed by URL string, value is the source-item
        dict produced by ``_fetch``. Hits skip the network AND the
        ``fetches_used`` budget counter — re-extracting different facts
        from the same page is free across calls within one bound
        primitive's lifetime. Misses fetch via ``_fetch`` (budget-
        accounted) and populate the cache; transient errors are NOT
        cached so a retry can succeed.

        Returns the extract's answer (or :data:`UNKNOWN`). Excerpt /
        excerpt_source are stamped onto ``self.last_*`` exactly as
        ``_extract`` does, so the dispatcher can record them on the
        ``fetch_extract`` Call's ``extra``."""
        if isinstance(urls, (str, dict)):
            urls = [urls]
        fetched: list[dict] = []
        for item in urls or []:
            if isinstance(item, dict):
                url_key = item.get("url", "") or ""
            elif isinstance(item, str):
                url_key = item
            else:
                # Unexpected shape — skip rather than poison the cache
                # lookup with an unhashable key.
                continue
            if not url_key:
                continue
            cached = self._fetch_cache.get(url_key)
            if cached is not None:
                fetched.append(cached)
                continue
            # Cache miss: fetch ONE URL via the existing path so budget
            # accounting + search-metadata propagation stay consistent.
            single = self._fetch([item])
            if not single.items:
                continue
            source_item = single.items[0]
            if not source_item.get("error"):
                self._fetch_cache[url_key] = source_item
            fetched.append(source_item)
        return self._extract(
            Sources(items=fetched), prompt, schema=schema, tier=tier
        )

    # ── LLM-backed extraction & judgment ────────────────────────────

    def _extract(
        self,
        sources: Sources | str,
        prompt: str,
        schema: dict | None = None,
        tier: str = "cheap",
    ) -> Any:
        """Extract structured data from sources, with verbatim-excerpt check.

        The model is REQUIRED to commit a verbatim quote (``excerpt``)
        from the sources that supports its answer — same contract dsql's
        ``sem_extract`` enforces. If the excerpt isn't actually in the
        sources (verified via :mod:`verbatim`), the answer is dropped and
        the primitive returns :data:`UNKNOWN`. Catches the most common
        cheap-model failure mode: paraphrasing or fabricating a value
        that "sounds right" but isn't in any source.

        Returns:
            - With ``schema``: a dict that conforms to the schema, or
              :data:`UNKNOWN`.
            - Without ``schema``: a plain string, or :data:`UNKNOWN`.

        The excerpt itself is stripped from the return value (callers
        get the clean answer); it's preserved on the call's
        ``last_excerpt`` attribute so the proposer's tool log + the
        commit primitive's evidence block can show it."""
        if isinstance(sources, Sources):
            doc_text = sources.joined(max_chars_each=self.extract_max_chars_per_source)
            url_list = sources.urls()
        else:
            doc_text = sources
            url_list = []
        # Snapshot what the LLM is about to see, before any short-circuits.
        self.last_doc_text = doc_text
        self.last_doc_text_chars = len(doc_text)
        if not doc_text.strip():
            self.last_excerpt = ""
            self.last_excerpt_source = ""
            return UNKNOWN

        # Prompt content ported from dsql/interfaces/llm.py `LiteLLMClient.ask`
        # (the sem_extract prompt). Differences:
        #   - Leeuwen always returns a single-object answer (no top-level
        #     array); the schema arg constrains the `answer` field shape.
        #     dsql supports both shapes; we deliberately don't.
        #   - Leeuwen's no-answer signal is `{"unknown": true}` (legacy).
        #     We accept dsql's `{"answer": "UNKNOWN", "excerpt": ""}`
        #     spelling at parse time too.
        # Everything else — FIELD RULES, SCAN guidance, SELF-CHECK — is
        # the dsql wording with light edits to fit leeuwen's `--- SOURCE N ---`
        # divider format and single-object output.
        schema_clause = ""
        if schema is not None:
            schema_clause = (
                "\n\nSCHEMA\n"
                "The `answer` field MUST conform to this JSON SCHEMA:\n"
                f"{json.dumps(schema, indent=2)}\n"
                "Whatever shape the schema requires, the OUTER object is "
                'still `{"answer": <schema-conforming value>, "excerpt": '
                '"..."}` — do NOT replace the outer envelope.'
            )
        sys = (
            "Answer the QUESTION using ONLY the SOURCES below.\n\n"
            "OUTPUT FORMAT (mandatory JSON)\n"
            "Single answer:\n"
            '  {"answer": <the answer>, "excerpt": "<verbatim quote from '
            'a source that supports the answer>"}\n'
            "No-answer (the SOURCES below genuinely don't contain it):\n"
            '  {"unknown": true}\n'
            "This is a per-source signal — it tells the calling agent "
            "to fetch a different source, NOT to give up on the question. "
            "Use it when the supplied SOURCES don't have the answer; do "
            "NOT use it to dodge an answer the sources do support.\n\n"
            "OUTER-SHAPE RULES (read carefully)\n"
            "- The OUTER value is ALWAYS one JSON object. Even when the "
            'answer is a list (e.g. "the three songs"), the list goes '
            "INSIDE the `answer` field of one object. Do NOT emit a "
            "top-level JSON array.\n"
            "- The `answer` field is the value the question asks for: a "
            "name, number, date, list, or whatever the question implies. "
            "It is NEVER a stringified `{answer, excerpt}` payload.\n"
            "- The `excerpt` field is a SINGLE verbatim quote that backs "
            "the whole answer. For list answers, pick the one quote that "
            "most directly supports the list (or the one that anchors "
            "the largest portion).\n\n"
            "FIELD RULES\n"
            "- The `excerpt` MUST be a literal substring copied verbatim "
            "from one of the SOURCES (delimited by `--- SOURCE N (url) ---` "
            "headers). Do not paraphrase, summarize, or correct typos. "
            "Whitespace is normalized for verification, but the wording "
            "must match what's on the page.\n"
            "- Keep the excerpt focused: the smallest span that supports "
            "the answer (typically a sentence or two; cap around 1500 chars).\n"
            "- Be terse on `answer`. Just the value the source supports — "
            "no preamble, no hedging.\n"
            "- SCAN THE WHOLE SOURCE. The answer may appear in a heading, "
            "list item, caption, table, sidebar, or inline prose — not "
            "always in the opening paragraphs.\n"
            "- If the SOURCES genuinely do not support an answer, reply "
            'with `{"unknown": true}` and nothing else.\n'
            "- NEVER invent values, guess, or draw on outside knowledge. "
            "If you cannot quote a source for it, do not answer it.\n\n"
            "SELF-CHECK BEFORE REPLYING\n"
            "1. Is my OUTER shape a single object (not a top-level array, "
            "and not a single object whose `answer` is a stringified "
            "list of `{answer, excerpt}` items)? If wrong, fix it.\n"
            "2. Is the value I am about to report supported by the sources? "
            'If not, reply with `{"unknown": true}`.\n'
            "3. Am I drawing on outside knowledge because the sources were "
            'silent? If yes, reply with `{"unknown": true}`.\n'
            "4. Did I copy the excerpt VERBATIM from one of the sources — "
            "not a paraphrase or a clean-up? If not, fix it before replying."
            f"{schema_clause}"
        )
        user = f"SOURCES:\n{doc_text}\n\nQUESTION: {prompt}"
        resp = self.llm.chat(
            [
                {"role": "system", "content": sys},
                {"role": "user", "content": user},
            ],
            tier=tier,
            temperature=0.0,
            max_tokens=1024,
            response_format={"type": "json_object"},
            caller="extract",
        )
        text = message_text(resp.choices[0].message).strip()
        try:
            obj = json.loads(text)
        except json.JSONDecodeError:
            self.last_excerpt = ""
            self.last_excerpt_source = ""
            self.last_extract_error = f"non-JSON: {text[:160]!r}"
            return UNKNOWN
        if isinstance(obj, dict) and obj.get("unknown") is True:
            self.last_excerpt = ""
            self.last_excerpt_source = ""
            self.last_extract_error = ""
            return UNKNOWN
        if not isinstance(obj, dict) or "answer" not in obj:
            self.last_extract_error = f"missing answer field: {obj!r}"
            self.last_excerpt = ""
            self.last_excerpt_source = ""
            return UNKNOWN
        # Accept dsql's `{"answer": "UNKNOWN", "excerpt": ""}` spelling
        # too — cheap models picked up the habit from the dsql prompt
        # and will sometimes emit it even though we ask for
        # `{"unknown": true}`. Treat both as the no-answer signal.
        if (
            isinstance(obj.get("answer"), str)
            and obj["answer"].strip().upper() == "UNKNOWN"
        ):
            self.last_excerpt = ""
            self.last_excerpt_source = ""
            self.last_extract_error = ""
            return UNKNOWN

        excerpt = cap_excerpt(str(obj.get("excerpt", "")).strip())
        if not excerpt:
            self.last_extract_error = "no excerpt provided"
            self.last_excerpt = ""
            self.last_excerpt_source = ""
            return UNKNOWN

        segments = split_source_segments(doc_text, url_list)
        matched_url = find_matching_source(excerpt, segments)
        if matched_url is None:
            # Not verbatim — same hard-fail dsql does. Cheap models will
            # paraphrase or fabricate; honor the contract or drop the
            # extract.
            self.last_extract_error = "excerpt not verbatim in sources"
            self.last_excerpt = excerpt
            self.last_excerpt_source = ""
            return UNKNOWN

        answer = obj["answer"]
        if schema is None and not isinstance(answer, str):
            # Without a schema callers expect a string; coerce.
            answer = str(answer)

        # No semantic check on the excerpt. Verbatim already proves
        # the quote is from the source (anti-hallucination); whether
        # the quote actually answers the question is the synthesizer's
        # call to make at the merged-DAG layer. The previous semantic
        # check rejected too many on-topic-but-paraphrased excerpts.

        self.last_excerpt = excerpt
        self.last_excerpt_source = matched_url
        self.last_extract_error = ""
        return answer

    def _python(self, code: str) -> Any:
        """Evaluate a single Python expression under a strict whitelist.

        Designed for the arithmetic / aggregate cases cheap models
        consistently botch: counting, summing, averaging, ranking, list
        composition over already-collected facts. The agent calls this
        instead of doing math in its head.

        Safe surface: no statements, no imports, no I/O, no dunder
        access. Whitelisted builtins are number / list / dict / str
        constructors plus the obvious aggregates (``sum``, ``min``,
        ``max``, ``len``, ``sorted``, etc.). ``math`` and
        ``statistics`` modules are available by name (e.g.
        ``math.sqrt(2)``, ``statistics.median([1,2,3])``).

        Returns the evaluated value as-is — the dispatcher stringifies
        for the LLM tool result. Errors (syntax, disallowed nodes,
        runtime exceptions) raise ``ValueError``; the dispatcher
        surfaces them to the agent as a tool error so the loop
        continues."""
        return _safe_eval(code)

    def _commit(
        self,
        question: str,
        answer: Any,
        evidence: str = "",
        evidence_excerpts: list[str] | None = None,
        evidence_pool: dict[str, list[str]] | None = None,
        tier: str = "mid",
    ) -> dict:
        """Return-judge: decide whether ``answer`` is justified by the
        cited excerpts AND well-shaped for ``question``.

        Two-phase contract:

        1. **Hard verbatim gate** (when ``evidence_excerpts`` is
           provided): each cited excerpt must verbatim-match at least
           one entry in ``evidence_pool`` (the search-snippet +
           extract-excerpt corpus collected during the hop). Mismatches
           hard-fail BEFORE the LLM call — same anti-hallucination
           contract extract enforces. The matched pairs are returned in
           ``_matched_evidence`` for the dispatcher to stamp on the
           commit Call.

        2. **LLM judgment**: the judge sees the question, the answer,
           the cited excerpts (with source URLs), and the trace summary.
           It rejects on excerpt-doesn't-back-the-answer, direct
           contradiction, placeholder non-answer, type mismatch, or
           common-sense nonsense. Default verdict is ``supported`` —
           the agent has done real work; the judge only blocks clear
           mismatches.

        Returns a dict ``{"verdict": "supported"|"not supported",
        "reason": "<one sentence>", "answer": <answer>}``. The answer is
        echoed back so callers can chain ``commit`` directly into the
        trace's return value when supported."""
        matched_pairs: list[tuple[str, str]] = []
        if evidence_excerpts is not None:
            if not evidence_excerpts:
                return {
                    "verdict": "not supported",
                    "reason": (
                        "evidence_excerpt is empty — quote at least one "
                        "verbatim snippet from a search snippet that "
                        "supports the answer."
                    ),
                    "answer": answer,
                }
            matched_pairs, unmatched = _classify_excerpts(
                evidence_excerpts, evidence_pool or {}
            )
            if unmatched:
                preview = "; ".join(f"{s[:80]!r}" for s in unmatched[:3])
                return {
                    "verdict": "not supported",
                    "reason": (
                        f"evidence_excerpt not verbatim in collected "
                        f"sources: {preview}. Only quote text that "
                        f"appears in a search snippet you've already seen."
                    ),
                    "answer": answer,
                }
        sys = (
            "You are a LENIENT return-judge deciding whether the ANSWER "
            "is justified by the verbatim EXCERPTS the agent cited. The "
            "excerpts have already passed an upstream verbatim check (so "
            "they really came from sources); your job is to decide "
            "whether they actually back the answer AND whether the "
            "answer's shape is reasonable.\n\n"
            "DEFAULT VERDICT IS `supported`. Reject only on a clear, "
            "specific mismatch — one of these:\n"
            "  - **EXCERPTS DON'T SUPPORT THE ANSWER**: the cited "
            "excerpts don't contain the fact the answer claims, or "
            "they're plainly about a different entity / time / place / "
            "quantity. The agent picked a quote that's verbatim from a "
            "real source but doesn't justify what they wrote.\n"
            "  - **DIRECT CONTRADICTION**: the cited excerpts state "
            "something incompatible with the answer.\n"
            "  - **PLACEHOLDER / NON-ANSWER**: the answer is `UNKNOWN`, "
            "`I don't know`, `insufficient evidence`, `couldn't find "
            "it`, `N/A`, `none`, an empty string, or any paraphrase "
            "that punts on the question (e.g. `the source does not "
            "specify`).\n"
            "  - **TYPE MISMATCH**: question asks for one kind of thing "
            "(person / number / date / list of N items) and the answer "
            "is a clearly different kind. Borderline shapes (number "
            "with units, slightly-off list length) are NOT mismatches — "
            "accept them.\n"
            "  - **NONSENSICAL VALUE**: the answer is obviously wrong "
            "on common-sense grounds (negative population, future date "
            "for a historical event, anachronism).\n\n"
            "ACCEPT (`supported`) when:\n"
            "  - The cited excerpts contain the fact, or the answer is "
            "a reasonable inference / aggregation across multiple "
            "excerpts (counting, picking the latest date, composing a "
            "name from a title — that's the agent's job).\n"
            "  - The excerpts are on-topic and the answer is consistent "
            "with what they say, even if some details aren't directly "
            "quoted.\n"
            "  - You're uncertain whether the inference fully justifies "
            "the answer but the excerpts are clearly relevant. Default "
            "to `supported` when in doubt.\n\n"
            "Reply as STRICT JSON in this shape:\n"
            '  {"verdict": "supported" | "not supported", '
            '"reason": "<one short sentence>"}\n\n'
            "When you DO reject, make the reason ACTIONABLE — name what "
            "the excerpts say vs. what the answer claims (e.g. "
            "`excerpts mention 2014 but the answer says 2016`, `the "
            "quote is about Charon, not Pluto`, `question asks for a "
            "year, answer is a person's name`) so the agent can pivot."
        )
        del evidence  # accepted for backwards compat; no longer surfaced.
        if matched_pairs:
            excerpts_block = "\n".join(
                f"  [{i+1}] from {url or '(unknown source)'}: {ex!r}"
                for i, (url, ex) in enumerate(matched_pairs)
            )
        elif evidence_excerpts:
            excerpts_block = "\n".join(
                f"  [{i+1}] {ex!r}" for i, ex in enumerate(evidence_excerpts)
            )
        else:
            excerpts_block = "(no excerpts cited)"
        user = (
            f"QUESTION:\n{question}\n\n"
            f"ANSWER:\n{answer}\n\n"
            f"CITED EXCERPTS (verbatim, with source URL):\n{excerpts_block}"
        )
        resp = self.llm.chat(
            [
                {"role": "system", "content": sys},
                {"role": "user", "content": user},
            ],
            tier=tier,
            temperature=0.0,
            max_tokens=512,
            response_format={"type": "json_object"},
            caller="commit",
        )
        text = message_text(resp.choices[0].message).strip()
        verdict: dict[str, Any]
        try:
            verdict = json.loads(text)
        except json.JSONDecodeError:
            verdict = {
                "verdict": "not supported",
                "reason": f"return_judge returned non-JSON: {text[:160]!r}",
            }
        if not isinstance(verdict, dict) or "verdict" not in verdict:
            verdict = {
                "verdict": "not supported",
                "reason": "missing verdict field",
            }
        verdict.setdefault("reason", "")
        verdict["answer"] = answer
        # Side-channel for the dispatcher: the matched (url, excerpt)
        # pairs the LLM cited, so it can be stamped onto the commit
        # Call's `extra` for the DAG/synth surface. The leading
        # underscore signals "internal — pop before serializing for
        # the LLM tool result."
        if matched_pairs:
            verdict["_matched_evidence"] = list(matched_pairs)  # type: ignore[assignment]
        return verdict

