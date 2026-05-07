"""Traced primitives the proposers call as ReAct tools.

The set is deliberately small — fewer tools = better tool-selection by
cheap models. Every primitive is wrapped with ``@traced`` so the proposer
trace records each call with arguments, result, and lineage.

External I/O (search, fetch) is delegated to providers borrowed from the
dsql agent so the two agents share the same retrieval surface and any
shared cache. The LLM-backed primitives (``rewrite_query``, ``extract``,
``judge``) take an :class:`LLMClient` so callers can swap models per
tier.
"""

from __future__ import annotations

import json
import re
from collections import Counter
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


# ── BM25-ish rerank (no LLM) ──────────────────────────────────────────────


_TOKEN = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text or "")]


def _bm25_score(doc_tokens: list[str], q_tokens: list[str]) -> float:
    """A tiny BM25-ish score. Good enough for reordering 10-30 search hits;
    avoids dragging in rank-bm25 just for the rerank primitive."""
    if not doc_tokens or not q_tokens:
        return 0.0
    counts = Counter(doc_tokens)
    dl = len(doc_tokens)
    score = 0.0
    k1, b, avgdl = 1.5, 0.75, 100.0
    for q in q_tokens:
        f = counts.get(q, 0)
        if f == 0:
            continue
        denom = f + k1 * (1 - b + b * dl / avgdl)
        score += (f * (k1 + 1)) / denom
    return score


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
    extract_max_chars_per_source: int = 8_000
    # Post-verbatim semantic check — mirrors dsql's `sem_extract` second
    # judge call. After the verbatim check passes, ask a mid-tier judge
    # whether the verbatim quote actually answers the question (catches
    # off-topic verbatim quotes that pass the substring check but don't
    # support the answer). Costs one extra mid-tier LLM call per
    # successful extract; set to False to disable when cost matters
    # more than that class of false positive.
    extract_semantic_check: bool = True
    # Tier the post-verbatim judge runs on. Mid by default — this is
    # the same tier the cluster reconciler uses, so cost characteristics
    # are predictable.
    extract_judge_tier: str = "mid"

    def bind(self, budget: Any | None = None) -> "BoundPrimitives":
        return BoundPrimitives(
            llm=self.llm,
            search_provider=self.search_provider,
            fetcher=self.fetcher,
            fetch_max_chars=self.fetch_max_chars,
            extract_max_chars_per_source=self.extract_max_chars_per_source,
            extract_semantic_check=self.extract_semantic_check,
            extract_judge_tier=self.extract_judge_tier,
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
    extract_semantic_check: bool = True
    extract_judge_tier: str = "mid"
    budget: Any = None

    def __post_init__(self) -> None:
        # Wrap each user-callable method with the trace recorder. We do
        # this here (not at class scope) because lineage is per-instance
        # — a class-level decorator would share the trace ID across all
        # bound primitives in the process.
        self.search = _named(traced(self._search), "search")
        self.rerank = _named(traced(self._rerank), "rerank")
        self.rewrite_query = _named(traced(self._rewrite_query), "rewrite_query")
        self.fetch = _named(traced(self._fetch), "fetch")
        self.extract = _named(traced(self._extract), "extract")
        self.judge = _named(traced(self._judge), "judge")
        self.commit = _named(traced(self._commit), "commit")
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

    def _rerank(self, results: list[dict], query: str, k: int = 3) -> list[dict]:
        """BM25-style reorder. NOT an LLM call — cheap by design."""
        if not results:
            return []
        q_tokens = _tokenize(query)
        scored = [
            (
                _bm25_score(
                    _tokenize(f"{r.get('title', '')} {r.get('snippet', '')}"),
                    q_tokens,
                ),
                r,
            )
            for r in results
        ]
        scored.sort(key=lambda p: p[0], reverse=True)
        return [r for _, r in scored[:k]]

    def _rewrite_query(self, question: str, n: int = 3) -> list[str]:
        """Small LLM call: returns up to n search-optimized phrasings."""
        prompt = (
            "Rewrite the following question into "
            f"{n} short search-engine queries that would surface "
            "authoritative sources. Return one query per line, no "
            "numbering, no commentary.\n\n"
            f"QUESTION: {question}"
        )
        resp = self.llm.chat(
            [{"role": "user", "content": prompt}],
            tier="cheap",
            temperature=0.3,
            max_tokens=256,
            caller="rewrite_query",
        )
        text = message_text(resp.choices[0].message)
        out = [line.strip(" -*\t") for line in text.splitlines() if line.strip()]
        return out[:n] or [question]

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
            "answer is a list (e.g. \"the three songs\"), the list goes "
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
            'list of `{answer, excerpt}` items)? If wrong, fix it.\n'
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

        # Post-verbatim semantic check — port of dsql's `sem_extract`
        # second judge call (`dsql/primitives.py:1043-1076`). Verbatim
        # passing only confirms "this quote is in the source"; it does
        # NOT confirm "this quote answers the question". A model can
        # quote a verbatim heading or sidebar that mentions the entity
        # but doesn't contain the asked-for attribute. The judge call
        # catches that. Costs one mid-tier LLM call per successful
        # extract; toggle off via `PrimitiveSet(extract_semantic_check=
        # False)` when cost matters more.
        if self.extract_semantic_check:
            claim = f"Q: {prompt}\nA: {answer}"
            verdict = self._judge(claim, excerpt, tier=self.extract_judge_tier)
            if verdict.get("verdict", "").strip().lower() == "not supported":
                reason = (verdict.get("reason") or "off-topic excerpt").strip()
                self.last_extract_error = f"semantic check failed: {reason}"
                self.last_excerpt = excerpt
                self.last_excerpt_source = matched_url
                return UNKNOWN

        self.last_excerpt = excerpt
        self.last_excerpt_source = matched_url
        self.last_extract_error = ""
        return answer

    def _commit(
        self,
        question: str,
        answer: Any,
        evidence: str = "",
        tier: str = "mid",
    ) -> dict:
        """Return-judge: decide whether ``answer`` satisfies ``question``
        given the supporting ``evidence``.

        Same shape as dsql's ``return_judge``: a structured verdict that
        either accepts or rejects, with an actionable one-sentence reason
        when it rejects. The proposer calls this when it's ready to
        return — if the verdict is ``not supported``, the proposer keeps
        going with the rejection reason in its context.

        Returns a dict ``{"verdict": "supported"|"not supported",
        "reason": "<one sentence>", "answer": <answer>}``. The answer is
        echoed back so callers can chain ``commit`` directly into the
        trace's return value when supported."""
        sys = (
            "You are a LENIENT return-judge deciding whether the ANSWER "
            "satisfies the QUESTION given the EVIDENCE. The EVIDENCE is "
            "the trace of tool calls the research agent made — search "
            "queries, fetched URLs, and extracted facts (each with a "
            "verbatim excerpt from a source).\n\n"
            "DEFAULT VERDICT IS `supported`. The agent has done real "
            "work to get here; reject only when there's a clear, "
            "specific reason — one of these:\n"
            "  - **TYPE MISMATCH**: the question asks for one kind of "
            "thing (a person, number, date, list of N items) and the "
            "answer is a clearly different kind (e.g. asks for a city, "
            "answer is a country). Borderline shapes (number-with-units "
            "vs number, slightly-off list length) are NOT type "
            "mismatches — accept them.\n"
            "  - **WRONG ENTITY / OFF-TARGET TRACE**: the evidence "
            "trace is plainly about a different subject than the "
            "question (the agent searched for / extracted from "
            "something unrelated).\n"
            "  - **DIRECT CONTRADICTION**: the evidence directly "
            "contradicts the answer.\n\n"
            "ACCEPT (`supported`) when:\n"
            "  - The evidence trace is on-topic and the answer is "
            "consistent with what was extracted, even if some details "
            "aren't fully verified.\n"
            "  - The agent had to make a reasonable inference to "
            "compose the answer from multiple extracts — that's the "
            "agent's job, not a reason to reject.\n"
            "  - Some hops returned UNKNOWN but enough useful evidence "
            "remains to support the answer.\n"
            "  - You're uncertain. Default to `supported` when in doubt.\n\n"
            "Reply as STRICT JSON in this shape:\n"
            '  {"verdict": "supported" | "not supported", '
            '"reason": "<one short sentence>"}\n\n'
            "When you DO reject, make the reason ACTIONABLE: name what "
            "is wrong (e.g. `the search targeted X but the answer is "
            "about Y`, `the year doesn't match`) so the agent can "
            "pivot. Don't reject just because the evidence is thin — "
            "reject only when it's clearly wrong."
        )
        evidence_block = evidence.strip() or "(no evidence trace provided)"
        user = (
            f"QUESTION:\n{question}\n\n"
            f"ANSWER:\n{answer}\n\n"
            f"EVIDENCE:\n{evidence_block}"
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
        try:
            verdict = json.loads(text)
        except json.JSONDecodeError:
            verdict = {
                "verdict": "not supported",
                "reason": f"return_judge returned non-JSON: {text[:160]!r}",
            }
        if not isinstance(verdict, dict) or "verdict" not in verdict:
            verdict = {"verdict": "not supported", "reason": "missing verdict field"}
        verdict.setdefault("reason", "")
        verdict["answer"] = answer
        return verdict

    def _judge(
        self,
        claim: str,
        evidence: Sources | str,
        tier: str = "mid",
    ) -> dict:
        """Verdict on whether the evidence supports the claim.

        Tuned to be **lenient** by default — this runs on every successful
        extract (one mid-tier call per extract) so false rejections are
        expensive both in dollars and in proposer churn (rejected extract
        → pivot → re-fetch → re-extract). Keep the bar low: reject only
        on clear mismatches (off-topic, wrong entity, contradicted),
        accept reasonable inferences and partial support."""
        ev_text = (
            evidence.joined(max_chars_each=self.extract_max_chars_per_source)
            if isinstance(evidence, Sources)
            else evidence
        )
        sys = (
            "You are a LENIENT judge deciding whether the CLAIM is "
            "supported by the EVIDENCE. The CLAIM is shaped as `Q: <question>"
            "\\nA: <answer>`; the EVIDENCE is a verbatim quote from a source.\n\n"
            "DEFAULT VERDICT IS `supported`. Reject (`not supported`) ONLY when "
            "you can name a clear, specific reason — one of these:\n"
            "  - The evidence is about a DIFFERENT ENTITY than the question "
            "asks about (e.g. the question is about Pluto but the quote is "
            "about Mars).\n"
            "  - The evidence DIRECTLY CONTRADICTS the answer (e.g. quote "
            "says \"discovered in 1929\" but answer says \"1930\").\n"
            "  - The evidence is so off-topic that no reasonable reader could "
            "derive the answer from it (e.g. quote is page navigation chrome "
            "with no facts).\n\n"
            "ACCEPT (`supported`) when:\n"
            "  - The evidence directly states the answer (literal support).\n"
            "  - The evidence implies or partially supports the answer through "
            "reasonable inference (the answer doesn't need to be word-for-word "
            "in the quote).\n"
            "  - The evidence covers the right entity and isn't contradicted, "
            "even if some details aren't in the quote (the quote was clipped "
            "for brevity; missing context is normal).\n"
            "  - You're uncertain. Default to `supported` when in doubt.\n\n"
            "Reply as JSON: "
            '{"verdict": "supported" | "not supported", '
            '"reason": "<one short sentence>"}'
        )
        user = f"CLAIM: {claim}\n\nEVIDENCE:\n{ev_text}"
        resp = self.llm.chat(
            [
                {"role": "system", "content": sys},
                {"role": "user", "content": user},
            ],
            tier=tier,
            temperature=0.0,
            max_tokens=256,
            response_format={"type": "json_object"},
            caller="judge",
        )
        text = message_text(resp.choices[0].message).strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Conservative fail-safe: when the judge gives us garbage we
            # default to `supported` — false rejections are more costly
            # than false acceptances given how often this fires. The
            # verbatim check already passed at this point, so the excerpt
            # IS in the source; the worst case is letting through a
            # tangentially-supported answer.
            return {"verdict": "supported", "reason": "judge returned non-JSON; defaulting to supported"}
