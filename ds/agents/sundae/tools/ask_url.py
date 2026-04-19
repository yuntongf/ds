"""``ask_url`` — one-shot sub-agent that reads a URL and answers a question.

Fetches the URL in isolation, passes its content to a focused LLM call
alongside the user's question, returns ONLY the answer. The document
itself never enters the caller's context — only the distilled answer.

This is the "summarization-as-a-tool" pattern: the sub-agent burns
tokens reading; the caller only pays for the short answer.
"""

from __future__ import annotations

from typing import Any

from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.core.tool import tool
from ds.agents.sundae.tools._fetch_utils import fetch_text


_DEFAULT_FETCH_CHARS = 120_000  # what we hand to the sub-LLM
_MAX_ANSWER_TOKENS = 512


def _fetch_body(url: str, render_js: bool, max_chars: int) -> tuple[str, str]:
    """Return (body, source_tag). Tries Firecrawl render first when asked;
    otherwise ``fetch_text`` (which handles PDF and HTML)."""
    if render_js:
        try:
            from ds.agents.sundae.tools.fetch_js import _get_client  # lazy

            client = _get_client()
            doc = client.scrape(
                url, formats=["markdown"], only_main_content=True, timeout=60000
            )
            md = (getattr(doc, "markdown", None) or "").strip()
            if md:
                return md[:max_chars], "firecrawl"
        except Exception:  # noqa: BLE001
            pass  # fall through to plain fetch

    text = fetch_text(url, max_chars=max_chars)
    return text or "", "http"


@tool(
    "Read a URL in a SEPARATE context and return only the answer to a "
    "specific question. The full document never enters your context — "
    "only the distilled answer. Use this to extract one fact from a "
    "long report without paying for the whole thing. Set render_js=true "
    "for SPAs."
)
def ask_url(
    url: str,
    question: str,
    render_js: bool = False,
    max_fetch_chars: int = _DEFAULT_FETCH_CHARS,
    _router: Any = None,
    _model: str = "",
    _subagent_model: str = "",
    _cost_tracker: Any = None,
) -> str:
    """url: Absolute URL (http/https) to read
    question: The specific thing you want to know from this page
    render_js: Use a headless browser to render JS before reading (default false)
    max_fetch_chars: Cap on chars of document fed to the sub-LLM (default 120000)
    """
    if _router is None:
        return "Error: router not wired."
    if not url or not question:
        return "Error: 'url' and 'question' are required."
    try:
        cap = int(max_fetch_chars) if max_fetch_chars else _DEFAULT_FETCH_CHARS
    except (TypeError, ValueError):
        cap = _DEFAULT_FETCH_CHARS
    cap = max(5000, min(cap, 400_000))

    body, source = _fetch_body(url, bool(render_js), cap)
    if not body:
        return f"Empty response from {url}."
    if body.startswith("[fetch_error]"):
        return body

    bus.emit(
        Event(
            "ask_url.fetch",
            {"url": url, "source": source, "bytes": len(body), "q": question[:80]},
        )
    )

    system = (
        "You are a research sub-agent. Answer the user's question using ONLY "
        "the document below.\n\n"
        "RULES\n"
        "- If the document does not contain the answer, reply 'not found' "
        "and say what you checked. Don't speculate. Don't guess shapes that "
        "fit the question.\n"
        "- Be terse. Quote exact values / phrases. No preamble.\n\n"
        "SUSPICIOUS-OUTPUT SELF-CHECK (run before returning numbers):\n"
        "1. Are the values you're about to report suspiciously IDENTICAL "
        "across fields? That is almost always hallucination from a page "
        "that didn't contain them. Prefer 'not found'.\n"
        "2. Does your output FORMAT match what the DOCUMENT actually "
        "contained, or just what the question asks for? If you can't "
        "point to the literal substring in the document text, return "
        "'not found'.\n"
        "3. Did the fetched text contain the LITERAL number string "
        "you're reporting? If not — especially if the page looks like a "
        "React/SPA skeleton — return 'not found with the source as "
        "fetched; page may be JS-rendered, retry with render_js=true'.\n"
        "Silent confabulation is worse than 'not found'."
    )
    user = (
        f"URL: {url}\n\n"
        f"QUESTION: {question}\n\n"
        f"DOCUMENT (truncated at {len(body)} chars):\n\n{body}"
    )

    # Prefer the sub-agent model when one is configured; this is
    # exactly the kind of single-page Q&A call the sub-agent override
    # is meant for.
    model_id = _subagent_model or _model or "auto"
    try:
        resp = _router.completion(
            model=model_id,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            stream=False,
            max_tokens=_MAX_ANSWER_TOKENS,
            temperature=0.0,
            timeout=120,
        )
        answer = resp.choices[0].message.content or ""
    except Exception as e:  # noqa: BLE001
        return f"[ask_url_error] {type(e).__name__}: {e}"

    # Roll the sub-LLM spend up into the parent's cost tracker, and
    # surface it as an llm.call event so it shows on the terminal and
    # in events.jsonl alongside main-loop calls.
    if _cost_tracker is not None:
        try:
            info = _cost_tracker.record(resp, model_id)
            info["caller"] = "ask_url"
            bus.emit(Event("llm.call", info))
        except Exception:  # noqa: BLE001
            pass

    return answer.strip()
