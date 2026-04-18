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
from ds.agents.sundae.core.prompts import ASK_URL_SYSTEM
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
    "for SPAs.",
    scope="retrieval",
)
def ask_url(
    url: str,
    question: str,
    render_js: bool = False,
    max_fetch_chars: int = _DEFAULT_FETCH_CHARS,
    _router: Any = None,
    _model: str = "",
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

    system = ASK_URL_SYSTEM
    user = (
        f"URL: {url}\n\n"
        f"QUESTION: {question}\n\n"
        f"DOCUMENT (truncated at {len(body)} chars):\n\n{body}"
    )

    model_id = _model or "auto"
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
