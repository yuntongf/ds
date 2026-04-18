"""``extract_from_url`` — surgical extraction from HTML or PDF.

Fetches a URL and returns ONLY the matched bits, not the whole document.
This is the single highest-leverage tool for cutting context: instead
of a 50K-token PDF, get the 200 tokens that matter.

Accepts any combination of:
- ``regex``: Python regex applied to the full page text (or each CSS
  match when ``css`` is also set). Returns matches with surrounding
  context.
- ``css``:   a CSS selector (BeautifulSoup), returns the text content
  of matching nodes.
- ``section``: a heading label; returns text under the first matching
  ``<h1>..<h6>`` (HTML) or the first paragraph starting with that
  label (PDF).
- no filter: returns the first ``max_chars`` of the cleaned text.

PDF support is lazy: requires ``pypdf`` (``pip install pypdf``). Falls
back to plain HTML behaviour if the URL clearly isn't a PDF.
"""

from __future__ import annotations

import json
import re
from typing import Any

from ds.agents.sundae.core.tool import tool


@tool(
    "Fetch a URL and surgically extract only the parts that matter — "
    "by regex, CSS selector, or section heading. Supports HTML and "
    "PDF. Returns the matches (plus a few lines of context) instead of "
    "the whole document. Use this whenever you want a specific table "
    "row, paragraph, infobox field, or regex hit rather than the "
    "entire page. Dramatically cheaper than `read_url` for large docs.",
    scope="retrieval",
)
def extract_from_url(
    url: str,
    regex: str = "",
    css: str = "",
    section: str = "",
    max_matches: int = 20,
    context_chars: int = 200,
    max_chars: int = 20000,
) -> str:
    """url: Absolute URL (http/https); HTML or PDF
    regex: Python regex pattern; returns matches with surrounding context
    css: CSS selector; returns text of matching nodes (HTML only)
    section: Heading label; returns text under the first matching heading
    max_matches: Cap on number of matches returned (default 20)
    context_chars: Chars of context around each regex match (default 200)
    max_chars: Truncate final output to this many chars (default 20000)
    """
    if not url:
        return "Error: 'url' is required."

    raw = _raw_fetch(url)
    if not raw:
        return f"Empty response from {url}."
    if raw.startswith(b"[fetch_error]") if isinstance(raw, bytes) else raw.startswith("[fetch_error]"):
        return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw

    is_pdf = url.lower().endswith(".pdf") or _looks_like_pdf(raw)
    if is_pdf:
        text, soup = _pdf_to_text(raw), None
    else:
        text, soup = _html_to_text_and_soup(raw)

    # CSS selector path — HTML only.
    if css and soup is not None:
        nodes = soup.select(css)
        if not nodes:
            return f"0 CSS matches for '{css}' on {url}"
        snippets = []
        for node in nodes[:max_matches]:
            snippet = " ".join(node.get_text(" ", strip=True).split())
            snippets.append(snippet)
        return (
            f"{len(nodes)} CSS match(es) for '{css}' on {url} "
            f"(showing up to {max_matches}):\n"
            + json.dumps(snippets, indent=1)
        )[:max_chars]

    # Section heading path.
    if section:
        excerpt = _extract_section(soup, text, section)
        if not excerpt:
            return f"No section matching '{section}' on {url}"
        return (f"Section '{section}' on {url}:\n\n{excerpt}")[:max_chars]

    # Regex path.
    if regex:
        try:
            pat = re.compile(regex, re.IGNORECASE | re.DOTALL)
        except re.error as e:
            return f"Error: invalid regex: {e}"
        matches = list(pat.finditer(text))
        if not matches:
            return f"0 regex matches for /{regex}/ on {url}"
        out = []
        for m in matches[:max_matches]:
            start = max(0, m.start() - context_chars)
            end = min(len(text), m.end() + context_chars)
            prefix = "…" if start > 0 else ""
            suffix = "…" if end < len(text) else ""
            snippet = " ".join(text[start:end].split())
            out.append(f"{prefix}{snippet}{suffix}")
        header = (
            f"{len(matches)} regex match(es) for /{regex}/ on {url} "
            f"(showing up to {max_matches}):"
        )
        return (header + "\n\n" + "\n---\n".join(out))[:max_chars]

    # No filter — return cleaned text prefix.
    return (f"URL: {url}\nBytes: {len(text)}\n\n{text[:max_chars]}")


# ── Helpers ────────────────────────────────────────────────────────────


def _raw_fetch(url: str) -> bytes | str:
    """Bytes for PDFs, text for HTML. HttpFetcher returns cleaned text;
    we need raw bytes for PDFs, so do our own fetch for those."""
    from urllib.error import URLError
    from urllib.request import Request, urlopen

    from ds.agents.sundae.tools._fetch_utils import safe_url as _safe_url

    req = Request(
        _safe_url(url),
        headers={"User-Agent": "ds-bench/sundae (+research)"},
    )
    try:
        with urlopen(req, timeout=30) as resp:
            data = resp.read(5 * 1024 * 1024)  # 5 MB cap
            ctype = (resp.headers.get("Content-Type") or "").lower()
    except (URLError, TimeoutError, ValueError, OSError) as e:
        return f"[fetch_error] {type(e).__name__}: {e}"

    if "pdf" in ctype or url.lower().endswith(".pdf") or data[:4] == b"%PDF":
        return data  # raw bytes for PDF
    try:
        return data.decode("utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        return data


def _looks_like_pdf(raw: Any) -> bool:
    if isinstance(raw, bytes):
        return raw[:4] == b"%PDF"
    return False


def _pdf_to_text(data: bytes) -> str:
    try:
        from pypdf import PdfReader
        from io import BytesIO
    except ImportError:
        return (
            "[pdf_error] pypdf not installed — install with `pip install pypdf` "
            "or fetch the file with `download` then parse it in python_exec."
        )
    try:
        reader = PdfReader(BytesIO(data))
        parts = []
        for page in reader.pages:
            try:
                parts.append(page.extract_text() or "")
            except Exception:  # noqa: BLE001
                continue
        return "\n\n".join(parts)
    except Exception as e:  # noqa: BLE001
        return f"[pdf_error] {type(e).__name__}: {e}"


def _html_to_text_and_soup(raw: str | bytes) -> tuple[str, Any]:
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    try:
        from bs4 import BeautifulSoup  # type: ignore[import]

        soup = BeautifulSoup(raw, "html.parser")
        # Drop script/style
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = soup.get_text("\n", strip=True)
        return text, soup
    except ImportError:
        # bs4 missing — strip tags with a regex
        text = re.sub(r"<script[\s\S]*?</script>", " ", raw, flags=re.I)
        text = re.sub(r"<style[\s\S]*?</style>", " ", text, flags=re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text, None


def _extract_section(soup: Any, fulltext: str, label: str) -> str:
    """Return text under the first heading that contains ``label``."""
    label_low = label.lower().strip()
    if soup is not None:
        headings = soup.find_all(re.compile(r"^h[1-6]$"))
        for h in headings:
            if label_low in h.get_text(" ", strip=True).lower():
                parts: list[str] = []
                for sib in h.next_siblings:
                    # stop at the next heading of same/greater rank
                    if getattr(sib, "name", None) and re.match(r"^h[1-6]$", sib.name):
                        if int(sib.name[1]) <= int(h.name[1]):
                            break
                    txt = sib.get_text(" ", strip=True) if hasattr(sib, "get_text") else str(sib).strip()
                    if txt:
                        parts.append(txt)
                return "\n\n".join(parts)[:20000]

    # Fallback: plain-text paragraph starting with label.
    lines = fulltext.splitlines()
    for i, line in enumerate(lines):
        if label_low in line.lower():
            end = min(i + 80, len(lines))
            return "\n".join(lines[i:end])
    return ""
