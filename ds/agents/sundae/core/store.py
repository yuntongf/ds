"""Semantic store — typed, projectable working memory.

Replaces the unbounded conversation history with a structured data store
the LLM reads via a refreshed projection each turn. Tool outputs become
typed entries (claims, dead ends, shortcuts, eliminations, inferences,
open questions) via directives the LLM emits inline with its reasoning.

The loop projects the store + a sliding window of recent rounds into the
prompt. Older rounds drop out of the window; their information survives
only if it was absorbed into a typed entry.

Public surface:
- :class:`SemanticStore` — the data structure.
- :func:`project` — render the store as a markdown working-memory block.
- :func:`absorb` — parse directives from LLM text and write entries.
- :func:`parse_directives` — low-level parser (exposed for tests).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any


# ── Entry types ────────────────────────────────────────────────────────


@dataclass
class Candidate:
    """A named option being evaluated against the conditions."""

    name: str
    note: str = ""


@dataclass
class Condition:
    """A boolean predicate the question requires (e.g. 'C1: FB ≥ 20%')."""

    id: str
    description: str


@dataclass
class Claim:
    """A verified factual assertion with provenance.

    ``value`` is the structured short form (e.g. ``"31%"``, ``"4.08"``)
    that ends up inline in the candidate matrix. ``thesis`` is the
    natural-language form used for provenance. ``source`` / ``evidence``
    stay in the store but are NOT projected — they exist for structural
    verification, not for the LLM's next-action decision.
    """

    id: str
    thesis: str
    value: str = ""
    source: str = ""
    evidence: str = ""
    rule: str = ""
    confidence: float = 1.0
    temporal_scope: str = ""
    candidate: str = ""
    condition: str = ""
    parent_ids: list[str] = field(default_factory=list)


@dataclass
class DeadEnd:
    """A strategy that failed — prevents retry."""

    domain: str
    tool: str = ""
    reason: str = ""
    attempts: int = 1


@dataclass
class Shortcut:
    """A discovered URL pattern or data shape that works.

    ``extraction`` is a human-readable hint the LLM emits when declaring
    the shortcut (e.g. ``"regex r'(\\d+)\\s*SCORE'"``). ``extraction_code``
    holds the actual runnable ``def extract(path) -> dict`` once
    bootstrapped — populated by ``batch_ask`` after a successful probe.
    """

    pattern: str
    yields: list[str] = field(default_factory=list)
    extraction: str = ""
    verified_on: list[str] = field(default_factory=list)
    extraction_code: str = ""


@dataclass
class OpenQuestion:
    """A cell in the candidate matrix that needs filling."""

    id: str
    question: str
    candidate: str = ""
    condition: str = ""
    attempts: int = 0
    priority: float = 0.5
    suggested_tool: str = ""
    status: str = "open"  # "open" | "resolved"


@dataclass
class Inference:
    """A derived conclusion from combining claims."""

    id: str
    thesis: str
    rule: str = ""
    parent_ids: list[str] = field(default_factory=list)
    result: str = ""
    candidate: str = ""
    condition: str = ""


@dataclass
class Elimination:
    """A candidate ruled out for a specific condition."""

    candidate: str
    condition: str = ""
    reason: str = ""
    evidence_id: str = ""


# ── Store ──────────────────────────────────────────────────────────────


@dataclass
class SemanticStore:
    """Structured working memory for one ``answer()`` turn.

    The store is the source of truth between LLM turns. The conversation
    sliding window holds the last few raw exchanges; everything older
    survives only as typed entries here.
    """

    candidates: list[Candidate] = field(default_factory=list)
    conditions: list[Condition] = field(default_factory=list)
    claims: list[Claim] = field(default_factory=list)
    dead_ends: list[DeadEnd] = field(default_factory=list)
    shortcuts: list[Shortcut] = field(default_factory=list)
    open_questions: list[OpenQuestion] = field(default_factory=list)
    inferences: list[Inference] = field(default_factory=list)
    eliminations: list[Elimination] = field(default_factory=list)

    _next_id: dict[str, int] = field(default_factory=dict)

    def next_id(self, prefix: str) -> str:
        n = self._next_id.get(prefix, 0) + 1
        self._next_id[prefix] = n
        return f"{prefix}_{n:03d}"

    def get_candidate(self, name: str) -> Candidate | None:
        nm = (name or "").strip().lower()
        for c in self.candidates:
            if c.name.lower() == nm:
                return c
        return None

    def get_condition(self, cid: str) -> Condition | None:
        cid = (cid or "").strip()
        for c in self.conditions:
            if c.id == cid:
                return c
        return None

    def find_shortcut(self, url_template: str) -> Shortcut | None:
        """Return a stored shortcut whose pattern matches ``url_template``.

        Matching is shape-based: protocol stripped, ``{...}`` placeholders
        and digit runs collapsed to ``*``. Lets a SHORTCUT recorded as
        ``ocindex.net/.../profile_{country}_{year}.pdf`` match a call to
        ``https://ocindex.net/.../profile_{c}_2023.pdf``.
        """
        target = _shape_signature(url_template)
        if not target:
            return None
        for sc in self.shortcuts:
            if _shape_signature(sc.pattern) == target:
                return sc
        return None

    def find_shortcut_for_url(self, url: str) -> Shortcut | None:
        """Find a shortcut whose pattern matches a fully-substituted URL.

        Used by ``fetch`` when the agent calls it with one concrete
        URL (e.g. ``ocindex.net/.../profile_australia_2023.pdf``).
        Treats ``{...}`` placeholders in the stored pattern as
        wildcards. Falls back to shape matching for patterns without
        placeholders.
        """
        if not url:
            return None
        for sc in self.shortcuts:
            if _pattern_matches_url(sc.pattern, url):
                return sc
        return None

    def find_shortcut_by_domain(self, url_template: str) -> Shortcut | None:
        """Return a working shortcut on the same domain, if any.

        Used by ``batch_ask`` to reroute a speculative URL template to a
        proven one — e.g. when the LLM calls
        ``ocindex.net/country/{c}`` but the store already has working
        code for ``ocindex.net/.../profile_{c}_2023.pdf``.

        Filters to shortcuts that:
        - share the same registrable domain;
        - have ``extraction_code`` (proven to work);
        - have a ``{c}`` placeholder in the pattern (callable as a
          ``batch_ask`` template);
        - don't already match the input pattern (would be a no-op).

        Picks the one with the most ``verified_on`` candidates as a
        rough proxy for confidence.
        """
        domain = _domain_of(url_template)
        if not domain:
            return None
        input_sig = _shape_signature(url_template)
        candidates = [
            sc
            for sc in self.shortcuts
            if _domain_of(sc.pattern) == domain
            and sc.extraction_code
            and "{c}" in sc.pattern
            and _shape_signature(sc.pattern) != input_sig
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda sc: len(sc.verified_on), reverse=True)
        return candidates[0]

    def is_eliminated(self, candidate: str, condition: str = "") -> bool:
        nm = (candidate or "").strip().lower()
        for e in self.eliminations:
            if e.candidate.lower() != nm:
                continue
            if not condition or e.condition == condition:
                return True
        return False

    def cell_status(self, candidate: str, condition: str) -> str:
        """Return ✓ / ✗ / ? for a (candidate, condition) cell."""
        nm = (candidate or "").strip().lower()
        # Eliminations dominate.
        for e in self.eliminations:
            if e.candidate.lower() == nm and e.condition == condition:
                return "✗"
        # Inferences with a passing/failing result.
        for i in self.inferences:
            if i.candidate.lower() != nm or i.condition != condition:
                continue
            r = (i.result or "").upper()
            if "PASS" in r or r.startswith("✓"):
                return "✓"
            if "FAIL" in r or r.startswith("✗"):
                return "✗"
        # Bare claim against this condition counts as resolved.
        for c in self.claims:
            if c.candidate.lower() == nm and c.condition == condition:
                return "✓"
        return "?"

    def cell_evidence(self, candidate: str, condition: str) -> str:
        """Pick a short evidence pointer for a cell (id of supporting entry)."""
        nm = (candidate or "").strip().lower()
        for e in self.eliminations:
            if e.candidate.lower() == nm and e.condition == condition:
                return e.evidence_id or "elim"
        for i in self.inferences:
            if i.candidate.lower() == nm and i.condition == condition:
                return i.id
        for c in self.claims:
            if c.candidate.lower() == nm and c.condition == condition:
                return c.id
        return ""


# ── Directive parsing ──────────────────────────────────────────────────


# ── Shortcut shape matching ────────────────────────────────────────────


def _domain_of(url_or_pattern: str) -> str:
    """Extract the bare hostname from a URL or template. Lower-cased,
    leading ``www.`` stripped. Returns ``""`` on garbage input."""
    if not url_or_pattern:
        return ""
    s = url_or_pattern.strip()
    s = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", "", s)
    s = s.split("/", 1)[0]
    s = s.split("?", 1)[0].split("#", 1)[0]
    s = s.lower()
    if s.startswith("www."):
        s = s[4:]
    return s


def _pattern_matches_url(pattern: str, url: str) -> bool:
    """Treat ``{...}`` placeholders in pattern as wildcards (one URL
    segment each), match against a literal URL.

    Both sides are protocol-stripped and digit-tolerant: a 4-digit run
    in the URL is accepted where the pattern has either a placeholder
    or a different 4-digit run (so a shortcut from year 2023 also
    matches the same URL with 2021)."""
    if not pattern or not url:
        return False
    p = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", "", pattern.strip()).lower()
    u = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", "", url.strip()).lower()
    if p.startswith("www."):
        p = p[4:]
    if u.startswith("www."):
        u = u[4:]

    # Build a regex from the pattern: split on placeholders, escape
    # literal chunks, join with a single-segment wildcard.
    parts = re.split(r"\{[^}]*\}", p)
    if len(parts) == 1:
        regex_src = re.escape(p)
    else:
        regex_src = "[^/?#]+".join(re.escape(part) for part in parts)
    # Loosen multi-digit literal runs in the pattern to accept any
    # 2+-digit run in the URL (year-tolerant matching).
    regex_src = re.sub(r"(?:\\d){2,}|(\d{2,})", r"\\d+", regex_src)
    try:
        return re.fullmatch(regex_src, u) is not None
    except re.error:
        return False


def _shape_signature(url_or_pattern: str) -> str:
    """Reduce a URL or template to a structural fingerprint.

    Collapses everything candidate-specific (``{placeholders}`` and
    digit runs of length >= 2) to ``*`` so two URLs sharing the same
    domain + path skeleton match. Strips protocol, fragments, and
    trailing slashes.
    """
    if not url_or_pattern:
        return ""
    s = url_or_pattern.strip()
    s = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://", "", s)
    s = s.split("#", 1)[0]
    s = s.lower()
    # Drop leading www.
    if s.startswith("www."):
        s = s[4:]
    # Placeholders → wildcard
    s = re.sub(r"\{[^}]*\}", "*", s)
    # Multi-digit runs (years, ids) → wildcard
    s = re.sub(r"\d{2,}", "*", s)
    # Collapse repeated wildcards
    s = re.sub(r"\*+", "*", s)
    return s.rstrip("/")


_DIRECTIVE_TYPES = (
    "CLAIM",
    "DEAD_END",
    "SHORTCUT",
    "ELIMINATE",
    "INFER",
    "OPEN_QUESTION",
    "CANDIDATE",
    "CONDITION",
)

_DIRECTIVE_RE = re.compile(
    r"\b(" + "|".join(_DIRECTIVE_TYPES) + r")\s*:\s*\{",
)


def _find_matching_brace(text: str, start: int) -> int:
    """Return the index of the brace matching ``text[start] == '{'``.

    String-aware: braces inside JSON strings don't change depth.
    Returns -1 if no match.
    """
    depth = 0
    in_str = False
    escape = False
    for i in range(start, len(text)):
        c = text[i]
        if escape:
            escape = False
            continue
        if in_str:
            if c == "\\":
                escape = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
    return -1


def strip_directives(text: str) -> str:
    """Remove ``TYPE: {json}`` directive blocks from text.

    Used on the final assistant message so users don't see the LLM's
    internal store-write directives in their answer. Whitespace-only
    lines left behind are collapsed.
    """
    if not text:
        return text
    pieces: list[str] = []
    pos = 0
    while pos < len(text):
        m = _DIRECTIVE_RE.search(text, pos)
        if not m:
            pieces.append(text[pos:])
            break
        pieces.append(text[pos : m.start()])
        brace_start = m.end() - 1
        brace_end = _find_matching_brace(text, brace_start)
        if brace_end == -1:
            pieces.append(text[m.start():])
            break
        pos = brace_end + 1
    cleaned = "".join(pieces)
    # Collapse blank-line runs AND consecutive duplicate non-empty
    # lines. The latter catches the LLM occasionally echoing the same
    # answer twice — e.g. when prior reasoning in the sliding window
    # primed it with the result and it re-emitted on the answer-only
    # turn. Cheap defense; idempotent on already-clean output.
    out_lines: list[str] = []
    blank = False
    last_nonblank = ""
    for line in cleaned.splitlines():
        stripped = line.strip()
        if stripped:
            if stripped == last_nonblank:
                continue
            out_lines.append(line)
            last_nonblank = stripped
            blank = False
        else:
            if not blank:
                out_lines.append("")
            blank = True

    # Block-level dedup: catches the stronger failure mode where the
    # LLM restates a whole list back-to-back — e.g.
    # ``"2019\n2022\n2023\n2019\n2022\n2023"`` — which the per-line
    # pass above leaves untouched because no two *consecutive* lines
    # are equal. If the non-empty lines form a perfect k-fold
    # repetition of a shorter period, collapse to one period. Blank
    # lines are preserved only up to the end of the kept block.
    out_lines = _collapse_block_repetition(out_lines)
    return "\n".join(out_lines).strip()


def _collapse_block_repetition(lines: list[str]) -> list[str]:
    """Return ``lines`` with any whole-block repetition collapsed once.

    Looks at the non-empty lines only: if their count is ``N`` and they
    form ``k`` identical blocks of length ``P`` (``N = k * P``, ``k >=
    2``), keep only the first block — plus any leading/within blanks
    up through that block. Returns the input unchanged if no such
    period exists.

    Conservative by design: the smallest period that tiles ``N`` wins,
    and we only collapse when tiling is EXACT. A near-match ("2019\\n
    2022\\n2023\\n2019\\n2022") where the tail doesn't complete a
    period is left alone — that's likely a half-failure worth seeing.
    """
    nonempty = [ln for ln in lines if ln.strip()]
    n = len(nonempty)
    if n < 2:
        return lines

    period = _smallest_period(nonempty)
    if period >= n:
        return lines

    kept: list[str] = []
    kept_nonempty = 0
    for line in lines:
        if line.strip():
            if kept_nonempty < period:
                kept.append(line)
                kept_nonempty += 1
            # else: drop — belongs to a duplicate block.
        else:
            # Blanks inside/around the first block are preserved;
            # blanks sitting between duplicate blocks get dropped
            # alongside the duplicates.
            if kept_nonempty < period:
                kept.append(line)
    return kept


def _smallest_period(items: list[str]) -> int:
    """Smallest ``p`` in ``[1, n]`` such that ``items`` is ``n//p`` copies
    of ``items[:p]``. Returns ``n`` if no proper period divides the list.
    """
    n = len(items)
    for p in range(1, n):
        if n % p != 0:
            continue
        block = items[:p]
        if all(items[i : i + p] == block for i in range(0, n, p)):
            return p
    return n


def parse_directives(text: str) -> list[tuple[str, dict]]:
    """Pull ``TYPE: {json}`` directives out of an LLM message.

    The parser scans forward, finding each ``TYPE: {`` and grabbing the
    balanced JSON object that follows. Malformed JSON is silently
    skipped — the rest of the message still parses.
    """
    if not text:
        return []
    out: list[tuple[str, dict]] = []
    pos = 0
    while pos < len(text):
        m = _DIRECTIVE_RE.search(text, pos)
        if not m:
            break
        type_name = m.group(1)
        brace_start = m.end() - 1
        brace_end = _find_matching_brace(text, brace_start)
        if brace_end == -1:
            pos = brace_start + 1
            continue
        raw = text[brace_start : brace_end + 1]
        try:
            data = json.loads(raw)
            if isinstance(data, dict):
                out.append((type_name, data))
        except json.JSONDecodeError:
            pass
        pos = brace_end + 1
    return out


# ── Absorption ─────────────────────────────────────────────────────────


def _str(d: dict, *keys: str, default: str = "") -> str:
    for k in keys:
        v = d.get(k)
        if v is not None and v != "":
            return str(v)
    return default


def _strlist(d: dict, *keys: str) -> list[str]:
    for k in keys:
        v = d.get(k)
        if v is None:
            continue
        if isinstance(v, list):
            return [str(x) for x in v]
        if isinstance(v, str):
            return [s.strip() for s in v.split(",") if s.strip()]
    return []


def absorb(store: SemanticStore, llm_text: str) -> list[Any]:
    """Parse directives from LLM text and write typed entries.

    Returns the list of new entries (for logging). Idempotent on
    duplicates: dead-ends, shortcuts, candidates, and conditions are
    deduplicated by their natural key.
    """
    new_entries: list[Any] = []
    for type_name, data in parse_directives(llm_text):
        try:
            entry = _absorb_one(store, type_name, data)
        except Exception:  # noqa: BLE001
            continue
        if entry is not None:
            new_entries.append(entry)

    # After absorbing, mark any open question whose cell is now resolved.
    for oq in store.open_questions:
        if oq.status != "open":
            continue
        if oq.candidate and oq.condition:
            if store.cell_status(oq.candidate, oq.condition) != "?":
                oq.status = "resolved"

    return new_entries


def _absorb_one(store: SemanticStore, type_name: str, data: dict) -> Any:
    if type_name == "CLAIM":
        c = Claim(
            id=store.next_id("c"),
            thesis=_str(data, "thesis", "claim", "fact"),
            value=_str(data, "value", "v"),
            source=_str(data, "source", "src"),
            evidence=_str(data, "evidence", "quote", "snippet"),
            rule=_str(data, "rule", "method"),
            confidence=float(data.get("confidence", 1.0) or 1.0),
            temporal_scope=_str(data, "temporal_scope", "year", "scope"),
            candidate=_str(data, "candidate"),
            condition=_str(data, "condition"),
            parent_ids=_strlist(data, "parents", "parent_ids"),
        )
        store.claims.append(c)
        return c

    if type_name == "DEAD_END":
        domain = _str(data, "domain", "url", "pattern")
        if not domain:
            return None
        tool = _str(data, "tool")
        for de in store.dead_ends:
            if de.domain == domain and de.tool == tool:
                de.attempts += 1
                if not de.reason and data.get("reason"):
                    de.reason = _str(data, "reason")
                return None
        de = DeadEnd(
            domain=domain,
            tool=tool,
            reason=_str(data, "reason"),
            attempts=int(data.get("attempts", 1) or 1),
        )
        store.dead_ends.append(de)
        return de

    if type_name == "SHORTCUT":
        pattern = _str(data, "pattern", "url_template", "url")
        if not pattern:
            return None
        for sc in store.shortcuts:
            if sc.pattern == pattern:
                # Merge yields/verified.
                for y in _strlist(data, "yields"):
                    if y not in sc.yields:
                        sc.yields.append(y)
                for v in _strlist(data, "verified_on"):
                    if v not in sc.verified_on:
                        sc.verified_on.append(v)
                if not sc.extraction and data.get("extraction"):
                    sc.extraction = _str(data, "extraction")
                return None
        sc = Shortcut(
            pattern=pattern,
            yields=_strlist(data, "yields"),
            extraction=_str(data, "extraction"),
            verified_on=_strlist(data, "verified_on"),
        )
        store.shortcuts.append(sc)
        return sc

    if type_name == "ELIMINATE":
        cand = _str(data, "candidate")
        if not cand:
            return None
        e = Elimination(
            candidate=cand,
            condition=_str(data, "condition"),
            reason=_str(data, "reason"),
            evidence_id=_str(data, "evidence_id", "evidence"),
        )
        store.eliminations.append(e)
        return e

    if type_name == "INFER":
        i = Inference(
            id=store.next_id("i"),
            thesis=_str(data, "thesis", "claim"),
            rule=_str(data, "rule", "method"),
            parent_ids=_strlist(data, "parents", "parent_ids"),
            result=_str(data, "result"),
            candidate=_str(data, "candidate"),
            condition=_str(data, "condition"),
        )
        store.inferences.append(i)
        return i

    if type_name == "OPEN_QUESTION":
        q = OpenQuestion(
            id=store.next_id("oq"),
            question=_str(data, "question", "text"),
            candidate=_str(data, "candidate"),
            condition=_str(data, "condition"),
            attempts=int(data.get("attempts", 0) or 0),
            priority=float(data.get("priority", 0.5) or 0.5),
            suggested_tool=_str(data, "suggested_tool", "tool"),
        )
        store.open_questions.append(q)
        return q

    if type_name == "CANDIDATE":
        name = _str(data, "name", "candidate")
        if not name:
            return None
        if store.get_candidate(name):
            return None
        c = Candidate(name=name, note=_str(data, "note"))
        store.candidates.append(c)
        return c

    if type_name == "CONDITION":
        cid = _str(data, "id")
        if not cid:
            return None
        if store.get_condition(cid):
            return None
        c = Condition(id=cid, description=_str(data, "description", "desc", "text"))
        store.conditions.append(c)
        return c

    return None


# ── Projection ─────────────────────────────────────────────────────────


def _truncate(s: str, n: int) -> str:
    s = s.replace("\n", " ").strip()
    if len(s) > n:
        return s[: n - 1] + "…"
    return s


def _format_conditions(store: SemanticStore) -> str:
    lines = []
    for c in store.conditions:
        lines.append(f"- {c.id}: {_truncate(c.description, 140)}")
    return "\n".join(lines)


# ── Year-gap detection (for row warnings) ──────────────────────────────


_YEAR_RE = re.compile(r"\b(19\d\d|20\d\d)\b")


def _condition_year(cond_desc: str) -> str:
    """Extract the year the condition asks about, if any. Returns the
    last year found in the description (most likely the target year)."""
    if not cond_desc:
        return ""
    matches = _YEAR_RE.findall(cond_desc)
    return matches[-1] if matches else ""


def _claim_year(claim_scope: str) -> str:
    """Pull a 4-digit year from a claim's temporal_scope, if present."""
    if not claim_scope:
        return ""
    m = _YEAR_RE.search(claim_scope)
    return m.group(1) if m else ""


def _row_warning(
    store: SemanticStore, candidate: str, cond_ids: list[str]
) -> str:
    """Look for cells whose evidence year doesn't match the condition's
    target year. Returns a short hint or ``""`` when clean."""
    nm = candidate.lower()
    for cid in cond_ids:
        cond = store.get_condition(cid)
        if cond is None:
            continue
        target = _condition_year(cond.description)
        if not target:
            continue
        for c in store.claims:
            if c.candidate.lower() != nm or c.condition != cid:
                continue
            cy = _claim_year(c.temporal_scope)
            if cy and cy != target:
                return f"YEAR GAP {cid} — verify {target} (have {cy})"
    return ""


# ── Cell value extraction ─────────────────────────────────────────────


def _cell_value(
    store: SemanticStore, candidate: str, condition: str
) -> tuple[str, str]:
    """Return (display, status) for a (candidate, condition) cell.

    ``display`` is the inline text shown in the matrix, e.g. ``"31%"``
    or ``"31%(2023)"`` — empty when the cell has nothing concrete.
    ``status`` is one of: ``"✓"``, ``"✗"``, ``"?"``, ``"—"`` (skipped).
    """
    nm = candidate.lower()
    # Eliminations win.
    for e in store.eliminations:
        if e.candidate.lower() == nm and e.condition == condition:
            short = _truncate(e.reason, 40) if e.reason else ""
            return (short, "✗")
    # Inferences with a result.
    for i in store.inferences:
        if i.candidate.lower() != nm or i.condition != condition:
            continue
        r = (i.result or "").upper()
        passing = "PASS" in r or r.startswith("✓")
        failing = "FAIL" in r or r.startswith("✗")
        head = _truncate(i.thesis, 32) if i.thesis else _truncate(i.result, 32)
        if failing:
            return (head, "✗")
        if passing:
            return (head, "✓")
        return (head, "?")
    # Direct claim.
    for c in store.claims:
        if c.candidate.lower() != nm or c.condition != condition:
            continue
        v = c.value or _truncate(c.thesis, 28)
        scope = _claim_year(c.temporal_scope)
        if scope and v:
            return (f"{v}({scope})", "✓")
        return (v, "✓")
    return ("", "?")


def _format_matrix(store: SemanticStore) -> str:
    """Compact per-row matrix.

    Surviving candidates get one row each with inline values per cell.
    Eliminated candidates collapse into one summary line per condition
    (count + threshold reason + first few names) — no per-row entries.
    """
    if not store.candidates or not store.conditions:
        return ""

    cond_ids = [c.id for c in store.conditions]
    eliminated_set: dict[str, list[Elimination]] = {}
    for e in store.eliminations:
        eliminated_set.setdefault(e.candidate.lower(), []).append(e)

    surviving: list[Candidate] = []
    eliminated: list[Candidate] = []
    for cand in store.candidates:
        if cand.name.lower() in eliminated_set:
            eliminated.append(cand)
        else:
            surviving.append(cand)

    rows: list[str] = []
    rows.append(
        f"## CANDIDATES ({len(surviving)} surviving / {len(store.candidates)} total)"
    )

    # Surviving rows — one line each with row icon + per-cell value.
    if surviving:
        cand_width = max(len(c.name) for c in surviving)
        for cand in surviving:
            warning = _row_warning(store, cand.name, cond_ids)
            icon = "🔶" if warning else "🟢"
            cells = []
            for cid in cond_ids:
                disp, st = _cell_value(store, cand.name, cid)
                if st == "?" or not disp:
                    cells.append(f"{cid}:?")
                elif st == "✓":
                    cells.append(f"{cid}:{disp}")
                elif st == "✗":
                    cells.append(f"{cid}:✗{disp}")
                else:
                    cells.append(f"{cid}:{disp}")
            row = f"{icon} {cand.name:<{cand_width}}  " + "  ".join(cells)
            if warning:
                row += f"   {warning}"
            rows.append(row)

    # Eliminations: aggregated per condition.
    if eliminated:
        per_cond: dict[str, list[Elimination]] = {}
        for el in store.eliminations:
            per_cond.setdefault(el.condition or "?", []).append(el)
        for cid, items in per_cond.items():
            names = ", ".join(f"{e.candidate}({_truncate(e.reason, 24)})"
                              if e.reason else e.candidate
                              for e in items[:5])
            extra = f", +{len(items) - 5} more" if len(items) > 5 else ""
            rows.append(f"⛔ {len(items)} eliminated on {cid}: {names}{extra}")

    return "\n".join(rows)


def _format_open_questions(store: SemanticStore) -> str:
    """One compact line per open question: ``oq_id (cand/cond) text``.

    Suggested tool dropped — the LLM can decide. Capped to 12 entries
    so a wide-open matrix doesn't dominate the projection."""
    lines: list[str] = []
    open_qs = [q for q in store.open_questions if q.status == "open" and q.attempts < 3]
    for q in open_qs[:12]:
        cell = ""
        if q.candidate or q.condition:
            cell = f"{q.candidate or '?'}/{q.condition or '?'}: "
        lines.append(f"- {q.id} {cell}{_truncate(q.question, 90)}")
    if len(open_qs) > 12:
        lines.append(f"- (+{len(open_qs) - 12} more open questions)")
    return "\n".join(lines)


def _format_claims(store: SemanticStore, limit: int = 30) -> str:
    """One short line per claim: ``[id] cand cond year: value``.

    Source URL and evidence quote stay in the store for verification
    but are NOT projected — the LLM doesn't need them to decide what
    to do next. Most recent last; capped to keep bounded."""
    lines: list[str] = []
    claims = store.claims[-limit:]
    for c in claims:
        bits: list[str] = [f"[{c.id}]"]
        if c.candidate:
            bits.append(c.candidate)
        if c.condition:
            bits.append(c.condition)
        scope = _claim_year(c.temporal_scope) or c.temporal_scope
        if scope:
            bits.append(scope)
        head = " ".join(bits)
        tail = c.value or _truncate(c.thesis, 80)
        lines.append(f"- {head}: {tail}")
    if len(store.claims) > limit:
        lines.insert(0, f"(showing last {limit} of {len(store.claims)} claims)")
    return "\n".join(lines)


_DELTA_KEYWORDS = (
    "delta", "change", "increase", "decrease", "rise", "drop",
    "diff", "gap", "growth", "decline", "shift",
)


def _detect_pending_deltas(store: SemanticStore) -> str:
    """If the matrix has delta-style conditions whose cells are still
    open AND the candidate has 2+ raw-value claims at different
    temporal scopes, return a one-line nudge:

        c1: australia, austria (run python_exec to compute deltas
        from claims and emit INFER/ELIMINATE)

    The agent should compute arithmetic in python_exec, not by
    re-reasoning over raw fetch outputs in the LLM."""
    pending: dict[str, list[str]] = {}
    for cond in store.conditions:
        desc = (cond.description or "").lower()
        if not any(k in desc for k in _DELTA_KEYWORDS):
            continue
        # candidates with 2+ claims at different temporal scopes
        # AND no resolved cell on this condition yet.
        for cand in store.candidates:
            if store.is_eliminated(cand.name):
                continue
            if store.cell_status(cand.name, cond.id) != "?":
                continue
            scopes = {
                _claim_year(c.temporal_scope)
                for c in store.claims
                if c.candidate.lower() == cand.name.lower()
                and c.value
                and _claim_year(c.temporal_scope)
            }
            scopes.discard("")
            if len(scopes) >= 2:
                pending.setdefault(cond.id, []).append(cand.name)
    if not pending:
        return ""
    parts = []
    for cid, cands in pending.items():
        names = ", ".join(cands[:5])
        extra = f" +{len(cands) - 5}" if len(cands) > 5 else ""
        parts.append(f"{cid}: {names}{extra}")
    return (
        "; ".join(parts)
        + " (run python_exec to compute deltas from claims, print "
          "INFER/ELIMINATE — don't do arithmetic in your head)"
    )


def project(store: SemanticStore) -> str:
    """Render the store as a compact working-memory block.

    Layout (sections appear only if they have content):

    - Conditions — one line each.
    - Candidate matrix — surviving rows with row-icon + inline cell
      values; eliminations aggregated into one summary line per
      condition.
    - Dead ends / Shortcuts — one line each.
    - Open questions — short list (capped).
    - Claims — compact ``[id] cand cond year: value`` per line.

    The matrix subsumes the old Eliminations and Inferences sections
    (cells show ✗ + reason inline; inferences populate the same cells
    as claims). Source URLs and evidence quotes stay on Claim records
    for structural verification but are NOT projected.
    """
    sections: list[str] = []

    if store.conditions:
        sections.append("### Conditions\n" + _format_conditions(store))

    matrix = _format_matrix(store)
    if matrix:
        sections.append(matrix)

    headline_bits: list[str] = []
    if store.dead_ends:
        headline_bits.append(
            "DEAD ENDS: "
            + "; ".join(
                de.domain + (f" → {_truncate(de.reason, 40)}" if de.reason else "")
                for de in store.dead_ends[:5]
            )
            + (f" (+{len(store.dead_ends)-5})" if len(store.dead_ends) > 5 else "")
        )
    if store.shortcuts:
        headline_bits.append(
            "SHORTCUTS: "
            + "; ".join(
                sc.pattern + (
                    f" → {', '.join(sc.yields)}" if sc.yields else ""
                )
                for sc in store.shortcuts[:5]
            )
        )
    deltas_pending = _detect_pending_deltas(store)
    if deltas_pending:
        headline_bits.append("DELTAS PENDING: " + deltas_pending)
    if headline_bits:
        sections.append("\n".join(headline_bits))

    open_qs = [q for q in store.open_questions if q.status == "open" and q.attempts < 3]
    if open_qs:
        sections.append(
            f"### OPEN ({len(open_qs)} cell{'s' if len(open_qs) != 1 else ''})\n"
            + _format_open_questions(store)
        )

    if store.claims:
        sections.append("### Claims\n" + _format_claims(store))

    return "\n\n".join(sections)


def project_verbose(store: SemanticStore) -> str:
    """Render the store with full evidence chains for external consumers.

    Unlike :func:`project` (which is tuned for the LLM's next-action
    decision and deliberately omits source URLs + evidence quotes to
    save tokens), this function includes every traceability field the
    store captured: source, evidence quote, rule, parent claim ids.

    Used by the ensemble's critic and synthesizer, which need to
    verify that stated answers actually derive from what the actor
    fetched — not just that a short value made it into the matrix.
    """
    sections: list[str] = []

    if store.conditions:
        sections.append("### Conditions\n" + _format_conditions(store))

    matrix = _format_matrix(store)
    if matrix:
        sections.append(matrix)

    if store.claims:
        sections.append("### Claims (with sources)\n" + _format_claims_verbose(store))

    if store.inferences:
        sections.append("### Inferences (with parents)\n" + _format_inferences_verbose(store))

    if store.eliminations:
        sections.append("### Eliminations\n" + _format_eliminations_verbose(store))

    if store.dead_ends:
        sections.append(
            "### Dead ends\n"
            + "\n".join(
                f"- {de.domain}"
                + (f" via {de.tool}" if de.tool else "")
                + (f" — {de.reason}" if de.reason else "")
                for de in store.dead_ends
            )
        )

    if store.shortcuts:
        sections.append(
            "### Shortcuts\n"
            + "\n".join(
                f"- {sc.pattern}"
                + (f" → {', '.join(sc.yields)}" if sc.yields else "")
                + (f"  [{sc.extraction}]" if sc.extraction else "")
                for sc in store.shortcuts
            )
        )

    return "\n\n".join(sections)


def _format_claims_verbose(store: SemanticStore) -> str:
    """One block per claim: id, header, value, source, evidence, rule."""
    lines: list[str] = []
    for c in store.claims:
        header_bits = [f"[{c.id}]"]
        if c.candidate:
            header_bits.append(c.candidate)
        if c.condition:
            header_bits.append(c.condition)
        scope = _claim_year(c.temporal_scope) or c.temporal_scope
        if scope:
            header_bits.append(scope)
        lines.append("- " + " ".join(header_bits) + f": {c.value or c.thesis}")
        if c.thesis and c.thesis != c.value:
            lines.append(f"    thesis: {c.thesis}")
        if c.source:
            lines.append(f"    source: {c.source}")
        if c.evidence:
            ev = c.evidence if len(c.evidence) <= 300 else c.evidence[:300] + "…"
            lines.append(f"    evidence: {ev}")
        if c.rule:
            lines.append(f"    rule: {c.rule}")
        if c.parent_ids:
            lines.append(f"    parents: {', '.join(c.parent_ids)}")
    return "\n".join(lines)


def _format_inferences_verbose(store: SemanticStore) -> str:
    lines: list[str] = []
    for i in store.inferences:
        head = [f"[{i.id}]"]
        if i.candidate:
            head.append(i.candidate)
        if i.condition:
            head.append(i.condition)
        lines.append("- " + " ".join(head) + f": {i.thesis}")
        if i.rule:
            lines.append(f"    rule: {i.rule}")
        if i.parent_ids:
            lines.append(f"    parents: {', '.join(i.parent_ids)}")
        if i.result:
            lines.append(f"    result: {i.result}")
    return "\n".join(lines)


def _format_eliminations_verbose(store: SemanticStore) -> str:
    lines: list[str] = []
    for e in store.eliminations:
        head = f"- {e.candidate}"
        if e.condition:
            head += f" × {e.condition}"
        lines.append(head)
        if e.reason:
            lines.append(f"    reason: {e.reason}")
        if e.evidence_id:
            lines.append(f"    evidence: {e.evidence_id}")
    return "\n".join(lines)


def is_answerable(store: SemanticStore) -> bool:
    """All surviving candidates have every condition resolved."""
    if not store.candidates or not store.conditions:
        return False
    for cand in store.candidates:
        if store.is_eliminated(cand.name):
            continue
        for cond in store.conditions:
            if store.cell_status(cand.name, cond.id) == "?":
                return False
    return True
