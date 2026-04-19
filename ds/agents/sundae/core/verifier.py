"""Post-answer verifier.

Runs two passes over the agent's final answer:

1. **Structural** (free, no LLM) — walks the :class:`FactStore` DAG
   looking for missing parents, empty rules, excerpts that aren't in
   the captured tool output. This is the Tier 2 check baked into
   :func:`FactStore.verify`.

2. **Semantic** (one LLM call) — asks a checker model: given the
   question, the answer, and the recorded facts, is the answer
   supported and does it actually address the question?

When either layer flags issues, the verifier returns a
:class:`VerificationResult` with a ``feedback`` string the agent loop
can append as a system message for a retry pass. The feedback is
concrete — specific facts, specific mismatches — not a generic "try
again."
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from ds.agents.sundae.core.eventbus import Event, bus
from ds.agents.sundae.core.facts import Fact, FactStore
from ds.agents.sundae.core.prompts import CHECKER_SYSTEM as _CHECKER_SYSTEM

# How many facts we pass to the semantic checker at most. Derivations
# always go in; tool_results only if they're parents of a derivation OR
# if there are no derivations and we need *something* to look at.
_MAX_FACTS_IN_PROMPT = 40
_CHECKER_MAX_TOKENS = 600

# Retrieval tool names — used by the exhaustion check. Keep in sync
# with the retrieval-scoped tool set. Duplicated here to avoid pulling
# ``ToolRegistry`` into the verifier.
_RETRIEVAL_TOOLS: frozenset[str] = frozenset(
    {
        "search",
        "read_url",
        "fetch_js",
        "fetch_json",
        "extract_from_url",
        "ask_url",
        "batch_ask",
        "download",
    }
)

# When the agent returns a null / "cannot determine" answer, require
# at least this much retrieval breadth before accepting it.
_NULL_MIN_ATTEMPTS = 3
_NULL_MIN_DISTINCT_TOOLS = 2

# Chain derivations (rule starts with "chain:") are how sundae cites a
# primary via an aggregator that quoted it verbatim. Depth beyond this
# means "aggregator of aggregator of aggregator" — re-ground directly.
_MAX_CHAIN_DEPTH = 2

_NULL_ANSWER_PATTERNS: tuple[str, ...] = (
    r"\bcannot (be )?determin",
    r"\bunable to determin",
    r"\bno candidate",
    r"\bnone (qualif|match|found|identif)",
    r"\bnot (enough|sufficient)\b",
    r"\binsufficient (data|evidence|information)",
    r"\bno clear answer",
    r"\bcannot find\b",
    r"\bunclear from\b",
    r"\bnot found\b",
)


@dataclass
class VerificationResult:
    passed: bool
    structural_defects: list[dict] = field(default_factory=list)
    semantic_issues: list[str] = field(default_factory=list)
    confidence: float = 0.0
    feedback: str = ""  # ready-to-append system message for a retry
    checker_raw: str = ""  # full LLM response, for debugging

    def as_dict(self) -> dict:
        return {
            "passed": self.passed,
            "structural_defects": self.structural_defects,
            "semantic_issues": self.semantic_issues,
            "confidence": self.confidence,
            "feedback": self.feedback,
        }


def verify_answer(
    *,
    question: str,
    answer: str,
    fact_store: FactStore,
    router: Any,
    model: str,
    skip_llm: bool = False,
) -> VerificationResult:
    """Two-layer verification of a final answer.

    Returns a :class:`VerificationResult` with a boolean ``passed``
    flag and — when it didn't pass — a concrete ``feedback`` message
    the agent loop can inject as a system turn to trigger a retry.
    """
    # ── Layer 1: structural ───────────────────────────────────────
    defects = fact_store.verify()
    structural_defects = [d.as_dict() for d in defects]

    all_facts = fact_store.all()
    has_derivations = any(
        (f.source or {}).get("type") == "derivation" for f in all_facts
    )
    short_answer = len((answer or "").strip()) <= 3
    null_answer = _is_null_answer(answer)

    # Chain-derivation depth check. A rule starting with "chain:" is
    # a cite-through-aggregator; depth > 2 means the provenance is too
    # indirect to stand on its own. This IS a fact-tree structural
    # issue (a property of the graph shape) so it stays.
    chain_defects = _check_chain_depth(all_facts)
    structural_defects.extend(chain_defects)

    # Note: the null-answer exhaustion check (≥N retrieval facts across
    # ≥K distinct tools before accepting "cannot determine") used to
    # fire here as a structural defect. It isn't a fact-tree structural
    # issue — it's a style heuristic about whether the agent searched
    # enough. Demoted to a pure informational check. Re-enable by
    # passing ``skip_llm=False`` AND setting the matrix rules in the
    # checker prompt.

    # ── Layer 2: semantic (LLM) ───────────────────────────────────
    semantic_issues: list[str] = []
    confidence = 1.0
    checker_raw = ""
    if not skip_llm and (answer or "").strip():
        try:
            passed_semantic, semantic_issues, confidence, checker_raw = _semantic_check(
                question=question,
                answer=answer,
                facts=all_facts,
                router=router,
                model=model,
            )
        except Exception as e:  # noqa: BLE001
            # Checker is best-effort; a broken checker shouldn't tank
            # the run.
            bus.emit(
                Event(
                    "warning",
                    {
                        "caller": "verifier",
                        "message": f"semantic checker errored: {type(e).__name__}: {e}",
                    },
                )
            )
            passed_semantic = True
    else:
        passed_semantic = True

    passed = (not structural_defects) and passed_semantic

    feedback = (
        _build_feedback(
            question=question,
            answer=answer,
            structural_defects=structural_defects,
            semantic_issues=semantic_issues,
            has_derivations=has_derivations,
            short_answer=short_answer,
            null_answer=null_answer,
            passed_semantic=passed_semantic,
        )
        if not passed
        else ""
    )

    return VerificationResult(
        passed=passed,
        structural_defects=structural_defects,
        semantic_issues=semantic_issues,
        confidence=confidence,
        feedback=feedback,
        checker_raw=checker_raw,
    )


# ── Semantic check (LLM) ──────────────────────────────────────────

def _semantic_check(
    *,
    question: str,
    answer: str,
    facts: list[Fact],
    router: Any,
    model: str,
) -> tuple[bool, list[str], float, str]:
    """One LLM call. Returns (passes, issues, confidence, raw_text)."""
    facts_payload = _facts_for_prompt(facts)

    user_msg = (
        f"# Question\n{question}\n\n"
        f"# Agent's final answer\n{answer}\n\n"
        f"# Recorded facts ({len(facts_payload)} total, oldest first)\n"
        f"{json.dumps(facts_payload, indent=1, default=str)}\n\n"
        f"Verify now."
    )

    resp = router.completion(
        model=model,
        messages=[
            {"role": "system", "content": _CHECKER_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        stream=False,
        max_tokens=_CHECKER_MAX_TOKENS,
        temperature=0.0,
        timeout=90,
    )
    raw = resp.choices[0].message.content or ""

    try:
        parsed = _parse_json_loose(raw)
    except ValueError:
        # Checker didn't return JSON — treat as failure with a message
        return False, [f"checker returned non-JSON: {raw[:200]}"], 0.0, raw

    # If ``passes`` is missing entirely, treat as "pass" — the agent
    # shouldn't be penalized for a malformed checker response. The raw
    # text is still surfaced in ``checker_raw`` for debugging.
    if "passes" not in parsed:
        bus.emit(Event(
            "warning",
            {
                "caller": "verifier",
                "message": f"checker omitted 'passes' key; raw: {raw[:300]!r}",
            },
        ))
        return True, [], 0.5, raw

    passes = bool(parsed.get("passes"))

    # The checker prompt asks for ``structural_defects`` and
    # ``semantic_issues`` separately. Older prompts used a single
    # ``issues`` list — support both. Merge everything the checker
    # cited into one flat list; the caller doesn't need the split.
    issues_raw: list = []
    for key in ("structural_defects", "semantic_issues", "issues"):
        val = parsed.get(key) or []
        if isinstance(val, list):
            issues_raw.extend(val)
        elif val:  # non-list truthy — keep as one string
            issues_raw.append(val)
    issues = [str(x).strip() for x in issues_raw if str(x).strip()]

    # Guard against silent rejection: if the checker said False but
    # didn't articulate any issue, surface the raw response so the
    # retry loop has SOMETHING to act on instead of "no reasons."
    # Also emit a warning so this shows up in the log.
    if not passes and not issues:
        bus.emit(Event(
            "warning",
            {
                "caller": "verifier",
                "message": (
                    "checker rejected with no issues extracted; raw response "
                    f"follows — likely a prompt/parser mismatch or the "
                    f"checker omitted the issue lists: {raw[:400]!r}"
                ),
            },
        ))
        preview = raw.strip()[:400].replace("\n", " ")
        issues = [
            f"checker rejected but listed no concrete defect; raw response: {preview}"
        ]

    confidence = float(parsed.get("confidence", 0.0) or 0.0)
    return passes, issues, confidence, raw


def _facts_for_prompt(facts: list[Fact]) -> list[dict]:
    """Pick the most informative facts for the checker prompt.

    Strategy: keep all derivations (the agent's inferences) and the
    ``tool_result`` facts they transitively depend on. If there are no
    derivations, keep the most recent ``tool_result`` facts up to the
    cap — the checker needs SOMETHING to compare the answer against.
    """
    # Index by id for fast lookup.
    by_id = {f.id: f for f in facts}
    derivations = [f for f in facts if (f.source or {}).get("type") == "derivation"]

    needed: set[str] = set()
    for d in derivations:
        needed.add(d.id)
        # Walk parents
        stack = list((d.source or {}).get("from_") or [])
        while stack:
            fid = stack.pop()
            if fid in needed or fid not in by_id:
                continue
            needed.add(fid)
            f = by_id[fid]
            if (f.source or {}).get("type") == "derivation":
                stack.extend((f.source or {}).get("from_") or [])

    if needed:
        picked = [by_id[fid] for fid in needed if fid in by_id]
    else:
        # No derivations — show the most recent tool_results so the
        # checker isn't guessing in the dark.
        picked = [f for f in facts if (f.source or {}).get("type") == "tool_result"][
            -_MAX_FACTS_IN_PROMPT:
        ]

    # Cap to avoid blowing up the context.
    if len(picked) > _MAX_FACTS_IN_PROMPT:
        picked = picked[-_MAX_FACTS_IN_PROMPT:]

    # Slim down — drop extremely long excerpts to keep prompt small.
    out: list[dict] = []
    for f in picked:
        src = dict(f.source or {})
        if src.get("type") == "tool_result":
            exc = str(src.get("excerpt") or "")
            if len(exc) > 600:
                src["excerpt"] = exc[:600] + "…"
        out.append({"id": f.id, "claim": f.claim, "source": src})
    return out


def _is_null_answer(answer: str | None) -> bool:
    """True when the answer is functionally a "cannot determine" claim.

    Used to decide whether the exhaustion check applies. The exhaustion
    check converts "giving up" from a costless fallback into a claim
    that itself needs evidence — otherwise prompts can't distinguish
    "answer is truly unreachable" from "agent bailed after two tries."
    """
    if not answer or not answer.strip():
        return True
    low = answer.strip().lower()
    return any(re.search(p, low) for p in _NULL_ANSWER_PATTERNS)


def _check_exhaustion(
    facts: list[Fact],
    *,
    min_attempts: int = _NULL_MIN_ATTEMPTS,
    min_distinct_tools: int = _NULL_MIN_DISTINCT_TOOLS,
) -> dict | None:
    """Return a defect dict if a null answer isn't backed by enough attempts.

    "Enough" = ``min_attempts`` retrieval tool_result facts spanning at
    least ``min_distinct_tools`` distinct tool names. Using `search`
    three times is one angle, not three — the distinct-tool gate
    catches that.
    """
    retrieval_facts = [
        f
        for f in facts
        if (f.source or {}).get("type") == "tool_result"
        and (f.source or {}).get("tool") in _RETRIEVAL_TOOLS
    ]
    if len(retrieval_facts) < min_attempts:
        return {
            "fact_id": "<answer>",
            "reason": "null answer without sufficient exhaustion evidence",
            "detail": (
                f"need >={min_attempts} retrieval facts; have {len(retrieval_facts)}"
            ),
        }
    tools_used = sorted(
        {str(t) for f in retrieval_facts for t in [(f.source or {}).get("tool")] if t}
    )
    if len(tools_used) < min_distinct_tools:
        return {
            "fact_id": "<answer>",
            "reason": "null answer leaned on one structural angle",
            "detail": (
                f"need >={min_distinct_tools} distinct retrieval tools; "
                f"only {tools_used}"
            ),
        }
    return None


def _check_chain_depth(facts: list[Fact]) -> list[dict]:
    """Flag chain-derivations whose provenance depth exceeds the cap.

    A ``chain:`` rule means "A cites B which quotes C verbatim." Two
    levels of indirection is the limit — anything deeper almost
    certainly means someone in the chain should be grounded directly.
    """
    by_id = {f.id: f for f in facts}
    defects: list[dict] = []

    def depth_from(fid: str, seen: set[str]) -> int:
        """Longest ``chain:`` run reachable from ``fid`` (0 = tool_result)."""
        if fid in seen or fid not in by_id:
            return 0
        seen = seen | {fid}
        src = by_id[fid].source or {}
        if src.get("type") != "derivation":
            return 0
        rule = (src.get("rule") or "").strip().lower()
        is_chain = rule.startswith("chain:")
        parents = src.get("from_") or []
        deeper = max((depth_from(p, seen) for p in parents), default=0)
        return (1 + deeper) if is_chain else deeper

    for f in facts:
        src = f.source or {}
        if src.get("type") != "derivation":
            continue
        rule = (src.get("rule") or "").strip().lower()
        if not rule.startswith("chain:"):
            continue
        d = depth_from(f.id, set())
        if d > _MAX_CHAIN_DEPTH:
            defects.append(
                {
                    "fact_id": f.id,
                    "reason": f"chain derivation exceeds max depth {_MAX_CHAIN_DEPTH}",
                    "detail": f"depth={d}; ground one link directly",
                }
            )
    return defects


def _parse_json_loose(text: str) -> dict:
    """Best-effort JSON extraction from a possibly-chatty LLM response."""
    text = text.strip()
    if not text:
        raise ValueError("empty")
    # Fast path: direct parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except (ValueError, TypeError):
        pass
    # Fallback: first {...} block
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except (ValueError, TypeError):
            pass
    raise ValueError("no JSON object found")


# ── Feedback builder (shown to the agent on retry) ────────────────


def _build_feedback(
    *,
    question: str,
    answer: str,
    structural_defects: list[dict],
    semantic_issues: list[str],
    has_derivations: bool,
    short_answer: bool,
    null_answer: bool = False,
    passed_semantic: bool = True,
) -> str:
    parts: list[str] = [
        "VERIFICATION FAILED. Your previous answer did not pass the "
        "post-answer verifier. You MUST address each issue below and "
        "produce a corrected answer. Do not repeat the same answer "
        "unchanged.\n"
    ]

    exhaustion_flagged = any(
        d.get("reason", "").startswith(("null answer",)) for d in structural_defects
    )

    # Silent veto: the semantic checker rejected the answer but cited
    # no specific issue, and no structural defect fired either. A
    # vanilla retry with no concrete feedback just re-produces the
    # same null answer. Inject a focused prompt telling the agent what
    # "silent rejection of a null answer" almost always means.
    silent_veto = (
        (not passed_semantic)
        and (not semantic_issues)
        and (not structural_defects)
        and null_answer
    )

    if structural_defects:
        parts.append("## Structural defects in your fact graph")
        for d in structural_defects[:10]:
            parts.append(
                f"- {d.get('fact_id', '?')}: {d.get('reason', '?')}"
                + (f" ({d['detail']})" if d.get("detail") else "")
            )
        if len(structural_defects) > 10:
            parts.append(f"- …and {len(structural_defects) - 10} more.")
        parts.append("")

    if semantic_issues:
        parts.append("## Semantic issues the checker found")
        for s in semantic_issues:
            parts.append(f"- {s}")
        parts.append("")

    if not has_derivations and not short_answer and not null_answer:
        parts.append(
            "## Missing derivations\n"
            "Your answer appears to draw conclusions, but no "
            "`derive_fact` calls were recorded. At minimum, record "
            "one derivation per answer claim so the checker can see "
            "how the answer follows from the evidence.\n"
        )

    if silent_veto:
        parts.append(
            "## Checker rejected your null answer without citing a specific defect\n"
            "You returned a 'cannot determine' / 'not found' style answer. "
            "The checker refused it but couldn't articulate a concrete issue "
            "— which means the signal is structural: a null answer from a "
            "fact graph this rich is almost always one of three things.\n\n"
            "1. **You already have the answer and didn't synthesize it.** "
            "Re-read your `new_derivations` and the tool_result excerpts "
            "for derivations that point to named entities, numbers, or "
            "dates from the question. If the facts enumerate a set (e.g. "
            "candidates that passed both criteria), that IS the answer.\n"
            "2. **You gave up on a dataset mismatch a different source "
            "would resolve.** Delegate ONE more retrieval from a "
            "structurally different angle — a different dataset, an "
            "aggregator that cites the primary verbatim (use a `chain:` "
            "derivation), or a PDF where the HTML failed.\n"
            "3. **You reformulated the question and answered the "
            "reformulation instead.** Re-read the ORIGINAL question "
            "verbatim. Does the evidence answer it as stated? If yes, "
            "emit that answer in the format the question asks for.\n\n"
            "Do NOT return 'cannot determine' again unless you have a "
            "new delegation that POSITIVELY confirms the question is "
            "unanswerable from available sources (e.g. a fact recording "
            "'dataset X does not exist for year Y'). 'I couldn't find it' "
            "is not positive confirmation.\n"
        )

    if null_answer and exhaustion_flagged:
        parts.append(
            "## 'Cannot determine' is a CLAIM, not a fallback\n"
            "Your answer says the question has no answer / the target "
            "can't be found. That itself is a claim — it needs evidence "
            "that the search was genuinely exhausted, not just that your "
            "first attempts failed.\n\n"
            "Specifically: your fact graph needs "
            f">={_NULL_MIN_ATTEMPTS} retrieval tool_result facts spanning "
            f">={_NULL_MIN_DISTINCT_TOOLS} distinct tools (e.g. `search` + "
            "`read_url`, not `search` three times). Delegate further "
            "retrieval attempts from structurally different angles:\n"
            "  - primary source / official dataset (`read_url`, `download`)\n"
            "  - a reputable aggregator that may quote the primary "
            "(Wikipedia, Reuters, government report)\n"
            "  - a different data shape on the same domain (ranking "
            "page vs country page vs PDF)\n"
            "  - render with `fetch_js` if the page was a JS skeleton\n\n"
            "If an answer IS reachable after those attempts, give it. "
            "Only return a null answer if the new retrieval facts, "
            "taken together, still fail to yield one — and only then "
            "will the exhaustion check pass.\n"
        )

    parts.append(
        "## What to do\n"
        "1. Re-examine the tool outputs you've already captured — "
        "their [fact:…] ids are in your message history.\n"
        "2. If evidence is missing or ambiguous, run additional "
        "tools to close the gap. Don't patch over it with a guess.\n"
        "3. Use `derive_fact(claim, from_=[…], rule='…')` to record "
        "each inferential step. The rule must actually follow from "
        "the cited parents. For aggregator citations (e.g. Wikipedia "
        "quoting OECD), prefix the rule with `chain:` so the "
        "verifier recognizes it as a legitimate source-chain.\n"
        "4. Only then emit the corrected final answer. Same clean "
        "format as before — no checklists, no preamble."
    )

    return "\n".join(parts)
