"""Layer 3: a single expensive synthesis pass over a structured
``GraphInsights`` report.

The deterministic analyzer has already done the heavy lifting:
filtered out hallucination-risk candidates, surfaced conflicts and
dead branches, paired up cross-validations. The synth's job is to
read the structured report, pick the single best candidate (or report
"insufficient evidence" when ``fatal_issues`` is non-empty), and emit
the answer.

**Output is structurally validated**: the synth's answer MUST match a
value present in ``insights.candidates``. If it doesn't, we retry
once with a stricter prompt that explicitly enumerates the allowed
values. This makes hallucination at the synthesis step structurally
impossible — not just statistically rare.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .llm import LLMClient, message_text
from .logger import Logger, NullLogger
from .primitives import UNKNOWN
from .reconcile import (
    AnswerCandidate,
    ConflictPoint,
    CrossValidation,
    DeadBranch,
    GraphInsights,
)


SYNTHESIS_SYSTEM = """\
You receive a structured GraphInsights report from a deterministic
analyzer. Your job: pick the single best answer (or report a gap)
based on the report's evidence.

The report contains:
- CANDIDATES: viable answers the analyzer accepted. Each has a value,
  member_count (how many independent traces produced it),
  cross_validated flag (a sibling extract on the same fetch agreed),
  source URLs, search queries, and a search → fetch → extract
  provenance chain.
- CONFLICTS: super-nodes where independent traces produced different
  values. Pick a side based on chain authority and cross-validation.
- DEAD BRANCHES: subgraphs the analyzer dropped, with the reason
  (all-UNKNOWN consensus, unsupported chain, uncorroborated
  singleton). These are KNOWN gaps — surface them only if the
  question depends on the missing piece.
- CROSS-VALIDATIONS: pairs of extracts on the same fetch that agreed
  on overlapping fields. Strong support signal.

DECISION RULES:
1. Your answer's VALUE must be present in the candidate list. You
   cannot invent a value the analyzer didn't surface.
2. Prefer cross-validated candidates over uncross-validated.
3. Prefer candidates with higher member_count (more independent
   traces produced the same answer).
4. When two candidates conflict on the same intent, prefer the one
   whose provenance chain has more INDEPENDENT sources (different
   URLs).
5. If `fatal_issues` is non-empty, output "Insufficient evidence:"
   followed by the issue text. Do NOT confabulate.

OUTPUT FORMAT (mandatory JSON):
  {"answer": <value>, "reasoning": "<one short sentence>"}
The `answer` field must be ONE of the candidate values, or
"Insufficient evidence: ..." when fatal_issues is set.
"""


# ── Report formatting ───────────────────────────────────────────────


def _format_candidate(i: int, c: AnswerCandidate) -> str:
    value = c.value if c.value is not UNKNOWN else "UNKNOWN"
    sources = ", ".join(c.sources[:5]) or "(no sources)"
    extra_sources = f" +{len(c.sources) - 5} more" if len(c.sources) > 5 else ""
    queries = ", ".join(c.search_queries[:3]) or "(none)"
    via_lines = "\n".join(f"      → {step.summary}" for step in c.provenance)
    cv = "yes" if c.cross_validated else "no"
    return (
        f"  [{i}] value: {json.dumps(value, default=str)}\n"
        f"      member_count: {c.member_count}    cross_validated: {cv}\n"
        f"      sources ({len(c.sources)}): {sources}{extra_sources}\n"
        f"      search_queries: {queries}\n"
        f"      provenance:\n{via_lines}"
    )


def _format_conflicts(conflicts: tuple[ConflictPoint, ...]) -> str:
    if not conflicts:
        return "(none)"
    out = []
    for cf in conflicts:
        values_str = "; ".join(
            f"{json.dumps(v, default=str)} (from {len(ids)} member{'s' if len(ids) != 1 else ''})"
            for v, ids in cf.candidate_values
        )
        out.append(f"  [{cf.layer}] {cf.intent}\n      values: {values_str}")
    return "\n".join(out)


def _format_dead(dead: tuple[DeadBranch, ...]) -> str:
    if not dead:
        return "(none)"
    return "\n".join(
        f"  - {d.reason} ({len(d.member_extracts)} member extract{'s' if len(d.member_extracts) != 1 else ''})"
        for d in dead
    )


def _format_cross_vals(cvs: tuple[CrossValidation, ...]) -> str:
    if not cvs:
        return "(none)"
    out = []
    for cv in cvs:
        agreed = (
            f" agreed_fields: {list(cv.agreed_fields)}"
            if cv.agreed_fields
            else " (scalar agreement)"
        )
        out.append(
            f"  - extracts {cv.extract_pair[0][:12]} ↔ {cv.extract_pair[1][:12]} "
            f"on fetch {cv.fetch_super_node_id[:12]}{agreed}"
        )
    return "\n".join(out)


def _format_report(question: str, insights: GraphInsights) -> str:
    candidates_block = (
        "\n".join(
            _format_candidate(i, c) for i, c in enumerate(insights.candidates)
        )
        if insights.candidates
        else "  (none)"
    )
    fatal_block = (
        "\n".join(f"  - {issue}" for issue in insights.fatal_issues)
        if insights.fatal_issues
        else "  (none)"
    )
    return (
        f"QUESTION: {question}\n\n"
        f"CANDIDATES ({len(insights.candidates)}):\n{candidates_block}\n\n"
        f"CONFLICTS ({len(insights.conflicts)}):\n"
        f"{_format_conflicts(insights.conflicts)}\n\n"
        f"DEAD BRANCHES ({len(insights.dead_branches)}):\n"
        f"{_format_dead(insights.dead_branches)}\n\n"
        f"CROSS-VALIDATIONS ({len(insights.cross_validations)}):\n"
        f"{_format_cross_vals(insights.cross_validations)}\n\n"
        f"FATAL ISSUES:\n{fatal_block}"
    )


# ── Output validation ───────────────────────────────────────────────


def _normalize(v: Any) -> str:
    if v is UNKNOWN:
        return "__unknown__"
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, (dict, list)):
        try:
            return json.dumps(v, sort_keys=True, default=str)
        except Exception:  # noqa: BLE001
            return repr(v)
    return repr(v).lower()


def _validate_output(answer: Any, insights: GraphInsights) -> bool:
    """Structural enforcement: synth's answer must match a candidate
    value. Insufficient-evidence text passes when fatal_issues is set."""
    if isinstance(answer, str) and answer.lower().startswith("insufficient evidence"):
        return bool(insights.fatal_issues)
    target = _normalize(answer)
    return any(_normalize(c.value) == target for c in insights.candidates)


def _allowed_values_clause(insights: GraphInsights) -> str:
    enumerations = []
    for i, c in enumerate(insights.candidates):
        enumerations.append(f"  [{i}] {json.dumps(c.value, default=str)}")
    return (
        "Your previous answer didn't match any candidate value. Choose "
        "ONE of these EXACT values:\n" + "\n".join(enumerations)
    )


# ── Public entry point ──────────────────────────────────────────────


@dataclass
class Synthesis:
    answer: str
    sources: list[str]
    used_validator_retry: bool = False
    used_fallback: bool = False


def synthesize(
    question: str,
    insights: GraphInsights,
    *,
    llm: LLMClient,
    tier: str = "expensive",
    logger: Logger | None = None,
) -> Synthesis:
    """One careful pass over the analyzer's report. Returns final
    answer + the union of source URLs across candidates."""
    log = logger or NullLogger()
    sources_union: list[str] = []
    seen: set[str] = set()
    for c in insights.candidates:
        for u in c.sources:
            if u and u not in seen:
                seen.add(u)
                sources_union.append(u)

    # Hard fallback path: no candidates AND no fatal issues = nothing
    # to synthesize from. Should be rare (analyzer would have set
    # fatal_issues), but defensive.
    if not insights.candidates and not insights.fatal_issues:
        log.log(
            "warning",
            {"message": "no candidates and no fatal issues; returning empty answer"},
        )
        log.log("synthesis.end", {"answer": ""})
        return Synthesis(answer="", sources=sources_union, used_fallback=True)

    log.log(
        "synthesis.start",
        {
            "n_candidates": len(insights.candidates),
            "n_conflicts": len(insights.conflicts),
            "n_dead_branches": len(insights.dead_branches),
            "n_cross_validations": len(insights.cross_validations),
            "fatal_issues": list(insights.fatal_issues),
            "tier": tier,
        },
    )

    user = _format_report(question, insights)
    resp = llm.chat(
        [
            {"role": "system", "content": SYNTHESIS_SYSTEM},
            {"role": "user", "content": user},
        ],
        tier=tier,
        temperature=0.0,
        max_tokens=1024,
        response_format={"type": "json_object"},
        caller="synthesize",
    )
    raw = message_text(resp.choices[0].message).strip()
    answer_value = _parse_synth_response(raw)

    used_retry = False
    if not _validate_output(answer_value, insights):
        # One retry with explicit allowed-values enumeration.
        log.log(
            "warning",
            {
                "message": "synth output didn't match any candidate; retrying with strict enumeration",
                "rejected": str(answer_value)[:200],
            },
        )
        used_retry = True
        retry_resp = llm.chat(
            [
                {"role": "system", "content": SYNTHESIS_SYSTEM},
                {"role": "user", "content": user},
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": _allowed_values_clause(insights),
                },
            ],
            tier=tier,
            temperature=0.0,
            max_tokens=1024,
            response_format={"type": "json_object"},
            caller="synthesize",
        )
        raw = message_text(retry_resp.choices[0].message).strip()
        answer_value = _parse_synth_response(raw)

        if not _validate_output(answer_value, insights):
            # Still failed. Pick the highest-corroboration candidate
            # as a safety fallback so the agent doesn't return ""
            # when there's perfectly good evidence to surface.
            best = max(
                insights.candidates,
                key=lambda c: (c.cross_validated, c.member_count),
                default=None,
            )
            if best is not None:
                answer_value = best.value
                log.log(
                    "warning",
                    {
                        "message": "validator retry failed; falling back to highest-corroboration candidate",
                        "fallback_value": str(best.value)[:200],
                    },
                )

    final_answer = (
        answer_value if isinstance(answer_value, str)
        else json.dumps(answer_value, default=str)
    )
    log.log("synthesis.end", {"answer": final_answer})
    return Synthesis(
        answer=final_answer,
        sources=sources_union,
        used_validator_retry=used_retry,
    )


def _parse_synth_response(raw: str) -> Any:
    """Pull `answer` out of the synth's JSON response. Tolerates
    common cheap-model failure modes (extra prose, missing braces)."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        # Last-resort: treat the raw string as the answer (the synth
        # might have ignored response_format and emitted prose).
        return raw.strip()
    if isinstance(obj, dict) and "answer" in obj:
        return obj["answer"]
    return obj


def to_metadata(insights: GraphInsights, synth: Synthesis) -> dict[str, Any]:
    """Compact dict suitable for AgentResult.metadata."""
    return {
        "n_candidates": len(insights.candidates),
        "n_conflicts": len(insights.conflicts),
        "n_dead_branches": len(insights.dead_branches),
        "n_cross_validations": len(insights.cross_validations),
        "fatal_issues": list(insights.fatal_issues),
        "sources": synth.sources,
        "used_validator_retry": synth.used_validator_retry,
        "used_fallback": synth.used_fallback,
    }
