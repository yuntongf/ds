"""Layer 3: a single expensive synthesis pass over verified evidence.

No searches at this layer — just careful reasoning over the package the
reconciler produced. The expensive model earns its cost here because:

- the failure mode at synthesis is precision (off-by-one on filters,
  wrong tie-breaking, missed edge cases) and bigger models are
  meaningfully better at exactly that;
- the inputs are already small (one cluster summary per sub-question),
  so the per-call cost is bounded.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .llm import LLMClient, message_text
from .logger import Logger, NullLogger
from .primitives import UNKNOWN
from .reconcile import ReconciledCluster, ReconciliationResult


SYNTHESIS_SYSTEM = """\
You are the final synthesizer. You will receive:

- the original QUESTION,
- VERIFIED FINDINGS: sub-answers that multiple independent agents \
agreed on (or that a judge resolved),
- ADDITIONAL CONTRIBUTIONS: sub-answers only one agent produced — \
weaker evidence, but sometimes uniquely useful.

Your job:
1. Apply the question's filter logic precisely (≥ vs >, exact dates, \
edition semantics, "at least N" vs "exactly N", etc.).
2. Compose the final answer from the verified findings. Treat \
contributions as supplementary unless the question depends on them.
3. If the verified findings genuinely don't support an answer, say so \
in one short line — no apology, no recap.
4. Never search, never invent, never use outside knowledge beyond what \
appears in the inputs.

Output: just the answer, in the format the question implies. Lists \
go one per line. Numbers go as numbers. No preamble, no methodology, \
no caveats."""


def _format_clusters(clusters: list[ReconciledCluster]) -> str:
    """Render clusters as evidence blocks for the synth prompt.

    Each block shows the verdict, agreement type, sources, AND a
    "via:" chain — one line per cluster member describing the
    pipeline that produced its answer (search query → fetch URLs →
    extract prompt → answer). The chain lets the synthesizer cite
    chain-of-evidence in its final composition rather than just
    listing source URLs."""
    if not clusters:
        return "(none)"
    blocks = []
    for c in clusters:
        value = c.value if c.value is not UNKNOWN else "UNKNOWN"
        sources = ", ".join(c.sources[:5]) or "(no sources)"
        via_lines = []
        for i, m in enumerate(c.members):
            if m.pipeline:
                via_lines.append(f"    [member {i}] {m.pipeline}")
        via_block = (
            "\n  via:\n" + "\n".join(via_lines) if via_lines else ""
        )
        blocks.append(
            f"- intent: {c.intent}\n"
            f"  value: {json.dumps(value, default=str)}\n"
            f"  confidence: {c.confidence}\n"
            f"  agreement: {c.agreement}\n"
            f"  sources: {sources}{via_block}"
        )
    return "\n".join(blocks)


@dataclass
class Synthesis:
    answer: str
    sources: list[str]
    used_proposer_fallback: bool


def synthesize(
    question: str,
    reconciled: ReconciliationResult,
    *,
    llm: LLMClient,
    tier: str = "expensive",
    logger: Logger | None = None,
) -> Synthesis:
    """One careful pass over clean evidence. Returns final answer + citations."""
    log = logger or NullLogger()
    verified = reconciled.verified()
    singletons = reconciled.singletons()

    if not verified and not singletons:
        # Nothing to synthesize — fall back to the most confident
        # proposer's free-text answer if any. This is a safety net for
        # when proposers all return prose without committing through the
        # extract primitive (some hint variants encourage that).
        for ans in reconciled.proposer_answers:
            if ans and ans.strip():
                log.log(
                    "warning",
                    {"message": "no clusters; falling back to proposer answer"},
                )
                log.log("synthesis.end", {"answer": ans.strip()})
                return Synthesis(answer=ans.strip(), sources=[], used_proposer_fallback=True)
        log.log("warning", {"message": "no clusters and no proposer answer"})
        log.log("synthesis.end", {"answer": ""})
        return Synthesis(answer="", sources=[], used_proposer_fallback=False)

    log.log(
        "synthesis.start",
        {"n_verified": len(verified), "n_singletons": len(singletons), "tier": tier},
    )
    user = (
        f"QUESTION: {question}\n\n"
        f"VERIFIED FINDINGS:\n{_format_clusters(verified)}\n\n"
        f"ADDITIONAL CONTRIBUTIONS:\n{_format_clusters(singletons)}"
    )
    resp = llm.chat(
        [
            {"role": "system", "content": SYNTHESIS_SYSTEM},
            {"role": "user", "content": user},
        ],
        tier=tier,
        temperature=0.0,
        max_tokens=1024,
        caller="synthesize",
    )
    answer = message_text(resp.choices[0].message).strip()
    sources: list[str] = []
    seen: set[str] = set()
    for c in verified + singletons:
        for u in c.sources:
            if u and u not in seen:
                seen.add(u)
                sources.append(u)
    log.log("synthesis.end", {"answer": answer})
    return Synthesis(answer=answer, sources=sources, used_proposer_fallback=False)


def to_metadata(reconciled: ReconciliationResult, synth: Synthesis) -> dict[str, Any]:
    """Compact dict suitable for AgentResult.metadata."""
    return {
        "n_clusters": len(reconciled.clusters),
        "n_verified": len(reconciled.verified()),
        "n_singletons": len(reconciled.singletons()),
        "sources": synth.sources,
        "used_proposer_fallback": synth.used_proposer_fallback,
        "proposer_answers": reconciled.proposer_answers,
    }
