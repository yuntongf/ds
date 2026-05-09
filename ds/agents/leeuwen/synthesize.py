"""Layer 3: a single expensive synthesis pass over the hop DAG.

The reconciler produces a hop-centric DAG with no analyzer step:
each leaf hop carries one or more committed values from different
perturbations, plus the search/fetch/extract lineage that produced
each value. The synth's job is to read the DAG, pick the single best
final answer from the leaves, and emit it.

The synth's response is passed through verbatim (modulo JSON parsing
of the `answer` field). No validator, no retry, no fallback — the
LLM is trusted to pick a sensible answer from the DAG. Format
mismatches between the synth's restating of a value and the literal
leaf-committed value (capitalisation, whitespace, quoted-list-vs-list)
should not block the answer from surfacing."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from .llm import LLMClient, message_text
from .logger import Logger, NullLogger
from .reconcile import HopDAG
from .reconcile.format import collect_sources, format_dag

SYNTHESIS_SYSTEM = """\
You receive a per-perturbation reasoning chain (a hop DAG) from a
multi-perturbation research ensemble. Each PATH in the DAG starts at
a root hop (the first sub-question) and walks through ordered hops
to a LEAF hop (the perturbation's final answer). Hops with similar
goals across perturbations are MERGED into one node carrying multiple
member commits.

Your job: pick the single best FINAL answer from the leaf hops'
committed values, OR report "Insufficient evidence:" when no leaf
gives a usable answer.

Each hop node lists:
- goal: the sub-question for that hop
- members: per-perturbation commits, each with its committed_value
  and a search → fetch → extract lineage that produced the value
- parent_ids: which prior hops fed into this one
- is_leaf: True when no downstream hop consumes this one
- (per member) is_surrogate: True when the lineage was inferred from
  trace recency rather than direct derived_from chaining; treat such
  evidence as slightly weaker

DECISION RULES:
1. Your answer's VALUE must be present as some leaf hop's
   committed_value. You cannot invent a value the DAG didn't surface.
2. Prefer leaf hops where multiple perturbations agreed on the same
   committed_value (higher member count on the merged hop).
3. Prefer leaves whose lineage chain reads as on-topic for the root
   question — searches/fetches/extracts that align with the question's
   subject matter.
4. When two leaves give different answers, pick the one whose chain
   has more independent sources (different fetch URLs across members).
5. Answer with the leaf's committed_value verbatim — match formatting,
   capitalization, list order.
6. Output "Insufficient evidence:" + a one-sentence reason when:
   - no leaves exist (no perturbation reached a final commit), or
   - every leaf's lineage is structurally off-topic.

OUTPUT FORMAT (mandatory JSON):
  {"answer": <value>, "reasoning": "<one short sentence>"}
"""


# ── Public entry point ──────────────────────────────────────────────


@dataclass
class Synthesis:
    answer: str
    sources: list[str]


def synthesize(
    question: str,
    dag: HopDAG,
    *,
    llm: LLMClient,
    tier: str = "expensive",
    logger: Logger | None = None,
) -> Synthesis:
    """One careful pass over the hop DAG. Returns the final answer
    plus the union of fetch URLs across every member's lineage.

    Pass-through: the synth's response is parsed (JSON `answer` field
    when present, otherwise raw text) and returned as-is. No
    validator, no retry, no fallback. The LLM is trusted to pick a
    sensible answer from the DAG; format mismatches between the
    LLM's restating and a leaf's literal committed value (whitespace,
    quoting) shouldn't block the answer from surfacing."""
    log = logger or NullLogger()
    sources_union = collect_sources(dag)
    leaves = dag.leaves()

    # Hard short-circuit: no leaves means no perturbation reached a
    # successful commit. The synth has nothing to pick from, so we
    # save an LLM call and return the canonical insufficient-evidence
    # message directly.
    if not leaves:
        log.log(
            "warning",
            {"message": "no leaf hops in DAG; reporting insufficient evidence"},
        )
        msg = "Insufficient evidence: no perturbation reached a final commit."
        log.log("synthesis.end", {"answer": msg})
        return Synthesis(answer=msg, sources=sources_union)

    log.log(
        "synthesis.start",
        {
            "n_nodes": len(dag.nodes),
            "n_leaves": len(leaves),
            "tier": tier,
        },
    )

    user = format_dag(question, dag)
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

    final_answer = (
        answer_value
        if isinstance(answer_value, str)
        else json.dumps(answer_value, default=str)
    )
    log.log("synthesis.end", {"answer": final_answer})
    return Synthesis(answer=final_answer, sources=sources_union)


def _parse_synth_response(raw: str) -> Any:
    """Pull `answer` out of the synth's JSON response. Tolerates
    common cheap-model failure modes (extra prose, missing braces)."""
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        return raw.strip()
    if isinstance(obj, dict) and "answer" in obj:
        return obj["answer"]
    return obj


def to_metadata(dag: HopDAG, synth: Synthesis) -> dict[str, Any]:
    """Compact dict suitable for AgentResult.metadata."""
    return {
        "n_nodes": len(dag.nodes),
        "n_leaves": len(dag.leaves()),
        "n_roots": len(dag.roots()),
        "sources": synth.sources,
    }
