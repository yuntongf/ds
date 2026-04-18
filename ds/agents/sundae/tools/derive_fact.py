"""``derive_fact`` — record an inferential step explicitly.

Every time you draw a conclusion from other facts — a candidate list,
a threshold decision, a set intersection — record it with this tool.
The discipline of stating the rule out loud is what prevents clean-
looking lineage from hiding hallucinated reasoning.

Returns the new fact's id so downstream derivations can reference it.
"""

from __future__ import annotations

from typing import Any

from ds.agents.sundae.core.tool import tool


@tool(
    "Record an inferential step as a fact. The claim is what you now "
    "believe; `from_` is the list of fact ids it's drawn from (either "
    "previously-captured tool-result fact ids like `f_abc12345` which "
    "are shown alongside each tool output, or prior derivation ids "
    "like `f_d001`); `rule` is a one-line statement of WHY this claim "
    "follows from those parents. Empty rule or empty from_ becomes a "
    "structural defect at verification. Use this every time you draw "
    "a conclusion — don't let inferences live only in your head."
)
def derive_fact(
    claim: str,
    from_: list[str],
    rule: str,
    _state: Any = None,
) -> str:
    """claim: What you now believe (e.g. "Luxembourg qualifies for ≥20% threshold")
    from_: IDs of parent facts this derivation rests on (from tool outputs' [fact:…] tags or earlier derivations)
    rule: One-line statement of why the claim follows from the parents
    """
    if _state is None or not hasattr(_state, "fact_store"):
        return "Error: fact store not wired."
    if not claim:
        return "Error: 'claim' is required."
    if not from_ or not isinstance(from_, list):
        return "Error: 'from_' must be a non-empty list of fact IDs."
    if not rule or not str(rule).strip():
        return (
            "Error: 'rule' is required — one line explaining why the "
            "claim follows from the parent facts. Silent inference is "
            "what this tool exists to prevent."
        )

    # Sanity check parents up front so the agent gets fast feedback.
    store = _state.fact_store
    missing = [str(fid) for fid in from_ if store.get(str(fid)) is None]
    if missing:
        return (
            f"Error: parent fact(s) not found: {missing}. Either you "
            f"mistyped an id, or you haven't yet captured the "
            f"underlying evidence as a fact. Re-check the [fact:…] "
            f"tags on recent tool outputs."
        )

    fact = store.record_derivation(claim=claim, from_=[str(x) for x in from_], rule=str(rule))
    return (
        f"recorded derivation {fact.id}\n"
        f"  claim: {fact.claim}\n"
        f"  from : {fact.source.get('from_')}\n"
        f"  rule : {fact.source.get('rule')}"
    )
