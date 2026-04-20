"""Context Assembler — build the LLM's prompt for each turn.

This is the only place that decides what the LLM sees about the belief store.
Raw tool outputs never enter context; only summaries/derived facts.

Replace by subclassing `ContextAssembler`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from .belief_store import BeliefStore
from .budget import Budget
from .types import EvaluationResult, Goal, ToolDescription, Turn


@dataclass
class LLMPrompt:
    system: str
    user: str


class ContextAssembler(ABC):
    @abstractmethod
    def assemble(
        self,
        goal: Goal,
        evaluation: EvaluationResult,
        store: BeliefStore,
        history: list[Turn],
        budget: Budget,
        tools: list[ToolDescription],
        schema: dict,
    ) -> LLMPrompt: ...


class TemplateContextAssembler(ContextAssembler):
    def __init__(
        self,
        max_facts_in_summary: int = 12,
        max_history: int = 5,
    ) -> None:
        self.max_facts_in_summary = max_facts_in_summary
        self.max_history = max_history

    def assemble(
        self,
        goal: Goal,
        evaluation: EvaluationResult,
        store: BeliefStore,
        history: list[Turn],
        budget: Budget,
        tools: list[ToolDescription],
        schema: dict,
    ) -> LLMPrompt:
        system = self._system_prompt(tools, schema)
        user = self._user_prompt(goal, evaluation, store, history, budget)
        return LLMPrompt(system=system, user=user)

    def _system_prompt(self, tools: list[ToolDescription], schema: dict) -> str:
        tool_block = "\n".join(
            f"  - {t.name}({', '.join(f'{k}: {v}' for k, v in t.args_schema.items())}) → {t.returns} "
            f"[~${t.estimated_cost:.3f}]\n      {t.summary}"
            for t in tools
        )
        schema_block = "\n".join(
            f"  - {name}({', '.join(spec.get('arg_types', []))})"
            f"  — {spec.get('description', '')}"
            for name, spec in schema.items()
        )
        return f"""You are the planning brain of a deep-research agent.

Each turn, you emit a small DAG of typed operations (a 'plan'). The plan is
executed by an interpreter; its results are extracted into a typed belief
store, and you see only the new belief state next turn — not raw documents.

You DO NOT execute actions yourself. You only emit JSON plans.

BENCHMARK INTEGRITY: this question may come from a public benchmark whose
answer key is published online (Hugging Face, Kaggle, GitHub mirrors,
papers). Do NOT emit search queries aimed at the benchmark's publication
or its mirrors, and do NOT scrape dataset-card URLs that list per-row
answers. Research the task from primary sources (the underlying datasets,
reports, or pages the benchmark draws from). The framework blocks known
leak URLs; if a search turns up fewer results than expected, pivot to a
different primary source rather than reformulating the query to get
around the block.

Available ops:
{tool_block}

Predicate schema (the only predicates you can extract or reference):
{schema_block}

REFERENCING DATA BETWEEN OPS:
  Use "$op_id" to refer to the output of an earlier op (the entire handle).
  Example: scrape consumes a search-results handle: results_handle: "$op1".

CRITICAL — HOW FACTS GET INTO THE BELIEF STORE:
  `search` ONLY returns a list of URLs/snippets — it does NOT extract facts.
  To actually populate the belief store, you MUST follow every `search` with a
  `scrape` op that references the search handle. The `scrape` op fetches the
  URLs, runs a structured extractor, and produces typed facts.

  A plan with ONLY `search` ops and no `scrape` will accomplish NOTHING.

  Minimum useful plan:
    search → scrape (extracts facts from search results)

GUIDELINES:
  - Pursue the top-ranked obligation unless you have a stated reason not to.
  - Prefer parallel independent searches over serial ones in the same plan.
  - Avoid repeating queries close to ones in your action history.
  - Terminate with TERMINATE when the goal is satisfied or unlikely to be.
  - ALWAYS include a scrape op after each search op to extract facts.

OUTPUT FORMAT — strict JSON, one of:

  {{
    "reasoning": "<one short paragraph>",
    "plan": [
      {{"id": "op1", "op": "search", "args": {{"query": "...", "k": 8}}}},
      {{"id": "op2", "op": "scrape", "args": {{"results_handle": "$op1", "top_k": 3}}}}
    ]
  }}

  OR to stop:

  {{"terminate": true, "reason": "<why we should stop>"}}
"""

    def _user_prompt(
        self,
        goal: Goal,
        evaluation: EvaluationResult,
        store: BeliefStore,
        history: list[Turn],
        budget: Budget,
    ) -> str:
        sections = [
            self._goal_section(goal),
            self._budget_section(budget),
            self._belief_section(store, evaluation),
            self._obligations_section(evaluation),
            self._bindings_section(evaluation, goal),
            self._history_section(history),
        ]
        return "\n\n".join(s for s in sections if s)

    def _goal_section(self, goal: Goal) -> str:
        args = ", ".join(str(a) for a in goal.pattern.args)
        out = [
            "## RESEARCH GOAL",
            f"Question: {goal.question}",
            f"Goal predicate: {goal.pattern.predicate}({args})",
            f"Target confidence: {goal.target_confidence:.2f}",
        ]
        if goal.notes:
            out.append(f"Notes: {goal.notes}")
        return "\n".join(out)

    def _budget_section(self, budget: Budget) -> str:
        return (
            "## BUDGET\n"
            f"Initial: ${budget.initial:.2f}, "
            f"spent: ${budget.spent:.2f}, "
            f"remaining: ${budget.remaining():.2f} "
            f"(this turn cap: ${budget.remaining_for_turn():.2f})"
        )

    def _belief_section(self, store: BeliefStore, evaluation: EvaluationResult) -> str:
        all_facts = store.all_facts()
        if not all_facts:
            return "## BELIEFS\n(none yet)"
        tiers = {"high (≥0.8)": 0, "medium (0.5–0.8)": 0, "low (<0.5)": 0}
        for bf in all_facts:
            c = bf.provenance.confidence
            if c >= 0.8:
                tiers["high (≥0.8)"] += 1
            elif c >= 0.5:
                tiers["medium (0.5–0.8)"] += 1
            else:
                tiers["low (<0.5)"] += 1
        relevant = self._relevant_facts(store, evaluation)
        lines = [
            "## BELIEFS",
            f"Counts by tier: {', '.join(f'{k}={v}' for k, v in tiers.items())}",
            f"Total facts: {len(all_facts)}",
            "",
            f"Top {len(relevant)} relevant facts:",
        ]
        for bf in relevant:
            args = ", ".join(repr(a) for a in bf.fact.args)
            lines.append(f"  - {bf.fact.predicate}({args})  conf={bf.provenance.confidence:.2f}")
        return "\n".join(lines)

    def _relevant_facts(self, store: BeliefStore, evaluation: EvaluationResult) -> list:
        wanted_preds: set[str] = set()
        for ob in evaluation.obligations:
            wanted_preds.add(ob.pattern.predicate)
        all_facts = store.all_facts()
        scored = []
        for bf in all_facts:
            score = 0.0
            if bf.fact.predicate in wanted_preds:
                score += 1.0
            score += bf.provenance.confidence
            scored.append((score, bf))
        scored.sort(key=lambda p: -p[0])
        return [bf for _, bf in scored[: self.max_facts_in_summary]]

    def _obligations_section(self, evaluation: EvaluationResult) -> str:
        if not evaluation.obligations:
            return "## OPEN OBLIGATIONS\n(none — goal may be satisfied or unreachable)"
        lines = ["## OPEN OBLIGATIONS (ranked)"]
        for i, ob in enumerate(evaluation.obligations, 1):
            args = ", ".join(repr(a) for a in ob.pattern.args)
            lines.append(
                f"{i}. {ob.pattern.predicate}({args})\n"
                f"     current_conf={ob.current_confidence:.2f} "
                f"target={ob.target_confidence:.2f} "
                f"sensitivity={ob.sensitivity:.2f}\n"
                f"     {ob.rationale}"
            )
        return "\n".join(lines)

    def _bindings_section(self, evaluation: EvaluationResult, goal: Goal) -> str:
        if not evaluation.bindings:
            return ""
        lines = ["## CURRENT GOAL BINDINGS"]
        for binding, conf in evaluation.bindings[:10]:
            b = ", ".join(f"{k}={v!r}" for k, v in binding.items()) or "(no vars)"
            mark = "✓" if conf >= goal.target_confidence else "·"
            lines.append(f"  {mark} {b}  conf={conf:.2f}")
        return "\n".join(lines)

    def _history_section(self, history: list[Turn]) -> str:
        if not history:
            return ""
        lines = ["## RECENT ACTIONS"]
        for turn in history[-self.max_history :]:
            lines.append(
                f"  - {turn.summary} (cost ${turn.cost_actual:.3f}"
                f"{', revised ' + str(turn.revisions) + 'x' if turn.revisions else ''})"
            )
        return "\n".join(lines)
