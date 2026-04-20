"""Bootstrap — one-shot initialization (question → goal/schema/rules) and one-shot
final synthesis (belief store → natural-language answer).

Both use the same `LLMClient` as the planning agent. They live separately because
they are run-edge events, not loop steps. Replace by passing alternative
implementations into the Orchestrator.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from .belief_store import BeliefStore
from .llm import LLMClient
from .types import Atom, EvaluationResult, Goal, Pattern, Predicate, Rule


@dataclass
class InitOutput:
    goal: Goal
    schema: dict[str, dict]                  # predicate name -> {arity, arg_types, description}
    predicates: list[Predicate]
    rules: list[Rule]


# --- Initialization -------------------------------------------------------

_INIT_SYSTEM = """You are designing the formal goal for a deep-research agent.
Given a research question in English, output a JSON object describing:
  - a goal predicate (predicate name + ground/variable arg list)
  - a schema of predicates (each with arity, arg types, brief description)
  - 0 or more derivation rules (Datalog: head + body atoms over the schema)

Conventions:
  - Variables in atoms start with an uppercase letter (X, Person, Org).
  - Constants are strings or numbers.
  - Keep the schema tight (3–6 predicates). Don't invent unneeded predicates.

OUTPUT FORMAT — strict JSON:

{
  "goal": {
    "predicate": "critic_of",
    "args": ["X", "google_quantum_supremacy_2019"],
    "target_confidence": 0.7,
    "notes": "X must also satisfy european_academic(X)."
  },
  "schema": {
    "critic_of":         {"arity": 2, "arg_types": ["person", "claim"],
                          "description": "Person publicly criticized claim."},
    "european_academic": {"arity": 1, "arg_types": ["person"],
                          "description": "Person is a European academic."},
    "affiliated_with":   {"arity": 2, "arg_types": ["person", "org"],
                          "description": "Person works/worked at org."},
    "european_inst":     {"arity": 1, "arg_types": ["org"],
                          "description": "Organization is European."}
  },
  "rules": [
    {
      "name": "european_via_affiliation",
      "head": {"predicate": "european_academic", "args": ["X"]},
      "body": [
        {"predicate": "affiliated_with", "args": ["X", "O"]},
        {"predicate": "european_inst",   "args": ["O"]}
      ]
    }
  ]
}
"""


def initialize(question: str, llm: LLMClient) -> InitOutput:
    parsed, _ = llm.complete_json(
        _INIT_SYSTEM,
        f"Research question: {question}\n\nProduce the JSON.",
        max_tokens=1500,
    )
    if not isinstance(parsed, dict):
        raise ValueError(f"init returned non-object: {parsed!r}")
    schema = parsed.get("schema", {}) or {}
    if not isinstance(schema, dict):
        raise ValueError("init: schema must be an object")

    predicates = [
        Predicate(
            name=name,
            arity=int(spec.get("arity", len(spec.get("arg_types", [])))),
            arg_types=tuple(spec.get("arg_types", [])),
        )
        for name, spec in schema.items()
    ]

    rules: list[Rule] = []
    for raw in parsed.get("rules", []) or []:
        try:
            head = _parse_atom(raw["head"])
            body = tuple(_parse_atom(b) for b in raw.get("body", []))
        except (KeyError, TypeError):
            continue
        rules.append(
            Rule(
                head=head,
                body=body,
                judged=bool(raw.get("judged", False)),
                name=str(raw.get("name", "")),
            )
        )

    goal_raw = parsed.get("goal", {})
    if not isinstance(goal_raw, dict):
        raise ValueError("init: missing goal")
    goal = Goal(
        question=question,
        pattern=Pattern(
            predicate=str(goal_raw["predicate"]),
            args=tuple(goal_raw.get("args", [])),
        ),
        target_confidence=float(goal_raw.get("target_confidence", 0.7)),
        notes=str(goal_raw.get("notes", "")),
    )

    return InitOutput(goal=goal, schema=schema, predicates=predicates, rules=rules)


def _parse_atom(raw: dict) -> Atom:
    return Atom(predicate=str(raw["predicate"]), args=tuple(raw.get("args", [])))


# --- Synthesis ------------------------------------------------------------

_SYNTH_SYSTEM = """You are the writer for a deep-research agent.
Given the original question, the goal predicate, the current bindings (with
confidences), and a sample of supporting facts, produce a concise natural-
language answer. Cite source URLs inline as [<n>] where they appear in the
provided source list. Be honest about uncertainty if confidence is low.

Benchmark integrity: do not fill in the answer from recalled benchmark Q/A
pairs. Draw only from the bindings and facts the research loop actually
collected. If the belief store lacks the evidence to answer, say so
honestly — an empty or hedged answer is correct when the evidence is
missing; a confident answer sourced from memory of a benchmark publication
is not.
"""


def synthesize(
    question: str,
    goal: Goal,
    store: BeliefStore,
    evaluation: EvaluationResult,
    llm: LLMClient,
) -> str:
    bindings_repr = [
        {"binding": {k: str(v) for k, v in b.items()}, "confidence": round(c, 3)}
        for b, c in evaluation.bindings[:10]
    ]
    facts_repr = []
    for bf in store.all_facts()[:30]:
        facts_repr.append(
            {
                "fact": f"{bf.fact.predicate}({', '.join(repr(a) for a in bf.fact.args)})",
                "confidence": round(bf.provenance.confidence, 3),
            }
        )
    sources_repr: list[str] = []
    seen: set[str] = set()
    for bf in store.all_facts():
        for s in store.explain(bf.fact_id):
            url = s.detail_dict().get("url")
            if isinstance(url, str) and url and url not in seen:
                seen.add(url)
                sources_repr.append(url)
    sources_repr = sources_repr[:20]

    user = (
        f"Question: {question}\n"
        f"Goal predicate: {goal.pattern.predicate}({', '.join(str(a) for a in goal.pattern.args)})\n"
        f"Target confidence: {goal.target_confidence}\n\n"
        f"BINDINGS:\n{json.dumps(bindings_repr, indent=2)}\n\n"
        f"SAMPLE FACTS (up to 30):\n{json.dumps(facts_repr, indent=2)}\n\n"
        f"SOURCES (numbered):\n"
        + "\n".join(f"  [{i + 1}] {u}" for i, u in enumerate(sources_repr))
        + "\n\nWrite the final answer."
    )
    resp = llm.complete(_SYNTH_SYSTEM, user, max_tokens=1200)
    return resp.text.strip()
