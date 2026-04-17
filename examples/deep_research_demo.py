"""Demo: run the Deep Research Agent end-to-end.

Two paths:

1) Pure-mock smoke test (no API keys needed). Uses a stubbed LLM that returns
   canned plans, and a mock search provider with one fixture. Verifies the loop
   wires together correctly.

2) Real-API run (requires ANTHROPIC_API_KEY; optionally GOOGLE_AIS_API_KEY for
   Gemini-backed search). Anthropic Claude as the planner and synthesizer; the
   Gemini search-grounding API as a URL surface.

Run:
    python examples/deep_research_demo.py            # mock
    python examples/deep_research_demo.py --real     # real APIs
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from ds.agents.deep_research import (
    Budget,
    DeepResearchAgent,
    MockLLMClient,
    MockSearchProvider,
    Orchestrator,
)
from ds.agents.deep_research.acquisition import (
    DefaultAcquisitionBackend,
    HttpFetcher,
    LLMExtractor,
    SearchResult,
)


# --- Mock LLM that mimics planner/extractor/init/synthesis ---------------

INIT_RESPONSE = {
    "goal": {
        "predicate": "founded_by",
        "args": ["X", "anthropic"],
        "target_confidence": 0.7,
        "notes": "X is a person who co-founded Anthropic.",
    },
    "schema": {
        "founded_by": {
            "arity": 2,
            "arg_types": ["person", "company"],
            "description": "Person co-founded company.",
        },
        "worked_at": {
            "arity": 2,
            "arg_types": ["person", "company"],
            "description": "Person previously worked at company.",
        },
    },
    "rules": [],
}

PLAN_RESPONSE = {
    "reasoning": "Search for Anthropic founders, then scrape top results.",
    "plan": [
        {"id": "op1", "op": "search", "args": {"query": "Anthropic founders", "k": 5}},
        {"id": "op2", "op": "scrape", "args": {"results_handle": "$op1", "top_k": 2}},
    ],
}

EXTRACT_RESPONSE = {
    "facts": [
        {
            "predicate": "founded_by",
            "args": ["Dario Amodei", "anthropic"],
            "confidence": 0.9,
            "rationale": "stated in source",
        },
        {
            "predicate": "founded_by",
            "args": ["Daniela Amodei", "anthropic"],
            "confidence": 0.9,
            "rationale": "stated in source",
        },
    ]
}

TERMINATE_RESPONSE = {"terminate": True, "reason": "facts found"}

SYNTH_RESPONSE = (
    "Anthropic was co-founded by Dario Amodei and Daniela Amodei in 2021."
)


def mock_route(system: str, user: str) -> str:
    if "designing the formal goal" in system:
        return json.dumps(INIT_RESPONSE)
    if "extract structured facts" in system:
        return json.dumps(EXTRACT_RESPONSE)
    if "writer for a deep-research" in system:
        return SYNTH_RESPONSE
    if "planning brain" in system:
        return json.dumps(TERMINATE_RESPONSE if "founded_by" in user and "Dario" in user else PLAN_RESPONSE)
    return json.dumps({"terminate": True, "reason": "unrecognized prompt"})


# --- Demo runs ------------------------------------------------------------

def run_mock() -> None:
    print("=== MOCK RUN ===")
    llm = MockLLMClient(route=mock_route)
    search = MockSearchProvider(
        fixtures={
            "anthropic": [
                SearchResult(
                    title="Anthropic — Wikipedia",
                    url="https://en.wikipedia.org/wiki/Anthropic",
                    snippet="Anthropic is an American AI safety startup founded in 2021 by Dario Amodei and Daniela Amodei.",
                ),
                SearchResult(
                    title="Anthropic homepage",
                    url="https://www.anthropic.com",
                    snippet="Anthropic is an AI safety company.",
                ),
            ]
        }
    )

    backend = DefaultAcquisitionBackend(
        search=search,
        fetcher=HttpFetcher(),
        extractor=LLMExtractor(llm=llm),
    )
    orch = Orchestrator(llm=llm, backend=backend, on_event=lambda k, p: print(f"  [{k}] {p}"))
    result = orch.run(
        question="Who founded Anthropic?",
        budget=Budget(initial=1.0),
    )
    print("\n--- ANSWER ---")
    print(result.answer)
    print(f"\nCost: ${result.cost:.4f}  Turns: {len(result.transcript)}  "
          f"Bindings: {len(result.bindings)}  Reason: {result.terminated_reason}")


def run_real() -> None:
    print("=== REAL RUN ===")
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY not set; aborting.", file=sys.stderr)
        sys.exit(2)

    use_gemini = bool(os.environ.get("GOOGLE_AIS_API_KEY"))
    if use_gemini:
        from ds.agents.deep_research.acquisition import GeminiSearchProvider
        search = GeminiSearchProvider()
    else:
        print("(no GOOGLE_AIS_API_KEY — falling back to MockSearchProvider)")
        search = None

    agent = DeepResearchAgent.with_defaults(
        search=search,
        budget_per_question=0.5,
        max_turns=4,
        log_events=True,
    )
    agent.setup()
    result = agent.answer("Who founded Anthropic, and where did the founders previously work?")
    print("\n--- ANSWER ---")
    print(result.answer)
    print(f"\nMetadata: {result.metadata}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--real", action="store_true", help="use real APIs (needs keys)")
    args = p.parse_args()
    if args.real:
        run_real()
    else:
        run_mock()


if __name__ == "__main__":
    main()
