"""Multi-agent pipeline for sundae.

Architecture::

    user query
        │
        ▼
    Planner ──► N expanded sub-queries
                    │
                    ▼
              Actors (parallel SundaeAgent runs — one per sub-query)
                    │
                    ▼
              Critic (scores each actor result)
                    │
                    ▼
              Synthesizer (merges scored results into final answer)

Everything is prompt-engineered. Planner, Critic, and Synthesizer are
single non-streaming LLM calls. Actors are full ``SundaeAgent`` runs
with the regular tool loop.
"""

from ds.agents.sundae.pipeline.orchestrator import SundaePipelineAgent

__all__ = ["SundaePipelineAgent"]
