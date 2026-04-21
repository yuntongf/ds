"""Sundae — friday-style research agent with a per-turn sandbox.

Public surface:

- :class:`SundaeAgent` — main entry point (implements ``ds.Agent``).
- :mod:`sundae.core` — tool registry, event bus, agentic loop, LLM helpers.
- :mod:`sundae.sandbox` — per-turn scratch filesystem + subprocess runner.
- :mod:`sundae.tools` — built-in tools (imported for side-effect registration).
"""

# Trigger .env load from ds.config so OPENROUTER_API_KEY etc. are populated
# even when sundae is imported before any ds-bench entry point runs.
import ds.config  # noqa: F401

from ds.agents.sundae.agent import SundaeAgent
from ds.agents.sundae.pipeline import SundaePipelineAgent

__all__ = ["SundaeAgent", "SundaePipelineAgent"]
