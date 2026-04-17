"""Deep Research Agent — modular vertical slice.

Top-level entry point is `DeepResearchAgent` (implements `ds.Agent`). All other
exports are interfaces/implementations for the seven layers; swap them at
construction time to replace pieces.
"""

from .agent import DeepResearchAgent
from .belief_store import BeliefStore, InMemoryBeliefStore
from .budget import Budget
from .context_assembler import ContextAssembler, TemplateContextAssembler
from .evaluator import Evaluator, GoalDirectedEvaluator
from .execution_layer import DefaultExecutionLayer, ExecutionLayer
from .acquisition import (
    AcquisitionBackend,
    DefaultAcquisitionBackend,
    DuckDuckGoSearchProvider,
    MockSearchProvider,
    SearchProvider,
)
from .llm import AnthropicLLMClient, LLMClient, MockLLMClient, OpenAILLMClient
from .llm_agent import LLMAgent
from .orchestrator import Orchestrator
from .types import (
    Atom,
    BoundFact,
    EvaluationResult,
    Fact,
    Goal,
    Obligation,
    Op,
    Pattern,
    Plan,
    Predicate,
    Provenance,
    ResearchResult,
    Rule,
    Source,
    TerminatePlan,
    Turn,
)

__all__ = [
    "AcquisitionBackend",
    "AnthropicLLMClient",
    "Atom",
    "BeliefStore",
    "BoundFact",
    "Budget",
    "ContextAssembler",
    "DefaultAcquisitionBackend",
    "DefaultExecutionLayer",
    "DeepResearchAgent",
    "DuckDuckGoSearchProvider",
    "EvaluationResult",
    "Evaluator",
    "ExecutionLayer",
    "Fact",
    "Goal",
    "GoalDirectedEvaluator",
    "InMemoryBeliefStore",
    "LLMAgent",
    "LLMClient",
    "MockLLMClient",
    "MockSearchProvider",
    "OpenAILLMClient",
    "Obligation",
    "Op",
    "Orchestrator",
    "Pattern",
    "Plan",
    "Predicate",
    "Provenance",
    "ResearchResult",
    "Rule",
    "SearchProvider",
    "Source",
    "TemplateContextAssembler",
    "TerminatePlan",
    "Turn",
]
