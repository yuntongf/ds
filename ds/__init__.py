"""ds-bench: pluggable deep-search agent evaluation across multiple benchmarks."""

from ds.agent import Agent, AgentResult
from ds.benchmark import Benchmark
from ds.evaluator import EvalResult, Evaluator, SequentialEvaluator
from ds.question import BenchmarkQuestion
from ds.registry import (
    available_agents,
    available_benchmarks,
    get_agent_factory,
    get_benchmark,
    register_agent,
    register_benchmark,
)
from ds.runner import BenchmarkRun, QuestionResult, Runner

# Trigger side-effect imports that populate the registries.
from ds import agents as _agents  # noqa: F401
from ds import benchmarks as _benchmarks  # noqa: F401

__all__ = [
    "Agent",
    "AgentResult",
    "Benchmark",
    "BenchmarkQuestion",
    "BenchmarkRun",
    "EvalResult",
    "Evaluator",
    "QuestionResult",
    "Runner",
    "SequentialEvaluator",
    "available_agents",
    "available_benchmarks",
    "get_agent_factory",
    "get_benchmark",
    "register_agent",
    "register_benchmark",
]
