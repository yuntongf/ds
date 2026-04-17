"""Agent interface for the deep-search bench."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentResult:
    answer: str
    metadata: dict[str, Any] = field(default_factory=dict)


class Agent(ABC):
    """Implement this interface to plug in a deep-search agent.

    The agent is dataset-agnostic: it receives a question string and
    returns free-text. Benchmarks handle evaluation on their own.
    """

    name: str = "unnamed-agent"

    def setup(self) -> None:
        """Initialize clients, models, indexes. Called once before any calls."""

    def teardown(self) -> None:
        """Release resources. Called once after the final call."""

    @abstractmethod
    def answer(self, question: str, **kwargs: Any) -> AgentResult:
        """Run the agent on a question and return an AgentResult."""
