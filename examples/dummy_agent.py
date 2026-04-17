"""Smoke-test agent that returns a static string. Useful for bench plumbing."""

from __future__ import annotations

from typing import Any

from ds.agent import Agent, AgentResult


class DummyAgent(Agent):
    name = "dummy-static"

    def __init__(self, reply: str = "I don't know.") -> None:
        self.reply = reply

    def answer(self, question: str, **_: Any) -> AgentResult:
        return AgentResult(answer=self.reply)
