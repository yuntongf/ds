"""Gemini 2.5 Flash + Google Search grounding — the notebook's default agent."""

from __future__ import annotations

import time
from typing import Any

from ds.agent import Agent, AgentResult
from ds.config import get_google_ais_key


class GeminiSearchAgent(Agent):
    name = "gemini-search"

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.name = f"gemini-search-{model}"
        self._api_key = api_key
        self._client = None

    def setup(self) -> None:
        from google import genai
        self._client = genai.Client(api_key=get_google_ais_key(self._api_key))

    def answer(self, question: str, **_: Any) -> AgentResult:
        from google.genai.types import GenerateContentConfig, GoogleSearch, Tool

        t0 = time.time()
        resp = self._client.models.generate_content(  # type: ignore[union-attr]
            model=self.model,
            contents=question,
            config=GenerateContentConfig(
                tools=[Tool(google_search=GoogleSearch())],
            ),
        )
        latency = time.time() - t0
        return AgentResult(
            answer=resp.text or "",
            metadata={"model": self.model, "latency": latency},
        )
