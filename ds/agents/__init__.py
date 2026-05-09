"""Register built-in agent factories."""

from ds.registry import register_agent


def _gemini_search(**kw):
    from ds.agents.gemini_search import GeminiSearchAgent
    return GeminiSearchAgent(**kw)


def _anthropic(**kw):
    from ds.agents.anthropic_agent import AnthropicAgent
    return AnthropicAgent(**kw)


def _openai(**kw):
    from ds.agents.openai_agent import OpenAIAgent
    return OpenAIAgent(**kw)


def _dummy(**kw):
    from ds.agent import Agent, AgentResult

    class DummyAgent(Agent):
        name = "dummy"

        def answer(self, question, **_):
            return AgentResult(answer="I don't know.")

    return DummyAgent(**kw)


def _deep_research(**kw):
    import os
    from ds.agents.deep_research import DeepResearchAgent

    kw.setdefault("log_events", True)
    if "search" not in kw:
        kw["search"] = _pick_search_provider()
    return DeepResearchAgent.with_defaults(**kw)


def _sundae(**kw):
    from ds.agents.sundae import SundaeAgent
    return SundaeAgent(**kw)


def _dsql(**kw):
    from ds.agents.dsql import DsqlAgent
    return DsqlAgent(**kw)


def _leeuwen(**kw):
    from ds.agents.leeuwen import LeeuwenAgent
    return LeeuwenAgent(**kw)


def _baseline_react(**kw):
    from ds.agents.baseline_react import BaselineReActAgent
    return BaselineReActAgent(**kw)


def _pick_search_provider():
    import os
    if os.environ.get("GOOGLE_AIS_API_KEY"):
        try:
            from ds.agents.deep_research.acquisition import GeminiSearchProvider
            return GeminiSearchProvider()
        except Exception:  # noqa: BLE001
            pass
    try:
        from ds.agents.deep_research.acquisition import DuckDuckGoSearchProvider
        return DuckDuckGoSearchProvider()
    except ImportError:
        pass
    return None  # falls back to MockSearchProvider in with_defaults()


register_agent("gemini-search", _gemini_search)
register_agent("anthropic", _anthropic)
register_agent("openai", _openai)
register_agent("dummy", _dummy)
register_agent("deep-research", _deep_research)
register_agent("sundae", _sundae)
register_agent("dsql", _dsql)
register_agent("leeuwen", _leeuwen)
register_agent("baseline-react", _baseline_react)
