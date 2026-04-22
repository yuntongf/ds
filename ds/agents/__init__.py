"""Register built-in agent factories."""

from ds.registry import register_agent


def _gemini_search(**kw):
    from ds.agents.gemini_search import GeminiSearchAgent
    return GeminiSearchAgent(**kw)


def _anthropic(**kw):
    from ds.agents.anthropic_agent import AnthropicAgent
    return AnthropicAgent(**kw)


def _anthropic_ptc(**kw):
    from ds.agents.anthropic_agent import AnthropicPTCAgent
    return AnthropicPTCAgent(**kw)


def _openai(**kw):
    from ds.agents.openai_agent import OpenAIAgent
    return OpenAIAgent(**kw)


def _openai_code(**kw):
    from ds.agents.openai_agent import OpenAICodeExecAgent
    return OpenAICodeExecAgent(**kw)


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


def _sundae_bare(**kw):
    from ds.agents.sundae_bare import SundaeBareAgent
    return SundaeBareAgent(**kw)


def _sundae_state(**kw):
    from ds.agents.sundae_state import SundaeStateAgent
    return SundaeStateAgent(**kw)


def _sundae_sandbox(**kw):
    from ds.agents.sundae_sandbox import SundaeSandboxAgent
    return SundaeSandboxAgent(**kw)


def _sundae_ensemble(**kw):
    from ds.agents.sundae_ensemble import SundaeEnsembleAgent
    return SundaeEnsembleAgent(**kw)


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
register_agent("anthropic-ptc", _anthropic_ptc)
register_agent("openai", _openai)
register_agent("openai-code", _openai_code)
register_agent("dummy", _dummy)
register_agent("deep-research", _deep_research)
register_agent("sundae", _sundae)
register_agent("sundae-bare", _sundae_bare)
register_agent("sundae-state", _sundae_state)
register_agent("sundae-sandbox", _sundae_sandbox)
register_agent("sundae-ensemble", _sundae_ensemble)
