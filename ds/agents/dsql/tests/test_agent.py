"""Tests for the DsqlAgent wiring + the per-role model resolver."""
from __future__ import annotations

import os
from unittest.mock import patch

from ds.agents.dsql.agent import DsqlAgent
from ds.agents.dsql.code_generator import LLMCodeGenerator
from ds.agents.dsql.interfaces.llm import resolve_model


# ── resolver ────────────────────────────────────────────────────────────


def _clear_model_env() -> dict[str, str]:
    """Strip every env var the resolver reads so each test starts clean."""
    return {
        "DSQL_CODE_GEN_MODEL": "",
        "DSQL_SEMANTIC_MODEL": "",
        "DSQL_MODEL": "",
        "SUNDAE_MODEL": "",
        "OPENROUTER_API_KEY": "",
    }


def test_resolve_model_uses_role_specific_env_first():
    with patch.dict(
        os.environ,
        {
            **_clear_model_env(),
            "DSQL_CODE_GEN_MODEL": "openai/gpt-4o-mini",
            "DSQL_SEMANTIC_MODEL": "anthropic/claude-sonnet-4-5",
            "DSQL_MODEL": "openai/gpt-fallback",
        },
        clear=False,
    ):
        assert resolve_model(role="code_gen") == "openai/gpt-4o-mini"
        assert resolve_model(role="semantic") == "anthropic/claude-sonnet-4-5"


def test_resolve_model_falls_back_to_dsql_model_when_role_specific_unset():
    with patch.dict(
        os.environ,
        {**_clear_model_env(), "DSQL_MODEL": "openai/gpt-shared"},
        clear=False,
    ):
        assert resolve_model(role="code_gen") == "openai/gpt-shared"
        assert resolve_model(role="semantic") == "openai/gpt-shared"


def test_resolve_model_explicit_spec_beats_env():
    """An explicit `spec` always wins, even over role-specific env."""
    with patch.dict(
        os.environ,
        {**_clear_model_env(), "DSQL_CODE_GEN_MODEL": "should-not-win"},
        clear=False,
    ):
        assert resolve_model("explicit/model", role="code_gen") == "explicit/model"


def test_resolve_model_routes_through_openrouter_when_key_set():
    with patch.dict(
        os.environ,
        {
            **_clear_model_env(),
            "DSQL_SEMANTIC_MODEL": "anthropic/claude-sonnet-4-5",
            "OPENROUTER_API_KEY": "sk-or-test",
        },
        clear=False,
    ):
        assert (
            resolve_model(role="semantic")
            == "openrouter/anthropic/claude-sonnet-4-5"
        )


def test_resolve_model_routes_bare_model_names_through_openrouter_too():
    """When OPENROUTER_API_KEY is set, the prefix is unconditional —
    even bare model names (no vendor `/`) get `openrouter/` prepended,
    so a stray `DSQL_SEMANTIC_MODEL=gpt-4o-mini` doesn't fall through
    to a direct OpenAI call requiring OPENAI_API_KEY."""
    with patch.dict(
        os.environ,
        {
            **_clear_model_env(),
            "DSQL_SEMANTIC_MODEL": "gpt-4o-mini",
            "OPENROUTER_API_KEY": "sk-or-test",
        },
        clear=False,
    ):
        assert resolve_model(role="semantic") == "openrouter/gpt-4o-mini"


def test_resolve_model_already_openrouter_prefixed_is_left_alone():
    """An explicit `openrouter/...` id is never double-prefixed."""
    with patch.dict(
        os.environ,
        {**_clear_model_env(), "OPENROUTER_API_KEY": "sk-or-test"},
        clear=False,
    ):
        assert (
            resolve_model("openrouter/anthropic/claude-sonnet-4-5")
            == "openrouter/anthropic/claude-sonnet-4-5"
        )


def test_resolve_model_no_openrouter_key_uses_direct_provider():
    """Without OPENROUTER_API_KEY the model id passes through unchanged
    so litellm uses the direct provider (requires that provider's key)."""
    with patch.dict(
        os.environ,
        {**_clear_model_env(), "DSQL_MODEL": "openai/gpt-4o-mini"},
        clear=False,
    ):
        assert resolve_model() == "openai/gpt-4o-mini"


def test_resolve_model_strips_openrouter_prefix_when_key_is_unset():
    """A stale `openrouter/...` id from a previous run must NOT trap the
    user on openrouter once they unset OPENROUTER_API_KEY — the prefix
    is peeled so litellm routes through the inner provider directly."""
    with patch.dict(
        os.environ,
        {
            **_clear_model_env(),
            "DSQL_MODEL": "openrouter/openai/gpt-4o-mini",
        },
        clear=False,
    ):
        assert resolve_model() == "openai/gpt-4o-mini"
    with patch.dict(
        os.environ,
        {
            **_clear_model_env(),
            "DSQL_SEMANTIC_MODEL": "openrouter/anthropic/claude-sonnet-4-5",
        },
        clear=False,
    ):
        assert (
            resolve_model(role="semantic") == "anthropic/claude-sonnet-4-5"
        )


def test_resolve_model_role_none_skips_role_specific_lookup():
    """Without a role, role-specific env vars are ignored — backward
    compatibility for callers that don't pass `role`."""
    with patch.dict(
        os.environ,
        {
            **_clear_model_env(),
            "DSQL_CODE_GEN_MODEL": "should-be-ignored",
            "DSQL_MODEL": "shared/model",
        },
        clear=False,
    ):
        assert resolve_model() == "shared/model"


# ── agent wiring ────────────────────────────────────────────────────────


def test_agent_builds_two_distinct_clients_when_no_llm_injected():
    """When the user doesn't inject a single shared LLM, the agent
    constructs separate clients for code-gen and semantic primitives so
    each role can resolve its own model from .env."""
    with patch.dict(
        os.environ,
        {
            **_clear_model_env(),
            "DSQL_CODE_GEN_MODEL": "openai/gpt-4o-mini",
            "DSQL_SEMANTIC_MODEL": "anthropic/claude-sonnet-4-5",
        },
        clear=False,
    ):
        agent = DsqlAgent(quiet=True)
        agent.setup()
        assert agent._interpreter is not None
        primitives_llm = agent._interpreter.primitives.llm
        code_gen = agent._interpreter.gen
        assert isinstance(code_gen, LLMCodeGenerator)
        # Distinct client instances per role.
        assert primitives_llm is not code_gen.llm
        # Each client carries its role-resolved model id.
        assert primitives_llm.model.endswith("anthropic/claude-sonnet-4-5")
        assert code_gen.llm.model.endswith("openai/gpt-4o-mini")


def test_agent_constructor_args_override_env():
    with patch.dict(
        os.environ,
        {
            **_clear_model_env(),
            "DSQL_CODE_GEN_MODEL": "env/code-gen",
            "DSQL_SEMANTIC_MODEL": "env/semantic",
        },
        clear=False,
    ):
        agent = DsqlAgent(
            quiet=True,
            code_gen_model="explicit/code-gen",
            semantic_model="explicit/semantic",
        )
        agent.setup()
        assert agent._interpreter is not None
        assert agent._interpreter.gen.llm.model.endswith("explicit/code-gen")
        assert agent._interpreter.primitives.llm.model.endswith("explicit/semantic")


def test_agent_shares_one_client_when_llm_is_injected():
    """Tests / custom wiring that inject `llm=` should not get split into
    two clients — backward compatibility."""
    from ds.agents.dsql.interfaces.llm import CallableLLM

    shared = CallableLLM(
        ask_fn=lambda q, d: "",
        generate_fn=lambda p: "",
        judge_fn=lambda c, e: "",
    )
    agent = DsqlAgent(quiet=True, llm=shared)
    agent.setup()
    assert agent._interpreter is not None
    assert agent._interpreter.primitives.llm is shared
    assert agent._interpreter.gen.llm is shared
