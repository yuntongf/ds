import time

from ds.agents.leeuwen.budget import Budget


def test_step_cap():
    b = Budget(max_steps=2)
    assert not b.exhausted()
    b.steps_used += 1
    assert not b.exhausted()
    b.steps_used += 1
    assert b.exhausted()


def test_search_cap():
    b = Budget(max_searches=1)
    b.searches_used = 1
    assert b.exhausted()


def test_time_cap():
    b = Budget(max_seconds=0.0)
    time.sleep(0.001)
    assert b.exhausted()


def test_token_cap_in_isolation():
    b = Budget(max_tokens=100)
    b.tokens_used = 100
    assert b.exhausted()


def test_remaining_never_negative():
    b = Budget(max_steps=1)
    b.steps_used = 5
    assert b.remaining()["steps"] == 0


# ── exhausted_reason: which cap tripped ─────────────────────────────


def test_exhausted_reason_none_when_unspent():
    assert Budget().exhausted_reason() is None


def test_exhausted_reason_reports_steps():
    b = Budget(max_steps=1)
    b.steps_used = 1
    assert b.exhausted_reason() == "max_steps"


def test_exhausted_reason_reports_searches():
    b = Budget(max_searches=1)
    b.searches_used = 1
    assert b.exhausted_reason() == "max_searches"


def test_exhausted_reason_reports_fetches():
    b = Budget(max_fetches=1)
    b.fetches_used = 1
    assert b.exhausted_reason() == "max_fetches"


def test_exhausted_reason_reports_tokens():
    b = Budget(max_tokens=10)
    b.tokens_used = 10
    assert b.exhausted_reason() == "max_tokens"


def test_exhausted_reason_reports_seconds():
    b = Budget(max_seconds=0.0)
    time.sleep(0.001)
    assert b.exhausted_reason() == "max_seconds"


def test_exhausted_reason_check_order_picks_steps_first():
    """When two caps trip at once, the field-order check wins. Documents
    behavior so a future re-order is intentional, not surprise."""
    b = Budget(max_steps=1, max_tokens=10)
    b.steps_used = 1
    b.tokens_used = 10
    assert b.exhausted_reason() == "max_steps"


# ── tokens_used is incremented via _on_llm_call when a budget is
# bound on the contextvar ──────────────────────────────────────────


def test_on_llm_call_credits_tokens_inside_budget_scope():
    """Direct unit test of the contextvar plumbing: with a budget
    bound, the agent's LLM-call hook bumps `tokens_used` by the call's
    total_tokens count."""
    from ds.agents.leeuwen import LeeuwenAgent
    from ds.agents.leeuwen.proposer import budget_scope

    agent = LeeuwenAgent(log_to_terminal=False)
    b = Budget(max_tokens=500)
    with budget_scope(b):
        agent._on_llm_call(
            {"prompt_tokens": 600, "completion_tokens": 100, "total_tokens": 700}
        )
    assert b.tokens_used == 700
    assert b.exhausted()  # past max_tokens=500


def test_on_llm_call_falls_back_to_prompt_plus_completion():
    """When the provider doesn't include `total_tokens`, sum prompt and
    completion instead — covers OpenRouter's occasional quirk where
    only the components are populated."""
    from ds.agents.leeuwen import LeeuwenAgent
    from ds.agents.leeuwen.proposer import budget_scope

    agent = LeeuwenAgent(log_to_terminal=False)
    b = Budget(max_tokens=10_000)
    with budget_scope(b):
        agent._on_llm_call({"prompt_tokens": 200, "completion_tokens": 50})
    assert b.tokens_used == 250


def test_on_llm_call_outside_budget_scope_is_a_noop():
    """Reconcile + synthesis-stage calls run outside any budget scope —
    they shouldn't crash, and they shouldn't credit anything."""
    from ds.agents.leeuwen import LeeuwenAgent

    agent = LeeuwenAgent(log_to_terminal=False)
    # No budget_scope — this is the reconcile / synthesize regime.
    agent._on_llm_call({"total_tokens": 500})  # must not raise
