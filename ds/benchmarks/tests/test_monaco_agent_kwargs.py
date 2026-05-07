"""Tests for `MonacoBenchmark.agent_kwargs` + the generic
`benchmark_agent_kwargs` hook in `ds.benchmark`."""
from __future__ import annotations

from pathlib import Path

import pytest

from ds.benchmark import benchmark_agent_kwargs
from ds.benchmarks.monaco import MonacoBenchmark


def test_monaco_advertises_local_wiki_when_index_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When a wiki index file exists at the configured path, MoNaCo
    must surface it under the `wiki_index_db` kwarg so the dsql agent
    swaps to local retrieval automatically — this is the whole reason
    the per-benchmark hook exists."""
    fake_db = tmp_path / "wiki.db"
    fake_db.write_text("placeholder")  # exists is enough; not opened here
    monkeypatch.setenv("MONACO_WIKI_INDEX_DB", str(fake_db))
    kwargs = MonacoBenchmark().agent_kwargs()
    assert kwargs == {"wiki_index_db": str(fake_db)}


def test_monaco_returns_empty_kwargs_when_index_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When no index is configured / the file is missing, MoNaCo
    returns an empty dict so the agent falls back to its default
    backend (Firecrawl, for dsql). The eval still runs — just with
    the usual snapshot-drift caveat."""
    monkeypatch.setenv("MONACO_WIKI_INDEX_DB", str(tmp_path / "nope.db"))
    assert MonacoBenchmark().agent_kwargs() == {}


def test_benchmark_agent_kwargs_safely_handles_missing_hook() -> None:
    """The CLI calls `benchmark_agent_kwargs(b)` against EVERY
    benchmark. Benchmarks that don't define the hook (DeepSearchQA,
    BrowseComp) must return an empty dict — i.e. business as usual."""

    class _NoHook:
        name = "stub"

    assert benchmark_agent_kwargs(_NoHook()) == {}  # type: ignore[arg-type]


def test_benchmark_agent_kwargs_accepts_callable_or_attribute() -> None:
    """The hook can be implemented as a method (call it) or a plain
    attribute (use it as-is) — keeps the contract loose for benchmarks
    that compute kwargs once at construction time."""

    class _MethodHook:
        name = "method"
        def agent_kwargs(self) -> dict:
            return {"alpha": 1}

    class _AttrHook:
        name = "attr"
        agent_kwargs = {"beta": 2}

    assert benchmark_agent_kwargs(_MethodHook()) == {"alpha": 1}  # type: ignore[arg-type]
    assert benchmark_agent_kwargs(_AttrHook()) == {"beta": 2}  # type: ignore[arg-type]
