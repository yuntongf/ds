"""Benchmark + agent registries."""

from __future__ import annotations

from typing import Callable

from ds.agent import Agent
from ds.benchmark import Benchmark

_BENCHMARKS: dict[str, Benchmark] = {}
_AGENT_FACTORIES: dict[str, Callable[..., Agent]] = {}


def register_benchmark(b: Benchmark) -> None:
    _BENCHMARKS[b.name] = b


def get_benchmark(name: str) -> Benchmark:
    if name not in _BENCHMARKS:
        raise KeyError(
            f"No benchmark registered as {name!r}. Known: {sorted(_BENCHMARKS)}"
        )
    return _BENCHMARKS[name]


def available_benchmarks() -> list[str]:
    return sorted(_BENCHMARKS)


def register_agent(name: str, factory: Callable[..., Agent]) -> None:
    _AGENT_FACTORIES[name] = factory


def get_agent_factory(name: str) -> Callable[..., Agent]:
    if name not in _AGENT_FACTORIES:
        raise KeyError(
            f"No agent registered as {name!r}. Known: {sorted(_AGENT_FACTORIES)}"
        )
    return _AGENT_FACTORIES[name]


def available_agents() -> list[str]:
    return sorted(_AGENT_FACTORIES)
