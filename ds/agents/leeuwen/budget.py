"""Per-proposer hard budget caps.

Hitting a cap is a normal termination condition for a proposer, not an
error — the reconciler handles partial traces just fine, and stuck
proposers are exactly what the cap exists to cut off. Counters are
incremented by the proposer wrapper as primitives fire.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class Budget:
    max_steps: int = 30
    max_searches: int = 30
    max_fetches: int = 20
    max_tokens: int = 500_000
    max_seconds: float = 120.0

    steps_used: int = field(default=0)
    searches_used: int = field(default=0)
    fetches_used: int = field(default=0)
    tokens_used: int = field(default=0)
    started_at: float = field(default_factory=time.time)

    def exhausted(self) -> bool:
        return self.exhausted_reason() is not None

    def exhausted_reason(self) -> str | None:
        """Return the name of the first cap that's tripped, or ``None``.

        The order matches :meth:`exhausted` and is the order the proposer
        log line surfaces — first-tripped wins, so two simultaneous caps
        report the one that fired first by check-order. Used by
        ``react_proposer`` to log a precise exit reason like
        ``budget_exhausted:max_seconds`` instead of bare
        ``budget_exhausted``."""
        if self.steps_used >= self.max_steps:
            return "max_steps"
        if self.searches_used >= self.max_searches:
            return "max_searches"
        if self.fetches_used >= self.max_fetches:
            return "max_fetches"
        if self.tokens_used >= self.max_tokens:
            return "max_tokens"
        if (time.time() - self.started_at) >= self.max_seconds:
            return "max_seconds"
        return None

    def remaining(self) -> dict[str, float]:
        return {
            "steps": max(0, self.max_steps - self.steps_used),
            "searches": max(0, self.max_searches - self.searches_used),
            "fetches": max(0, self.max_fetches - self.fetches_used),
            "tokens": max(0, self.max_tokens - self.tokens_used),
            "seconds": max(0.0, self.max_seconds - (time.time() - self.started_at)),
        }
