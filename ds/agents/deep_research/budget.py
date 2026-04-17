"""Budget tracking for a single research run."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Budget:
    initial: float
    spent: float = 0.0
    per_turn_fraction: float = 0.5      # max fraction of remaining to spend in one turn

    def remaining(self) -> float:
        return max(0.0, self.initial - self.spent)

    def remaining_for_turn(self) -> float:
        return self.remaining() * self.per_turn_fraction

    def charge(self, amount: float) -> None:
        self.spent += max(0.0, amount)

    def fraction_used(self) -> float:
        return min(1.0, self.spent / self.initial) if self.initial > 0 else 1.0
