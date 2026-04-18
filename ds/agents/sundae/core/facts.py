"""Fact store — structured, DAG-shaped evidence lineage.

Every fact is a self-contained record. Sources come in two shapes:
- ``tool_result``: ``{type, tool, call_id, excerpt}`` — grounded directly
  in a tool output.
- ``derivation``: ``{type, from_, rule}`` — inferred from other facts,
  with the inferential rule stated explicitly.

The dependency graph is implicit in the union of all sources; there's
no separate adjacency table to keep in sync. Verification walks backward
from any fact: every derivation's ``from_`` list must resolve to
existing facts, every derivation must carry a non-empty ``rule``, and
every tool_result's ``excerpt`` must actually appear in the captured
tool output. Unfilled dependencies and unjustified inferential leaps
show up as concrete structural defects rather than absences in prose.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


# ── Data types ────────────────────────────────────────────────────────


@dataclass
class Fact:
    """A single assertion with its source of evidence.

    ``source`` is a dict because it's heterogeneous (tool_result vs
    derivation) and we serialize it directly to jsonl. The expected
    shapes:

        {"type": "tool_result", "tool": str, "call_id": str, "excerpt": str}
        {"type": "derivation",  "from_": list[str], "rule": str}

    ``origin`` is "auto" when the fact was captured automatically from
    a tool call's output, "manual" when an agent explicitly recorded it
    via ``derive_fact``.
    """

    id: str
    claim: str
    source: dict
    origin: str = "auto"
    timestamp: str = ""

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "claim": self.claim,
            "source": self.source,
            "origin": self.origin,
            "timestamp": self.timestamp,
        }


@dataclass
class Defect:
    """A structural violation found by ``FactStore.verify``."""

    fact_id: str
    reason: str
    detail: str = ""

    def as_dict(self) -> dict:
        return {"fact_id": self.fact_id, "reason": self.reason, "detail": self.detail}


# ── Store ─────────────────────────────────────────────────────────────


class FactStore:
    """Append-only fact store. Thread-safe.

    Layout is flat — ``{id: Fact}`` — with a side cache of the original
    tool outputs so excerpts can be structurally verified. Both maps
    are reset with ``.clear()`` between questions.
    """

    # Max chars of tool output we keep as an "excerpt" on the fact.
    EXCERPT_MAX = 1000
    # Max chars we cache of the full tool output (for substring check).
    FULL_CACHE_MAX = 40_000

    def __init__(self) -> None:
        self._facts: dict[str, Fact] = {}
        self._tool_output_cache: dict[str, str] = {}  # call_id -> full output
        self._lock = threading.Lock()
        self._deriv_seq = 0

    # ── Recording ─────────────────────────────────────────────────

    def record_tool_result(
        self,
        *,
        tool: str,
        call_id: str,
        full_output: str,
        claim: str | None = None,
    ) -> Fact:
        """Tier 1 auto-capture: every tool.result becomes a fact.

        Idempotent: recording the same (tool, call_id) twice returns
        the existing fact. The fact's ``excerpt`` is the first
        ``EXCERPT_MAX`` chars of output; the full output is cached for
        later substring verification.
        """
        with self._lock:
            # Content-addressed id — two identical outputs dedupe.
            seed = f"{tool}|{call_id}|{(full_output or '')[:200]}"
            fid = self._gen_id(seed)
            if fid in self._facts:
                return self._facts[fid]

            excerpt = (full_output or "")[: self.EXCERPT_MAX]
            auto_claim = claim or _auto_claim_for(tool, full_output)

            fact = Fact(
                id=fid,
                claim=auto_claim,
                source={
                    "type": "tool_result",
                    "tool": tool,
                    "call_id": call_id,
                    "excerpt": excerpt,
                },
                origin="auto",
                timestamp=time.strftime("%H:%M:%S.%f")[:-3],
            )
            self._facts[fid] = fact
            self._tool_output_cache[call_id] = (full_output or "")[: self.FULL_CACHE_MAX]
            return fact

    def record_derivation(
        self,
        *,
        claim: str,
        from_: Iterable[str],
        rule: str,
    ) -> Fact:
        """Tier 2: an inferential step stated explicitly by the agent.

        ``from_`` lists the IDs the claim is drawn from — either
        previously-recorded fact IDs (including auto-captured
        tool_result facts) or other derivations. ``rule`` is the
        one-line statement of WHY the claim follows. Both are required
        for the fact to survive verification.
        """
        with self._lock:
            self._deriv_seq += 1
            fid = f"f_d{self._deriv_seq:03d}"
            fact = Fact(
                id=fid,
                claim=claim,
                source={
                    "type": "derivation",
                    "from_": [str(x) for x in from_],
                    "rule": rule,
                },
                origin="manual",
                timestamp=time.strftime("%H:%M:%S.%f")[:-3],
            )
            self._facts[fid] = fact
            return fact

    # ── Queries ───────────────────────────────────────────────────

    def get(self, fid: str) -> Fact | None:
        with self._lock:
            return self._facts.get(fid)

    def all(self) -> list[Fact]:
        with self._lock:
            return list(self._facts.values())

    def ids(self) -> list[str]:
        with self._lock:
            return list(self._facts.keys())

    def clear(self) -> None:
        with self._lock:
            self._facts.clear()
            self._tool_output_cache.clear()
            self._deriv_seq = 0

    # ── Verification ──────────────────────────────────────────────

    def verify(self, roots: Iterable[str] | None = None) -> list[Defect]:
        """Structural walk backward from ``roots`` (all facts if None).

        Defects caught:
        - A referenced parent fact doesn't exist.
        - A derivation has no parents or no rule.
        - A tool_result excerpt isn't a substring of the cached tool
          output (the most common sign the LLM paraphrased rather than
          quoted).
        - A source type is unknown.

        Returns an empty list when the graph is structurally clean.
        Semantic validity — "does the rule actually imply the claim?"
        — is NOT checked; that requires a separate LLM pass.
        """
        defects: list[Defect] = []
        with self._lock:
            facts = dict(self._facts)
            cache = dict(self._tool_output_cache)

        to_check: list[str] = list(roots) if roots is not None else list(facts.keys())
        seen: set[str] = set()

        while to_check:
            fid = to_check.pop()
            if fid in seen:
                continue
            seen.add(fid)

            fact = facts.get(fid)
            if fact is None:
                defects.append(
                    Defect(fact_id=fid, reason="referenced fact does not exist")
                )
                continue

            src = fact.source or {}
            stype = src.get("type")

            if stype == "tool_result":
                tool = src.get("tool", "?")
                call_id = src.get("call_id", "")
                excerpt = src.get("excerpt", "") or ""
                full = cache.get(call_id, "")
                if not excerpt.strip():
                    defects.append(
                        Defect(
                            fact_id=fid,
                            reason="tool_result has empty excerpt",
                            detail=f"tool={tool}",
                        )
                    )
                elif full and excerpt not in full:
                    defects.append(
                        Defect(
                            fact_id=fid,
                            reason="excerpt not found in cited tool output",
                            detail=f"tool={tool} call={call_id}",
                        )
                    )
                # if full is empty we can't verify — not a defect per se
                continue

            if stype == "derivation":
                from_ids = src.get("from_") or []
                rule = (src.get("rule") or "").strip()
                if not rule:
                    defects.append(
                        Defect(
                            fact_id=fid,
                            reason="derivation has no rule",
                            detail=f"claim={fact.claim[:80]!r}",
                        )
                    )
                if not from_ids:
                    defects.append(
                        Defect(
                            fact_id=fid,
                            reason="derivation has no parent facts",
                            detail=f"claim={fact.claim[:80]!r}",
                        )
                    )
                for parent in from_ids:
                    if parent not in facts:
                        defects.append(
                            Defect(
                                fact_id=fid,
                                reason=f"derivation references non-existent fact {parent}",
                                detail=f"claim={fact.claim[:80]!r}",
                            )
                        )
                    else:
                        to_check.append(parent)
                continue

            defects.append(
                Defect(
                    fact_id=fid,
                    reason=f"unknown source type: {stype!r}",
                )
            )

        return defects

    # ── Persistence ───────────────────────────────────────────────

    def persist(self, path: Path) -> int:
        """Write one line per fact to ``path``. Returns the count."""
        with self._lock:
            facts = list(self._facts.values())
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as f:
            for fact in facts:
                f.write(json.dumps(fact.as_dict(), default=str) + "\n")
        return len(facts)

    # ── Helpers ───────────────────────────────────────────────────

    @staticmethod
    def _gen_id(seed: str) -> str:
        h = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]
        return f"f_{h}"


def _auto_claim_for(tool: str, output: str) -> str:
    """Pick a short human-readable claim from a tool's output."""
    if not output:
        return f"{tool} returned empty"
    first = ""
    for line in output.splitlines():
        if line.strip():
            first = line.strip()
            break
    return (first[:200]) if first else f"{tool} returned {len(output)} chars"
