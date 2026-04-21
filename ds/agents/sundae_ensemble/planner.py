"""Planner — fork targeted sub-questions for worker actors.

After the scout run produces a first-draft answer + open questions +
dead ends, the planner reads all that and emits ``N`` concrete
sub-questions for worker actors to investigate in parallel. Each
sub-question should address a DIFFERENT unresolved piece of the
original question, so parallelism actually buys coverage.

The planner is a single LLM call that returns a structured JSON
object. It's small and stateless — no tools, no loop.

If the scout already answered the question cleanly (no open
questions, no weak claims), the planner returns zero workers. The
orchestrator then skips straight to synthesis.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from ds.agents.sundae_ensemble.critic import ActorRun


SYSTEM_PROMPT = """\
You are the PLANNER in a scout-then-workers research ensemble. A
SCOUT agent has just produced a first-draft answer and logged its
unresolved questions, dead ends, and partial findings. Your job: read
the scout's work and fork N targeted sub-questions for SPECIALIST
WORKER agents to investigate in parallel.

## Rules for good worker assignments

Each sub-question you emit must:

1. **Target a DIFFERENT unresolved piece** of the original question.
   If actor A chases the IVNA selection year and actor B also chases
   the IVNA selection year, you've wasted a slot. Each worker should
   explore a distinct part of the search space.

2. **Be concrete and bounded**. "Find more information about X" is
   useless. "What year did IVNA get selected for the MLK Park
   Neighborhood Feasibility Study? (Expected: a 4-digit year with a
   source URL)" is useful.

3. **Leverage the scout's findings**. Don't re-ask things the scout
   already resolved cleanly with a CLAIM. If the scout identified
   the city as East Grand Rapids with clean sourcing, don't ask
   workers to re-verify the city — ask about things downstream of
   that fact.

4. **Name the expected data shape**. Each sub-question should say
   what would count as a valid resolution: a number, a date, a URL,
   a boolean, a list, etc. This lets the worker know when to stop.

## When to emit 0 workers

If the scout's draft answer is clean — every load-bearing fact has a
CLAIM with source + evidence, every matrix cell is ✓/✗ (no ?), no
flagged OPEN_QUESTIONs — return an empty ``workers`` array. The
synthesizer will polish the scout's answer directly.

## When to emit fewer than ``N`` workers

Better to emit 2 focused workers than 3 where one is a manufactured
make-work task. Only assign as many workers as there are genuinely
distinct unresolved pieces.

## Output format — ONLY a JSON object, no prose wrapper

{
  "strategy": "one sentence on the overall investigation plan",
  "workers": [
    {
      "sub_question": "concrete question the worker will investigate",
      "rationale": "why this gap matters for the final answer",
      "success_criteria": "what counts as resolved (data shape + provenance)"
    },
    ...
  ]
}

No preamble, no commentary outside the JSON.
"""


@dataclass
class WorkerAssignment:
    """One sub-question the planner hands to a worker."""

    sub_question: str
    rationale: str = ""
    success_criteria: str = ""


@dataclass
class PlanResult:
    """Output of the planner."""

    strategy: str = ""
    workers: list[WorkerAssignment] = None  # type: ignore[assignment]
    raw: dict = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.workers is None:
            self.workers = []
        if self.raw is None:
            self.raw = {}


def _strip_fences(text: str) -> str:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.DOTALL)
    return cleaned


def _extract_json(text: str) -> dict:
    cleaned = _strip_fences(text)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        return {}
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return {}


def _parse_workers(raw: Any, max_n: int) -> list[WorkerAssignment]:
    """Normalize a raw ``workers`` list into :class:`WorkerAssignment`s.

    Drops entries without a ``sub_question``, caps to ``max_n``, and
    coerces all fields to strings.
    """
    if not isinstance(raw, list):
        return []
    out: list[WorkerAssignment] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        sub = str(item.get("sub_question") or "").strip()
        if not sub:
            continue
        out.append(
            WorkerAssignment(
                sub_question=sub,
                rationale=str(item.get("rationale") or "").strip(),
                success_criteria=str(item.get("success_criteria") or "").strip(),
            )
        )
        if len(out) >= max_n:
            break
    return out


def plan_workers(
    *,
    question: str,
    scout: ActorRun,
    max_workers: int,
    router: Any,
    model: str,
    trace_char_budget: int = 8000,
    cost_tracker: Any = None,
    emit_event: Any = None,
) -> PlanResult:
    """Run the planner and return worker assignments.

    Returns an empty worker list if the planner call fails or the
    scout's work looks complete; the orchestrator treats that as "skip
    directly to synthesis."
    """
    if max_workers <= 0:
        return PlanResult(strategy="n_workers=0, skipping fork", workers=[])

    scout_trace = (
        scout.store_projection_verbose
        or scout.store_projection
        or "(scout emitted no evidence chain)"
    )
    if len(scout_trace) > trace_char_budget:
        scout_trace = scout_trace[:trace_char_budget] + "\n… [trace truncated]"

    scout_err = f"\nScout ERROR: {scout.error}" if scout.error else ""
    user_prompt = (
        f"Original question:\n{question}\n\n"
        f"Scout's draft answer:\n{scout.answer or '(empty)'}{scout_err}\n\n"
        f"Scout's findings (evidence chain + open questions + matrix):\n"
        f"{scout_trace}\n\n"
        f"Emit up to {max_workers} worker assignments as JSON per the "
        f"schema. Return zero workers only if the scout's draft already "
        f"resolves everything cleanly."
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    try:
        resp = router.completion(
            model=model,
            messages=messages,
            timeout=120,
            stream=False,
        )
        if cost_tracker is not None:
            info = cost_tracker.record(resp, model)
            if emit_event is not None:
                emit_event("planner", info)
        text = (resp.choices[0].message.content or "").strip()
    except Exception:  # noqa: BLE001
        return PlanResult(
            strategy="planner LLM failed — no workers",
            workers=[],
        )

    parsed = _extract_json(text)
    if not parsed:
        return PlanResult(
            strategy="planner response was not valid JSON — no workers",
            workers=[],
            raw={"text": text[:400]},
        )

    strategy = str(parsed.get("strategy") or "").strip()
    workers = _parse_workers(parsed.get("workers"), max_workers)
    return PlanResult(strategy=strategy, workers=workers, raw=parsed)
