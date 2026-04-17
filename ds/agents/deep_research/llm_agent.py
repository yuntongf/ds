"""LLM Agent — turns assembled prompts into Plans (or TerminatePlans).

Wraps a `LLMClient`. Responsible only for prompt → JSON → Plan parsing and
(a) the propose_plan call and (b) the revise call. Strategy lives in the prompt
(see ContextAssembler); this class is the parser.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .context_assembler import LLMPrompt
from .llm import LLMClient, LLMResponse
from .types import CostEstimate, Op, Plan, TerminatePlan


@dataclass
class LLMAgent:
    llm: LLMClient
    max_tokens: int = 2048
    cost_log: list[float] = field(default_factory=list)

    def propose_plan(self, prompt: LLMPrompt) -> Plan | TerminatePlan:
        return self._call(prompt, extra_user="")

    def revise(
        self,
        prompt: LLMPrompt,
        plan: Plan,
        hint: str,
        estimate: CostEstimate,
    ) -> Plan | TerminatePlan:
        del plan  # included in the contract for future revisers; not used in v0.1
        revision_note = (
            "\n\n## REVISION REQUEST\n"
            f"Your previous plan had estimated cost ${estimate.total:.3f}, which "
            "exceeds the per-turn budget cap. Hint: " + hint + ".\n"
            "Per-op estimates: "
            + ", ".join(f"{k}=${v:.3f}" for k, v in estimate.per_op.items())
            + "\nReturn a cheaper plan in the same format."
        )
        return self._call(prompt, extra_user=revision_note)

    def _call(self, prompt: LLMPrompt, extra_user: str) -> Plan | TerminatePlan:
        try:
            parsed, raw = self.llm.complete_json(
                prompt.system, prompt.user + extra_user, max_tokens=self.max_tokens
            )
        except ValueError:
            # One retry with an explicit reminder.
            retry_user = (
                prompt.user
                + extra_user
                + "\n\nYour previous response was not valid JSON. Reply with JSON only, "
                "matching the format in the system prompt."
            )
            parsed, raw = self.llm.complete_json(prompt.system, retry_user, max_tokens=self.max_tokens)
        self._log(raw)
        return _parse(parsed)

    def _log(self, response: LLMResponse) -> None:
        self.cost_log.append(response.cost)


def _parse(parsed: object) -> Plan | TerminatePlan:
    if not isinstance(parsed, dict):
        return TerminatePlan(reason="LLM returned non-object JSON")
    if parsed.get("terminate") is True:
        return TerminatePlan(reason=str(parsed.get("reason", "no reason given")))
    plan_raw = parsed.get("plan")
    if not isinstance(plan_raw, list):
        return TerminatePlan(reason="LLM JSON missing 'plan' array")
    ops: list[Op] = []
    for raw in plan_raw:
        if not isinstance(raw, dict):
            continue
        op_id = str(raw.get("id", f"op{len(ops) + 1}"))
        op_type = str(raw.get("op", ""))
        args = raw.get("args", {}) or {}
        if not isinstance(args, dict):
            args = {}
        ops.append(Op(id=op_id, op=op_type, args=args))
    if not ops:
        return TerminatePlan(reason="LLM emitted an empty plan")
    return Plan(ops=ops, reasoning=str(parsed.get("reasoning", "")))
