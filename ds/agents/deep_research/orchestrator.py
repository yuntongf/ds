"""Research Orchestrator — drives the main loop.

Owns no state. Wires the seven components together. Replaceable as a whole if
you want a different control strategy (e.g. multi-branch search), but the
default loop matches the architecture spec.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .belief_store import BeliefStore, InMemoryBeliefStore
from .bootstrap import initialize, synthesize
from .budget import Budget
from .context_assembler import ContextAssembler, TemplateContextAssembler
from .evaluator import Evaluator, GoalDirectedEvaluator
from .acquisition import AcquisitionBackend
from .execution_layer import DefaultExecutionLayer, PlanValidationError
from .llm import LLMClient
from .llm_agent import LLMAgent
from .types import EvaluationResult, ResearchResult, TerminatePlan, Turn


def _noop_event(kind: str, payload: dict) -> None:
    del kind, payload


@dataclass
class Orchestrator:
    llm: LLMClient
    backend: AcquisitionBackend
    store_factory: Callable[[], BeliefStore] = field(default=InMemoryBeliefStore)
    evaluator: Evaluator = field(default_factory=GoalDirectedEvaluator)
    assembler: ContextAssembler = field(default_factory=TemplateContextAssembler)
    max_turns: int = 12
    max_revisions_per_turn: int = 2
    on_event: Callable[[str, dict], None] | None = None     # observability hook

    def run(self, question: str, budget: Budget) -> ResearchResult:
        emit = self.on_event or _noop_event
        llm_baseline = self.llm.cumulative_cost
        llm_total_for_run = 0.0

        def charge_llm(stage: str) -> float:
            nonlocal llm_baseline, llm_total_for_run
            delta = self.llm.cumulative_cost - llm_baseline
            llm_baseline = self.llm.cumulative_cost
            if delta > 0:
                budget.charge(delta)
                llm_total_for_run += delta
                emit("llm_cost", {"stage": stage, "delta": delta, "spent": budget.spent})
            return delta

        # --- Init ---
        init = initialize(question, self.llm)
        emit(
            "init",
            {
                "question": question,
                "goal": f"{init.goal.pattern.predicate}({list(init.goal.pattern.args)})",
                "predicates": list(init.schema),
                "rule_count": len(init.rules),
            },
        )
        charge_llm("init")

        store = self.store_factory()
        for pred in init.predicates:
            store.declare_predicate(pred)
        for rule in init.rules:
            store.add_rule(rule)

        execution = DefaultExecutionLayer(backend=self.backend, schema=init.schema)
        agent = LLMAgent(llm=self.llm)
        history: list[Turn] = []
        terminated_reason = ""
        evaluation: EvaluationResult = self.evaluator.evaluate(init.goal, store)

        # --- Loop ---
        for turn_ix in range(self.max_turns):
            if budget.remaining() <= 0:
                terminated_reason = "budget exhausted"
                break

            evaluation = self.evaluator.evaluate(init.goal, store)
            emit(
                "evaluate",
                {
                    "turn": turn_ix,
                    "is_satisfied": evaluation.is_satisfied,
                    "obligations": [
                        {
                            "pattern": f"{o.pattern.predicate}({list(o.pattern.args)})",
                            "current": o.current_confidence,
                            "sensitivity": o.sensitivity,
                        }
                        for o in evaluation.obligations
                    ],
                    "bindings": len(evaluation.bindings),
                },
            )
            if evaluation.is_satisfied:
                terminated_reason = "goal satisfied"
                break

            prompt = self.assembler.assemble(
                goal=init.goal,
                evaluation=evaluation,
                store=store,
                history=history,
                budget=budget,
                tools=self.backend.available_tools(),
                schema=init.schema,
            )
            plan = agent.propose_plan(prompt)
            charge_llm(f"turn_{turn_ix}_plan")
            plan_detail: dict = {"turn": turn_ix, "kind": type(plan).__name__}
            if hasattr(plan, "ops"):
                plan_detail["ops"] = [
                    {"id": o.id, "op": o.op, "args": o.args} for o in plan.ops
                ]
            if hasattr(plan, "reasoning"):
                plan_detail["reasoning"] = plan.reasoning[:200]
            if hasattr(plan, "reason"):
                plan_detail["reason"] = plan.reason[:200]
            emit("plan_proposed", plan_detail)

            if isinstance(plan, TerminatePlan):
                terminated_reason = f"agent terminate: {plan.reason}"
                break

            # Compile + revision loop
            try:
                dag = execution.compile(plan)
            except PlanValidationError as e:
                emit("plan_invalid", {"turn": turn_ix, "error": str(e)})
                terminated_reason = f"plan invalid: {e}"
                break

            estimate = execution.estimate_cost(dag)
            revisions = 0
            while estimate.total > budget.remaining_for_turn() and revisions < self.max_revisions_per_turn:
                revisions += 1
                emit(
                    "revise",
                    {
                        "turn": turn_ix,
                        "revision": revisions,
                        "estimated": estimate.total,
                        "cap": budget.remaining_for_turn(),
                    },
                )
                plan = agent.revise(prompt, plan, hint="cheaper", estimate=estimate)
                charge_llm(f"turn_{turn_ix}_revise_{revisions}")
                if isinstance(plan, TerminatePlan):
                    terminated_reason = f"agent terminate during revision: {plan.reason}"
                    break
                try:
                    dag = execution.compile(plan)
                except PlanValidationError as e:
                    emit("plan_invalid", {"turn": turn_ix, "error": str(e)})
                    terminated_reason = f"revised plan invalid: {e}"
                    plan = TerminatePlan(reason=terminated_reason)
                    break
                estimate = execution.estimate_cost(dag)
            if isinstance(plan, TerminatePlan):
                break
            if estimate.total > budget.remaining_for_turn():
                emit("budget_block", {"turn": turn_ix, "estimated": estimate.total})
                terminated_reason = "plan exceeds budget after revisions"
                break

            result = execution.execute(dag, store)
            backend_cost = result.cost_incurred  # search/fetch only — LLM tracked separately
            budget.charge(backend_cost)
            llm_cost_this_turn = charge_llm(f"turn_{turn_ix}")
            turn_total = backend_cost + llm_cost_this_turn
            summary = (
                f"plan({len(dag.ops)} ops) → {len(result.facts_asserted)} new facts "
                f"(backend ${backend_cost:.4f} + llm ${llm_cost_this_turn:.4f})"
            )
            history.append(
                Turn(
                    plan=plan,
                    cost_estimated=estimate.total,
                    cost_actual=turn_total,
                    summary=summary,
                    revisions=revisions,
                )
            )
            emit(
                "executed",
                {
                    "turn": turn_ix,
                    "ops": len(dag.ops),
                    "backend_cost": backend_cost,
                    "llm_cost": llm_cost_this_turn,
                    "facts_asserted": len(result.facts_asserted),
                    "errors": result.errors,
                },
            )

        # --- Final eval & synthesis ---
        if not terminated_reason:
            terminated_reason = "max turns reached"

        answer = synthesize(question, init.goal, store, evaluation, self.llm)
        charge_llm("synthesis")

        return ResearchResult(
            answer=answer,
            bindings=[
                bf
                for bf in store.query(init.goal.pattern)
                if bf.provenance.confidence > 0.0
            ],
            cost=budget.spent,
            transcript=history,
            terminated_reason=terminated_reason,
        )
