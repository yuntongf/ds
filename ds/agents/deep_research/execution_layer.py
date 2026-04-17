"""Execution Layer — compile, estimate, execute LLM-emitted plans.

The plan is a small typed IR (DAG of ops). This layer:
  1. resolves `$op_id` references between ops,
  2. caches identical sub-plans within a run,
  3. groups independent ops for concurrent execution,
  4. estimates cost (so the orchestrator can revise expensive plans),
  5. drives the AcquisitionBackend and asserts extracted facts to the BeliefStore.

Replace by subclassing `ExecutionLayer`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

from .acquisition import AcquisitionBackend, OpResult
from .belief_store import BeliefStore
from .types import (
    CompiledDag,
    CostEstimate,
    ExecutionResult,
    Op,
    Pattern,
    Plan,
    Source,
)


# --- Errors ---------------------------------------------------------------

class PlanValidationError(Exception):
    pass


# --- Interface ------------------------------------------------------------

class ExecutionLayer(ABC):
    @abstractmethod
    def compile(self, plan: Plan) -> CompiledDag: ...

    @abstractmethod
    def estimate_cost(self, dag: CompiledDag) -> CostEstimate: ...

    @abstractmethod
    def execute(self, dag: CompiledDag, store: BeliefStore) -> ExecutionResult: ...


# --- Default implementation ----------------------------------------------

@dataclass
class DefaultExecutionLayer(ExecutionLayer):
    backend: AcquisitionBackend
    schema: dict[str, Any]                       # predicate name -> spec dict
    max_workers: int = 4
    cache: dict[str, OpResult] = field(default_factory=dict)

    # --- compile ---

    def compile(self, plan: Plan) -> CompiledDag:
        self._validate(plan)
        ops = self._auto_scrape(list(plan.ops))
        cached_ids: set[str] = set()
        for op in ops:
            digest = self._digest(op)
            if digest in self.cache:
                cached_ids.add(op.id)
        groups = self._parallel_groups(ops)
        return CompiledDag(ops=ops, cached_op_ids=cached_ids, parallel_groups=groups)

    def _auto_scrape(self, ops: list[Op]) -> list[Op]:
        """If a search op has no downstream scrape referencing it, append one."""
        search_ids = {op.id for op in ops if op.op == "search"}
        consumed = set()
        for op in ops:
            if op.op == "scrape":
                ref = op.args.get("results_handle", "")
                if isinstance(ref, str) and ref.startswith("$"):
                    consumed.add(ref[1:].split(".")[0])
        added = []
        for sid in search_ids - consumed:
            new_id = f"_auto_scrape_{sid}"
            log.info("  auto-appending scrape for orphan search %s", sid)
            added.append(Op(id=new_id, op="scrape", args={"results_handle": f"${sid}", "top_k": 3}))
        return ops + added

    def _validate(self, plan: Plan) -> None:
        seen: set[str] = set()
        valid_ops = {"search", "fetch", "scrape", "query_belief", "assert_facts"}
        for op in plan.ops:
            if op.id in seen:
                raise PlanValidationError(f"duplicate op id {op.id!r}")
            seen.add(op.id)
            if op.op not in valid_ops:
                raise PlanValidationError(f"unknown op type {op.op!r} (id={op.id})")
            for v in op.args.values():
                if isinstance(v, str) and v.startswith("$"):
                    ref = v[1:].split(".")[0]
                    if ref not in seen:
                        raise PlanValidationError(
                            f"op {op.id!r} references {v!r} but {ref!r} is not declared earlier"
                        )

    def _digest(self, op: Op) -> str:
        payload = json.dumps({"op": op.op, "args": op.args}, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()

    def _parallel_groups(self, ops: list[Op]) -> list[list[str]]:
        """Group ops by dependency level (Kahn-style)."""
        deps: dict[str, set[str]] = {op.id: set() for op in ops}
        for op in ops:
            for v in op.args.values():
                if isinstance(v, str) and v.startswith("$"):
                    ref = v[1:].split(".")[0]
                    if ref in deps:
                        deps[op.id].add(ref)
        levels: list[list[str]] = []
        placed: set[str] = set()
        remaining = list(ops)
        while remaining:
            this_level = [op.id for op in remaining if deps[op.id] <= placed]
            if not this_level:
                # Cycle (shouldn't happen given _validate's "earlier" rule).
                break
            levels.append(this_level)
            placed |= set(this_level)
            remaining = [op for op in remaining if op.id not in placed]
        return levels

    # --- estimate ---

    def estimate_cost(self, dag: CompiledDag) -> CostEstimate:
        per_op: dict[str, float] = {}
        total = 0.0
        for op in dag.ops:
            if op.id in dag.cached_op_ids:
                per_op[op.id] = 0.0
                continue
            cost = self.backend.estimate_cost(op.op, op.args)
            per_op[op.id] = cost
            total += cost
        return CostEstimate(total=total, per_op=per_op)

    # --- execute ---

    def execute(self, dag: CompiledDag, store: BeliefStore) -> ExecutionResult:
        op_results: dict[str, OpResult] = {}
        op_summaries: dict[str, str] = {}
        per_op_costs: dict[str, float] = {}
        errors: list[str] = []
        facts_asserted: list[str] = []
        handles: dict[str, str] = {}
        op_by_id = {op.id: op for op in dag.ops}

        for level in dag.parallel_groups:
            futures = {}
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                for op_id in level:
                    op = op_by_id[op_id]
                    if op.id in dag.cached_op_ids:
                        op_results[op.id] = self.cache[self._digest(op)]
                        per_op_costs[op.id] = 0.0
                        continue
                    log.info("  exec op %s: %s(%s)", op.id, op.op, op.args)
                    futures[pool.submit(self._run_op, op, op_results, store)] = op
                for fut in as_completed(futures):
                    op = futures[fut]
                    try:
                        result = fut.result()
                    except Exception as e:  # noqa: BLE001
                        log.warning("  op %s crashed: %r", op.id, e)
                        errors.append(f"op {op.id} crashed: {e!r}")
                        result = OpResult(
                            output_handle="",
                            errors=[repr(e)],
                            summary=f"{op.op} crashed",
                        )
                    op_results[op.id] = result
                    self.cache[self._digest(op)] = result
                    per_op_costs[op.id] = result.cost_incurred
                    log.info(
                        "  op %s done: %s | facts=%d errors=%d",
                        op.id, result.summary, len(result.extracted_facts), len(result.errors),
                    )
                    if result.errors:
                        errors.extend(f"{op.id}: {e}" for e in result.errors)

            # After level completes, assert any extracted facts and capture handles/summaries.
            for op_id in level:
                op = op_by_id[op_id]
                result = op_results[op.id]
                handles[op.id] = result.output_handle
                op_summaries[op.id] = result.summary
                for fact, source, conf in result.extracted_facts:
                    fact_id = store.assert_fact(fact, source, conf)
                    facts_asserted.append(fact_id)

        return ExecutionResult(
            facts_asserted=facts_asserted,
            handles=handles,
            op_summaries=op_summaries,
            cost_incurred=sum(per_op_costs.values()),
            per_op_costs=per_op_costs,
            errors=errors,
        )

    # --- per-op dispatch ---

    def _run_op(self, op: Op, prior: dict[str, OpResult], store: BeliefStore) -> OpResult:
        resolved = {k: self._resolve_ref(v, prior) for k, v in op.args.items()}
        if op.op == "search":
            query = str(resolved.get("query", ""))
            k = int(resolved.get("k", 8))
            return self.backend.run_search(query, k=k)
        if op.op == "fetch":
            url = str(resolved.get("url", ""))
            return self.backend.run_fetch(url)
        if op.op == "scrape":
            handle = str(resolved.get("results_handle", ""))
            top_k = int(resolved.get("top_k", 3))
            schema = resolved.get("schema") or self.schema
            return self.backend.run_scrape(handle, schema=schema, top_k=top_k)
        if op.op == "query_belief":
            pred = str(resolved.get("predicate", ""))
            args = tuple(resolved.get("args", []))
            results = store.query(Pattern(predicate=pred, args=args))
            return OpResult(
                output_handle="",
                cost_incurred=0.0,
                summary=f"query_belief({pred}) → {len(results)} matches",
            )
        if op.op == "assert_facts":
            # Manual assertion of facts the LLM wants to inject directly.
            ts = time.time()
            facts_payload = resolved.get("facts", [])
            triples = []
            for raw in facts_payload:
                try:
                    pred = raw["predicate"]
                    args = tuple(raw["args"])
                    conf = float(raw.get("confidence", 0.5))
                except (KeyError, TypeError, ValueError):
                    continue
                src = Source.make("llm_assert", ts, predicate=pred)
                from .types import Fact
                triples.append((Fact(predicate=pred, args=args), src, conf))
            return OpResult(
                output_handle="",
                extracted_facts=triples,
                cost_incurred=0.0,
                summary=f"assert_facts → {len(triples)} facts",
            )
        return OpResult(output_handle="", errors=[f"unknown op {op.op}"], summary="unknown op")

    def _resolve_ref(self, value: Any, prior: dict[str, OpResult]) -> Any:
        if not (isinstance(value, str) and value.startswith("$")):
            return value
        # Format: $op_id  -> handle id of op_id
        # (Future: $op_id.field, $op_id.results[:5])
        ref = value[1:].split(".")[0]
        prior_result = prior.get(ref)
        if prior_result is None:
            return value
        return prior_result.output_handle
