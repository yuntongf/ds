"""Sundae agent — friday-style ReAct loop with a per-turn sandbox.

Workflow per call to :meth:`answer`:

1. Spin up a fresh :class:`SundaeState` (documents, trace, finished flag)
   and :class:`Sandbox` (tmpdir + subprocess runner).
2. Seed ``messages`` with a system prompt and the user's question.
3. Run :func:`agentic_loop` with sundae's tool schemas and state plumbing
   injected as ``_state`` / ``_sandbox`` / ``_backend`` / ``_router`` /
   ``_registry`` / ``_model`` / ``_cost_tracker`` private kwargs.
4. When the loop finishes, return the final text as an :class:`AgentResult`.
   If the loop gathered documents but the model didn't synthesize an
   answer, do a one-shot synthesis call from the collection.
5. Optionally tear down the sandbox.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ds.agent import Agent, AgentResult
from ds.agents.deep_research.acquisition import SearchProvider

# Import tools — side effect: registers them with the global registry.
from ds.agents.sundae import tools as _tools_pkg  # noqa: F401
from ds.agents.sundae.core.cost import CostTracker
from ds.agents.sundae.core.eventbus import Event, FileSink, bus
from ds.agents.sundae.core.llm import build_router, get_default_model, resolve_model
from ds.agents.sundae.core.loop import agentic_loop
from ds.agents.sundae.core.prompts import MAIN_SYSTEM as SYSTEM_PROMPT
from ds.agents.sundae.core.sinks import StderrSink, TextFileSink
from ds.agents.sundae.core.state import SundaeState
from ds.agents.sundae.core.tool import registry as _global_registry
from ds.agents.sundae.sandbox import Sandbox
from ds.agents.sundae.tools import search as _search_tool

@dataclass
class SundaeAgent(Agent):
    """Friday-style tool-calling agent with a per-turn sandbox."""

    model: str = "auto"
    max_rounds: int = 150
    max_parallel_tools: int = 10
    tool_names: list[str] = field(default_factory=list)
    log_events: bool = True
    cleanup_sandbox: bool = False

    # Optional path for durable logs. When set, every bus event is
    # appended to ``<log_dir>/events.jsonl`` (raw, structured) and
    # ``<log_dir>/events.log`` (human-readable, no truncation).
    log_dir: Any = None

    # Post-answer verifier. Structural checks (fact-graph shape,
    # excerpt-is-substring, chain-depth) always run when ``verify`` is
    # True — they're free, deterministic, and catch real hallucinations.
    #
    # The LLM-based semantic checker (traceability + answer sanity) is
    # OPT-IN via ``verify_semantic``. It's off by default because it
    # tends to over-reject good single-fact answers with matrix-style
    # reasoning that doesn't fit simpler questions. Flip to True when
    # the workload is multi-condition questions where the matrix
    # completeness check earns its cost.
    #
    # On failure the verifier builds a concrete feedback message and
    # runs the agent loop again, up to ``max_verify_retries`` times.
    # Each pass (first + retries) gets the full ``max_rounds`` budget.
    verify: bool = True
    verify_semantic: bool = False
    max_verify_retries: int = 5

    # Optional search-provider override (else the search tool auto-picks).
    search: SearchProvider | None = None

    name: str = "sundae"

    _router: Any = field(default=None, init=False, repr=False)
    _stderr_sink: StderrSink | None = field(default=None, init=False, repr=False)
    _file_sinks: list = field(default_factory=list, init=False, repr=False)

    def setup(self) -> None:
        self._router = build_router([self.model])
        if self.search is not None:
            _search_tool.set_provider(self.search)
        if self.log_events and self._stderr_sink is None:
            self._stderr_sink = StderrSink()
            bus.add_sink(self._stderr_sink)
        if self.log_dir and not self._file_sinks:
            from pathlib import Path as _Path

            d = _Path(self.log_dir)
            d.mkdir(parents=True, exist_ok=True)
            jsonl = FileSink(d / "events.jsonl")
            text = TextFileSink(d / "events.log")
            bus.add_sink(jsonl)
            bus.add_sink(text)
            self._file_sinks = [jsonl, text]
            bus.emit(
                Event(
                    "run.started",
                    {
                        "agent": self.name,
                        "model": self.model,
                        "max_rounds": self.max_rounds,
                        "log_dir": str(d),
                    },
                )
            )

    def answer(self, question: str, **kwargs: Any) -> AgentResult:
        if self._router is None:
            self.setup()
        assert self._router is not None

        qid = str(kwargs.get("qid", ""))
        bus.emit(Event("question.start", {"qid": qid, "question": question}))

        state = SundaeState(question=question)
        sandbox = Sandbox(cleanup_on_close=self.cleanup_sandbox)
        cost = CostTracker()

        resolved_model = (
            resolve_model(self.model) if self.model != "auto" else get_default_model()
        )

        tool_names = self.tool_names or _global_registry.names_for_scope("main")
        schemas = _global_registry.get_schemas(tool_names)

        tool_extras = {
            "_state": state,
            "_sandbox": sandbox,
            "_router": self._router,
            "_registry": _global_registry,
            "_model": resolved_model,
            "_cost_tracker": cost,
        }

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]

        bus.emit(Event("thinking", {"question": question}))
        final_text = ""
        docs_in_sandbox = 0
        verify_attempts: list[dict] = []
        try:
            # First pass + each retry both get the full ``max_rounds``
            # budget — no reservation, no aggregate cap. This is a
            # deliberate choice: the retry is only valuable if it has
            # room to actually fix the problem, and verification is the
            # gate that decides when to stop retrying.
            final_text = agentic_loop(
                router=self._router,
                registry=_global_registry,
                messages=messages,
                tool_schemas=schemas,
                tool_extras=tool_extras,
                max_rounds=self.max_rounds,
                model=resolved_model,
                caller="sundae",
                cost_tracker=cost,
                max_parallel_tools=self.max_parallel_tools,
            )

            # ── Post-answer verify-and-retry ──────────────────────
            if self.verify:
                from ds.agents.sundae.core.verifier import verify_answer

                for attempt in range(self.max_verify_retries + 1):
                    vr = verify_answer(
                        question=question,
                        answer=final_text,
                        fact_store=state.fact_store,
                        router=self._router,
                        model=resolved_model,
                        skip_llm=not self.verify_semantic,
                    )
                    verify_attempts.append(
                        {
                            "attempt": attempt,
                            "passed": vr.passed,
                            "structural_defects": len(vr.structural_defects),
                            "semantic_issues": vr.semantic_issues,
                            "confidence": vr.confidence,
                        }
                    )
                    bus.emit(
                        Event(
                            "verify.result",
                            {
                                "qid": qid,
                                "attempt": attempt,
                                "passed": vr.passed,
                                "structural_defects": vr.structural_defects[:5],
                                "semantic_issues": vr.semantic_issues[:5],
                                "confidence": vr.confidence,
                            },
                        )
                    )

                    if vr.passed:
                        break
                    if attempt >= self.max_verify_retries:
                        # Out of retries — return what we have and flag.
                        break

                    # Feed the verifier's feedback back in as a system
                    # turn and continue the loop with remaining rounds.
                    messages.append({"role": "assistant", "content": final_text})
                    messages.append({"role": "system", "content": vr.feedback})
                    bus.emit(
                        Event(
                            "verify.retry",
                            {
                                "qid": qid,
                                "attempt": attempt + 1,
                            },
                        )
                    )
                    final_text = agentic_loop(
                        router=self._router,
                        registry=_global_registry,
                        messages=messages,
                        tool_schemas=schemas,
                        tool_extras=tool_extras,
                        max_rounds=self.max_rounds,
                        model=resolved_model,
                        caller="sundae",
                        cost_tracker=cost,
                        max_parallel_tools=self.max_parallel_tools,
                    )
        finally:
            # Snapshot sandbox state *before* close — close may wipe it.
            try:
                docs_in_sandbox = len(sandbox.list_files())
            except Exception:  # noqa: BLE001
                docs_in_sandbox = 0

            # Persist + verify the fact graph built during this turn.
            fact_count = 0
            defects: list = []
            try:
                fact_count = len(state.fact_store.all())
                defects = state.fact_store.verify()
                # Write facts.jsonl (machine-readable) + facts.log
                # (human-readable) into the per-run log dir, and dump
                # the scratchpad keys so they survive sandbox teardown.
                import json as _json
                from pathlib import Path as _P

                if self.log_dir:
                    safe_qid = "".join(
                        c if c.isalnum() or c in "_-." else "_" for c in (qid or "q")
                    )

                    facts_dir = _P(self.log_dir) / "facts"
                    facts_dir.mkdir(parents=True, exist_ok=True)
                    state.fact_store.persist(facts_dir / f"{safe_qid}.jsonl")
                    _write_facts_log(facts_dir / f"{safe_qid}.log", state.fact_store)
                    _write_facts_tree(
                        facts_dir / f"{safe_qid}.tree.txt", state.fact_store
                    )

                    pad_dir = _P(self.log_dir) / "scratchpad"
                    pad_dir.mkdir(parents=True, exist_ok=True)
                    with (pad_dir / f"{safe_qid}.json").open("w") as _fp:
                        _json.dump(dict(state.scratchpad), _fp, indent=1, default=str)
                bus.emit(
                    Event(
                        "facts.verification",
                        {
                            "qid": qid,
                            "fact_count": fact_count,
                            "defect_count": len(defects),
                            "defects": [d.as_dict() for d in defects[:10]],
                        },
                    )
                )
            except Exception as _e:  # noqa: BLE001
                bus.emit(
                    Event(
                        "warning",
                        {
                            "caller": "sundae",
                            "message": f"fact-store persist/verify failed: {_e}",
                        },
                    )
                )

            if cost.call_count > 0:
                bus.emit(Event("cost.summary", cost.summary()))
            bus.emit(
                Event(
                    "question.end",
                    {
                        "qid": qid,
                        "answer": final_text,
                        "cost": cost.summary(),
                        "model": resolved_model,
                        "sandbox_root": str(sandbox.root),
                        "docs_in_sandbox": docs_in_sandbox,
                        "fact_count": fact_count,
                        "fact_defects": len(defects),
                    },
                )
            )
            sandbox.close()

        last_verify = verify_attempts[-1] if verify_attempts else None
        return AgentResult(
            answer=final_text,
            metadata={
                "model": resolved_model,
                "rounds_used": cost.call_count,
                "cost": cost.summary(),
                "sandbox_root": str(sandbox.root),
                "docs_in_sandbox": docs_in_sandbox,
                "fact_count": fact_count,
                "fact_defects": len(defects),
                "verify_enabled": self.verify,
                "verify_attempts": len(verify_attempts),
                "verify_passed": (last_verify or {}).get("passed", None),
                "verify_history": verify_attempts,
            },
        )

    def teardown(self) -> None:
        if self._file_sinks:
            bus.emit(Event("run.ended", {"agent": self.name}))
            for s in self._file_sinks:
                try:
                    s.flush()
                except Exception:  # noqa: BLE001
                    pass
                bus.remove_sink(s)
            self._file_sinks = []
        if self._stderr_sink is not None:
            bus.remove_sink(self._stderr_sink)
            self._stderr_sink = None
        self._router = None


def _write_facts_log(path: Any, fact_store: Any) -> None:
    """Dump the fact store as a human-readable log beside facts.jsonl.

    Each fact gets a short block: id, origin, timestamp, claim, then
    the source shape — tool_result excerpt or derivation rule + from_.
    Trims very long excerpts so the file stays scannable; the jsonl
    next to it keeps the full record for programmatic use.
    """
    try:
        facts = fact_store.all()
    except Exception:  # noqa: BLE001
        return
    with open(path, "w") as fp:
        fp.write(f"# Fact log — {len(facts)} facts\n\n")
        for f in facts:
            src = f.source or {}
            stype = src.get("type", "?")
            fp.write(f"[{f.id}] {stype}  origin={f.origin}  ts={f.timestamp}\n")
            fp.write(f"  claim: {f.claim}\n")
            if stype == "tool_result":
                tool = src.get("tool", "?")
                call_id = src.get("call_id", "")
                excerpt = (src.get("excerpt") or "").replace("\n", " ")
                if len(excerpt) > 400:
                    excerpt = excerpt[:399] + "…"
                fp.write(f"  tool:    {tool}  call_id={call_id}\n")
                fp.write(f"  excerpt: {excerpt}\n")
            elif stype == "derivation":
                fp.write(f"  rule:    {src.get('rule', '')}\n")
                fp.write(f"  from_:   {src.get('from_') or []}\n")
            fp.write("\n")


def _write_facts_tree(path: Any, fact_store: Any) -> None:
    """Dump the fact graph as an ASCII provenance tree.

    For each derivation (``origin=manual``), render the DAG of
    ancestors with indented ``└─`` branches so the evidentiary chain
    is readable at a glance. Tool_result "leaves" get a short excerpt.
    Tool_result facts that are never cited by any derivation are
    listed at the bottom as "uncited evidence" so nothing is hidden.

    The fact graph is a DAG, not a tree — a fact may have multiple
    parents, and a parent may be shared across children. Rendering
    repeats shared parents under each child rather than trying to
    collapse them; the repetition reads cleaner than cross-references
    in a text file.
    """
    try:
        facts = fact_store.all()
    except Exception:  # noqa: BLE001
        return

    by_id = {f.id: f for f in facts}
    derivations = [f for f in facts if (f.source or {}).get("type") == "derivation"]
    tool_results = [f for f in facts if (f.source or {}).get("type") == "tool_result"]

    # Which tool_result facts are cited somewhere in a derivation's
    # transitive ancestry? The rest are "uncited evidence."
    cited: set[str] = set()

    def _walk_ancestors(fid: str, seen: set[str]) -> None:
        if fid in seen or fid not in by_id:
            return
        seen.add(fid)
        f = by_id[fid]
        src = f.source or {}
        if src.get("type") == "tool_result":
            cited.add(fid)
            return
        for p in src.get("from_") or []:
            _walk_ancestors(str(p), seen)

    for d in derivations:
        _walk_ancestors(d.id, set())

    def _render_node(
        fid: str,
        out: list,
        prefix: str,
        is_last: bool,
        seen: set[str],
    ) -> None:
        """Render one fact node and recurse into its parents."""
        f = by_id.get(fid)
        connector = "└─ " if is_last else "├─ "
        if f is None:
            out.append(f"{prefix}{connector}[{fid}] <missing>")
            return
        if fid in seen:
            out.append(f"{prefix}{connector}[{fid}] (cycle — already shown above)")
            return
        seen = seen | {fid}

        src = f.source or {}
        stype = src.get("type", "?")
        claim = (f.claim or "").replace("\n", " ")
        if len(claim) > 160:
            claim = claim[:159] + "…"

        if stype == "tool_result":
            tool = src.get("tool", "?")
            excerpt = (src.get("excerpt") or "").replace("\n", " ")
            if len(excerpt) > 120:
                excerpt = excerpt[:119] + "…"
            out.append(f"{prefix}{connector}[{fid}] tool_result  {tool}  — {claim}")
            if excerpt:
                child_prefix = prefix + ("   " if is_last else "│  ")
                out.append(f"{child_prefix}excerpt: {excerpt}")
            return

        rule = (src.get("rule") or "").replace("\n", " ")
        if len(rule) > 140:
            rule = rule[:139] + "…"
        parents = list(src.get("from_") or [])
        out.append(f"{prefix}{connector}[{fid}] derivation  — {claim}")
        child_prefix = prefix + ("   " if is_last else "│  ")
        if rule:
            out.append(f"{child_prefix}rule: {rule}")
        for i, p in enumerate(parents):
            _render_node(str(p), out, child_prefix, i == len(parents) - 1, seen)

    with open(path, "w") as fp:
        header = (
            f"# Fact provenance tree\n"
            f"# {len(tool_results)} tool_result facts, {len(derivations)} "
            f"derivations, {len(facts)} total\n\n"
        )
        fp.write(header)

        if not derivations:
            fp.write(
                "(no derivations were recorded — the agent cited tool outputs "
                "directly. All tool_result facts listed below.)\n\n"
            )

        for d in derivations:
            lines: list[str] = []
            _render_node(d.id, lines, "", True, set())
            fp.write("\n".join(lines))
            fp.write("\n\n")

        uncited = [t for t in tool_results if t.id not in cited]
        if uncited:
            fp.write("# Uncited tool_result facts\n")
            fp.write(
                "# (captured by the auto-fact layer but never referenced by "
                "a derivation — raw evidence the agent didn't build on)\n\n"
            )
            for t in uncited:
                src = t.source or {}
                tool = src.get("tool", "?")
                claim = (t.claim or "").replace("\n", " ")
                if len(claim) > 160:
                    claim = claim[:159] + "…"
                fp.write(f"[{t.id}] {tool} — {claim}\n")
