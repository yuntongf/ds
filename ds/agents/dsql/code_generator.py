from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .ast_nodes import Line
from .interfaces.llm import LLMInterface
from .parser import ParseError, Parser
from .sinks import LogEvent, LogSink

_CODE_FENCE_RE = re.compile(r"```(?:dsql)?\s*\n?(.*?)```", re.DOTALL)


class CodeGenerationError(Exception):
    pass


@dataclass
class GenerationContext:
    goal: str
    variables: dict[str, str]
    variable_sources: dict[str, list[str]] = field(default_factory=dict)
    depth: int = 0
    history_text: str = ""
    previous_turn_text: str = ""
    root_question: str = ""
    ancestor_goals: list[str] = field(default_factory=list)
    ancestor_turn_budgets: list[tuple[int, int]] = field(default_factory=list)
    turn_count: int = 0
    turn_cap: int = 0
    parent_history_lines: str = ""
    max_depth: int = 3
    max_lines_per_turn: int = 0
    previous_failure: str | None = None
    static_pool: dict[str, tuple[str, str]] = field(default_factory=dict)


@dataclass
class GenerationOutput:
    code: str
    lines: list[Line]


class CodeGenerator(ABC):
    @abstractmethod
    def generate(self, ctx: GenerationContext) -> GenerationOutput: ...


class LLMCodeGenerator(CodeGenerator):
    def __init__(
        self,
        llm: LLMInterface,
        parser: Parser | None = None,
        max_retries: int = 1,
        sink: LogSink | None = None,
    ) -> None:
        self.llm = llm
        self.parser = parser or Parser()
        self.max_retries = max_retries
        self.sink: LogSink | None = sink

    def set_sink(self, sink: LogSink) -> None:
        self.sink = sink

    def _emit_reject(
        self,
        ctx: GenerationContext,
        kind: str,
        reason: str,
        code: str,
    ) -> None:
        if self.sink is None:
            return
        self.sink.emit(
            LogEvent(
                kind="code_gen_reject",
                depth=ctx.depth,
                data={"kind": kind, "reason": reason, "code": code},
            )
        )

    def generate(self, ctx: GenerationContext) -> GenerationOutput:
        last_error: str | None = ctx.previous_failure
        for _ in range(self.max_retries + 1):
            prompt = self._build_prompt(ctx, correction=last_error)
            if self.sink is not None:
                self.sink.emit(
                    LogEvent(
                        kind="code_gen_prompt",
                        depth=ctx.depth,
                        data={
                            "prompt": prompt,
                            "dynamic": self._build_dynamic_view(
                                ctx, correction=last_error
                            ),
                            "goal": ctx.goal,
                        },
                    )
                )
            text = self.llm.generate(prompt, caller="code_gen")
            code = self._extract_code(text)
            if not code.strip():
                last_error = "no ```dsql block found in response"
                self._emit_reject(ctx, "no_dsql_block", last_error, text)
                continue
            try:
                program = self.parser.parse(code)
            except ParseError as e:
                last_error = f"parse error: {e}"
                if self.sink is not None:
                    self.sink.emit(
                        LogEvent(
                            kind="parse_fail",
                            depth=ctx.depth,
                            data={"error": str(e), "code": code},
                        )
                    )
                continue
            # Comments-only programs are now ALLOWED — they're a pure-thought
            # turn that the interpreter classifies as "unproductive" (won't
            # count against the turn budget). Returning the empty `lines`
            # here lets the interpreter make the call.
            if ctx.max_lines_per_turn and len(program.lines) > ctx.max_lines_per_turn:
                last_error = (
                    f"Too many statements: limit at this layer is "
                    f"{ctx.max_lines_per_turn}, you emitted {len(program.lines)}. "
                    f"Pick the {ctx.max_lines_per_turn} most important and run; "
                    f"see results in EXECUTION SO FAR before the next turn."
                )
                self._emit_reject(ctx, "too_many_lines", last_error, code)
                continue
            return GenerationOutput(code=code.strip(), lines=program.lines)
        raise CodeGenerationError(
            f"code generator gave up after {self.max_retries + 1} attempts; "
            f"last error: {last_error}"
        )

    def _build_prompt(
        self, ctx: GenerationContext, correction: str | None = None
    ) -> str:
        sections: list[str] = [
            _SYSTEM_PREFACE,
            _build_layer_section(ctx),
            _COMMON_RULES,
        ]
        sections.append(
            f"=== GOAL (depth={ctx.depth}/{ctx.max_depth}"
            f"{_format_turn_budget(ctx.turn_count, ctx.turn_cap, ctx.max_lines_per_turn, prefix=', ')}"
            f") ===\n{ctx.goal}"
        )
        parent_section = self._format_parent_history(ctx)
        if parent_section:
            sections.append(parent_section)
        sections.append(self._format_static_pool(ctx))
        sections.append(self._format_history(ctx))
        sections.append(self._format_vars(ctx.variables, ctx.variable_sources))
        if correction:
            sections.append(
                f"=== LAST RESPONSE REJECTED ===\n{correction}\nFix and respond again."
            )
        sections.append(_RESPONSE_FORMAT)
        return "\n\n".join(sections)

    def _build_dynamic_view(
        self, ctx: GenerationContext, correction: str | None = None
    ) -> str:
        """Per-turn-changing sections, minus EXECUTION SO FAR (which the
        terminal already streams as `[exec]` / `[bind]` / `[scope]` events)."""
        sections: list[str] = [
            f"=== GOAL (depth={ctx.depth}/{ctx.max_depth}"
            f"{_format_turn_budget(ctx.turn_count, ctx.turn_cap, ctx.max_lines_per_turn, prefix=', ')}"
            f") ===\n{ctx.goal}",
        ]
        parent_section = self._format_parent_history(ctx)
        if parent_section:
            sections.append(parent_section)
        sections.append(self._format_static_pool(ctx))
        sections.append(self._format_vars(ctx.variables, ctx.variable_sources))
        if correction:
            sections.append(f"=== LAST RESPONSE REJECTED ===\n{correction}")
        return "\n\n".join(sections)

    @staticmethod
    def _format_parent_history(ctx: GenerationContext) -> str:
        body = (ctx.parent_history_lines or "").strip()
        if not body:
            return ""
        return (
            "=== PARENT TRACE (line headers only — you cannot see parent's values) ===\n"
            + body
        )

    @staticmethod
    def _format_history(ctx: GenerationContext) -> str:
        older = ctx.history_text.strip()
        latest = ctx.previous_turn_text.strip()
        if not older and not latest:
            return "=== EXECUTION SO FAR ===\n(nothing run yet)"
        parts: list[str] = []
        if latest:
            older_body = older or "(no earlier turns)"
            parts.append("=== EXECUTION SO FAR (earlier turns) ===\n" + older_body)
            parts.append("=== PREVIOUS TURN OUTPUT ===\n" + latest)
        else:
            parts.append("=== EXECUTION SO FAR ===\n" + older)
        return "\n\n".join(parts)

    @staticmethod
    def _format_static_pool(ctx: GenerationContext) -> str:
        if not ctx.static_pool:
            return "=== STATIC POOL ===\n(empty)"
        lines = []
        for name, (value, comment) in ctx.static_pool.items():
            lines.append(f"  {name} = {_clip(value, 120)}")
            if comment:
                lines.append(f"    # {comment}")
        return "=== STATIC POOL ===\n" + "\n".join(lines)

    @staticmethod
    def _format_vars(
        variables: dict[str, str],
        variable_sources: dict[str, list[str]] | None = None,
    ) -> str:
        if not variables:
            return "=== VARIABLES ===\n(none)"
        sources = variable_sources or {}
        lines: list[str] = []
        for name, value in variables.items():
            lines.append(f"- {name} = {_clip(value, 200)}")
            urls = sources.get(name, [])
            if urls:
                shown = ", ".join(urls[:3])
                suffix = f" …(+{len(urls) - 3} more)" if len(urls) > 3 else ""
                lines.append(f"    sources: {_clip(shown + suffix, 300)}")
        return "=== VARIABLES ===\n" + "\n".join(lines)

    @staticmethod
    def _extract_code(text: str) -> str:
        if not text:
            return ""
        fence = _CODE_FENCE_RE.search(text)
        if fence:
            return fence.group(1).strip()
        return text.strip()


def _clip(text: str, limit: int) -> str:
    flat = str(text).replace("\n", " ")
    return flat if len(flat) <= limit else flat[:limit] + "…"


def _format_turn_budget(
    used: int, cap: int, max_lines: int = 0, prefix: str = ""
) -> str:
    parts: list[str] = []
    if cap > 0:
        upcoming = used + 1
        remaining_after = max(cap - used - 1, 0)
        parts.append(f"turn {upcoming}/{cap}, {remaining_after} left")
    if max_lines > 0:
        parts.append(f"max {max_lines} non-comment line(s) this turn")
    if not parts:
        return ""
    return prefix + ", ".join(parts)


# =============================================================================
# CENTRAL DOCS
# =============================================================================
_PRIMITIVE_DOCS: dict[str, str] = {
    "web_search": "web_search(q, 10) → list of strings, where each string contains the url, query, search snippet, capped to 10 results."
    "You can use `site:` filter, but beware that `site:` with deep path almost always return 0 results, "
    "so you end up wasting turns. Use `site:` sparingly and prefer broad domain matches."
    "If you choose to use quoted keywords, make them short, and do NOT use more than two keywords in the same search query.",
    "fetch": (
        "fetch(urls, max=20000) → scalar page text (HTML stripped). "
        "Accepts 1-5 URLs. Four shapes:\n"
        "  - `fetch(urls)` where `urls` is a list-valued binding.\n"
        "  - `fetch(url)` where `url` is a scalar URL binding.\n"
        "  - `fetch(urls[0])` to fetch a single indexed item.\n"
        "  - `fetch(list(urls[0], urls[1]))` to splice individual refs "
        "inline — `list(...)` is the only call you can nest inside a "
        "primitive arg, and only `ref` / `index` elements are accepted.\n"
        "When ≥ 2 URLs are passed, bodies concatenate with "
        "`--- SOURCE N ---` dividers so ONE downstream `sem_extract` "
        "cross-checks across sources in a single LLM call. Multi-source "
        "fetches are still preferred for fact-checking; single-URL is "
        "fine for cheap scouting / known-good pages.\n"
        "Up to 5 URLs per call (more makes batched sem_extract unreliable). "
        "PDFs rejected — use download + python."
    ),
    "list": (
        "list(a, b, xs[0], ...) → bundle bound refs into a list. Each "
        "arg MUST be a bound variable name (`a`) or indexed list ref "
        "(`xs[0]`); string / int literals are rejected so each item "
        "carries its own sources. Replaces the old `[a, b, c]` literal."
    ),
    "download": "download(url, name=None) → scalar file path. Use in python().",
    "inspect": (
        "inspect(path) → scalar multi-line peek at a file: type, size, "
        "and format-specific sample (xlsx → sheet names + first 5 rows; "
        "csv/tsv → headers + first 5 rows; pdf → page count + first page "
        "text; json → top-level shape; parquet → schema + row count). "
        "Cheap; call BEFORE deciding how to process a downloaded file."
    ),
    "read_table": (
        "read_table(path) or read_table(path, sheet) or "
        "read_table(path, sheet, range) → list of row dicts (each item "
        "is a JSON-encoded row). Supports XLSX, CSV, TSV, Parquet. "
        "`sheet` is a name or index (XLSX only). `range` is an A1 range "
        'like "A2:F100" (XLSX only). Use inside `python()` via '
        "`for row in rows: parsed = json.loads(row); ...` — or just iterate "
        "if you only need raw access from the kernel."
    ),
    "python": (
        "python(python_code) → scalar stdout. BARE PYTHON SOURCE — no "
        "shell wrapper. DSQL variables you reference by name are "
        "available as Python LOCALS automatically: write `print(urls[0])` "
        "or `for u in urls: ...`, NOT `print('${urls[0]}')`. List-typed "
        "DSQL bindings come in as Python `list[str]`. End with "
        "`print(...)` so stdout has the result. `__scratch__` is the "
        "download dir. For real shell commands use `bash(...)`."
    ),
    "bash": (
        "bash(cmd) → scalar stdout. `${var}` is a bash env var: scalar "
        "DSQL bindings expand to the string value; list / structured "
        "DSQL bindings become a JSON FILE PATH (`jq -r '.[]' \"$var\"`). "
        "`${__scratch__}` is the download dir."
    ),
    "sem_extract": (
        "sem_extract(q_literal, text_var) → scalar OR list (the runtime "
        "tracks the shape from what the LLM returns). `text` MUST be a "
        "variable. UNKNOWN fails the assignment. "
        "You can sem_extract on any variables --- not just have to be fetched pages. "
        "It can also be urls with search snippets, and other variables."
    ),
    "sem_judge": "sem_judge(claim, evidence) → scalar verdict + reason.",
    "sem_filter": (
        "sem_filter(list_var, criteria) → list. First arg MUST be a "
        "list-valued binding."
    ),
}


_SYNTAX_DOCS: dict[str, str] = {
    "assignment": (
        "ASSIGNMENT\n"
        "  var = <call>       binding (scalar or list — runtime tracks the\n"
        "                     actual shape from the value).\n"
        "  list_var[k]        pick k-th item from a list-valued binding.\n"
        'No literals: `x = "v"` and `n = 42` are parse errors. Every value '
        "must come from a call (or compose other bound vars). The old `var[] = ...` "
        "LHS marker has been removed — drop the `[]`."
    ),
    "static": (
        "static var = <call>  # why    publish to STATIC POOL (visible to "
        "sibling subs). Trailing `# why` comment required."
    ),
    "sub": (
        'var = sub "goal"    spawn child scope. Child INHERITS your '
        "current variables (read-only) and can reference them by name. "
        "Bindings the child makes during its run do NOT flow back — only "
        "the value it returns crosses the boundary. `${var}` substitution "
        "into the goal text still works as a way to inline a value. Goal "
        "MUST state the exact return shape."
    ),
    "for_loop": (
        "var = for x in xs: <call>    fan-out sugar. Iterates the\n"
        "list-valued binding `xs`, executing `<call>` once per item with\n"
        '`x` bound in the scope. `<call>` is a single `sub "goal '
        'with ${x}"` or a primitive call.\n'
        "Successful iterations are collected into the list-valued\n"
        "result; failed iterations are SKIPPED (the for-line as a whole\n"
        "succeeds when at least one iteration produced a value, fails\n"
        "when every iteration failed). The loop variable `x` does NOT\n"
        "leak — it's removed from the scope after the for-line."
    ),
    "return": (
        "`return <var>` hands the bound value back to the caller. <var> cannot be "
        "literals or expressions. "
        "You should only call return on <var>'s that are extracted from sources."
        "You can NOT return variables that are urls from `web_search` or sources from `fetch`."
        "The return-judge runs at this boundary; if it "
        "rejects the answer, the scope keeps running and you can pivot."
    ),
    "asserts": (
        "assert(<pred>)    standalone line; verifies a predicate without\n"
        "  binding any variable. A FAILED assert records a (FAIL) entry\n"
        "  but DOES NOT discard the previously-bound variable — so when\n"
        "  the binding is wrong-format-but-right-content (e.g. a scalar\n"
        "  where a list was expected), you can pivot on the next turn\n"
        "  WITHOUT re-fetching.\n"
        "  Forms:\n"
        "    Deterministic — `len(VAR) ==/</> N` (VAR list-valued),\n"
        "      `VAR.is_nonempty`, `VAR.sources.count >= N`.\n"
        '    Semantic — `assert("<claim with ${var} substituted in>")`.\n'
        "      Use `${var}` to inline a variable's value into the claim;\n"
    ),
}


# =============================================================================
# LAYER SPECIFICATIONS
# =============================================================================


@dataclass(frozen=True)
class LayerSpec:
    name: str
    role_text: str
    tools: tuple[str, ...]
    examples: str


_LAYERS: dict[int, LayerSpec] = {
    0: LayerSpec(
        name="Decomposer",
        role_text=(
            "You receive a research question. Plan it as a sequence of hops, "
            "then dispatch all hops.\n\n"
            "When there's dependencies, substitute prior-hop values via `${var}`."
            """
            ## Decomposition Rules (Decomposer)

            Break the question into hops. Each hop is one of:

            | Op | Does | Dispatch |
            |---|---|---|
            | SELECT | resolve an entity / set from a description | `sub` |
            | PROJECT | look up attribute Y of entity X | `sub`, chains via `${x}` |
            | FILTER | narrow a set by a predicate | `sub` (semantic) or `exec` (mechanical) |
            | GROUP | per-item lookup over a known list | one `sub` per item |
            | AGGREGATE | count / sum / min / max over a set | `exec` if values bound; one `sub` if list unknown |
            | UNION | combine bound values into a list | `var = list(a, b, c)` |
            | ARITHMETIC / COMPARE | math, ranking | `exec` (never `sub`) |
            | VERIFY | confirm a candidate satisfies remaining constraints | `sub` returning value or UNKNOWN |

            Rules:

            1. One op per `sub`. Never "find X then also find Y" in one goal.
            2. Multiple `sub`s for an op is allowed. The is query/source diversification to reduce risk.
            3. State the return shape in every sub goal: scalar / list of N.
            4. Carry constraints verbatim from the parent goal into every child — proper nouns, years, units, qualifiers, named sources. Substitute prior-hop values via `${var}`.
            5. Per-item lookups: known short list → one `sub` per item, then `list(a, b, c)`. Unknown / large list → one aggregate `sub`.
            6. Verify before chaining when SELECT matched on only one of several constraints — a wrong entity cascades through every later hop.
            7. Fragile hop? Spawn two `sub`s with strategies that hit different retrieval surfaces (decomposition shape, anchor entity, or source prior — not synonym swaps).
            """
        ),
        tools=(
            "sub",
            "primitive:python",
            "primitive:list",
            "asserts",
            "return",
        ),
        examples=(
            # ---------------------------------------------------------------
            # Pattern A: SELECT → PROJECT → PROJECT (linear chain, scalars)
            # Question shape: "What is the <attr2> of the <attr1> of the X
            # described by <constraint>?"
            # ---------------------------------------------------------------
            "```dsql\n"
            "# Hop 1 — SELECT the anchor entity from the description.\n"
            'entity = sub "Identify the <entity-type> described by: <constraint phrase copied verbatim from parent goal>. Return scalar: name only."\n'
            "```\n"
            "```dsql\n"
            "# Hop 2 — PROJECT first attribute. Constraints from the parent\n"
            "# goal that still bind on this hop are carried verbatim.\n"
            'attr1 = sub "For ${entity}, return the <attr1-description> during <time-window from parent>. Return scalar."\n'
            "```\n"
            "```dsql\n"
            "# Hop 3 — PROJECT the final attribute off the previous hop.\n"
            'attr2 = sub "For ${attr1}, return <attr2-description>. Return scalar."\n'
            "```\n"
            "```dsql\n"
            "return attr2\n"
            "```\n"
            "\n"
            # ---------------------------------------------------------------
            # Pattern B: SELECT with VERIFY before chaining
            # Use this when the SELECT matches on only one of several
            # constraints in the description — a wrong entity here cascades.
            # ---------------------------------------------------------------
            "```dsql\n"
            "# Hop 1 — SELECT a candidate from the most distinctive constraint.\n"
            'candidate = sub "Identify the <entity-type> that satisfies <distinctive constraint>. Return scalar."\n'
            "```\n"
            "```dsql\n"
            "# Hop 2 — VERIFY the remaining constraints against the candidate.\n"
            "# Returning a value or UNKNOWN lets the next hop branch on the result.\n"
            'verified = sub "Confirm that ${candidate} also satisfies <remaining constraints>. Return scalar: ${candidate} if all constraints hold, else UNKNOWN."\n'
            "```\n"
            "```dsql\n"
            "# Hop 3 — PROJECT off the verified entity, not the raw candidate.\n"
            'answer = sub "For ${verified}, return <attribute>. Return scalar."\n'
            "```\n"
            "```dsql\n"
            "return answer\n"
            "```\n"
            "\n"
            # ---------------------------------------------------------------
            # Pattern C: SELECT → PROJECT producing a list of fixed length
            # When the parent goal asks for "the N <items>", the final sub's
            # return shape must say "list of N", and the parent returns the list.
            # ---------------------------------------------------------------
            "```dsql\n"
            'entity = sub "Identify the <entity-type> described by: <constraint>. Return scalar."\n'
            "```\n"
            "```dsql\n"
            'items = sub "For ${entity}, return the <N> <items> that satisfy <list-constraint>. Return list of <N> scalars: <item-type> only, no annotations."\n'
            "```\n"
            "```dsql\n"
            "return items\n"
            "```\n"
            "\n"
            # ---------------------------------------------------------------
            # Pattern D: GROUP — per-item lookup over a known short list,
            # then UNION via list(...). Use when the parent goal enumerates
            # a small fixed set ("for each of A, B, C, find ...").
            # ---------------------------------------------------------------
            "```dsql\n"
            'val_a = sub "For <item-A>, return <attribute>. Return scalar."\n'
            'val_b = sub "For <item-B>, return <attribute>. Return scalar."\n'
            'val_c = sub "For <item-C>, return <attribute>. Return scalar."\n'
            "```\n"
            "```dsql\n"
            "values = list(val_a, val_b, val_c)\n"
            "```\n"
            "```dsql\n"
            "return values\n"
            "```\n"
            "\n"
            # ---------------------------------------------------------------
            # Pattern E: AGGREGATE — list is unknown or too large to enumerate.
            # One `sub` does the aggregate; do NOT decompose into per-item subs.
            # ---------------------------------------------------------------
            "```dsql\n"
            'entity = sub "Identify the <set-description>. Return scalar: name of the set/category."\n'
            "```\n"
            "```dsql\n"
            'answer = sub "For the <items> in ${entity}, return the <aggregate: count / sum / max / etc.> of <attribute>. Return scalar."\n'
            "```\n"
            "```dsql\n"
            "return answer\n"
            "```\n"
            "\n"
            # ---------------------------------------------------------------
            # Pattern F: ARITHMETIC / COMPARE after subs bind values.
            # Math, ranking, and comparisons go in `python`, never in a `sub`.
            # ---------------------------------------------------------------
            "```dsql\n"
            'val_x = sub "Return the <numeric-attribute> of <entity-X>. Return scalar: number with units."\n'
            'val_y = sub "Return the <numeric-attribute> of <entity-Y>. Return scalar: number with units."\n'
            "```\n"
            "```dsql\n"
            "# Mechanical compare — no sub. The values are already bound.\n"
            "larger = python(\"print('X' if float(val_x.split()[0]) > float(val_y.split()[0]) else 'Y')\")\n"
            "```\n"
            "```dsql\n"
            "return larger\n"
            "```\n"
            "\n"
            # ---------------------------------------------------------------
            # Pattern G: Diversification on a fragile hop.
            # When the SELECT could resolve to the wrong entity, spawn TWO
            # subs with DIFFERENT retrieval shapes (different anchor entity,
            # different source prior — not synonym swaps).
            # ---------------------------------------------------------------
            "```dsql\n"
            "# Strategy A: anchor on the named source/publication.\n"
            'cand_a = sub "Find the <entity> mentioned in <named-source> as <role>. Return scalar."\n'
            "# Strategy B: anchor on the year/event, ignoring the source.\n"
            'cand_b = sub "Find the <entity> who <action> in <year/event>. Return scalar."\n'
            "```\n"
            "```dsql\n"
            "# Reconcile via a verify hop that demands all original constraints hold.\n"
            'reconciled = sub "Of {${cand_a}, ${cand_b}}, return the one that satisfies BOTH <constraint-1> AND <constraint-2>. Return scalar, or UNKNOWN if neither."\n'
            "```\n"
            "```dsql\n"
            "return reconciled\n"
            "```"
        ),
    ),
    # You may scope out the existing resouces and index on the web using `web_search` primitive.
    # You should NOT bias the sub agent's search by restricting search to a very specific domain --- the
    # web_search primitive is solely for you to understand broad categories of sources.
    # Emit web_search primitive by itself, you will see the results and use them to understand the search space.
    1: LayerSpec(
        name="Rewriter",
        role_text=(
            """
            You receive an atomic reseasrch task. You don't solve it yourself; you emit goals for subagents.
            The goals must contain different sources or angle of attack.
            Once a subagent returns, you will see its execution history along with the result variables.

            The end goal is to return a result that satisfies your given research task.
            The result can come from a single subagent's answer if you deem it sufficient; or composed from
            multiple subagents' answers if you deem it necessary.
            Put your final answer in a variable and return it at the end.
            You may use the `sub` primitive to spawn subagents.
            You may use the `list(...)` primitive to bundle bound refs into a list.
            You may use the `return` primitive to return the result. It can share a turn with prior statements.
            """
        ),
        tools=(
            # "primitive:web_search",
            "sub",
            "primitive:list",
            "return",
        ),
        examples=(
            # "```dsql\n"
            # 'urls = web_search("search query")\n'
            # "```\n"
            "```dsql\n"
            'first_answer = sub "task for sub agent"\n'
            "```\n"
            # "```dsql\n"
            # "# If you are not too confident about the answer, you can search and dispatch more.\n"
            # 'urls = web_search("different query to see more")\n'
            # "```\n"
            "```dsql\n"
            'second_answer = sub "task for sub agent"\n'
            "```\n"
            "```dsql\n"
            "# whenever you think you have enough information, return the result.\n"
            "final = list(first_answer, second_answer)\n"
            "```\n"
            "```dsql\n"
            "return final\n"
            "```"
        ),
    ),
    2: LayerSpec(
        name="Executor",
        role_text=(
            "You receive a research task. Use primitives to find the "
            "answer, then return.\n\n"
            "Standard pattern:\n"
            "  1. `urls[] = web_search` (alone in its turn) — never "
            "paraphrase a constraint into a vaguer form.\n"
            "  2. Pick top URLs from snippets in the previous-turn output.\n"
            "  3. `fetch` a list of URLs → `sem_extract` over the "
            "concatenated bodies (cheaper and more robust than per-source "
            "extraction).\n"
            # "PDFs: `download` + `python(pdfplumber)`. Never `fetch` a PDF.\n\n"
            "If the task is genuinely two-hop (one search-fetch-extract chain "
            'won\'t cover it), you may `sub "..."` to delegate one hop to a '
            "Sub-Executor — or use the `for x in xs:` fan-out form for "
            'per-item lookups (`results = for c in countries: sub "find '
            '<X> for ${c}"`). Each sub the for-loop spawns is a fresh '
            "Sub-Executor scope. The Sub-Executor cannot itself sub — it "
            "must answer with primitives only."
            # """
            # Budget your calls in the turn! You will see the number of remaining calls.
            # Balance exploration vs exploitation. Use at least half of your budget exploring.
            # Do not lock in on an option too early unless source is authoratitive and reliable.
            # To explore, use web_search with broad search terms.
            # To exploit, use web_search with specific search terms and sites;
            # then fetch, sem_extract, use other primitives, or use `sub` to
            # delegate to a Sub-Executor.
            # `return` may share a turn with prior statements.
            # """
        ),
        tools=(
            "primitive:web_search",
            "primitive:fetch",
            # "primitive:download",
            # "primitive:inspect",
            # "primitive:read_table",
            # "primitive:python",
            # "primitive:bash",
            "primitive:sem_extract",
            "sub",
            "for_loop",
            "primitive:list",
            "return",
        ),
        examples=(
            "```dsql\n"
            'urls = web_search("your search query")\n'
            "```\n"
            "```dsql\n"
            "pages = fetch(list(urls[0], urls[1], urls[2]))\n"
            'answer = sem_extract("your semantic query about the sources", pages)\n'
            "```\n"
            "```dsql\n"
            "# Per-item lookup via for-loop fan-out — each iteration\n"
            "# spawns a Sub-Executor scope, and the loop collects the\n"
            "# successful returns into a list-valued binding.\n"
            'per_country = for c in countries: sub "the <field> for ${c} in <year>, with all original constraints"\n'
            "```\n"
            "```dsql\n"
            "return per_country\n"
            "```"
        ),
    ),
    3: LayerSpec(
        name="Sub-Executor",
        role_text=(
            "You receive an atomic task spawned by a parent Executor. "
            "Use primitives to find the answer, then return. You CANNOT "
            "spawn `sub` at this depth — answer with primitives only.\n\n"
            "Standard pattern:\n"
            "  1. `urls = web_search(...)` (alone in its turn).\n"
            "  2. Pick top URLs from the snippets.\n"
            "  3. `fetch` → `sem_extract`. Or `sem_extract` directly on "
            "snippets when the answer is obviously in them.\n"
            "PDFs: `download` + `python(pdfplumber)`. Never `fetch` a PDF."
        ),
        tools=(
            "primitive:web_search",
            "primitive:fetch",
            "primitive:download",
            "primitive:inspect",
            "primitive:read_table",
            "primitive:python",
            "primitive:bash",
            "primitive:sem_extract",
            "for_loop",
            "primitive:list",
            "return",
        ),
        examples=(
            "```dsql\n"
            'urls = web_search("specific query")\n'
            "```\n"
            "```dsql\n"
            "top_urls = list(urls[0], urls[1], urls[2])\n"
            "pages = fetch(top_urls)\n"
            'answer = sem_extract("the exact thing asked for", pages)\n'
            "```\n"
            "```dsql\n"
            "return answer\n"
            "```"
        ),
    ),
}


def _layer_spec_for(interp_depth: int) -> LayerSpec:
    user_depth = max(0, interp_depth - 1)
    if user_depth in _LAYERS:
        return _LAYERS[user_depth]
    return _LAYERS[max(_LAYERS.keys())]


def _render_tools(spec: LayerSpec) -> str:
    parts: list[str] = ["=== TOOLS AT THIS LAYER ==="]
    for key in spec.tools:
        if key.startswith("primitive:"):
            name = key.split(":", 1)[1]
            doc = _PRIMITIVE_DOCS.get(name)
        else:
            doc = _SYNTAX_DOCS.get(key)
        if doc:
            parts.append(doc)
    return "\n\n".join(parts)


def _build_layer_section(ctx: GenerationContext) -> str:
    spec = _layer_spec_for(ctx.depth)
    user_depth = max(0, ctx.depth - 1)
    parts: list[str] = [
        f"=== ROLE — d={user_depth}: {spec.name.upper()} ===\n{spec.role_text}",
        _SYNTAX_DOCS["assignment"],
        _render_tools(spec),
        f"=== EXAMPLE ===\n{spec.examples}",
    ]
    return "\n\n".join(parts)


# =============================================================================
# COMMON SECTIONS
# =============================================================================


_SYSTEM_PREFACE = """\
You are a research agent. Your action language is DSQL. Each turn you emit ONE fenced ```dsql block with one or more statements. Statements run top-to-bottom; the first failure stops the batch and feeds into the next turn's history. `return <var>` may share a turn with prior statements — preceding lines run first, then the return fires (and is judged before crossing the scope boundary).

You operate at one depth of a layered architecture. Tools outside your layer's set are not available to you.
"""


_COMMON_RULES = """\
=== RULES ===
- No literal assignment. Every variable comes from a call. `x = "v"` and `n = 42` are parse errors.
- Failed assignments (empty value, `UNKNOWN`, type mismatch) surface as `[assign FAIL]`. Treat them as feedback — change something concrete before retrying. Repeating the same failing line aborts the scope.
- Sub goals are contracts. State the exact return shape (single value, list of N, format, type).
- `return <var>` may share a turn with the statements that produced its value — preceding lines run first, then the return fires (and the implicit return-judge sees the freshly-bound result as evidence).
"""


_RESPONSE_FORMAT = """\
=== RESPONSE FORMAT ===
First, a thinking block in the form of multi-line comments in dsql (same as python, use # for each line, /**/ is NOT supported). Use it to answer, briefly:
  1. What did the previous turn actually reveal? (Quote a snippet or
     binding if relevant. If nothing has run yet: what's the shape of
     this goal — entity SELECT, attribute PROJECT, aggregate, etc.?)
  2. What is the single next step that moves you closest to a
     returnable answer? Why this step, not an alternative?
  3. What is the most likely way that step fails, and what's your
     fallback on the next turn?

Keep it tight — bullets or short sentences, not an essay. The thinking
is for you; only the dsql block executes.

Then, exactly one fenced block. One statement per line.
`return` may share a turn with prior statements; the implicit
return-judge runs at the boundary, so if you bundle `return ans` with
the call that produced `ans`, the judge will see the freshly-bound
value as evidence.

Use descriptive variable names: `band_drummer`, `oecd_pdf_path`,
`iceland_2024_population` — not `x`, `tmp`, `ans`.
"""
