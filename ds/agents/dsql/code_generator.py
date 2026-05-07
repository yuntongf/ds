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
    # High-visibility banner surfaced by the interpreter when the same
    # error has fired twice or more in a row at this scope. Tells the
    # LLM to stop retrying minor variations and try a different
    # approach altogether. None when no streak is active.
    repeated_error_warning: str | None = None
    # When True, the runtime is wired to a local Wikipedia FTS5 backend
    # (snapshot-grounded benchmarks like MoNaCo). The codegen prompt
    # swaps `web_search` / `fetch` out for `wiki_search` / `wiki_fetch`
    # so the LLM never tries to reach the live web — and never has to
    # think about which mode it's in.
    local_wiki_mode: bool = False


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
        if ctx.repeated_error_warning:
            sections.append(ctx.repeated_error_warning)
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
        if ctx.repeated_error_warning:
            sections.append(ctx.repeated_error_warning)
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
        # `variable_sources` is accepted for caller-site stability but
        # NOT surfaced to the codegen LLM — provenance lives in the
        # runtime, not the prompt. List bindings have already been
        # expanded into `name[0]`, `name[1]`, ... keys by
        # `SymbolTable.snapshot()`, so each list slot renders as its
        # own line here.
        del variable_sources
        if not variables:
            return "=== VARIABLES ===\n(none)"
        lines = [f"- {name} = {_clip(value, 200)}" for name, value in variables.items()]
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
    # The codegen LLM is intentionally NOT shown its turn count or
    # remaining turn budget — that info encourages premature
    # completion or budget-grinding behavior. Only the per-turn line
    # cap (a hard structural limit on this turn's output) is
    # surfaced. `used` / `cap` are accepted for caller-site stability
    # but ignored.
    del used, cap
    if max_lines <= 0:
        return ""
    return prefix + f"max {max_lines} non-comment line(s) this turn"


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
    "wiki_search": (
        "wiki_search(query, k=5) → list of search-result blocks over a "
        "FIXED Wikipedia snapshot (BM25 over the local FTS5 index). "
        "Each item carries the article TITLE first, then a "
        "`wiki://<title>` URL, then the search query and snippet — the "
        "TITLE is the natural identifier you carry into `wiki_fetch`. "
        "The snapshot is closed: there is NO live web. Phrase queries "
        "with proper-noun anchors (entity names, dates, proper places); "
        "BM25 over a single corpus rewards specificity. `site:` filters "
        "and quoted phrases do nothing here."
    ),
    "wiki_fetch": (
        "wiki_fetch(items, max=20000) → scalar concatenated body of "
        "Wikipedia articles, with `--- SOURCE N ---` dividers between "
        "pages so ONE downstream `sem_extract` can cross-check across "
        "articles. First arg shapes (same as `fetch`):\n"
        "  - `wiki_fetch(results)` where `results` is a list-valued "
        "binding from `wiki_search`.\n"
        "  - `wiki_fetch(results[0])` for a single indexed item.\n"
        "  - `wiki_fetch(list(results[0], results[1]))` to splice "
        "specific items inline.\n"
        'Per-item input may also be a bare title (e.g. `"Iceland"`) '
        "or a `wiki://<title>` URL — http(s) URLs are REJECTED because "
        "the local backend can't reach the live web. Up to 5 articles "
        "per call (more makes batched sem_extract unreliable)."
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
        "tracks the shape from what the LLM returns). `text_var` MUST be a "
        "variable and must NOT be a literal."
        # "If sem_extract returns UNKNOWN, there is a high probability that information is not in the text_var content."
        # "If you are confident that there are information in the sources (based on search snippets), feel free to try again."
        # "You can sem_extract on any variables --- not just have to be fetched pages. But NOT literals."
        # "If you believe a search snippet such as urls[1] contains the result already, "
        # 'you can do sem_extract("your semantic query", urls[1]) to extract directly from the search result snippet.'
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
            "You receive a research question. Plan the WHOLE decomposition "
            "and emit every hop in ONE turn — every `sub`,"
            " any local `list(...)` / `python(...)` composition, "
            "and the final "
            "`return` all in a single fenced ```dsql block. The runtime "
            "executes the lines top-to-bottom; later subs can reference "
            "earlier hops via `${var}` substitution (the substitution "
            "happens at execute time, after the earlier sub has bound).\n\n"
            "Do NOT spread the decomposition across multiple turns. The "
            "first turn is your only planning surface; subsequent turns "
            "exist for recovering from failures (e.g. a sub returned "
            "UNKNOWN), not for dribbling out one hop at a time."
            """
            ## Decomposition Rules (Decomposer)

            Break the question into hops. Each hop is one of:

            | Op | Does | Dispatch |
            |---|---|---|
            | SELECT | resolve an entity / set from a description | `sub` |
            | PROJECT | look up attribute Y of entity X | `sub`, chains via `${x}` |
            | FILTER | narrow a set by a predicate | `sub` (semantic) or `exec` (mechanical) |
            | GROUP | per-item lookup over a known list | ONE `sub` over a joint index/ranking page if one plausibly exists; per-item fan-out only as a fallback |
            | AGGREGATE | count / sum / min / max over a set | `exec` if values bound; one `sub` if list unknown |
            | UNION | combine bound values into a list | `var = list(a, b, c)` |
            | ARITHMETIC / COMPARE | math, ranking | `exec` (never `sub`) |

            Rules:

            1. One op per `sub`. Never "find X then also find Y" in one goal.
            2. Multiple `sub`s for an op is allowed. The is query/source diversification to reduce risk.
            3. State the return shape in every sub goal: scalar / list of N.
            4. Carry constraints verbatim from the parent goal into every child — proper nouns, years, units, qualifiers, named sources. Substitute prior-hop values via `${var}`.
            5. Per-item lookups: BEFORE fanning out one `sub` per item, ask whether the set is published as a single index / ranking / league-table / leaderboard / official table page that covers the whole set with the attribute(s) you need (e.g. OECD / UN / World Bank tables, sport league standings, ranking indices, government statistics tables). If yes, spawn ONE `sub` whose goal is to fetch that joint page and extract every item's value in one pass — collapses N items × M attributes from N×M sub-scopes to ~1 fetch + 1 sem_extract, and the per-item fan-out is also where most retrieval failures originate. Phrase the joint sub explicitly: `"SELECT-AND-PROJECT: from the single <index/table> page that lists <items> with <attribute> for <year>, return list of N {item, attribute} pairs."`. Fan out one `sub` per item only when you've considered a joint source and concluded none plausibly exists (truly disparate entities, attribute is too obscure for any aggregator). Unknown / large list with no joint source → one aggregate `sub`.
            6. Fragile hop? Spawn two `sub`s with strategies that hit different retrieval surfaces (decomposition shape, anchor entity, or source prior — not synonym swaps).
            7. EMIT THE WHOLE PLAN AT ONCE.
            8. Paraphrase AS LITTLE AS POSSIBLE when decomposing. Keep the original constraints VERBATIM in the decompmosed parts.
            9. The user's original question contains the entity name explicitly → no SELECT, just start with PROJECT. "Who was Obama's first VP" doesn't need a SELECT to identify Obama.
            """
        ),
        tools=(
            "sub",
            "primitive:python",
            "primitive:list",
            "for_loop",
            "asserts",
            "return",
        ),
        examples=(
            # Each example below is ONE turn — one fenced ```dsql block
            # with the full plan + return inside. The Decomposer should
            # emit the whole decomposition like this; subsequent turns
            # are reserved for recovery, not for stretching the plan.
            #
            # ---------------------------------------------------------------
            # Pattern A: SELECT → PROJECT → PROJECT (linear chain, scalars)
            # ---------------------------------------------------------------
            "```dsql\n"
            "# SELECT — resolve the anchor entity from the description.\n"
            'entity = sub "SELECT: identify the <entity-type> described by: <constraint phrase copied verbatim from parent goal>. Return scalar: name only."\n'
            "# PROJECT — look up an attribute of the entity bound above.\n"
            "# Constraints from the parent goal that still bind on this hop are carried verbatim.\n"
            'attr1 = sub "PROJECT: for ${entity}, return the <attr1-description> during <time-window from parent>. Return scalar."\n'
            "# PROJECT — chain the next attribute off the previous hop's value.\n"
            'attr2 = sub "PROJECT: for ${attr1}, return <attr2-description>. Return scalar."\n'
            "return attr2\n"
            "```\n"
            "\n"
            # ---------------------------------------------------------------
            # Pattern C: SELECT → PROJECT producing a list of fixed length
            # ---------------------------------------------------------------
            "```dsql\n"
            "# SELECT — resolve the anchor entity.\n"
            'entity = sub "SELECT: identify the <entity-type> described by: <constraint>. Return scalar."\n'
            "# PROJECT — final attribute is a fixed-length list.\n"
            'items = sub "PROJECT: for ${entity}, return the <N> <items> that satisfy <list-constraint>. Return list of <N> scalars: <item-type> only, no annotations."\n'
            "return items\n"
            "```\n"
            "\n"
            # ---------------------------------------------------------------
            # Pattern D: GROUP per-item lookup, then UNION via list(...).
            # ---------------------------------------------------------------
            "```dsql\n"
            "# GROUP — one sub per known item; same op replicated, not different ops.\n"
            'val_a = sub "PROJECT: for <item-A>, return <attribute>. Return scalar."\n'
            'val_b = sub "PROJECT: for <item-B>, return <attribute>. Return scalar."\n'
            'val_c = sub "PROJECT: for <item-C>, return <attribute>. Return scalar."\n'
            "# UNION — combine the bound scalars into a list. No sub; pure local op.\n"
            "values = list(val_a, val_b, val_c)\n"
            "return values\n"
            "```\n"
            "\n"
            # ---------------------------------------------------------------
            # Pattern E: AGGREGATE — list is unknown or too large to enumerate.
            # ---------------------------------------------------------------
            # "```dsql\n"
            # "# SELECT — resolve the set/category to aggregate over.\n"
            # 'entity = sub "SELECT: identify the <set-description>. Return scalar: name of the set/category."\n'
            # "# AGGREGATE — single sub does the count/sum/max over the set.\n"
            # "# Do NOT decompose into per-item subs when the list is unknown.\n"
            # 'answer = sub "AGGREGATE: for the <items> in ${entity}, return the <count / sum / max / etc.> of <attribute>. Return scalar."\n'
            # "return answer\n"
            # "```\n"
            # "\n"
            # ---------------------------------------------------------------
            # Pattern F: ARITHMETIC / COMPARE after subs bind values.
            # ---------------------------------------------------------------
            "```dsql\n"
            "# PROJECT — one sub per numeric value to compare.\n"
            'val_x = sub "PROJECT: return the <numeric-attribute> of <entity-X>. Return scalar: number with units."\n'
            'val_y = sub "PROJECT: return the <numeric-attribute> of <entity-Y>. Return scalar: number with units."\n'
            "# COMPARE — mechanical, no sub. Values are already bound.\n"
            "larger = python(\"print('X' if float(val_x.split()[0]) > float(val_y.split()[0]) else 'Y')\")\n"
            "return larger\n"
            "```\n"
            "\n"
            # ---------------------------------------------------------------
            # Pattern H: JOINT-SOURCE GROUP — when the items live on a
            # single index / ranking / league table / leaderboard /
            # official-statistics page that covers the whole set with
            # the attribute we need, fetch that page ONCE and extract
            # every item's value in one pass. Always prefer this over
            # per-item fan-out: collapses N×M sub-scopes to 1 fetch + 1
            # sem_extract and is also more reliable (per-item fan-out
            # is where most retrieval failures originate).
            # ---------------------------------------------------------------
            "```dsql\n"
            "# SELECT — bind the set we're grouping over.\n"
            'members = sub "SELECT: list the members of <named-set> that satisfy <constraint>. Return list of N scalars."\n'
            "# JOINT GROUP — ONE sub fetches the index page and reads every member off it.\n"
            "# State the joint source explicitly in the goal so the Executor knows to fetch the table, not per-item pages.\n"
            'pairs = sub "SELECT-AND-PROJECT: from the single <index/ranking/table> page that lists <items> with <attribute> for <year>, return list of N pairs aligned with ${members} as JSON: [{\\"item\\": ..., \\"attribute\\": ...}, ...]."\n'
            "# COMPARE / FILTER — mechanical, no sub. Parse pairs and apply the predicate.\n"
            "matching = python(\"import json; rows=[json.loads(r) for r in pairs]; print([r['item'] for r in rows if <predicate on r['attribute']>])\")\n"
            "return matching\n"
            "```\n"
            "\n"
            # ---------------------------------------------------------------
            # Pattern I: SELECT a list, then for-loop fan-out for the
            # per-item PROJECT. Use this when the items aren't known
            # ahead of time (so you can't enumerate them as separate
            # `sub` lines like Pattern D), but the list is small enough
            # to look up each item individually. Each iteration of the
            # loop spawns its own sub; the loop variable holds the
            # current item's value.
            # ---------------------------------------------------------------
            "```dsql\n"
            "# SELECT — bind a list-typed result.\n"
            'items = sub "SELECT: identify the <N> <items> that satisfy <constraint>. Return list of <N> scalars: <item-type> only."\n'
            "# GROUP via for-loop — one sub per item, results collected into a list.\n"
            'per_item = for x in items: sub "PROJECT: for ${x}, return <attribute>. Return scalar."\n'
            "return per_item\n"
            "```"
            "```dsql\n"
            "# PROJECT directly when the entity can be taken from the question directly.\n"
            'per_item = sub "PROJECT: return <attribute> of <some entity taken directly from the question>. Return scalar."\n'
            "return per_item\n"
            "```"
        ),
    ),
    1: LayerSpec(
        name="Executor",
        role_text=(
            "You receive a research task spawned by the Decomposer.\n\n"
            "TWO-STAGE PLAY: try ONCE to answer the goal from a single "
            "joint source — an index page / ranking / league table / "
            "leaderboard / official-statistics page that lists every "
            "entity in the goal alongside the attribute you need. If "
            "such a source plausibly exists for this goal, do this:\n"
            "  1. `urls = web_search(...)` — anchor on the joint source "
            "(`OECD criminality index 2021 ranking`, not "
            "`<country> criminality 2021`). Don't paraphrase.\n"
            "  2. Pick joint-source URL(s) from snippets in the "
            "previous-turn output.\n"
            "  3. `fetch` the URL(s) → ONE `sem_extract` that asks "
            "for ALL entities × attributes in a single pass.\n"
            "PDFs: `download` + `python(pdfplumber)`.\n\n"
            "FALL BACK to fan-out only when the joint path can't work: "
            "no plausible joint source exists for this exact goal, OR "
            "the joint `sem_extract` returned UNKNOWN, OR the goal is "
            "irreducibly per-entity (different sources per item). Then "
            "spawn a `sub` per entity, or a `for x in xs: sub \"...\"` "
            "loop. Each child runs at the layer below (Sub-Executor) "
            "and returns a single value; you compose the returns with "
            "`list(...)` / `python(...)` and finalize.\n\n"
            "CARDINAL RULE: prefer ONE joint sem_extract over N "
            "per-entity subs whenever both can answer the goal. "
            "Per-entity fan-out is where most retrieval failures "
            "originate, and it costs roughly N× more LLM calls than "
            "the joint path.\n\n"
            "Move thresholding/aggregation out of sem_extract and "
            "into deterministic Python. Extractors should transcribe; "
            "code should reason."
        ),
        tools=(
            "primitive:web_search",
            "primitive:fetch",
            # "primitive:download",
            # "primitive:inspect",
            # "primitive:read_table",
            "primitive:python",
            # "primitive:bash",
            "primitive:sem_extract",
            "primitive:list",
            "sub",
            "for_loop",
            "asserts",
            "return",
        ),
        examples=(
            # Joint-first happy path — what to TRY FIRST. Single search
            # anchored on the index/ranking page, single fetch, single
            # sem_extract that asks for all entities × attribute.
            "```dsql\n"
            "# Joint-source attempt — one shot at the answer.\n"
            'urls = web_search("OECD <attribute> ranking <year> table all countries")\n'
            "top_urls = list(urls[0], urls[1])\n"
            "pages = fetch(top_urls)\n"
            'answer = sem_extract("for each of <countries>, return its <attribute> as JSON: [{country, attribute}, ...]", pages)\n'
            "return answer\n"
            "```\n"
            "\n"
            # Per-entity fallback — only when joint fails. Spawned subs
            # are Sub-Executors that run primitives.
            "```dsql\n"
            "# Joint source not available — fall back to per-entity fan-out.\n"
            'per_country = for c in countries: sub "PROJECT: for ${c}, return <attribute> in <year>. Return scalar."\n'
            "return per_country\n"
            "```"
        ),
    ),
    2: LayerSpec(
        name="Sub-Executor",
        role_text=(
            "You receive a per-entity research task spawned by the "
            "Executor. You are TERMINAL — you CANNOT spawn `sub`; "
            "answer with primitives only, then return.\n\n"
            "Standard pattern:\n"
            "  1. `urls = web_search(...)` (alone in its turn) — never "
            "paraphrase a constraint into a vaguer form.\n"
            "  2. Pick top URLs from snippets in the previous-turn output.\n"
            "  3. `fetch` a list of URLs → `sem_extract` over the "
            "concatenated bodies (cheaper and more robust than per-source "
            "extraction).\n"
            "PDFs: `download` + `python(pdfplumber)`. Never `fetch` a PDF.\n\n"
            "Move thresholding/aggregation out of sem_extract and "
            "into deterministic Python. "
            "Extractors should transcribe; code should reason."
        ),
        tools=(
            "primitive:web_search",
            "primitive:fetch",
            # "primitive:download",
            # "primitive:inspect",
            # "primitive:read_table",
            "primitive:python",
            # "primitive:bash",
            "primitive:sem_extract",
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
            'answer = sem_extract("your semantic query", pages)\n'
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


def _render_tools(spec: LayerSpec, *, local_wiki_mode: bool = False) -> str:
    parts: list[str] = ["=== TOOLS AT THIS LAYER ==="]
    for key in _apply_local_wiki_swap(spec.tools, local_wiki_mode):
        if key.startswith("primitive:"):
            name = key.split(":", 1)[1]
            doc = _PRIMITIVE_DOCS.get(name)
        else:
            # Syntax docs (e.g. `_SYNTAX_DOCS["return"]`) also mention
            # `web_search` / `fetch` by name — apply the word-bounded
            # swap so the LLM doesn't get conflicting guidance about a
            # primitive it can't see.
            doc = _SYNTAX_DOCS.get(key)
            if doc and local_wiki_mode:
                doc = _swap_web_terms_for_wiki(doc)
        if doc:
            parts.append(doc)
    return "\n\n".join(parts)


# When the runtime is wired to the local Wikipedia FTS5 backend
# (`PrimitiveSet.is_local_wiki()` → True), swap the live-web primitives
# out of the codegen-visible tool set. Hiding `web_search` / `fetch`
# entirely (instead of just adding the wiki ones alongside) prevents
# mode confusion: the LLM cannot accidentally call a primitive that
# would route through Firecrawl when there is no Firecrawl client wired
# in, and cannot reach the live web in benchmarks that grade against a
# fixed snapshot. Anchored at the primitive layer so layer-specific
# tool lists upstream don't have to know which mode they're in.
_LOCAL_WIKI_PRIMITIVE_REPLACEMENTS: dict[str, str] = {
    "primitive:web_search": "primitive:wiki_search",
    "primitive:fetch": "primitive:wiki_fetch",
}


def _apply_local_wiki_swap(
    tools: tuple[str, ...], local_wiki_mode: bool
) -> tuple[str, ...]:
    if not local_wiki_mode:
        return tools
    seen: set[str] = set()
    out: list[str] = []
    for key in tools:
        replacement = _LOCAL_WIKI_PRIMITIVE_REPLACEMENTS.get(key, key)
        if replacement in seen:
            continue
        seen.add(replacement)
        out.append(replacement)
    return tuple(out)


# Word-boundary text swap for the prose surfaces (role text, examples,
# return doc) — `web_search` → `wiki_search`, `fetch` → `wiki_fetch`.
# `\bfetch\b` correctly leaves `wiki_fetch` / `fetched` / `fetcher`
# alone (the `_` and trailing letters break the word boundary), so
# this can run blanket-style over any rendered text without rewrites.
_WEB_SEARCH_WORD_RE = re.compile(r"\bweb_search\b")
_FETCH_WORD_RE = re.compile(r"\bfetch\b")


def _swap_web_terms_for_wiki(text: str) -> str:
    text = _WEB_SEARCH_WORD_RE.sub("wiki_search", text)
    text = _FETCH_WORD_RE.sub("wiki_fetch", text)
    return text


def _build_layer_section(ctx: GenerationContext) -> str:
    spec = _layer_spec_for(ctx.depth)
    user_depth = max(0, ctx.depth - 1)
    role_text = spec.role_text
    examples = spec.examples
    if ctx.local_wiki_mode:
        # Role text and examples reference `web_search` / `fetch` by
        # name — rewrite those surfaces too so the LLM gets a coherent
        # view across role-text + tools + examples instead of being
        # told to use a primitive that's been hidden from its toolset.
        role_text = _swap_web_terms_for_wiki(role_text)
        examples = _swap_web_terms_for_wiki(examples)
    parts: list[str] = [
        f"=== ROLE — d={user_depth}: {spec.name.upper()} ===\n{role_text}",
        _SYNTAX_DOCS["assignment"],
        _render_tools(spec, local_wiki_mode=ctx.local_wiki_mode),
        f"=== EXAMPLE ===\n{examples}",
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
Add your reasoning in the form of multi-line comments in dsql (same as python, use # for each line, /**/ is NOT supported).

After reasoning comments, emit dsql code (could be multiple lines of code).

Use descriptive variable names: `band_drummer`, `oecd_pdf_path`,
`iceland_2024_population` — not `x`, `tmp`, `ans`.
"""


# Use it to answer, briefly:
#     1. What did the previous turn actually reveal? (Quote a snippet or
#        binding if relevant. If nothing has run yet: what's the shape of
#        this goal — entity SELECT, attribute PROJECT, aggregate, etc.?)
#     2. What is the single next step that moves you closest to a
#        returnable answer? Why this step, not an alternative?
#     3. What is the most likely way that step fails, and what's your
#        fallback on the next turn?

#   Keep it tight — bullets or short sentences, not an essay. The thinking
#   is for you; only the dsql block executes.

#   Then, exactly one fenced block. One statement per line.
#   `return` may share a turn with prior statements; the implicit
#   return-judge runs at the boundary, so if you bundle `return ans` with
#   the call that produced `ans`, the judge will see the freshly-bound
#   value as evidence.
