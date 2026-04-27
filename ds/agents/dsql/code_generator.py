from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .ast_nodes import Line, ReturnLine
from .interfaces.llm import LLMInterface
from .parser import ParseError, Parser

_CODE_FENCE_RE = re.compile(r"```(?:dsql)?\s*\n?(.*?)```", re.DOTALL)


class CodeGenerationError(Exception):
    pass


@dataclass
class GenerationContext:
    goal: str
    variables: dict[str, str]
    depth: int
    history_text: str
    previous_turn_text: str = ""
    root_question: str = ""
    ancestor_goals: list[str] = field(default_factory=list)
    max_depth: int = 5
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
    ) -> None:
        self.llm = llm
        self.parser = parser or Parser()
        self.max_retries = max_retries

    def generate(self, ctx: GenerationContext) -> GenerationOutput:
        last_error: str | None = ctx.previous_failure
        for _ in range(self.max_retries + 1):
            prompt = self._build_prompt(ctx, correction=last_error)
            text = self.llm.generate(prompt, caller="code_gen")
            code = self._extract_code(text)
            if not code.strip():
                last_error = "no ```dsql block found in response"
                continue
            try:
                program = self.parser.parse(code)
            except ParseError as e:
                last_error = f"parse error: {e}"
                continue
            if not program.lines:
                last_error = "code block contained only comments / no DSQL statements"
                continue
            has_return = any(isinstance(l, ReturnLine) for l in program.lines)
            if has_return and len(program.lines) > 1:
                last_error = (
                    "`return <var>` must be the ONLY statement in its turn — "
                    "do NOT bundle it with earlier statements. Emit the "
                    "preceding statements first (any number is fine), see "
                    "their results in EXECUTION SO FAR, THEN decide on the "
                    "next turn whether to `return` or keep going."
                )
                continue
            uncommented = [
                l
                for l in program.lines
                if not (getattr(l, "comment", None) or "").strip()
            ]
            if uncommented:
                missing = ", ".join(
                    repr(getattr(l, "variable", "return")) for l in uncommented[:3]
                )
                last_error = (
                    "Every DSQL statement MUST end with a trailing `# ...` "
                    "comment that explains WHY this line — not what it does "
                    "(the code shows that). Lines missing a trailing "
                    f"comment: {missing}. Re-emit each statement with a "
                    "short trailing reason, e.g. "
                    "`page = fetch(urls[0])  # snippet looked authoritative` "
                    "or `return ans  # confirmed by both sources`."
                )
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
            _DSQL_REFERENCE,
            _FEW_SHOT_EXAMPLES,
            _DEPTH_STRATEGY(ctx),
        ]
        sections.append(self._format_call_stack(ctx))
        sections.append(
            f"=== CURRENT GOAL (depth={ctx.depth}/{ctx.max_depth}) ===\n{ctx.goal}"
        )
        sections.append(self._format_static_pool(ctx))
        sections.append(self._format_history(ctx))
        sections.append(self._format_vars(ctx.variables))
        if correction:
            sections.append(
                f"=== YOUR LAST RESPONSE WAS REJECTED ===\n{correction}\n"
                "Fix the issue and respond again with the required format."
            )
        sections.append(_RESPONSE_FORMAT)
        return "\n\n".join(sections)

    @staticmethod
    def _format_history(ctx: GenerationContext) -> str:
        older = ctx.history_text.strip()
        latest = ctx.previous_turn_text.strip()
        if not older and not latest:
            return (
                "=== EXECUTION SO FAR ===\n"
                "(no lines have run in this scope yet)"
            )
        parts: list[str] = []
        if latest:
            older_body = older or "(no earlier turns in this scope)"
            parts.append("=== EXECUTION SO FAR (earlier turns) ===\n" + older_body)
            parts.append("=== OUTPUT FROM PREVIOUS TURN ===\n" + latest)
        else:
            parts.append("=== EXECUTION SO FAR ===\n" + older)
        return "\n\n".join(parts)

    @staticmethod
    def _format_static_pool(ctx: GenerationContext) -> str:
        if not ctx.static_pool:
            return "=== STATIC POOL (shared across scopes) ===\n(empty)"
        lines = []
        for name, (value, comment) in ctx.static_pool.items():
            preview = _clip(value, 120)
            lines.append(f"  {name} = {preview}")
            if comment:
                lines.append(f"    # {comment}")
        return "=== STATIC POOL (shared across scopes) ===\n" + "\n".join(lines)

    @staticmethod
    def _format_call_stack(ctx: GenerationContext) -> str:
        lines: list[str] = []
        if ctx.root_question:
            lines.append(f"root question: {_clip(ctx.root_question, 500)}")
        for i, goal in enumerate(ctx.ancestor_goals, start=1):
            lines.append(f"  depth {i}: {_clip(goal, 300)}")
        if not lines:
            return "=== CALL STACK ===\n(this is the root scope)"
        return "=== CALL STACK ===\n" + "\n".join(lines)

    @staticmethod
    def _format_vars(variables: dict[str, str]) -> str:
        if not variables:
            return "=== CURRENT VARIABLES ===\n(none)"
        lines = [f"- {name} = {_clip(value, 200)}" for name, value in variables.items()]
        return "=== CURRENT VARIABLES ===\n" + "\n".join(lines)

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


_SYSTEM_PREFACE = """\
You are a research agent. Your action language is DSQL. Each turn you may
write ONE OR MORE DSQL statements (plus any `#` comments). The interpreter
executes them top-to-bottom; if one fails, execution stops there and you get
the next turn with the failure recorded in EXECUTION SO FAR. If they all
succeed, EXECUTION SO FAR updates and you get the next turn to continue.

`return <var>` is special: it MUST be the ONLY statement in its turn. NEVER
bundle `return` with earlier statements — the point is to first see the
result of the preceding work in EXECUTION SO FAR, then decide on a fresh
turn whether to return or keep going.

When to batch vs single-step:
- Batch when the next 2–3 steps are obvious from the current state (e.g.
  `urls = web_search(...)` immediately followed by `page = fetch(urls[0])`
  when you already know which URL is right).
- Single-step when the next move depends on what you see — e.g. you need
  to read snippets before choosing a URL, or read a fetched page before
  writing a regex.
- ALWAYS single-step the `return`.

Core rules:
- Every variable MUST come from `sub` or a primitive. Literal assignment
  (`x = "v"` or `x = 42`) is a parse error.
- *** TYPE THE LHS. *** Variables that hold a LIST (web_search results,
  `pack`, `sem_filter`, `for ... in ...`, `sem_extract` whose answer is
  a JSON array, or any `sub` whose return is a list) MUST be declared
  with `[]` after the variable name:
      urls[] = web_search("...")     # web_search returns list
      pages[] = for u in urls: fetch(u)  # `for` returns list
      kept[] = sem_filter(items, "...")  # sem_filter returns list
      bundle[] = pack(a, b, c)       # pack returns list
      years[] = sem_extract("which years?", page)  # answer is a list
      hits[] = sub "list every X that matches Y"   # sub returns list
  Variables that hold a SCALAR have NO `[]`:
      page = fetch(urls[0])
      ans = sem_extract("which?", page)
      band = sub "find the band that ..."
  The interpreter rejects the assignment if the LHS declaration and the
  RHS shape disagree — so a sem_extract that you EXPECTED to return a
  scalar but returned a list will fail the line and surface the
  mismatch on the next turn instead of silently binding the wrong shape.
- TREAT `(FAIL)` ENTRIES AS FEEDBACK, NOT NOISE. Each failed step shows
  the line and the error underneath. Do NOT re-emit the same line
  expecting a different result — change something concrete.
  Repeating a failed line without changing the inputs WILL be detected
  and abort the scope.
- DECOMPOSE multi-hop questions into atomic single-fact `sub` calls,
  chained via `${var}` interpolation.
- *** SUB GOALS MUST STATE EXACTLY WHAT TO RETURN. *** A `sub`
  instruction is a CONTRACT with the child scope: the goal text must
  name the precise value the child must `return` (the field, the
  format, the type), so the parent can rely on the bound result.
  Vague goals waste turns because the child doesn't know when it's
  done.
    BAD:  `band = sub "research the band"`
    GOOD: `band = sub "return the official name of the band that won
                       'Best Holy Local Band' at Phoenix New Times 2006"`
    BAD:  `info = sub "look into Andrew Jackson Jihad's drummer"`
    GOOD: `drummer = sub "return the full name of Andrew Jackson
                          Jihad's drummer between 2016 and 2021"`
- *** CHILD SCOPES STOP AT THEIR STATED GOAL. *** Inside a `sub`
  scope, your only job is to satisfy the parent's stated goal —
  nothing more. As soon as you have a bound variable that matches
  what the goal asked for, single-step a `return <var>`. Do NOT
  collect extra context, verify a second source, or reformulate the
  question into something broader. The PARENT decides what comes
  next; if more validation is needed, that's the parent's job (e.g.
  via diversification at depth 3 or a follow-up sub). Going past the
  goal burns turns and risks blowing the parent's call budget.
- USE YOUR PRIOR KNOWLEDGE to write SPECIFIC queries (target the page you
  expect to be authoritative). But the bound answer must come from a
  sourced primitive — never from memory alone.
- EXTRACT, then COMPUTE. `sem_extract` reads values out of text; it is
  NOT a calculator. Bind raw values, then arithmetic / comparisons /
  thresholds / aggregation in `exec(...)`.
- `${var}` IS REQUIRED INSIDE `exec(...)` AND `bash(...)`. A bare name
  inside the code string is just an undefined identifier.
- `sem_extract(question, text)` — `text` must be a variable holding
  fetched/extracted content (literals have no provenance). The question
  IS a literal string.
- `static VAR = CALL  # what and why` — write to a pool visible to sibling sub
  scopes. The trailing `# comment` is required and must explain what
  VAR holds and why it's worth sharing.
- `return <var>` ONLY accepts a bound variable name — no literals, no
  expressions, no calls. To return a value, bind it first then return it
  on the next turn.
"""


_DSQL_REFERENCE = """\
=== DSQL PRIMITIVES ===

DETERMINISTIC:
  web_search(query)            → list of URLs with snippets. `urls[k]`
                                  picks the k-th. Domain restriction is
                                  DISABLED — do NOT inline `site:` /
                                  `-site:` operators in the query;
                                  search the open web with plain
                                  keywords instead.
  web_search(query, k)         → cap result count (k is an int literal).
  fetch(url_or_text)           → full page text (HTML stripped). Argument
                                  can be a bare URL or any string
                                  containing one. PDF URLs (path ends in
                                  `.pdf`) are REJECTED — use `download` +
                                  `exec` for PDFs (better for tables and
                                  keeps the bytes out of context).
  fetch(url_or_text, max_chars)→ cap the body. Use small caps only when
                                  a snippet showed the answer at the top.
  download(url_or_text)        → save the URL's bytes to a sandbox file
                                  WITHOUT putting them in your context.
                                  Use for files you'll process with code
                                  (XLSX, CSV, parquet, big PDFs with
                                  tables, JSON dumps). Bound value is
                                  the absolute FILE PATH on disk —
                                  use it directly as a path in `exec`,
                                  e.g.
                                    file = download("https://.../data.csv")
                                    head = exec("import pandas as pd; print(pd.read_csv('${file}').head())")
                                  Metadata (URL, byte count, content
                                  type) appears in the content_summary
                                  shown in EXECUTION SO FAR — not in the
                                  bound value. The `${__scratch__}`
                                  template var also exposes the scratch
                                  directory if you'd rather list / glob
                                  it from inside `exec`.
  download(url_or_text, name)  → same, but suggested filename (basename
                                  only; no path traversal).
  exec(python_code)            → runs Python in a subprocess; stdout is
                                  the result. `${var}` inside the code
                                  injects a DSQL variable into the
                                  sandbox. SPECIAL: `${__scratch__}`
                                  resolves to the per-run scratch
                                  directory path — use it to read files
                                  written by `download(...)`, e.g.
                                  `import pandas as pd; df = pd.read_csv(__scratch__ + "/data.csv")`.
  bash(shell_command)          → stdout. `${var}` → env variable.
                                  `${__scratch__}` also works.
  pack(var1, var2, ...)        → bundle already-bound scalars into a
                                  list-typed variable. Members must be
                                  bound variable names (`a`) or indexed
                                  list refs (`mylist[0]`). String
                                  literals and numbers are NOT allowed —
                                  pack carries each member's sources
                                  through. Use it when a child scope
                                  needs to return multiple facts to its
                                  parent: extract each fact, then
                                  `pack(...)` them and `return` the
                                  bundle. The parent picks them out with
                                  `bundle[0]`, `bundle[1]`, etc.
                                  Indexed inputs are useful for
                                  reshuffling: `pack(au[0], nz[0], au[1],
                                  nz[1])` interleaves two paired lists.

SEMANTIC (LLM calls):
  sem_extract(question, text)  → extract an answer from `text`. `text` is
                                  normally a SCALAR variable holding a
                                  fetched page (or other extracted prose).
                                  The default workflow is to read the
                                  search snippets yourself (they're in
                                  EXECUTION SO FAR), pick the right URL,
                                  fetch it, and call sem_extract on the
                                  fetched page. Question is a literal
                                  string. Returns "UNKNOWN" if not
                                  found, failing the line.

INDEXING:
  `urls[k]` picks one item from a list-typed variable.

CONTROL:
  var = sub "instruction"       → push a child scope with its own agent loop.
  var = sub "goal A",
            "goal B"            → DIVERSIFIED sub. Branches run independently
                                  on different sources / methods; ONE
                                  reconciliation LLM call merges them. ONLY
                                  allowed at the ROOT (depth 0) — any
                                  diversified `sub` deeper is rejected by
                                  the interpreter. Use it for fragile or
                                  source-dependent answers (numeric values,
                                  lists, ambiguous metrics, anything where
                                  one source might silently disagree with
                                  another). Each goal MUST target a
                                  DIFFERENT source/method — three goals on
                                  the same Wikipedia page is not
                                  diversification. Sources from every `ok`
                                  branch merge into the bound result, so
                                  the answer is pre-corroborated.
  @assert(<predicate>)          → suffix on an assignment; deterministic
                                  shape check. Predicates:
                                    len(VAR) == N (and `<` / `>` / etc.)
                                    VAR.is_nonempty
                                    VAR.sources.mention(OTHER)
                                    VAR.sources.count >= N
                                  Failure fails the line; the LLM retries.
  static VAR = CALL  # why      → same as VAR = CALL, also publishes VAR to
                                  a pool visible to sibling sub scopes. The
                                  `# comment` is required.
  return var                    → return the bound value (and its sources)
                                  to the parent scope.
"""


_FEW_SHOT_EXAMPLES = """\
=== FEW-SHOT EXAMPLES ===

Each fenced block is ONE turn. Between blocks, all statements in the block
ran (stopping at the first failure) and EXECUTION SO FAR updated. A turn
may contain multiple statements; `return` is always its OWN turn.

EXAMPLE 1 — DEFAULT leaf pipeline: read snippets, fetch the right
one, extract. After every `web_search`, READ the snippets in
EXECUTION SO FAR. The trailing comment on the fetch line should name
WHICH snippet pointed at the URL — that justifies the choice and
makes the trace auditable.
```dsql
urls[] = web_search("subject Q specific query")  # probe; snippets will tell me which result is canonical
```
```dsql
# (history shows `[i] <url>\n    <snippet>` per result; one snippet directly named the field)
page = fetch(urls[1])  # snippet [1] mentions "<key phrase from the snippet>", so this is the source
```
```dsql
ans = sem_extract("the question?", page)  # extract the named field from the fetched page
```
```dsql
return ans  # grounded in the page that the snippet flagged
```

EXAMPLE 2 — batched fast path. When the query is tight AND a snippet
makes urls[0] obviously the right page (or you already know the
canonical URL), batch everything into one turn.
```dsql
urls[] = web_search("subject Q specific query")  # tight query; expecting the canonical page at urls[0]
page = fetch(urls[0])                            # urls[0] is the obvious source given the query
ans = sem_extract("the question?", page)         # extract the named field from the fetched page
```
```dsql
return ans  # value is grounded in the fetched page; done in one turn
```

EXAMPLE 2b — when no snippet looks promising, REFORMULATE — don't
fetch a URL whose snippet gave you no signal.
```dsql
urls[] = web_search("vague query")  # snippets came back generic / off-topic
```
```dsql
urls[] = web_search("tighter query with named entity, year, source")  # narrow the search
```

EXAMPLE 2c — download a structured file (CSV, XLSX, big PDF, parquet)
and process it from `exec`. The bytes never enter your context — the
bound value is JUST the absolute file path on disk. Use this whenever
a question wants a value computed from a dataset, not paragraphs of
prose.
```dsql
file = download("https://data.example.com/series.csv")  # 5MB CSV; too big for fetch + sem_extract
```
```dsql
peak = exec("import pandas as pd; df = pd.read_csv('${file}'); print(df['value'].max())")  # ${file} is the file path; pandas opens it directly
```
```dsql
return peak  # peak is grounded in the downloaded CSV (sources flow from `file`)
```

For PDFs the same pattern:
```dsql
pdf = download("https://example.com/report.pdf")  # save bytes to scratch
```
```dsql
text = exec("import pdfplumber; doc = pdfplumber.open('${pdf}'); print('\\n'.join((p.extract_text() or '') for p in doc.pages))")  # ${pdf} is the file path
```

EXAMPLE 3 — root decomposition with chained subs (4 turns):
```dsql
a = sub "find FACT_A"  # first atomic hop — needed before we can ask about FACT_B
```
```dsql
b = sub "find FACT_B about ${a}"  # FACT_B depends on the value of ${a}
```
```dsql
c = sub "find FACT_C derived from ${b}"  # FACT_C is what the user asked for; chains off ${b}
```
```dsql
return c  # final answer of the multi-hop chain
```

EXAMPLE 3b — DIVERSIFIED `sub` at the ROOT for a fragile / numeric /
list-typed answer. Three branches run independently against DIFFERENT
sources/methods; one reconciliation LLM call merges them. Sources from
every successful branch flow into the bound result, so the answer is
pre-corroborated. Diversification is ONLY allowed at depth 0 — child
scopes can't issue another diversified `sub`.
```dsql
# One root statement → three independent branches → one reconciliation.
qual = sub "find via Wikipedia 'List of ...' page",
           "find via official agency data (UNODC / IMF / WHO etc.)" # cross-validate the metric
```
```dsql
return qual  # value is the reconciled answer with sources from all branches
```

EXAMPLE 4 — child returns multiple facts via `pack`, parent unpacks
by index. Use this when one child scope already gathered N facts the
parent needs (e.g. paired before/after values, multi-country lookups)
— packing is free (no LLM call) and preserves each fact's sources.

Inside the child scope:
```dsql
aus_21 = sem_extract("Australia 2021 score?", page1)   # numeric value for AUS in 2021
aus_23 = sem_extract("Australia 2023 score?", page1)   # paired 2023 value, same page
nz_21  = sem_extract("New Zealand 2021 score?", page2)  # NZ baseline
nz_23  = sem_extract("New Zealand 2023 score?", page2)  # NZ paired
scores[] = pack(aus_21, aus_23, nz_21, nz_23)           # `pack` returns a list — declare with `[]`
```
```dsql
return scores  # parent will index back out to compute pairwise deltas
```

In the parent scope (a `sub` returned `scores`):
```dsql
aus_21 = scores[0]  # rebind by position; child's source flows through
aus_23 = scores[1]  # 2023 paired
nz_21  = scores[2]  # NZ baseline
nz_23  = scores[3]  # NZ paired
```
```dsql
delta = exec("print(float(${aus_23}) - float(${aus_21}))")  # compute AUS year-over-year change
```

EXAMPLE 5 — `static` shares an authoritative URL across sibling sub
scopes. The first sub discovers the URL and publishes it via `static`;
a sibling sub later in the SAME parent scope sees `band_page` in its
STATIC POOL section and skips the `web_search` entirely. Use it
whenever multiple atomic hops would all hit the same canonical source.

ROOT scope (depth 0) — two atomic hops, both about the same band:
```dsql
drummer = sub "find the drummer of BAND_X"  # this sub will discover the wiki page; bassist sub will reuse it
```
```dsql
bassist = sub "find the bassist of BAND_X"  # picks up `band_page` from STATIC POOL — no second search
```

INSIDE the first sub (depth 1+) — search ONCE, share the URL, then
do the extraction:
```dsql
urls[] = web_search("BAND_X wikipedia members")  # canonical wiki page is the obvious source
```
```dsql
static band_page = urls[0]  # publish to STATIC POOL so the bassist sibling sub can reuse it
```
```dsql
page = fetch(band_page)  # fetch the page we just shared
```
```dsql
ans = sem_extract("Who is the drummer?", page)  # pull the field from the lineup section
```
```dsql
return ans  # confirmed in the band's wiki infobox
```

INSIDE the second sub (sibling, depth 1+) — STATIC POOL already
contains `band_page`; the LLM sees it in its prompt and skips
`web_search`:
```dsql
page = fetch(band_page)  # `band_page` came from STATIC POOL (no search needed in this sub)
```
```dsql
ans = sem_extract("Who is the bassist?", page)  # extract bassist from the same canonical page
```
```dsql
return ans  # grounded in the same authoritative wiki page as the drummer sub
```
"""


def _DEPTH_STRATEGY(ctx: "GenerationContext") -> str:
    header = "=== STRATEGY AT THIS DEPTH ===\n"
    if ctx.depth == 1:
        # Depth 1 is the LLM's entry scope (depth 0 is the interpreter's
        # synthetic root, never seen by the LLM). Pure decomposition —
        # diversification is reserved for depth 3.
        return (
            header + "ENTRY (depth 1) — PLAN ONLY.\n"
            "Your job here is decomposition, NOT primitive work and NOT "
            "diversification. Break the question into 3–6 atomic single-"
            "fact hops, ONE single-goal `sub` per turn, chained via "
            "`${var}` interpolation. Each child sub will get its own "
            "scope where it can decompose further; eventually the chain "
            "reaches depth 3 where cross-source diversification is "
            "available.\n"
            "EVERY sub goal MUST state EXACTLY what value to return — "
            "the field, the format, the type. The child scope treats "
            "the goal as a contract and stops as soon as that value is "
            "bound. Vague goals like \"research X\" or \"look into X\" "
            "burn turns; precise goals like \"return the full name of "
            "the drummer of BAND between 2016 and 2021\" don't.\n"
            "Diversified `sub` is REJECTED at this depth — save it for "
            "the cross-validation tier (depth 3) where goals are narrow "
            "enough that source-level disagreement is the real risk.\n"
            "Do NOT call web_search / fetch / sem_extract / exec directly "
            "at the entry depth unless the question is a single "
            "indivisible hop. Final turn: `return <var>`."
        )
    if ctx.depth == 2:
        return (
            header + "MID (depth 2) — DECOMPOSE ONLY.\n"
            "You're one hop down from the entry plan. The CURRENT GOAL "
            "above is the contract you owe your parent: as soon as you "
            "have a bound variable that satisfies that exact value, "
            "single-step `return <var>` and stop. Do NOT broaden the "
            "scope, gather extra context, or verify a second source — "
            "the parent decides what comes next.\n"
            "While the goal still contains multiple atomic hops, break "
            "it down with single-goal `sub` calls (chained via "
            "`${var}`). Each child `sub` you emit MUST state exactly "
            "what value it should return.\n"
            "Diversified `sub` is REJECTED at this depth — save it for "
            "depth 3.\n"
            "ONLY drop down to driving primitives yourself when the "
            "goal is genuinely a SINGLE indivisible lookup with one "
            "obvious canonical source. When in doubt: decompose."
        )
    if ctx.depth == 3:
        return (
            header
            + "CROSS-VALIDATE (depth 3) — DIVERSIFY when the answer is "
            "fragile.\n"
            "The CURRENT GOAL above is the contract you owe your parent. "
            "Once you have a bound variable that satisfies that exact "
            "value, single-step `return <var>` and stop — don't keep "
            "going past the stated goal.\n"
            "This is the only depth where diversified `sub` is allowed. "
            "Two valid moves:\n"
            "  (a) DIVERSIFY with a multi-goal `sub` — three or four "
            "goals each targeting a DIFFERENT source/method — when the "
            "answer is FRAGILE (numeric values, lists, ambiguous "
            "metrics, anything where one source might silently disagree "
            "with another). Each goal MUST hit a different source — "
            "three goals on the same Wikipedia page is not "
            "diversification. Each branch goal MUST also state exactly "
            "what value to return.\n"
            "  (b) Single-goal `sub` to push one more level down (the "
            "leaf), or drive primitives yourself when the goal is a "
            "SINGLE indivisible lookup with one obvious canonical "
            "source.\n"
            "Example that diversifies: \"current population of country "
            "X\" → sub via official stats office, sub via UN data, sub "
            "via World Bank. Sources from every successful branch flow "
            "into the bound result, so the answer is pre-corroborated."
        )
    if ctx.depth >= ctx.max_depth - 1:
        return (
            header + f"LEAF (depth {ctx.depth} of max {ctx.max_depth}) — "
            "PURE PRIMITIVES.\n"
            "No `sub` calls of any kind from here. You can't push deeper, "
            "and the parent expects a returned value, not more delegation. "
            "The CURRENT GOAL above is the contract: as soon as you have "
            "a bound variable that satisfies it, `return <var>` and stop. "
            "Don't fetch a second corroborating page or extract more "
            "facts than the goal asked for — that's the parent's job.\n"
            "Pipeline: web_search → READ THE SNIPPETS in EXECUTION SO FAR "
            "with your own eyes → fetch the URL whose snippet pointed at "
            "the answer → sem_extract on the fetched page (or `exec` + "
            "regex for tabular data) → return. If no snippet looks "
            "promising, reformulate the query and search again — don't "
            "fetch a URL whose snippet gave you no signal. If a primitive "
            "fails, switch URL / rephrase the question / change strategy "
            "— don't repeat the same line."
        )
    return (
        header + f"Depth {ctx.depth}. Single-goal `sub` only. Either "
        "decompose further (emit one or more single-goal `sub` calls, "
        "chained via `${var}`) OR do real work: web_search → read "
        "snippets → fetch + sem_extract → return. `return` is its own "
        "turn."
    )


_RESPONSE_FORMAT = """\
=== RESPONSE FORMAT ===
Respond with EXACTLY ONE fenced ```dsql code block. The block may contain
ONE OR MORE DSQL statements.

```dsql
<DSQL statement>          # REQUIRED trailing comment: WHY, not what
<another DSQL statement>  # REQUIRED trailing comment
```

EVERY statement MUST end with a `# ...` trailing comment explaining WHY
this line (not what — the code already shows that). Statements without a
trailing comment are rejected. The comment should make the line
self-justifying: which hypothesis you're testing, which URL/snippet
you're using, why this question phrasing, why this branch.

`return <var>` MUST be the only statement in its turn. Bundling
`return` with earlier statements is rejected — emit the earlier
statements first, see their results, THEN return on a fresh turn.
`return` itself also needs a comment, e.g. `return ans  # confirmed
by S1 and S2 with consistent values`.

Rules:
- No prose outside the ```dsql block.
- Statements run top-to-bottom; the first failure stops the batch.
- No literal assignment — `x = "v"` and `x = 42` are parse errors.
- `static VAR = CALL  # why` requires the trailing `# why` comment.
- Put each statement on ONE line, EXCEPT a diversified `sub` may
  wrap across lines as long as each continuation is reached by a
  trailing `,` on the previous line:
      qual = sub "via A",
                 "via B" # required trailing comment
"""
