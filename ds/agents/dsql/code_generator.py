from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .ast_nodes import Line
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
            if len(program.lines) > 1:
                last_error = (
                    f"respond with EXACTLY ONE DSQL statement per turn "
                    f"(you sent {len(program.lines)}). Comments are unlimited; "
                    f"only the statement count is capped. After this line "
                    f"executes you'll see the result and can write the next one."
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
        sections.append(
            "=== EXECUTION SO FAR ===\n"
            + (ctx.history_text.strip() or "(no lines have run in this scope yet)")
        )
        sections.append(self._format_vars(ctx.variables))
        if correction:
            sections.append(
                f"=== YOUR LAST RESPONSE WAS REJECTED ===\n{correction}\n"
                "Fix the issue and respond again with the required format."
            )
        sections.append(_RESPONSE_FORMAT)
        return "\n\n".join(sections)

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
You are a research agent. Your action language is DSQL. Each turn you write
EXACTLY ONE DSQL statement (with as many `#` comments as you like). It runs,
the result appears in EXECUTION SO FAR, then you get the next turn. The
one-statement cap is strict — multi-statement responses are rejected.

Core rules:
- Every variable MUST come from `sub` or a primitive. Literal assignment
  (`x = "value"` or `x = 42`) is a parse error. Provenance is enforced by
  the grammar: if it has a name, it has sources.
- READ the EXECUTION SO FAR carefully. web_search results include snippets —
  read them. Often one snippet already points to the right URL; target it.
- DECOMPOSE AGGRESSIVELY. A multi-hop question almost always benefits from
  splitting into MANY small `sub` calls instead of one big one. Each sub
  should look up ONE atomic fact ("find the band", "find the drummer of X",
  "find the songs by Y"). If you catch yourself writing a sub like "find X
  and then determine Y", split it into two subs. Smaller scopes = cleaner
  reasoning, cheaper retries, and better reuse via `static`.
- *** PREFER DIVERSIFIED `sub` FOR ANY FRAGILE LOOKUP ***. `sub` accepts
  multiple comma-separated goals (e.g.
  `x = sub "find via wiki", "find via UNODC", "find via news"`). Each goal
  runs as an independent branch on a DIFFERENT source/method, then ONE
  reconciliation LLM call merges them. This is the DEFAULT for any sub
  whose answer depends on:
    • a numeric value, list, or table (counts, rates, rankings, populations,
      "which countries…", "how many of …")
    • a page that might be truncated, JS-rendered, or paywalled
    • a metric that can be defined multiple ways ("gun deaths" vs
      "gun homicides", "GDP nominal" vs "GDP PPP", "CPI" vs "core CPI")
    • any question where prior runs might fail silently because one source
      lacked the data
  A single-source path is FRAGILE — when it goes wrong, it loops on the
  same broken page and burns calls. Three short diversified paths +
  reconciliation cost less than one path that spirals. Single-goal subs are
  fine ONLY for trivial lookups with one canonical authoritative source
  (a band's Wikipedia page when you already know the band name; a single
  named PDF the question explicitly cites).
  Diversity rules:
    • Each goal MUST target a DIFFERENT source or method. Three goals on
      the same page is not diversification.
    • Good diversity examples:
        sub "Find via Wikipedia 'List of …' page",
            "Find via official agency data (UNODC / IMF / WHO)",
            "Find via news search citing the figure"
        sub "Compute via fetched HTML table parse",
            "Compute via fetched PDF report",
            "Compute via search-snippet aggregation"
    • Bad diversity (all branches share a failure mode):
        sub "Find on WPR with regex A",  # same page
            "Find on WPR with regex B"   # same page → same truncation
- USE YOUR PRIOR KNOWLEDGE to write MORE SPECIFIC queries. If you already
  have a strong belief about the answer (e.g., you suspect the band is
  "Andrew Jackson Jihad"), craft a targeted query
  (`web_search("Andrew Jackson Jihad Phoenix New Times 2006 Best Holy Local Band")`)
  instead of a broad fishing search. Your prior tells you WHERE to look.
  But evidence tells you WHAT IS TRUE — you still MUST verify via
  web_search + sem_extract. Never bind an answer to a variable from
  your memory alone; it has to come from a sourced primitive.
- SEARCH IS CHEAP, sem_extract IS EXPENSIVE. `web_search` is basically
  free; `sem_extract` is an LLM call (slow + costs tokens). Snippets are
  the most information-dense thing you'll see — a tighter, more specific
  query often gives back snippets that already contain the answer. So
  before reaching for `sem_extract`, do MULTIPLE more-specific searches
  and READ the snippets in EXECUTION SO FAR. Reformulate the query using
  what you learn (a name, a date, a phrase) and search again. Treat
  searches as a free probe of the open web. Only fall back to
  `fetch + sem_extract` when the snippets clearly can't carry the answer
  (long article prose, table rows not surfaced in the snippet preview,
  etc.).
- STRUCTURED DATA → exec + regex. UNSTRUCTURED PROSE → sem_extract.
  When the answer lives in a TABLE, list of rates / scores / rankings,
  infobox, or any tabular layout where the field names and values follow
  a predictable pattern, do NOT use sem_extract — it's flaky on tables.
  Use `exec(...)` with a regex pulled from the page format, and parse the
  numbers in Python. e.g.
    page = fetch(urls[0])
    score = exec("import re; m = re.search(r'Criminality score[^\\\\d]+([\\\\d.]+)', ${page}); print(m.group(1) if m else 'UNKNOWN')")
  Reserve sem_extract for free-form prose where the answer is woven into
  sentences (band names in a write-up, a person's role, a quote).
- INSPECT THE PAGE FORMAT BEFORE WRITING REGEX. Before reaching for
  `exec("re.search(...)")` on a fetched page, you usually do NOT know
  the page's exact schema (column order, units, header labels, whether
  values use commas vs dots, whether the row uses `|`, tabs, `<td>`,
  markdown link wrappers, etc.). Guessing the format wastes turns —
  a regex that doesn't match returns empty / 'UNKNOWN'. The diagnostic
  move FIRST is one tiny exec that prints a representative row so you
  can read the actual schema:
    sample = exec("
        for line in ${page}.splitlines():
            if 'Berlin' in line or 'Tokyo' in line:
                print(line[:500])
                break
    ")
  Pick anchor strings (city names, ticker symbols, well-known IDs) you
  expect to appear in the table. Read the printed row in EXECUTION SO
  FAR — it tells you which columns exist, what units the numbers use,
  and what the surrounding markup looks like. THEN write the real
  regex targeted at that schema. If `exec("re.search(...)")` prints
  'UNKNOWN' on a page that obviously contains the data, do NOT just
  tweak the regex and retry — run the diagnostic exec, look at one
  row, and rewrite based on what the page actually contains.
- SEPARATE EXTRACTION FROM COMPUTATION. `sem_extract` is for PULLING
  VALUES OUT OF TEXT — use it to read names, dates, quotes, categories,
  list items from a page. It is NOT a calculator. Do NOT ask it to do
  arithmetic, count items, compare numbers, aggregate, sort, diff, or
  apply thresholds on text. For any numeric / logical work, extract the
  raw values with `sem_extract`, bind them to variables, then do the
  computation in `exec(...)` with Python. e.g.
    # BAD: asks sem_extract to do math.
    delta = sem_extract("What is the increase from 2021 to 2023?", page)
    # GOOD: extract raw values, compute in Python.
    y2021 = sem_extract("Score in 2021? number only.", page)
    y2023 = sem_extract("Score in 2023? number only.", page)
    delta = exec("print(float(${y2023}) - float(${y2021}))")
- *** USE `${var}` INSIDE exec(...) AND bash(...) — NEVER A BARE NAME. ***
  This is the most common mistake — read it twice. The interpreter scans
  the code string for `${name}` markers and ONLY injects those into the
  sandbox. A bare `page` is just an undefined Python identifier — you
  will get NameError. To use a DSQL variable in your Python code, wrap it
  in `${...}`:
    BAD:   section = exec("import re; re.search(r'X', page)")
           #   ^ NameError: name 'page' is not defined
    GOOD:  section = exec("import re; re.search(r'X', ${page})")
           #   ${page} is replaced with the variable name `page` AND the
           #   sandbox is injected with `page = <value>`.
  This rule applies to EVERY reference to a DSQL variable inside an exec
  or bash string, no exceptions. If you write a bare DSQL name, the
  primitive will fail with NameError.
  For bash, `${var}` becomes an env variable of the same name (lists are
  space-joined).
- `sem_extract(question, text)` takes PURE TEXT from a VARIABLE. The text
  argument MUST be a variable reference, not a string literal — literals
  have no provenance. The LLM question IS a literal string (that's fine).
- `static VAR = CALL  # why this matters` — writes VAR to a global pool
  visible to sibling scopes. The trailing `# comment` is REQUIRED and must
  explain why the value is worth sharing (URL, fetched page, key fact).
  Use `static` when you discover something a later sub will need, so that
  sibling scope doesn't redo the search/fetch.
- When a bound variable satisfies the CURRENT GOAL, emit `return <var>`.
  *** `return` ONLY ACCEPTS A BOUND VARIABLE NAME ***. NEVER write
  `return New Zealand`, `return "Iceland"`, `return [a, b]`, or
  `return some_call(...)`. The parser rejects any literal value or
  expression after `return`. If the answer you want to return is a
  literal, bind it to a variable FIRST via a primitive — typically the
  same primitive that produced the answer (sem_extract, exec, etc.) —
  and then on the next turn write `return <that_var>`.
    BAD:   return New Zealand    # parse error: not a single ident
    BAD:   return "Iceland"      # parse error: literal not allowed
    GOOD:  ans = sem_extract("Q?", page)
           # next turn:
           return ans
"""


_DSQL_REFERENCE = """\
=== DSQL PRIMITIVES ===

DETERMINISTIC:
  web_search(query)            → list of URLs. Snippets travel along as
                                  source context that shows up in the log
                                  and helps you pick which URL to fetch.
                                  Use `urls[k]` to target one specific URL.
  web_search(query, k)         → k is an int literal (e.g. 5)
  fetch(url_or_text)           → full page text (HTML stripped, or PDF
                                  extracted when the URL returns a PDF).
                                  Uses Firecrawl markdown when
                                  FIRECRAWL_API_KEY is set. Single source
                                  attached (the URL). The argument can be a
                                  bare URL *or* any string containing one —
                                  the first http(s) URL found is fetched.
                                  Default returns the whole document.
  fetch(url_or_text, max_chars)→ same, but cap the returned body at
                                  `max_chars` chars. Use a SMALL cap (e.g.
                                  3000–8000) ONLY when the search snippet
                                  shows the answer sits at the very top of
                                  the page — snippets typically come from
                                  the page's lead, so a tight cap captures
                                  it cheaply. For anything else, omit the
                                  argument and fetch the full doc.
  exec(python_code)            → runs Python code in a subprocess; stdout is
                                  the result. Use stdlib (urllib, json, re).
                                  `${var}` inside the code = the DSQL
                                  variable injected as a Python variable.
                                  e.g. exec("print(len(${page}))") runs with
                                  `page` already defined.
  bash(shell_command)          → stdout. `${var}` becomes an env variable.

SEMANTIC (LLM-powered — cost tokens):
  sem_extract(question, text)  → extract an answer from readable text. Reads
                                  text.value LITERALLY — does NOT fetch.
                                  `text` must be a FETCHED PAGE (or another
                                  sourced extraction); e.g.
                                    page = fetch(urls[0])
                                    ans = sem_extract("Q?", page)
                                  Returns exactly "UNKNOWN" when not found,
                                  which fails the line and breaks back to
                                  the LLM to retry with a different source.
  sem_compare(a, b, criteria)  → comparison result
  sem_classify(text, cats)     → category label
  sem_summarize(text)          → summary
  sem_judge(claim, evidence)   → "supported" / "not supported" + reason
  sem_filter(list, criteria)   → filtered list (first arg MUST be a list var)

INDEXING:
  When a variable holds a list (e.g. `urls` from web_search), use `urls[k]`
  to pick the k-th item. It resolves to a single scalar Entity with just
  that one source attached — lineage stays precise.

CONTROL:
  var = sub "instruction"      → push a new scope with its own agent loop
  var = sub "goal A", "goal B", "goal C"
                                → DIVERSIFIED sub. Each goal runs as an
                                  INDEPENDENT child scope (no shared symbol
                                  table between branches), then a single
                                  reconciliation LLM call merges the results
                                  into one answer. The reconciliation prompt
                                  sees the source URLs each branch touched
                                  and weights agreement on DIFFERENT sources
                                  more strongly than agreement on the same
                                  source. Use this when:
                                    • the answer depends on a single page that
                                      may be truncated or JS-rendered,
                                    • multiple authoritative sources exist and
                                      cross-validation is worth the cost,
                                    • prior runs have shown source-dependent
                                      failures on similar questions.
                                  Each goal MUST target a DIFFERENT source or
                                  method. Three goals hitting the same page
                                  with different regex give three copies of
                                  the same failure — that's not diversity.
                                  Good diversity:
                                    sub "Find X on Wikipedia",
                                        "Find X on UNODC data portal",
                                        "Find X via news search 2023"
                                  Bad diversity:
                                    sub "Find X on WPR with regex A",
                                        "Find X on WPR with regex B"
                                  Cost: ~3× a single-goal sub plus one extra
                                  LLM call. Worth it when single-source runs
                                  spiral on truncation or wrong-metric pages.
  var = for X in LIST: CALL    → map a call over a list variable. Each
                                  iter binds X to the list item; `var`
                                  collects a list of the per-iter result
                                  Entities. Failed iterations are dropped
                                  silently. e.g.
                                    pages = for u in urls: fetch(u)
                                    answers = for u in urls: sem_extract("Q?", u)
                                    scores = for c in countries: sub "find ${c}'s index"
                                  Use it when you'd otherwise hand-unroll
                                  the same call over urls[0]/urls[1]/...,
                                  or when you want cross-source agreement
                                  by extracting from each result.
  @assert(<predicate>)         → SUFFIX on an assignment line. Deterministic
                                  checks (no LLM cost) verify shape after
                                  the line runs. Supported predicates:
                                    @assert(len(VAR) == N)
                                    @assert(len(VAR) > N) / `<` / `>=` etc.
                                    @assert(VAR.is_nonempty)
                                    @assert(VAR.sources.mention(OTHER))
                                    @assert(VAR.sources.count >= N)
                                  e.g. countries = sem_extract("...", page)
                                         @assert(len(countries) == 10)
                                  If the assertion fails, the line fails
                                  and the LLM gets to retry with the
                                  failure visible in the trace.
  static VAR = CALL  # why     → same as VAR = CALL, but also writes VAR to
                                  a global pool visible to sibling scopes.
                                  The `# comment` is REQUIRED and should say
                                  exactly what VAR contains so another scope
                                  knows whether to use it.
  return var                   → scope returns; value + all sources flow up
"""


_FEW_SHOT_EXAMPLES = """\
=== FEW-SHOT EXAMPLES (exact format you must follow) ===

Each fenced block below is ONE TURN. Between blocks, the prior statement
ran and EXECUTION SO FAR updated. Notice every block has exactly one
DSQL statement.

Example A — search → fetch → extract → return, four turns:
  Goal: "Which band won Best Holy Local Band in Phoenix New Times 2006?"

  Turn 1 — search first; snippets often reveal the authoritative URL.
```dsql
# Search first; the snippets should reveal the authoritative URL.
urls = web_search("Phoenix New Times Best of Phoenix 2006 Best Holy Local Band", 5)
```

  Turn 2 — EXECUTION SO FAR shows urls[1] is the canonical PNT page whose
  snippet mentions "Andrew Jackson Jihad". Fetch it.
```dsql
# urls[1] is the canonical Phoenix New Times page.
page = fetch(urls[1])
```

  Turn 3 — the page is bound; extract the band name from it.
```dsql
band = sem_extract("Which band won Best Holy Local Band?", page)
```

  Turn 4 — band is bound and matches the goal; return it.
```dsql
return band
```

Example B — root decomposition; one `sub` per turn:
  Goal: "Find the drummer (2016–2021) of the band that won X, then their
         TikTok songs." Depth = 0.

  Turn 1 — kick off the first hop.
```dsql
# Multi-hop. First, find the band that won X.
band = sub "Find the band that won X in 2006."
```

  Turn 2 — band is now bound (e.g. "Andrew Jackson Jihad"). Use it in the
  next sub instruction via `${band}`.
```dsql
drummer = sub "Identify the drummer of ${band} from 2016 to 2021."
```

  Turn 3 — chain the next hop.
```dsql
songs = sub "Find the two songs by ${drummer} that went viral on TikTok."
```

  Turn 4 — return the final answer.
```dsql
return songs
```

Example C — sharing a useful URL via `static` (inside a sub scope):
  Inside the "Find the band..." sub, you find an authoritative Wikipedia
  URL that ALSO lists the drummer — worth sharing for later subs.

  Turn 1 — search.
```dsql
urls = web_search("AJJ band Wikipedia 2006 award")
```

  Turn 2 — fetch the top hit.
```dsql
page = fetch(urls[0])
```

  Turn 3 — extract.
```dsql
band = sem_extract("Which band won Best Holy Local Band?", page)
```

  Turn 4 — share the wiki URL with sibling sub scopes via `static`.
```dsql
static band_wiki = urls[0]  # AJJ Wikipedia URL — full member list with year ranges; later subs reuse it
```

  Turn 5 — return.
```dsql
return band
```

  Then the drummer sub scope sees `band_wiki` in STATIC POOL and reuses it:

  Turn 1 (drummer sub) — fetch the shared URL directly, no search needed.
```dsql
# band_wiki (static) is the AJJ Wikipedia page — has members + year ranges.
page = fetch(band_wiki)
```

  Turn 2 — extract the drummer.
```dsql
drummer = sem_extract("Who played drums for AJJ from 2016 to 2021?", page)
```

  Turn 3 — return.
```dsql
return drummer
```

Example D — iterate searches when the first is too generic:
  Turn 1 — broad search first.
```dsql
urls = web_search("Phoenix New Times 2006 best local band", 5)
```

  Turn 2 — snippets are too generic. Re-search with a tighter query
  (search is cheap; reformulate before reaching for fetch+extract).
```dsql
urls = web_search("Phoenix New Times 2006 \\"Best Holy Local Band\\" winner", 5)
```

  Turn 3 — new snippets pin the answer at urls[0]. Fetch.
```dsql
page = fetch(urls[0])
```

  Turn 4 — extract and return next turn.
```dsql
band = sem_extract("Which band won Best Holy Local Band?", page)
```

```dsql
return band
```

Example E — diversified sub for a brittle, source-dependent question:
  Goal: "Which countries had a 2022 firearm-homicide rate below 0.20 per
         100k?"  This is the kind of question where one source may be
         truncated or use a different metric. Diversify across three
         independent sources in a SINGLE statement.

  Turn 1 — issue the diversified sub. Three branches run, then a single
  reconciliation LLM call merges them into one answer.
```dsql
# Cross-validate across three independent sources. Each branch will do
# its own search/fetch/extract; reconciliation merges by source overlap.
qualifying = sub "Find countries with 2022 gun-homicide rate < 0.20 via Wikipedia 'List of countries by firearm-related death rate'",
                 "Find countries with 2022 gun-homicide rate < 0.20 via the World Population Review gun-deaths page",
                 "Find countries with 2022 gun-homicide rate < 0.20 via UNODC firearms data"
```

  Turn 2 — return the reconciled list.
```dsql
return qualifying
```
"""


def _DEPTH_STRATEGY(ctx: "GenerationContext") -> str:
    if ctx.depth == 0:
        return (
            "=== STRATEGY AT THIS DEPTH ===\n"
            "You are at the ROOT. DECOMPOSE AGGRESSIVELY. Plan the SMALLEST "
            "sequence of atomic sub-goals (typically 3–6 `sub` calls), where "
            "each sub looks up ONE fact. Issue ONE sub per turn — between "
            "turns you'll see what the previous sub returned and can adjust "
            "the next sub's instruction (e.g. interpolate the result via "
            "`${var}`). If a sub feels compound ('find X and then determine "
            "Y'), split it.\n"
            "Rules:\n"
            "  • One fact per `sub`. Keep instructions concrete and answerable.\n"
            "  • Chain subs via ${var} interpolation (each sub builds on the\n"
            "    last bound variable).\n"
            "  • Do NOT call web_search / fetch / sem_extract directly at the\n"
            "    root unless the question is a single, indivisible hop.\n"
            "  • DEFAULT TO DIVERSIFIED SUBS for any sub whose answer "
            "involves numeric data, lists / tables of items, country-level\n"
            "    statistics, dated figures, or anything the question phrases\n"
            "    as 'which X had Y'. Use the multi-goal form\n"
            "    `x = sub \"via source A\", \"via source B\", \"via source C\"`\n"
            "    so the agent doesn't lose to a single broken source.\n"
            "    Single-goal `sub` is for trivial atomic lookups with ONE\n"
            "    obvious canonical source.\n"
            "  • Final turn: `return <var>` once the answer is bound."
        )
    if ctx.depth >= ctx.max_depth - 1:
        return (
            "=== STRATEGY AT THIS DEPTH ===\n"
            f"You are at depth {ctx.depth} of max {ctx.max_depth}. No more `sub` "
            "calls allowed. Use primitives only."
        )
    return (
        "=== STRATEGY AT THIS DEPTH ===\n"
        f"You are at depth {ctx.depth}. ONE statement per turn. Two paths:\n"
        "  A) If THIS sub is itself multi-hop (the goal compounds two or more\n"
        "     atomic facts), DECOMPOSE FURTHER — emit `sub` calls one per turn,\n"
        "     chaining via `${var}`.\n"
        "  B) If the goal is a single atomic fact, work step by step:\n"
        "     1. Turn 1: web_search for the specific sub-question.\n"
        "     2. Next turn: READ the snippets in EXECUTION SO FAR. If they\n"
        "        don't carry the answer, do another (more specific) search.\n"
        "        Search is cheap — iterate until the answer is in a snippet\n"
        "        OR you have narrowed down the authoritative URL.\n"
        "     3. When the snippet pins the answer, ONE more turn:\n"
        "        sem_extract on the page (or on the snippet text directly).\n"
        "        Otherwise, two turns: `page = fetch(urls[k])`, then\n"
        '        `ans = sem_extract("Q?", page)`.\n'
        "     4. If UNKNOWN, next turn try a different URL or refine search.\n"
        "     5. Final turn: `return <var>`."
    )


_RESPONSE_FORMAT = """\
=== RESPONSE FORMAT ===
Respond with EXACTLY ONE fenced ```dsql code block containing EXACTLY ONE
DSQL statement. Comments (`#` lines or trailing `# ...`) are unlimited and
do not count — only one real statement. Multi-statement responses are
rejected.

Shape:
```dsql
# (free-form reasoning about the EXECUTION SO FAR and what you plan)
# (more reasoning, any number of lines)
<single DSQL statement>   # optional inline comment
```

`return <var>` IS a statement. To bind and then return, take two turns:
turn N binds the variable, turn N+1 emits `return <var>`. You will see the
binding in EXECUTION SO FAR before writing the return.

Rules:
- No prose outside the ```dsql block.
- No literal string assignment — grammar rejects `x = "value"`.
- For `static VAR = CALL`, the trailing `# ...` comment is REQUIRED and
  must briefly describe what VAR contains and why it's worth sharing.
- A single statement MAY wrap across raw lines, BUT every continuation
  line must be reached via a trailing `,` on the previous line. Concretely:
  diversified subs and primitive calls with many args can use this:
      qual = sub "via A",
                 "via B",
                 "via C"
      urls = web_search("query",
                        5)
  An orphan continuation line (a quoted string sitting on its own line
  with no leading comma from the previous line) is a parse error. If in
  doubt, put the whole statement on ONE line.
"""
