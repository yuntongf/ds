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
            return GenerationOutput(code=code.strip(), lines=program.lines)
        raise CodeGenerationError(
            f"code generator gave up after {self.max_retries + 1} attempts; "
            f"last error: {last_error}"
        )

    def _build_prompt(self, ctx: GenerationContext, correction: str | None = None) -> str:
        sections: list[str] = [
            _SYSTEM_PREFACE,
            _DSQL_REFERENCE,
            _FEW_SHOT_EXAMPLES,
            _DEPTH_STRATEGY(ctx),
        ]
        sections.append(self._format_call_stack(ctx))
        sections.append(f"=== CURRENT GOAL (depth={ctx.depth}/{ctx.max_depth}) ===\n{ctx.goal}")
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
You are a research agent. Your action language is DSQL. After each turn you'll
see real results in EXECUTION SO FAR — search snippets, extractions, errors —
and then write more DSQL.

Core rules:
- Every variable MUST come from `sub` or a primitive. Literal assignment
  (`x = "value"` or `x = 42`) is a parse error. Provenance is enforced by
  the grammar: if it has a name, it has sources.
- READ the EXECUTION SO FAR carefully. web_search results include snippets —
  read them. Often one snippet already points to the right URL; target it.
- USE YOUR PRIOR KNOWLEDGE to write MORE SPECIFIC queries. If you already
  have a strong belief about the answer (e.g., you suspect the band is
  "Andrew Jackson Jihad"), craft a targeted query
  (`web_search("Andrew Jackson Jihad Phoenix New Times 2006 Best Holy Local Band")`)
  instead of a broad fishing search. Your prior tells you WHERE to look.
  But evidence tells you WHAT IS TRUE — you still MUST verify via
  web_search + sem_extract. Never bind an answer to a variable from
  your memory alone; it has to come from a sourced primitive.
- Inside `exec(...)` code, `${var}` is NAMESPACE INJECTION: the interpreter
  binds `var` as a real Python variable inside the sandbox with the value
  of the DSQL variable. Example: `exec("print(len(${page}))")` becomes
  equivalent to Python code that already has `page` defined. Sources from
  referenced vars flow into the output Entity automatically.
- Inside `bash(...)`, `${var}` becomes an environment variable of the same
  name in the subprocess. Lists are joined with spaces.
- `sem_extract(question, text)` takes PURE TEXT from a VARIABLE. The text
  argument MUST be a variable reference, not a string literal — literals
  have no provenance. The LLM question IS a literal string (that's fine).
- `static VAR = CALL  # why this matters` — writes VAR to a global pool
  visible to sibling scopes. The trailing `# comment` is REQUIRED and must
  explain why the value is worth sharing (URL, fetched page, key fact).
  Use `static` when you discover something a later sub will need, so that
  sibling scope doesn't redo the search/fetch.
- When a bound variable satisfies the CURRENT GOAL, emit `return <var>`.
"""


_DSQL_REFERENCE = """\
=== DSQL PRIMITIVES ===

DETERMINISTIC:
  web_search(query)            → list of URLs + snippets
  web_search(query, k)         → k is an int literal (e.g. 5)
  fetch(url_or_text)           → page text (HTML stripped, or PDF extracted
                                  when the URL returns a PDF). Uses Firecrawl
                                  markdown when FIRECRAWL_API_KEY is set.
                                  Single source attached (the URL).
                                  The argument can be a bare URL *or* any
                                  string containing one — the first http(s)
                                  URL found is fetched. So `fetch(urls[0])`
                                  and `fetch(answer_mentioning_a_url)` both
                                  work.
  fetch(url_or_text, max_chars)→ cap the returned text length
  exec(python_code)            → runs Python code in a subprocess; stdout is
                                  the result. Use stdlib (urllib, json, re).
                                  `${var}` inside the code = the DSQL
                                  variable injected as a Python variable.
                                  e.g. exec("print(len(${page}))") runs with
                                  `page` already defined.
  bash(shell_command)          → stdout. `${var}` becomes an env variable.

SEMANTIC (LLM-powered — cost tokens):
  sem_extract(question, text)  → extract an answer from readable text.
                                  `text` is a scalar Entity (previously-fetched
                                  page, extracted value, etc.). Does NOT fetch.
                                  Returns exactly "UNKNOWN" when not found.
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
  var = for X in LIST: CALL    → map a call over a list variable. Each iter
                                  binds X to the list item; `var` collects a
                                  list of the per-iter result Entities. Failed
                                  iterations are silently skipped.
                                  e.g. pages = for u in urls: fetch(u)
                                       answers = for u in urls: sem_extract("Q?", u)
                                       scores = for c in countries: sub "find ${c}'s index"
  static VAR = CALL  # why     → same as VAR = CALL, but also writes VAR to
                                  a global pool visible to sibling scopes.
                                  The `# comment` is REQUIRED and should say
                                  exactly what VAR contains so another scope
                                  knows whether to use it.
  return var                   → scope returns; value + all sources flow up
"""


_FEW_SHOT_EXAMPLES = """\
=== FEW-SHOT EXAMPLES (exact format you must follow) ===

Example A — search + fetch + extract; reasoning lives in `#` comments:
  Goal: "Which band won Best Holy Local Band in Phoenix New Times 2006?"

```dsql
# Search first; the snippets should reveal the authoritative URL.
urls = web_search("Phoenix New Times Best of Phoenix 2006 Best Holy Local Band", 5)
```

  (Next turn, urls[1] is the phoenixnewtimes page whose snippet mentions
   "Andrew Jackson Jihad".)

```dsql
# urls[1] is the canonical Phoenix New Times page; fetch + extract.
page = fetch(urls[1])
band = sem_extract("Which band won Best Holy Local Band?", page)
return band
```

Example B — root decomposition + sharing a useful URL via `static`:
  Goal: "Find the drummer (2016–2021) of the band that won X, then their
         TikTok songs." Depth = 0.

```dsql
# Multi-hop. Break into concrete sub-goals; each sub does its own search.
band = sub "Find the band that won X in 2006."
drummer = sub "Identify the drummer of ${band} from 2016 to 2021."
songs = sub "Find the two songs by ${drummer} that went viral on TikTok."
return songs
```

  Inside the "Find the band..." sub, you find an authoritative band
  Wikipedia URL that ALSO lists the drummer — worth sharing:

```dsql
urls = web_search("AJJ band Wikipedia 2006 award")
page = fetch(urls[0])
band = sem_extract("Which band won Best Holy Local Band?", page)
static band_wiki = urls[0]  # AJJ Wikipedia URL — full member list with year ranges; later subs reuse it
return band
```

  Then the drummer sub scope sees `band_wiki` in STATIC POOL and reuses it:

```dsql
# band_wiki (static) is the AJJ Wikipedia page — has members + year ranges.
# Skip the search; fetch + extract directly.
page = fetch(band_wiki)
drummer = sem_extract("Who played drums for AJJ from 2016 to 2021?", page)
return drummer
```

Example C — `for` to cross-check across multiple search results:

```dsql
# Extract the winner from every search result; multiple sources agreeing
# = strong evidence.
urls = web_search("Phoenix New Times 2006 Best Holy Local Band", 5)
answers = for u in urls: sem_extract("Which band won?", u)
band = answers[0]
return band
```

Example D — namespace injection trims a huge page before extraction:

```dsql
# Page is huge; narrow to the award section with a regex, then extract.
section = exec("import re\\nm = re.search(r'BEST HOLY LOCAL BAND[^#]{0,500}', ${page})\\nprint(m.group(0) if m else ${page}[:4000])")
band = sem_extract("Which band is named after BEST HOLY LOCAL BAND?", section)
return band
```
"""


def _DEPTH_STRATEGY(ctx: "GenerationContext") -> str:
    if ctx.depth == 0:
        return (
            "=== STRATEGY AT THIS DEPTH ===\n"
            "You are at the ROOT. Prefer decomposition: break the question into "
            "2–4 concrete `sub` calls, each advancing one hop. The child scopes "
            "will do their own searches and extractions. DO NOT call web_search "
            "directly at the root unless the question is a single hop."
        )
    if ctx.depth >= ctx.max_depth - 1:
        return (
            "=== STRATEGY AT THIS DEPTH ===\n"
            f"You are at depth {ctx.depth} of max {ctx.max_depth}. No more `sub` "
            "calls allowed. Use primitives only."
        )
    return (
        "=== STRATEGY AT THIS DEPTH ===\n"
        f"You are at depth {ctx.depth}. Do real work — don't push to another "
        "sub just to rephrase the goal.\n"
        "  1. web_search for the specific sub-question.\n"
        "  2. Read the snippets. Pick the single most authoritative URL.\n"
        "  3. page = fetch(urls[k]) — pull the page text.\n"
        "  4. answer = sem_extract(\"precise question?\", page) — extract from text.\n"
        "  5. If UNKNOWN, try a different URL or narrow the search.\n"
        "  6. return the bound variable."
    )


_RESPONSE_FORMAT = """\
=== RESPONSE FORMAT ===
Respond with EXACTLY ONE fenced ```dsql code block and nothing else.
Put your reasoning as `#` comments inside the code block — on their own
lines (multi-line thinking is fine) or trailing at the end of statements.

Shape:
```dsql
# (free-form reasoning about the EXECUTION SO FAR and what you plan)
# (more reasoning, any number of lines)
<DSQL line>   # optional inline comment
<DSQL line>
return <var>
```

Rules:
- No prose outside the ```dsql block.
- No literal string assignment — grammar rejects `x = "value"`.
- For `static VAR = CALL`, the trailing `# ...` comment is REQUIRED and
  must briefly describe what VAR contains and why it's worth sharing.
"""
