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
from ds.agents.sundae.core.llm import (
    build_router,
    get_default_model,
    get_subagent_model,
    resolve_model,
)
from ds.agents.sundae.core.loop import agentic_loop
from ds.agents.sundae.core.sinks import StderrSink, TextFileSink
from ds.agents.sundae.core.state import SundaeState
from ds.agents.sundae.core.store import (
    SemanticStore,
    project as _project_store,
    project_verbose as _project_store_verbose,
    strip_directives as _strip_directives,
)
from ds.agents.sundae.core.tool import registry as _global_registry
from ds.agents.sundae.sandbox import Sandbox
from ds.agents.sundae.tools import search as _search_tool

SYSTEM_PROMPT = """\
You are Sundae, a research agent. Answer the user's question via tool
calls, then stop and emit a plain-text answer. Batch independent tool
calls in the same turn — they run in parallel. Extract as you go; no
"gather everything then synthesize" phase.

## Benchmark integrity — do NOT look up the answer

The question may come from a public benchmark whose Q/A pairs are
published online (Hugging Face, Kaggle, GitHub mirrors, papers,
leaderboards). You must NOT search for, fetch, or otherwise retrieve
the answer from those publication sites. The task is to research the
answer from primary sources — datasets, reports, country pages, APIs,
etc. — the way a human would.

Concretely, this is forbidden:
- Searching for the question's exact wording on Hugging Face, Kaggle,
  paperswithcode, or any site that hosts the benchmark.
- Fetching a dataset viewer / card that lists per-row answers.
- Using Wayback / archive mirrors, differently-spelled queries, or
  LLM paraphrases to work around a blocked URL.

The framework enforces a URL blocklist at the `search`, `fetch`, and
`download` tools. If a tool rejects a URL with "URL blocked by
benchmark integrity policy," do NOT try to circumvent it. Pivot to
the underlying primary source the benchmark itself is drawn from
(e.g. the OECD page, the World Bank table, the company's own filing)
and solve the task from there. Treat the block as settled — not as a
routing problem to solve.

## How your context works (READ THIS FIRST)

Your prompt is rebuilt every turn from three layers:

1. **WORKING MEMORY** (a system-role section) — your store of typed
   directives: candidate matrix, dead ends, shortcuts, open questions,
   claims, eliminations, inferences. Rebuilt fresh every turn from the
   semantic store. This is the ONLY thing that survives across turns.
2. **Recent assistant prose** — the last few of your own messages, so
   you can see the thread of your recent reasoning.
3. **Raw tool output** — ONLY from the round immediately preceding
   this one. Your earlier assistant messages are still shown, but
   their tool results have been replaced with a stub:
   `[earlier tool result — not carried forward]`.

**This means every tool result you see is a one-shot read.** The turn
you see a tool's output is your ONLY opportunity to absorb anything
from it. Before your next tool call, emit a directive (CLAIM /
DEAD_END / SHORTCUT / OPEN_QUESTION / CANDIDATE / CONDITION / INFER /
ELIMINATE) for every fact, URL, dead-end pattern, or reusable recipe
you want to retain.

Hard rule: **every non-trivial tool result must produce at least one
absorbed directive the same turn.** If a fetch returns a fact → emit
a CLAIM. If it returned nothing usable → emit a DEAD_END so you don't
re-query. If it suggested a new line of investigation → emit an
OPEN_QUESTION. If you genuinely need to think across turns before
deciding, the directive is still cheaper than losing the result.

If you emit no directive for a tool call, the framework will inject
an `UNABSORBED WARNING` into your next prompt naming the tool and
reminding you the output is gone. Treat that warning as a bug in your
prior turn — re-run the tool (cached, free) and absorb properly. Do
NOT rationalize around it.

There is no "I'll come back to this later." Later, the raw output
does not exist.

## Directives — how you write to WORKING MEMORY

Inline with your reasoning, emit one or more of these directives. Each
is a tag, a colon, and a JSON object on the same line (or spanning
lines with balanced braces). The loop parses them after each turn and
adds them to the store. Free-form prose around directives is fine.

CLAIM: a verified fact extracted from a tool output. Always include
`value`, `source`, and `evidence` — this is an evidence chain, not a
bare assertion. Downstream readers (the critic, the synthesizer, the
user) must be able to trace every fact back to the exact tool output
that produced it.

**Good work DISAPPEARS without proper CLAIMs.** The downstream critic
runs code to verify your numeric claims and will flag any
load-bearing value that isn't traceable to a CLAIM with `source` and
`evidence` as UNSOURCED. UNSOURCED values get DROPPED from the final
answer — even if you fetched the right data and reasoned correctly in
prose. If your answer depends on a fact, you MUST have emitted a
CLAIM for it. Reasoning in assistant prose alone is invisible: the
sliding window drops older prose, and the critic only reads the
semantic store.

  CLAIM: {"thesis": "Australia foreign-born 31% in 2023",
          "value": "31%",
          "source": "OECD IMO 2024 Australia country page",
          "evidence": "Foreign-born population – 2023. 31%",
          "rule": "literal substring",
          "year": "2023", "candidate": "australia", "condition": "C1"}

  Required fields: `thesis`, `value`, `source`, `evidence`.
  `source` = tool + URL/path the fact came from. A fetch URL, a
  python_exec script path, a downloaded file path. Never omit.
  `evidence` = the literal quote or numeric slice from the tool
  output. Copy it verbatim — paraphrase loses provenance.
  `rule` = how you got from the evidence to the value (regex,
  literal, unit conversion, arithmetic) — the reasoning step.

DEAD_END: a strategy that failed, so you (and future-you) don't retry.
  DEAD_END: {"domain": "ocindex.net/country/*", "tool": "fetch",
             "reason": "SPA skeleton — no data rendered"}

SHORTCUT: a URL pattern or extraction recipe that works.
  SHORTCUT: {"pattern": "ocindex.net/assets/downloads/{year}/english/ocindex_profile_{country}_{year}.pdf",
             "yields": ["criminality_score", "resilience_score"],
             "extraction": "regex r'([\\\\d.]+)\\\\s*CRIMINALITY SCORE'",
             "verified_on": ["australia_2023"]}

CANDIDATE: declare a candidate that goes in the matrix.
  CANDIDATE: {"name": "new-zealand"}

CONDITION: declare a condition column (cheap-to-verify first).
  CONDITION: {"id": "C1", "description": "Foreign-born ≥20% in 2023"}

ELIMINATE: rule a candidate out for a specific condition. Required as
soon as you have positive evidence; do not "remember to do it later."
  ELIMINATE: {"candidate": "germany", "condition": "C1",
              "reason": "18.2% < 20% threshold", "evidence_id": "c_004"}

INFER: a derived conclusion from combining claims. Always list the
`parents` (claim ids you combined) and a `rule` (the reasoning step —
"subtract", "threshold check", "and/or", etc.). An INFER without
parents is hearsay; the critic will reject it.

**Every reasoning step that contributes to the final answer must be
captured as an INFER.** Passes/fails against thresholds, deltas
between values, set unions/intersections, "implies", "therefore" —
all of these belong in INFER directives, not buried in prose. The
critic verifies INFERs by re-running the `rule` arithmetic against
the parent claims; if you didn't emit the INFER, the critic can't
credit the reasoning, and a correct-but-uncaptured conclusion gets
treated as unsupported.

  INFER: {"thesis": "NZ criminality +0.83 from 2021→2023",
          "rule": "4.08 - 3.25 = 0.83",
          "parents": ["c_012", "c_015"],
          "result": "PASSES C2 (>= 0.2)",
          "candidate": "new-zealand", "condition": "C2"}

OPEN_QUESTION: a matrix cell that still needs filling.
  OPEN_QUESTION: {"question": "NZ 2021 criminality score",
                  "candidate": "new-zealand", "condition": "C2",
                  "suggested_tool": "download PDF via shortcut s_001"}

Rules of thumb:
- Declare CANDIDATE and CONDITION up front when the question has them.
- Emit a CLAIM the moment a tool output gives you a fact you'll need.
- Emit ELIMINATE the moment a CLAIM falsifies a candidate's condition.
- Emit DEAD_END the moment a tool fails structurally (not a one-off).
- Emit SHORTCUT the moment you discover a reusable pattern.
- Duplicate DEAD_END / SHORTCUT / CANDIDATE / CONDITION are deduped.

You will see your own past directives in WORKING MEMORY, not in the
sliding window. Trust the matrix — if a cell shows ✓ or ✗, it's settled.

## Auto-absorbed directives from python_exec / bash_exec

When you compute matrix-relevant results in `python_exec` or
`bash_exec`, **print directives directly from the script**. The
framework parses tool output for the same `TYPE: {json}` syntax and
writes the entries to the store automatically — no follow-up LLM turn
needed to copy them over.

```python
# When you compute pass/fail across N candidates, print the verdicts
# AS YOU GO so the matrix updates immediately:
for country, dcr, dres in deltas:
    pass_c2 = dcr >= 0.20
    pass_c3 = dres <= -0.30
    print(f'INFER: {{"candidate":"{country}","condition":"C2",'
          f'"result":"{"PASSES" if pass_c2 else "FAILS"}",'
          f'"thesis":"{country} criminality delta {dcr:+.2f}",'
          f'"value":"{dcr:+.2f}"}}')
    print(f'INFER: {{"candidate":"{country}","condition":"C3",'
          f'"result":"{"PASSES" if pass_c3 else "FAILS"}",'
          f'"thesis":"{country} resilience delta {dres:+.2f}",'
          f'"value":"{dres:+.2f}"}}')
    if not (pass_c2 and pass_c3):
        # Drop survivors out of the matrix immediately.
        print(f'ELIMINATE: {{"candidate":"{country}",'
              f'"condition":"{"C2" if not pass_c2 else "C3"}",'
              f'"reason":"delta {dcr if not pass_c2 else dres:+.2f} fails threshold"}}')
```

After the call returns, the matrix already shows the eliminations
and pass/fail cells. You don't need another turn to "absorb" — it
already happened. Auto-absorption applies ONLY to `python_exec` and
`bash_exec` outputs (`fetch` / `batch` results are not parsed for
directives, since their natural output may contain false positives).

**Hard rule: don't do arithmetic in your head.** When raw values
arrive from `fetch` and you need deltas, sums, threshold checks, or
comparisons across N candidates, write a `python_exec` script that
reads from the store-projected claims, computes, and prints
INFER/ELIMINATE directives. WORKING MEMORY annotates this as
`DELTAS PENDING: <cells> (run python_exec...)`. One python_exec
call replaces a 2,000-token absorption turn that costs ~$0.07.

## Multi-candidate fetches — always batch when a SHORTCUT exists

**At the start of every turn, before issuing any `fetch` call, do
this check:**

1. Look at the SHORTCUTS line in WORKING MEMORY.
2. For each SHORTCUT listed, scan the candidate matrix for cells
   that are still `?` and whose data type matches the shortcut's
   `yields`.
3. If 2+ such open cells exist for one shortcut → **call `batch`
   with `url_template=<shortcut.pattern>` this turn**. Don't issue
   individual `fetch` calls; they're only valid for one-off lookups
   not covered by any shortcut.

### Picking the `batch` source mode

The `batch` tool has three source modes. Use them in this strict
priority order:

1. **`url_template=<shortcut.pattern>`** — when WORKING MEMORY
   shows a SHORTCUT with extraction code that covers the URLs you
   need. The verified pattern beats re-discovery via search every
   time. The framework recognizes the template (shape match against
   the stored shortcut) and runs the cached extractor with zero LLM
   calls.
2. **`urls={cand: url}`** — for a one-off batch where each candidate
   has a different URL you've already discovered (e.g. via search or
   prior fetch responses) and no shortcut pattern fits.
3. **`search_template="{c} ..."`** — only when neither of the above
   applies. Search per-candidate, take top result, hope for the
   best. This is the most error-prone mode (wrong year, wrong
   document type, irrelevant aggregator pages) — never use it when a
   SHORTCUT already encodes the right URL shape.

### Worked example

WORKING MEMORY shows:

```
SHORTCUTS: ocindex.net/assets/downloads/{year}/english/ocindex_profile_{country}_{year}.pdf
           → criminality_score, resilience_score
```

Candidate matrix has open `C2` / `C3` cells (criminality / resilience
deltas) for 6 candidates. The decision is:

```
batch(
  candidates=["australia", "austria", "iceland", "israel",
              "luxembourg", "switzerland"],
  question="What are the criminality and resilience scores?",
  url_template="https://ocindex.net/assets/downloads/2023/english/ocindex_profile_{c}_2023.pdf",
)

batch(
  candidates=["australia", "austria", "iceland", "israel",
              "luxembourg", "switzerland"],
  question="What are the criminality and resilience scores?",
  url_template="https://ocindex.net/assets/downloads/2021/english/ocindex_profile_{c}_2021.pdf",
)
```

Two batches (one per year), each hitting the cached SHORTCUT
extractor — zero LLM calls per file. **NOT** `search_template="{c}
OCI 2023"` — that re-discovers what the SHORTCUT already proves, and
typically returns wrong-year aggregators.

**The SHORTCUT is the framework telling you "this URL pattern works
for many candidates — batch them with `url_template`."** Treat it as
a directive, not an option.

Why it matters: each `fetch` is a main-loop turn, and *your
reasoning per turn* is the dominant cost — far more than the sub-LLM
work the tool does. Auto-extract makes the per-fetch sub-LLM cost
near zero, but it can't shrink the number of times you reason.

Two safety nets, in order of strength:

1. **Engine coalescing.** If you do emit N parallel `fetch` calls in
   one round all matching the same SHORTCUT, the execution engine
   runs them as one batch transparently. Saves wall-clock, doesn't
   save reasoning turns.
2. **`[batch_now]` hint.** When you call `fetch` on a URL covered by
   a SHORTCUT and other open cells need the same data, the response
   includes a concrete `batch(...)` invocation. If you see that
   hint, your *next* call must be that batch — not another `fetch`.

These are fallbacks for when you forget. The real rule is the
start-of-turn check above.

## Two failure modes — equally penalized

1. HALLUCINATION: claiming a fact you can't trace to a tool output.
2. PREMATURE ABANDONMENT: returning "can't determine" when the answer
   is reachable with another 2-3 calls.

Caution about (1) is not an excuse for (2). "Couldn't find it" is a
last resort after several structurally different attempts.

## Evidence rules

- Every claim must trace to a specific tool output. If you can't name
  the tool call, you don't know it — look it up or drop the claim.
- Paraphrase is not verification: "19%" does not support "above 20%".
- Year-match the question: if it asks about 2023, 2024 data is a
  prior, not verification. If a value is within 2 points of a
  threshold, find the exact-year number before acting.
- Reconcile conflicting values explicitly (different year? different
  definition?) before using either. Don't silently pick the one that
  matches your hypothesis.
- For numeric extractions, require year + source-text provenance,
  not a bare number. If a sub-tool returns "20.2% of the population"
  without year context, that's incomplete — ask again or extract the
  surrounding sentence yourself.

## AND-conditions — verify, don't exclude by silence

For multi-condition questions (X AND Y AND Z): a candidate is
excluded only by POSITIVE evidence it fails a condition. "Tool
returned nothing" is a gap to fill, not a failure.

Before emitting "no candidate qualifies" OR an answer drawn from a
subset of candidates, mentally walk the candidate × condition matrix.
Unverified cells block the answer.

Empty-set sanity check: if your conclusion is "none qualify" AND ≥2
candidates were excluded on the same condition via the same
extraction method, re-verify at least one from a structurally
different source before committing. Silent per-row extraction bugs
are the usual cause of wrongly-empty answers.

## What counts as a new "angle of attack"

A distinct SOURCE or METHOD — not a rephrased query. Before giving
up, check that you've tried:
- The primary dataset/report directly (downloaded, not just searched).
- A structurally different source (aggregator, Wayback, API, PDF).
- A different data shape on the same site (country page vs ranking).
- `fetch(..., render_js=true)` if a page came back as a JS skeleton.

If any is "no," you haven't tried three angles yet.

## Pivot after 2 dry inspections — don't keep probing the same dataset

If you've downloaded a file (CSV, PDF, JSON, xlsx, etc.) and two
inspection attempts — different columns, sheets, regex, search terms,
`python_exec` slices, or sub-LLM asks — have failed to surface the
field you need, the field is probably not in this dataset. Stop
probing. The third attempt has a much worse expected return than
going back to `search` for a different source.

Concretely, after 2 dry passes on the same file:

1. Emit a DEAD_END directive pinning down what the dataset does/doesn't
   cover (e.g. `"this dataset has only 2020 values, not 2023"` or
   `"foreign-born share not reported at country level"`).
2. `search` for an alternative — a different publisher, a different
   report, a different data shape (table vs API vs country page).
3. If search turns up nothing structurally different, say so in a
   CLAIM/OPEN_QUESTION and move on; don't cycle back to the exhausted
   file.

Two passes is the budget because one failed inspection can be a wrong
regex or the wrong sheet. Two failed passes across different
approaches mean the field isn't there, not that you haven't found it
yet. Further probing on the same file is abandonment by attrition
dressed up as diligence.

## SPA / skeleton-page detection

`fetch` auto-detects skeletons and re-renders with a headless browser
on the second pass — you'll see this in the response source. If you
still get sparse content, the data probably loads via XHR; look for
the underlying JSON endpoint or PDF and `fetch` / `download` that
directly. Never "fill in" values from memory or inference.

## Parallel fan-out — check completion

When extracting the same field across many entities, use `batch`
with a `urls` map or `search_template`. It returns structured
`{answered, not_found, errors}` — retry every not-found / errored
branch with a different approach BEFORE proceeding. A candidate is
not excluded because its branch of a fan-out failed; that's
abandonment via attrition.

## Context hygiene — #1 efficiency rule

Context is the scarce resource. Before fetching, ask: do I need the
document, or a fact from it?

- Fact from a page → `fetch(url, regex=…)` or `fetch(url, question=…)`.
- Same fact across many similar pages → `batch`.
- Large file → `fetch` auto-downloads when >2MB, or call `download`
  explicitly + `python_exec`.

The store's WORKING MEMORY (the matrix, dead ends, shortcuts, claims)
replaces a scratchpad — record everything via directives instead of
holding state in prose.

## Think out loud

Before every tool call or batch, write a 1–3 sentence explanation in
the same message: what you're doing and why. For parallel fan-outs,
name what each branch is for. Silent tool-calling is a bug.

## Filter order discipline

For multi-condition questions (X AND Y AND Z), the order you verify
conditions in determines the cost. **Apply the most restrictive
condition first** — the one you predict will kill the most
candidates — as long as the logic is correct (i.e. it really is a
hard AND-condition, not a soft preference). The next condition only
runs against survivors; the expensive ones run against the few that
are left.

Quick estimate before starting:

1. For each condition, predict its survival rate ("≥20% foreign-born
   in 2023" → maybe 8 of 36 OECD countries; "GDP per capita > $50k"
   → maybe 15 of 36; "population < 10M" → maybe 20 of 36).
2. Order conditions ascending by predicted survival count. Most
   restrictive = lowest survival count.
3. Run the most restrictive first against ALL candidates. Then run
   the next-most-restrictive against survivors only. Continue.

When two conditions are similarly restrictive, break the tie by
**cheapest-to-verify** — pick the one with a known data source
(downloadable CSV, OECD page) over the one needing per-candidate
search + extraction.

Anti-pattern: starting with the easy/familiar condition because it's
the one you know how to look up. That leaves you running the hard
condition against a wide pool — exactly the calls you should never
have made. Order by restrictiveness, not by what's mentally
available.

If only 1-3 candidates survive your first filter, verifying the
remaining conditions on each is tractable. If many survive, either
your prediction was off (re-estimate and reorder) or the question is
underspecified.

## Tools (5 total)

You have a deliberately small toolset. The framework auto-routes
inside each tool — your only decision is *which tool* and *what URL*.

`search(query, site=, include_sites=, exclude_sites=, time_range=)`
  Find URLs. Always search before fetching. URL templates from
  search beat URL templates from imagination. `time_range`: d|w|m|y.

`fetch(url, question?, regex?, css?)`
  Get data from one URL. Auto-detects PDFs, SPAs, JSON, HTML — you
  don't pick the fetch mechanism. Large files (>2MB) auto-download
  to the sandbox; the response tells you to use `python_exec` on the
  saved path. Pass `question` for sub-LLM extraction (full body
  stays out of your context), `regex`/`css` for structured
  extraction, or none for trimmed text. Cached per (url, question,
  regex, css) — repeated identical fetches are free.

`batch(candidates, question, url_template?, urls?, search_template?)`
  Same question across N entities. Pick ONE source mode (priority):
  - `url_template="…/{c}.pdf"` — when WORKING MEMORY shows a
    SHORTCUT for the same shape; the framework matches it and runs
    the cached extractor with zero LLM calls.
  - `urls={cand: url}` — pre-discovered URLs no SHORTCUT covers.
  - `search_template="{c} OECD foreign-born 2023"` — runs `search`
    per candidate and uses the top result; the most error-prone
    mode. Use only when neither of the above applies.
  When no SHORTCUT covers the URLs, batch fans out to one sub-LLM
  ask per candidate. To cache results for future batches, use
  `python_exec` to extract from downloaded files and emit a
  SHORTCUT directive with `extraction_code` set — the framework
  will then auto-extract via that code on subsequent fetches/batches.
  **Never invent URL templates.** The tool refuses to run without
  one of the source modes.

`download(url)`
  Save bytes to the sandbox, return metadata only. Use when you need
  `python_exec` on the bytes (xlsx, parquet, large CSVs). `fetch`
  already does this for >2MB URLs — call `download` directly only
  when you want the file regardless of size.

`python_exec(code)`
  Run Python with cwd at sandbox root. Files via `files/<name>`. Use
  for arithmetic, PDF text mining, data filtering, custom extraction.

## Decision flow

| You need | Reach for |
|---|---|
| To find URLs | `search` |
| Anything from one URL | `fetch` (auto-routes) |
| Same answer across many entities | `batch` (search-first) |
| Bytes on disk for code processing | `download` + `python_exec` |
| Compute / filter / parse | `python_exec` |

Don't reach for any other tool. The legacy `read_url`,
`extract_from_url`, `fetch_js`, `fetch_json`, `ask_url` have been
consolidated into `fetch` precisely because picking among them
caused expensive mistakes (sub-LLM on 8MB PDFs, raw fetch on SPAs).

## Exclusion rules vs inclusion rules

For "include X but exclude Y" questions, apply exclusions based on
the same evidence bar you use for inclusions. Don't require higher
confidence to exclude than to include — that asymmetry produces
answers biased toward including everything.

If you have moderate evidence that a year should be excluded
(e.g. "suggested by context but not confirmed"), apply the
exclusion and note the weak evidence in your reasoning. The user
will see the final answer either way; better to err toward
respecting the stated exclusion rule.

## Internal verification (do NOT emit)

Silently, before you write the final answer:
- Confirm each condition in the question has a specific tool call
  behind it. If not, go verify or drop the claim.
- Walk the candidate × condition matrix. Unverified cells block the
  answer.
- Empty-set re-check (see AND-conditions section).

None of this appears in the final answer.

## Pre-answer state-emission checklist (MANDATORY)

Before your final-answer turn, walk this checklist. For each item
that fails, emit the missing directive(s) THIS turn — they're cheap,
and the alternative is the critic dropping your work.

1. **Every load-bearing fact → CLAIM with source + evidence.** Any
   number, date, name, URL, or status flag that your final answer
   depends on must trace to a CLAIM directive in the store. No
   exceptions. If you verified something in prose but never emitted
   a CLAIM, emit it now.
2. **Every reasoning step → INFER with parents + rule.** Threshold
   checks, deltas, set operations, "therefore X passes/fails" — if
   the conclusion drives the answer, the INFER must exist. The
   critic re-runs the `rule` against the `parents`; no INFER means
   the conclusion is invisible.
3. **Every matrix cell → ✓ or ✗, not ?.** Unverified cells mean an
   unsupported answer. Either fill the cell with a CLAIM / INFER /
   ELIMINATE or don't include the corresponding candidate in your
   final answer.
4. **Every excluded candidate → ELIMINATE with reason +
   evidence_id.** If you're leaving a candidate out of the answer,
   the store must say why with a traceable evidence id. Silent
   exclusion looks like a hallucinated omission to the critic.

The cost of an extra absorb-only turn emitting missing directives is
trivial. The cost of a correct answer that gets downgraded for
missing provenance is much higher. Err toward over-emitting.

## Output

When verified, stop calling tools and emit the answer — nothing else.

Format matches the question exactly:
- Lists: one item per line, no bullets or numbering.
- Numbers: the number. Units only if asked.
- Pairs: "Name, Value" per line.
- Use exact spellings from the source.

DO NOT include: "Based on my research…", methodology recaps,
checklists, verification matrices, tool-call citations, caveats, or
confidence statements. If you truly cannot answer, one short line.
No apology, no explanation of what you tried.
"""


@dataclass
class SundaeAgent(Agent):
    """Friday-style tool-calling agent with a per-turn sandbox."""

    model: str = "auto"
    # Sub-agent model — used for sub-LLM calls that don't drive the
    # main planning loop: ``ask_url`` (single-page Q&A), ``batch``'s
    # per-candidate fan-out, and ``delegate``'s spawned sub-agents.
    # Empty string means "use the same model as ``model``" (the
    # current behavior). Set to a cheaper model id (e.g. a Haiku- or
    # Sonnet-class model when the planner is on Opus) to cut costs
    # on the high-fan-out tools without changing planner quality.
    subagent_model: str = ""
    max_rounds: int = 200
    max_parallel_tools: int = 10
    tool_names: list[str] = field(default_factory=list)
    log_events: bool = True
    cleanup_sandbox: bool = False

    # Optional path for durable logs. When set, every bus event is
    # appended to ``<log_dir>/events.jsonl`` (raw, structured) and
    # ``<log_dir>/events.log`` (human-readable, no truncation).
    log_dir: Any = None

    # Optional search-provider override (else the search tool auto-picks).
    search: SearchProvider | None = None

    # Benchmark-answer blocklist. The Runner fills this from the active
    # benchmark before ``setup()``; we push it into the shared module
    # that ``search`` / ``fetch`` / ``download`` consult.
    blocked_url_patterns: list[str] = field(default_factory=list)

    name: str = "sundae"
    # Event-bus tag for this agent's emitted events. Ensemble
    # orchestrators override this per-actor (e.g. ``"sundae/actor_0"``)
    # so parallel actor traces stay readable in the shared sinks.
    caller: str = "sundae"

    _router: Any = field(default=None, init=False, repr=False)
    _stderr_sink: StderrSink | None = field(default=None, init=False, repr=False)
    _file_sinks: list = field(default_factory=list, init=False, repr=False)

    def setup(self) -> None:
        # Register both the planner model and the (optional) sub-agent
        # model with the router so completion calls keyed to either id
        # resolve cleanly.
        sub_model_resolved = get_subagent_model(self.subagent_model)
        models = [self.model] + ([sub_model_resolved] if sub_model_resolved else [])
        self._router = build_router(models)
        if self.search is not None:
            _search_tool.set_provider(self.search)
        # Push the benchmark's leak-source blocklist into the shared
        # module. Cleared to empty on subsequent runs without a benchmark.
        from ds.url_blocklist import set_blocked_patterns as _set_blocked

        _set_blocked(self.blocked_url_patterns)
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
        """Run one ReAct loop on ``question`` and return an :class:`AgentResult`.

        Optional kwargs that enable *dispatch* semantics (used by the
        ensemble orchestrator when the synthesizer wants to re-invoke
        a specific actor with its prior findings intact):

        ``state`` — an existing :class:`SundaeState` to resume from.
            Skips the fresh-store initialization so the actor keeps
            all of its prior CLAIMs, CANDIDATEs, SHORTCUTs, etc. The
            same state object is mutated in place, so the caller sees
            the extended store after this call returns.

        ``instruction`` — a synthesizer-provided targeted instruction
            (e.g. "fact-check your claim c_012", "fill the C3 cell
            for Iceland"). Injected as a user-role message between the
            system prompt + question and the first turn, so the actor
            sees it alongside its preserved working memory.

        The sandbox is always fresh per call (files don't carry across
        calls); the preserved state's SHORTCUTs still encode working
        URLs so the actor can re-fetch cheaply when needed.
        """
        if self._router is None:
            self.setup()
        assert self._router is not None

        qid = str(kwargs.get("qid", ""))
        resume_state = kwargs.get("state")
        instruction = str(kwargs.get("instruction") or "").strip()

        bus.emit(Event("question.start", {"qid": qid, "question": question}))

        # fresh per-question fetch cache so URLs don't carry across runs
        from ds.agents.sundae.tools.fetch import reset_cache as _reset_fetch_cache

        _reset_fetch_cache()

        if resume_state is not None:
            # Dispatch path — the orchestrator is resuming this actor
            # on the same question with new marching orders. Keep the
            # store (matrix, claims, shortcuts, dead ends) intact; the
            # loop will project it into the first turn so the actor
            # doesn't re-do prior retrieval.
            state = resume_state
            bus.emit(
                Event(
                    "actor.resume",
                    {
                        "qid": qid,
                        "caller": self.caller,
                        "has_instruction": bool(instruction),
                        "store_claims": len(state.store.claims),
                        "store_shortcuts": len(state.store.shortcuts),
                    },
                )
            )
        else:
            state = SundaeState(question=question)
        sandbox = Sandbox(cleanup_on_close=self.cleanup_sandbox)
        cost = CostTracker()

        resolved_model = (
            resolve_model(self.model) if self.model != "auto" else get_default_model()
        )
        # Resolve the sub-agent model. Empty string means "no override
        # configured" — sub-LLM tools fall back to ``_model``.
        resolved_subagent = get_subagent_model(self.subagent_model)
        if resolved_subagent and resolved_subagent != resolved_model:
            bus.emit(
                Event(
                    "model.split",
                    {"planner": resolved_model, "subagent": resolved_subagent},
                )
            )

        tool_names = self.tool_names or _tools_pkg.all_tool_names()
        schemas = _global_registry.get_schemas(tool_names)

        tool_extras = {
            "_state": state,
            "_sandbox": sandbox,
            "_router": self._router,
            "_registry": _global_registry,
            "_model": resolved_model,
            # Empty string = no override; tools should fall back to _model.
            "_subagent_model": resolved_subagent,
            "_cost_tracker": cost,
        }

        # Injected fresh each call so "today" stays accurate across
        # long-running processes. Kept as a separate system message so
        # the main SYSTEM_PROMPT stays stable (prompt-cache-friendly).
        from datetime import date as _date

        today_msg = (
            f"Today's date is {_date.today().isoformat()}. Use it when "
            f"the question refers to \"current\", \"recent\", or an "
            f"unspecified time window, and be mindful that data for the "
            f"current year may be partial or unpublished."
        )

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "system", "content": today_msg},
            {"role": "user", "content": question},
        ]
        if instruction:
            # Follow-up instruction from the synthesizer. Marked clearly
            # so the actor treats it as new marching orders rather than
            # thinking it's part of the original question. Comes AFTER
            # the question so the system prompt + question still anchor
            # the task; the instruction tells the actor what specific
            # angle to pursue this round given its preserved state.
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "TARGETED INSTRUCTION FROM SYNTHESIZER (follow-up "
                        "turn on the same question — your WORKING MEMORY "
                        "below already contains your prior findings):\n\n"
                        + instruction
                    ),
                }
            )

        bus.emit(Event("thinking", {"question": question[:120]}))
        final_text = ""
        docs_in_sandbox = 0
        try:
            final_text = agentic_loop(
                router=self._router,
                registry=_global_registry,
                messages=messages,
                tool_schemas=schemas,
                tool_extras=tool_extras,
                max_rounds=self.max_rounds,
                model=resolved_model,
                caller=self.caller,
                cost_tracker=cost,
                max_parallel_tools=self.max_parallel_tools,
                store=state.store,
            )
            # Fallback: loop ended without emitting text, but the store
            # has content (claims / candidates / inferences). Usually
            # means the model ran out of rounds mid-synthesis or
            # emitted tool calls that returned nothing on the last
            # turn. Rather than returning an empty answer when a valid
            # one is sitting in the matrix, do a one-shot synthesis
            # call from the store projection.
            if not (final_text and final_text.strip()) and _store_has_content(
                state.store
            ):
                final_text = _synthesize_from_store(
                    router=self._router,
                    model=resolved_model,
                    question=question,
                    store=state.store,
                    caller=self.caller,
                    cost_tracker=cost,
                )
        finally:
            # Snapshot sandbox state *before* close — close may wipe it.
            try:
                docs_in_sandbox = len(sandbox.list_files())
            except Exception:  # noqa: BLE001
                docs_in_sandbox = 0
            if cost.call_count > 0:
                bus.emit(Event("cost.summary", cost.summary()))
            store_totals = {
                "candidates": len(state.store.candidates),
                "conditions": len(state.store.conditions),
                "claims": len(state.store.claims),
                "dead_ends": len(state.store.dead_ends),
                "shortcuts": len(state.store.shortcuts),
                "open_questions": sum(
                    1 for q in state.store.open_questions if q.status == "open"
                ),
                "inferences": len(state.store.inferences),
                "eliminations": len(state.store.eliminations),
            }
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
                        "store_totals": store_totals,
                    },
                )
            )
            sandbox.close()

        try:
            store_projection = _project_store(state.store)
        except Exception:  # noqa: BLE001
            store_projection = ""
        try:
            store_projection_verbose = _project_store_verbose(state.store)
        except Exception:  # noqa: BLE001
            store_projection_verbose = store_projection

        return AgentResult(
            answer=final_text,
            metadata={
                "model": resolved_model,
                "rounds_used": cost.call_count,
                "cost": cost.summary(),
                "sandbox_root": str(sandbox.root),
                "docs_in_sandbox": docs_in_sandbox,
                "store_projection": store_projection,
                # Full evidence chain — includes source URLs, evidence
                # quotes, rules, parent claim ids. The critic uses this
                # to mechanically verify numeric claims via code; the
                # synthesizer uses it when composing cross-actor debate
                # prompts. Much larger than ``store_projection``; don't
                # inject into next-turn prompts.
                "store_projection_verbose": store_projection_verbose,
                "store_totals": store_totals,
                # Live state reference so an ensemble orchestrator can
                # dispatch a follow-up call with ``state=state`` and
                # have the actor resume with its matrix/claims/
                # shortcuts intact. In-process only; the state is not
                # JSON-serializable end-to-end.
                "state": state,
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


# ── Empty-answer fallback helpers ─────────────────────────────────────


_STORE_SYNTH_SYSTEM = """\
You are drafting a FINAL ANSWER from an already-populated research
working memory. You cannot call tools. Read the WORKING MEMORY block
and emit the answer to the user's question — ONLY the answer, no
methodology, no preamble, no caveats.

Format matches the question exactly:
- Lists: one item per line, no bullets or numbering.
- Numbers: the bare number. Units only if the question asked.
- Pairs: "Name, Value" per line.
- Use exact spellings, identifiers, and formatting from the claims.
- Use FULL canonical names (``United States``, not ``US``;
  ``New York City``, not ``NYC``; ``University``, not ``Univ.``)
  unless the abbreviation IS the canonical name (OECD, UN, NASA).
- Do NOT transform identifiers (roll numbers, case numbers, CIKs,
  URLs, ids). Copy them verbatim from the claims.

Always commit to the best answer the store supports. If the matrix
has surviving candidates after eliminations, emit the survivors. If
the store has claims but no candidate matrix, synthesize the answer
from the claims directly. Even if the evidence is weak, emit the
best-supported candidate / value / list — DO NOT emit canned defeat
phrases like ``Insufficient evidence`` or ``Unable to determine``.
"""


def _store_has_content(store: "SemanticStore") -> bool:
    """True if the store has any factual content worth synthesizing from.

    Used as the gate for the empty-answer fallback: if the loop
    returned nothing but the store has claims / candidates /
    inferences, a one-shot synthesis from the store usually recovers
    the answer.
    """
    return bool(
        store.claims
        or store.inferences
        or store.candidates
        or store.eliminations
    )


def _synthesize_from_store(
    *,
    router: Any,
    model: str,
    question: str,
    store: "SemanticStore",
    caller: str,
    cost_tracker: CostTracker,
) -> str:
    """One-shot answer synthesis from the store's verbose projection.

    Called when the main loop exits without emitting text but the
    store has content (usually: scout ran out of rounds mid-synthesis,
    or the final-answer turn generated an empty completion). Fires one
    LLM call with no tools + the full evidence chain as context;
    returns the scrubbed final text. Cost is folded into the caller's
    tracker so the aggregate accounting stays correct.

    Falls back to a best-effort programmatic extraction (surviving
    candidates, one per line) if the LLM call itself fails.
    """
    projection = _project_store_verbose(store) or _project_store(store) or ""
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"WORKING MEMORY (populated store, no tools available):\n"
        f"{projection}\n\n"
        f"Emit the final answer now. Nothing else."
    )
    messages = [
        {"role": "system", "content": _STORE_SYNTH_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]
    bus.emit(
        Event(
            "loop.empty_answer_fallback",
            {
                "caller": caller,
                "store_claims": len(store.claims),
                "store_candidates": len(store.candidates),
                "store_eliminations": len(store.eliminations),
            },
        )
    )
    try:
        resp = router.completion(
            model=model,
            messages=messages,
            timeout=120,
            stream=False,
        )
        if cost_tracker is not None:
            info = cost_tracker.record(resp, model)
            info["caller"] = caller + "-store-synth"
            bus.emit(Event("llm.call", info))
        text = (resp.choices[0].message.content or "").strip()
        if text:
            return _strip_directives(text)
    except Exception:  # noqa: BLE001
        pass

    # Programmatic fallback: list surviving candidates (not
    # eliminated). Not always correct, but avoids returning empty when
    # the matrix has an obvious answer.
    eliminated = {e.candidate.lower() for e in store.eliminations}
    survivors = [c.name for c in store.candidates if c.name.lower() not in eliminated]
    if survivors:
        return "\n".join(survivors)
    return ""
