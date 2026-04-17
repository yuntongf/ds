# ds-bench

Pluggable testing bench for deep-search agents. Run one agent implementation against multiple QA benchmarks, each with its own evaluator.

Currently ships:

- **monaco** — the MoNaCo benchmark (1,315 complex multi-document questions). Local string/numeric matching evaluator ported from `monaco-bench`.
- **deepsearchqa** — the DeepSearchQA benchmark (Kaggle). Gemini 2.5 Flash LLM-judge evaluator (structured-JSON grader with per-answer booleans + excessive-answer tracking).

Agents shipped:

- `gemini-search` — Gemini 2.5 Flash with Google Search grounding.
- `anthropic` — Claude (closed-book).
- `dummy` — returns a static string; used to smoke-test plumbing.

## Install

```bash
cd ds
pip install -e ".[all]"           # gemini + anthropic + pandas
# or pick and choose:
pip install -e ".[gemini,deepsearchqa]"
```

## Environment

```bash
export GOOGLE_AIS_API_KEY=...     # Gemini (agent + DSQA grader)
export ANTHROPIC_API_KEY=...      # optional, for anthropic agent
export MONACO_JSONL=/Users/you/Projects/monaco/monaco_version_1_release.jsonl
export DSQA_CSV=/Users/you/data/DSQA-full.csv
# optional:
export DS_GRADER_THREADS=5
export DS_GRADER_RETRIES=5
```

## CLI

```bash
ds-bench list

ds-bench run --agent dummy        --benchmark monaco       -n 3
ds-bench run --agent gemini-search --benchmark deepsearchqa -n 3
ds-bench run --agent anthropic    --benchmark monaco       -n 5 -o runs/claude-monaco.json

# Override dataset path at runtime:
ds-bench run --agent gemini-search --benchmark deepsearchqa --data ~/data/DSQA-full.csv -n 10

# Specific question IDs:
ds-bench run --agent gemini-search --benchmark monaco -q 0,296,340

# Custom agent via dotted path:
ds-bench run --agent mymodule.MyAgent --benchmark monaco -n 5
```

## Python API

```python
from ds import Runner, get_benchmark, get_agent_factory

benchmark = get_benchmark("deepsearchqa")
agent = get_agent_factory("gemini-search")()

questions = benchmark.load(limit=10)
run = Runner(agent, benchmark, questions).run()
run.save("runs/gemini-dsqa.json")
```

## Adding a new benchmark

Create `ds/benchmarks/my_bench.py`:

```python
from ds.evaluator import EvalResult, SequentialEvaluator
from ds.question import BenchmarkQuestion
from ds.registry import register_benchmark


class MyEvaluator(SequentialEvaluator):
    name = "my-eval"
    def evaluate(self, q, agent_answer):
        ...
        return EvalResult(qid=q.qid, correct=..., precision=..., recall=..., f1=...)


class MyBenchmark:
    name = "mybench"
    def load(self, *, limit=None, qids=None, data_path=None):
        ...  # return list[BenchmarkQuestion]
    def evaluator(self):
        return MyEvaluator()


register_benchmark(MyBenchmark())
```

Import it from `ds/benchmarks/__init__.py` so registration happens on package import.

### LLM-graded evaluators

Override `evaluate_batch()` instead of inheriting `SequentialEvaluator` — see `ds/benchmarks/deepsearchqa.py` for a `ThreadPoolExecutor`-based fan-out pattern with retries.

## Adding a new agent

```python
from ds.agent import Agent, AgentResult

class MyAgent(Agent):
    name = "my-agent"
    def setup(self): ...
    def answer(self, question, **_):
        return AgentResult(answer=...)
```

Optionally register it under a short name in `ds/agents/__init__.py` so it works with `--agent my-agent`.

Task | Command |
|---|---|
| Stop it | `cd ~/searxng && docker-compose stop` |
| Start again | `cd ~/searxng && docker-compose start` |
| Tear down (keeps data) | `cd ~/searxng && docker-compose down` |
| Tear down (wipes volumes) | `cd ~/searxng && docker-compose down -v` |
| See logs | `cd ~/searxng && docker-compose logs -f core` |
| Update image | `cd ~/searxng && docker-compose pull && docker-compose up -d
