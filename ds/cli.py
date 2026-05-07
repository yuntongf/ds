"""CLI: `ds-bench list`, `ds-bench run ...`"""

from __future__ import annotations

import argparse
import importlib
import logging
import sys
from typing import Callable

from ds.agent import Agent
from ds.benchmark import benchmark_agent_kwargs
from ds.registry import (
    available_agents,
    available_benchmarks,
    get_agent_factory,
    get_benchmark,
)
from ds.runner import Runner


def _setup_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )


def _resolve_agent(spec: str) -> Callable[..., Agent]:
    """Either a registered agent name or a dotted path `pkg.mod.Cls`."""
    if "." in spec:
        mod_name, cls_name = spec.rsplit(".", 1)
        mod = importlib.import_module(mod_name)
        return getattr(mod, cls_name)
    return get_agent_factory(spec)


def _parse_qids(s: str | None) -> list[str] | None:
    if not s:
        return None
    return [x.strip() for x in s.split(",") if x.strip()]


def _resolve_log_dir(
    raw: str | None, agent_name: str, benchmark_name: str
) -> str | None:
    """Turn the CLI flag into a concrete path (or None).

    - ``None``        -> no on-disk logging
    - ``"auto"``      -> ``logs/<YYYY-MM-DDTHH-MM-SS>_<agent>_<benchmark>``
    - anything else   -> used as-is
    """
    if raw is None:
        return None
    if raw.lower() == "auto":
        import time
        from pathlib import Path

        stamp = time.strftime("%Y-%m-%dT%H-%M-%S")
        safe_agent = agent_name.replace("/", "_")
        safe_bench = benchmark_name.replace("/", "_")
        return str(Path("logs") / f"{stamp}_{safe_agent}_{safe_bench}")
    return raw


def _cmd_list(_: argparse.Namespace) -> int:
    print("Benchmarks:")
    for n in available_benchmarks():
        print(f"  - {n}")
    print("\nAgents:")
    for n in available_agents():
        print(f"  - {n}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    factory = _resolve_agent(args.agent)
    benchmark = get_benchmark(args.benchmark)
    # Per-benchmark agent overrides (e.g. MoNaCo opting dsql into a
    # local Wikipedia FTS5 backend). Agents that don't recognize a key
    # are expected to ignore it; agents that DO recognize it use it
    # instead of their default. Empty dict for benchmarks that don't
    # implement the hook — i.e. business as usual.
    agent = factory(**benchmark_agent_kwargs(benchmark))
    questions = benchmark.load(
        limit=args.limit,
        qids=_parse_qids(args.qids),
        data_path=args.data,
    )
    if not questions:
        print("No questions loaded.", file=sys.stderr)
        return 2

    log_dir = _resolve_log_dir(args.log_dir, args.agent, args.benchmark)
    runner = Runner(
        agent,
        benchmark,
        questions,
        verbose=not args.quiet,
        log_dir=log_dir,
        restart=getattr(args, "restart", False),
    )
    run = runner.run()

    if args.output:
        run.save(args.output)
        print(f"Saved run to {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ds-bench")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp_list = sub.add_parser("list", help="List registered benchmarks and agents")
    sp_list.set_defaults(func=_cmd_list)

    sp_run = sub.add_parser("run", help="Run an agent against a benchmark")
    sp_run.add_argument("--agent", required=True, help="Agent name or dotted path")
    sp_run.add_argument("--benchmark", required=True, help="Benchmark name")
    sp_run.add_argument("-n", "--limit", type=int, default=None)
    sp_run.add_argument("-q", "--qids", default=None, help="Comma-separated qids")
    sp_run.add_argument("-o", "--output", default=None, help="Save JSON run")
    sp_run.add_argument("--data", default=None, help="Override dataset path")
    sp_run.add_argument("--quiet", action="store_true")
    sp_run.add_argument(
        "--log-dir",
        default=None,
        help=(
            "Write full run logs to this directory "
            "(events.jsonl, events.log, questions.jsonl, summary.json). "
            "Pass 'auto' to use a timestamped path under ./logs/. "
            "If the dir already has a questions.jsonl, the run RESUMES: "
            "already-graded qids are skipped. Override with --restart."
        ),
    )
    sp_run.add_argument(
        "--restart",
        action="store_true",
        help=(
            "When --log-dir points at an existing dir, ignore its "
            "questions.jsonl and start over from scratch. Default is to "
            "resume."
        ),
    )
    sp_run.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Python logging level (default: INFO)",
    )
    sp_run.set_defaults(func=_cmd_run)

    args = p.parse_args(argv)
    if hasattr(args, "log_level"):
        _setup_logging(args.log_level)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
