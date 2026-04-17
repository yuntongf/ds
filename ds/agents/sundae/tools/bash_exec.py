"""``bash_exec`` — run a bash command in the sandbox (allowlisted)."""

from __future__ import annotations

from typing import Any

from ds.agents.sundae.core.tool import tool
from ds.agents.sundae.core.eventbus import Event, bus


_DEFAULT_TIMEOUT = 60
_MAX_OUTPUT = 40_000


@tool(
    "Run a bash command in the sandbox. Program names are checked "
    "against an allowlist (ls, cat, head, grep, find, jq, python, "
    "unzip, tar, …). Pipelines are fine as long as every referenced "
    "binary is on the allowlist. Use for quick inspection; prefer "
    "python_exec for computation."
)
def bash_exec(command: str, timeout: int = _DEFAULT_TIMEOUT, _sandbox: Any = None) -> str:
    """command: Bash command line (pipelines, redirection ok)
    timeout: Seconds before the process is killed (default 30, max 300)
    """
    if _sandbox is None:
        return "Error: sandbox not wired."
    if not command:
        return "Error: 'command' is required."
    try:
        to = int(timeout) if timeout else _DEFAULT_TIMEOUT
    except (TypeError, ValueError):
        to = _DEFAULT_TIMEOUT
    to = max(1, min(to, 300))

    bus.emit(Event("sandbox.exec", {"kind": "bash", "command": command[:120], "timeout": to}))
    result = _sandbox.run_bash(command, timeout=to)

    stdout = (result.stdout or "")[:_MAX_OUTPUT]
    stderr = (result.stderr or "")[:4_000]
    header = (
        f"exit={result.returncode} duration={result.duration_s:.2f}s "
        f"cwd={result.cwd}"
    )
    body = stdout.rstrip()
    tail = f"\n--- stderr ---\n{stderr.rstrip()}" if stderr.strip() else ""
    tag = "bash_exec" if result.returncode == 0 else "bash_exec FAILED"
    return f"[{tag}] {header}\n{body}{tail}"
