"""``python_exec`` — run Python code in the sandbox."""

from __future__ import annotations

from typing import Any

from ds.agents.sundae.core.tool import tool
from ds.agents.sundae.core.eventbus import Event, bus


_DEFAULT_TIMEOUT = 60
_MAX_OUTPUT = 40_000


@tool(
    "Run a Python snippet with the sandbox as the working directory. "
    "Files downloaded with `download` are accessible at their `files/…` "
    "path. Returns stdout; stderr is appended after the separator. Use "
    "this to compute answers against large files without pulling the "
    "file content into context."
)
def python_exec(code: str, timeout: int = _DEFAULT_TIMEOUT, _sandbox: Any = None) -> str:
    """code: Python source. print() what you need returned.
    timeout: Seconds before the process is killed (default 30, max 300)
    """
    if _sandbox is None:
        return "Error: sandbox not wired."
    if not code:
        return "Error: 'code' is required."
    try:
        to = int(timeout) if timeout else _DEFAULT_TIMEOUT
    except (TypeError, ValueError):
        to = _DEFAULT_TIMEOUT
    to = max(1, min(to, 300))

    bus.emit(Event("sandbox.exec", {"kind": "python", "bytes": len(code), "timeout": to}))
    result = _sandbox.run_python(code, timeout=to)
    return _format(result)


def _format(result) -> str:
    stdout = (result.stdout or "")[:_MAX_OUTPUT]
    stderr = (result.stderr or "")[:4_000]
    header = (
        f"exit={result.returncode} duration={result.duration_s:.2f}s "
        f"cwd={result.cwd}"
    )
    body = stdout.rstrip()
    tail = ""
    if stderr.strip():
        tail = f"\n--- stderr ---\n{stderr.rstrip()}"
    if result.returncode != 0:
        return f"[python_exec FAILED] {header}\n{body}{tail}"
    return f"[python_exec] {header}\n{body}{tail}"
