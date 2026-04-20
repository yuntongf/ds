"""Per-agent scratch sandbox.

Design goals:

- **Context hygiene**: large files fetched from the web live on disk,
  not in LLM messages. Tools reference them by relative path (``files/…``).
- **Isolation** is *operational*, not *adversarial*. Code runs as the
  current user with cwd pinned to the sandbox. This is enough to prevent
  an LLM from accidentally mangling the user's shell, but not a
  security boundary — don't run untrusted code here.
- **Lifetime**: one sandbox per :class:`SundaeAgent` instance. Cleanup
  on teardown is opt-in (keep=True by default for post-mortem inspection).

Layout::

    <root>/                 # default: tempfile.mkdtemp(prefix="sundae-")
    ├── files/              # downloads land here; agent refers to files/<name>
    ├── work/               # scratch space for python_exec / bash_exec
    └── manifest.jsonl      # one line per file ingest (url, path, size, content-type)
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse


@dataclass
class SandboxExecResult:
    returncode: int
    stdout: str
    stderr: str
    duration_s: float
    command: str
    cwd: str

    @property
    def success(self) -> bool:
        return self.returncode == 0


class Sandbox:
    """A per-agent scratch directory + subprocess runner."""

    # Commands allowed by default for bash_exec. Extend via ``allow_bash``.
    DEFAULT_BASH_ALLOWLIST: tuple[str, ...] = (
        "ls", "cat", "head", "tail", "wc", "file", "stat",
        "grep", "rg", "find", "sort", "uniq", "cut", "tr", "awk", "sed",
        "echo", "printf", "pwd", "basename", "dirname",
        "python3", "python", "pip", "jq",
        "unzip", "tar", "gunzip", "bzip2",
    )

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        allow_bash: Iterable[str] = (),
        python_bin: str | None = None,
        cleanup_on_close: bool = False,
    ) -> None:
        if root is None:
            root = tempfile.mkdtemp(prefix="sundae-")
        self.root = Path(root).resolve()
        self.files_dir = self.root / "files"
        self.work_dir = self.root / "work"
        self.manifest_path = self.root / "manifest.jsonl"
        self.root.mkdir(parents=True, exist_ok=True)
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

        self.allowlist = set(self.DEFAULT_BASH_ALLOWLIST) | set(allow_bash)
        self.python_bin = python_bin or os.environ.get("SUNDAE_PYTHON") or "python3"
        self.cleanup_on_close = cleanup_on_close

    # ── Introspection ──────────────────────────────────────────────

    def list_files(self) -> list[dict]:
        """Return metadata for every file in the sandbox."""
        out: list[dict] = []
        for p in sorted(self.files_dir.iterdir()):
            if not p.is_file():
                continue
            try:
                stat = p.stat()
            except OSError:
                continue
            out.append(
                {
                    "path": f"files/{p.name}",
                    "bytes": stat.st_size,
                    "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(stat.st_mtime)),
                }
            )
        return out

    def path_for(self, rel_or_name: str) -> Path:
        """Resolve a sandbox-relative path, guarding against escapes."""
        candidate = (self.root / rel_or_name).resolve()
        if self.root not in candidate.parents and candidate != self.root:
            raise ValueError(f"Path escapes sandbox: {rel_or_name}")
        return candidate

    # ── File ingest ────────────────────────────────────────────────

    def write_file(
        self,
        content: bytes | str,
        *,
        suggested_name: str | None = None,
        source_url: str | None = None,
        content_type: str | None = None,
    ) -> dict:
        """Save bytes/text under ``files/<name>`` and append to the manifest.

        Returns ``{path, bytes, sha256, content_type, source_url}``.
        The agent receives this dict — it never sees the actual content.
        """
        if isinstance(content, str):
            data = content.encode("utf-8")
        else:
            data = bytes(content)

        sha = hashlib.sha256(data).hexdigest()[:12]
        name = _safe_filename(suggested_name, source_url, content_type, sha)
        dest = self.files_dir / name
        # De-dup: if a file with this sha already exists under any name, reuse it.
        with self._lock:
            for existing in self.files_dir.iterdir():
                try:
                    if existing.is_file() and existing.stat().st_size == len(data):
                        if hashlib.sha256(existing.read_bytes()).hexdigest()[:12] == sha:
                            dest = existing
                            break
                except OSError:
                    continue
            if not dest.exists():
                dest.write_bytes(data)

            record = {
                "path": f"files/{dest.name}",
                "bytes": len(data),
                "sha256": sha,
                "content_type": content_type or mimetypes.guess_type(dest.name)[0] or "",
                "source_url": source_url or "",
                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            with self.manifest_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
        return record

    def read_text(self, rel_path: str, max_chars: int = 20000) -> str:
        """Read a sandbox file as text (truncated). Used sparingly — most
        reads should stay in-sandbox via ``python_exec``/``bash_exec``."""
        p = self.path_for(rel_path)
        return p.read_text(encoding="utf-8", errors="replace")[:max_chars]

    # ── Execution ──────────────────────────────────────────────────

    def run_python(
        self,
        code: str,
        *,
        timeout: int = 30,
        env: dict[str, str] | None = None,
    ) -> SandboxExecResult:
        """Run a Python snippet with cwd=sandbox root.

        The snippet can open files via relative paths like
        ``open("files/data.xlsx", "rb")``. stdout and stderr are
        captured as text; both are truncated at the LLM layer.
        """
        return self._run(
            [self.python_bin, "-c", code],
            cwd=self.root,
            timeout=timeout,
            env=env,
            label="python",
        )

    def run_bash(
        self,
        command: str,
        *,
        timeout: int = 30,
        env: dict[str, str] | None = None,
    ) -> SandboxExecResult:
        """Run a bash command after checking it against the allowlist.

        Only the *program names* referenced by the command are checked
        (rough shell-word split). Pipelines are allowed as long as every
        referenced binary is on the allowlist. This is a guardrail, not
        a security boundary."""
        blocked = _disallowed_programs(command, self.allowlist)
        if blocked:
            return SandboxExecResult(
                returncode=126,
                stdout="",
                stderr=f"bash_exec: disallowed program(s): {sorted(blocked)}",
                duration_s=0.0,
                command=command,
                cwd=str(self.work_dir),
            )
        return self._run(
            ["bash", "-c", command],
            cwd=self.root,
            timeout=timeout,
            env=env,
            label="bash",
        )

    def _run(
        self,
        argv: list[str],
        *,
        cwd: Path,
        timeout: int,
        env: dict[str, str] | None,
        label: str,
    ) -> SandboxExecResult:
        full_env = os.environ.copy()
        if env:
            full_env.update(env)
        t0 = time.time()
        try:
            proc = subprocess.run(
                argv,
                cwd=str(cwd),
                env=full_env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            rc = proc.returncode
            stdout = proc.stdout or ""
            stderr = proc.stderr or ""
        except subprocess.TimeoutExpired as e:
            rc = 124
            stdout = (e.stdout or b"").decode("utf-8", errors="replace") if isinstance(e.stdout, (bytes, bytearray)) else (e.stdout or "")
            stderr = f"[{label}] timed out after {timeout}s"
        except FileNotFoundError as e:
            rc = 127
            stdout = ""
            stderr = f"[{label}] command not found: {e}"
        duration = time.time() - t0
        return SandboxExecResult(
            returncode=rc,
            stdout=stdout,
            stderr=stderr,
            duration_s=duration,
            command=" ".join(argv[:2]) + ("…" if len(argv) > 2 else ""),
            cwd=str(cwd),
        )

    # ── Manifest ───────────────────────────────────────────────────

    def _read_manifest_nolock(self) -> list[dict]:
        """Read manifest.jsonl and merge records by path (last entry wins)."""
        if not self.manifest_path.exists():
            return []
        merged: dict[str, dict] = {}
        with self.manifest_path.open() as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    key = r.get("path") or json.dumps(r, sort_keys=True)
                    merged[key] = r
                except json.JSONDecodeError:
                    continue
        return list(merged.values())

    def read_manifest(self) -> list[dict]:
        """Public view of the merged manifest."""
        with self._lock:
            return self._read_manifest_nolock()

    # ── Cleanup ────────────────────────────────────────────────────

    def close(self) -> None:
        if self.cleanup_on_close and self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)


# ── Helpers ────────────────────────────────────────────────────────


def _safe_filename(
    suggested: str | None,
    url: str | None,
    content_type: str | None,
    sha: str,
) -> str:
    """Pick a safe-ish filename: prefer suggested, else URL basename, else sha + ext."""
    if suggested:
        name = Path(suggested).name
    elif url:
        parsed = urlparse(url)
        name = Path(parsed.path).name or sha
    else:
        name = sha

    # Strip odd characters
    safe = "".join(c if (c.isalnum() or c in "._-") else "_" for c in name).strip("._") or sha
    # Ensure an extension based on content-type when missing
    if "." not in safe and content_type:
        ext = mimetypes.guess_extension(content_type.split(";")[0].strip() or "") or ""
        if ext:
            safe += ext
    # Prepend sha for collision avoidance
    return f"{sha}-{safe}"[:120]


def _disallowed_programs(command: str, allowlist: set[str]) -> set[str]:
    """Return the subset of program names in ``command`` that aren't on the allowlist.

    The parser is deliberately simple: it splits on shell separators
    (``|``, ``&&``, ``||``, ``;``) and treats the first token of each
    segment as the program. This catches common pipelines without
    mis-flagging flags/args. Backticks, ``$()``, redirections, and env
    prefixes (``FOO=bar cmd``) are ignored (treated as part of the
    program token) — we accept some false negatives in exchange for
    simplicity. If you need real isolation, don't run bash_exec.
    """
    import re

    segments = re.split(r"\|\||&&|\||;|&(?!>)", command)
    offenders: set[str] = set()
    for seg in segments:
        seg = seg.strip()
        if not seg:
            continue
        # drop leading env-var assignments: FOO=bar BAZ=qux cmd ...
        toks = seg.split()
        while toks and "=" in toks[0] and not toks[0].startswith("-"):
            toks.pop(0)
        if not toks:
            continue
        prog = toks[0].lstrip("(")  # subshell prefix
        prog = Path(prog).name  # allow ./python or /usr/bin/python
        if prog not in allowlist:
            offenders.add(prog)
    return offenders
