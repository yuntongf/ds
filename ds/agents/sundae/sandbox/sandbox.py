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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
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
        self.extractors_dir = self.root / "extractors"
        self.extractions_dir = self.root / "extractions"
        self.manifest_path = self.root / "manifest.jsonl"
        self.bindings_path = self.root / "bindings.json"
        self.root.mkdir(parents=True, exist_ok=True)
        self.files_dir.mkdir(parents=True, exist_ok=True)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.extractors_dir.mkdir(parents=True, exist_ok=True)
        self.extractions_dir.mkdir(parents=True, exist_ok=True)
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

            prior = self._read_manifest_nolock()
            prior_urls = [r.get("source_url", "") for r in prior if r.get("source_url")]
            template_hint = (
                _derive_template(source_url, prior_urls) if source_url else ""
            )
            record = {
                "path": f"files/{dest.name}",
                "bytes": len(data),
                "sha256": sha,
                "content_type": content_type or mimetypes.guess_type(dest.name)[0] or "",
                "source_url": source_url or "",
                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "group": None,
                "template_hint": template_hint,
            }
            with self.manifest_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
                # Retro-tag: the first sibling of a kind had no template
                # because it had no peer at save time. Now that we have
                # a second member, back-fill template_hint on priors
                # that would match the same pattern.
                if template_hint:
                    for r in prior:
                        if r.get("template_hint"):
                            continue  # already tagged
                        purl = r.get("source_url", "")
                        if not purl:
                            continue
                        # Re-derive against this record's source_url alone —
                        # if it produces the same template, the prior one
                        # is a sibling too.
                        if _derive_template(purl, [source_url]) == template_hint:
                            updated = dict(r)
                            updated["template_hint"] = template_hint
                            f.write(json.dumps(updated) + "\n")
        # Auto-apply bound extractors — runs outside the lock (subprocess).
        auto = self._maybe_auto_apply(record)
        if auto:
            record["auto_extracted"] = auto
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

    # ── Manifest / grouping ────────────────────────────────────────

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

    def tag_files(
        self,
        group: str,
        files: list[str] | None = None,
        pattern: str | None = None,
    ) -> dict:
        """Attach a ``group`` tag to manifest records.

        Matches by explicit ``files`` paths and/or a URL glob ``pattern``
        (applied against ``source_url`` and ``template_hint``). Returns
        ``{tagged, files}``.
        """
        import fnmatch

        if not group:
            raise ValueError("group is required")
        with self._lock:
            records = self._read_manifest_nolock()
            target_paths = set(files or [])
            if pattern:
                for r in records:
                    url = r.get("source_url", "")
                    templ = r.get("template_hint", "")
                    if fnmatch.fnmatch(url, pattern) or fnmatch.fnmatch(templ, pattern):
                        target_paths.add(r["path"])
            tagged: list[str] = []
            for r in records:
                if r["path"] in target_paths:
                    r["group"] = group
                    with self.manifest_path.open("a") as f:
                        f.write(json.dumps(r) + "\n")
                    tagged.append(r["path"])
            return {"group": group, "tagged": len(tagged), "files": tagged}

    def resolve_group(self, group: str) -> list[str]:
        """Return paths of files whose ``group`` OR ``template_hint`` matches."""
        import fnmatch

        records = self.read_manifest()
        out = []
        for r in records:
            g = r.get("group")
            t = r.get("template_hint", "")
            if g == group or t == group or (t and fnmatch.fnmatch(t, group)):
                out.append(r["path"])
        return out

    # ── Extractors ─────────────────────────────────────────────────

    _EXTRACTOR_NAME_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")

    def _sanitize_extractor_name(self, name: str) -> str:
        safe = "".join(c for c in name if c in self._EXTRACTOR_NAME_CHARS)
        if not safe:
            raise ValueError("extractor name must be alphanumeric / underscore")
        return safe

    def save_extractor(self, name: str, code: str) -> dict:
        """Write ``extractors/<name>.py``. Validates syntax and that
        ``def extract(path) -> dict`` is defined. Returns ``{name, path, bytes}``."""
        import ast

        safe = self._sanitize_extractor_name(name)
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            raise SyntaxError(f"extractor syntax error: {e}") from e
        has_extract = any(
            isinstance(n, ast.FunctionDef) and n.name == "extract" and len(n.args.args) >= 1
            for n in tree.body
        )
        if not has_extract:
            raise ValueError("extractor must define `def extract(path)` taking at least one arg")
        path = self.extractors_dir / f"{safe}.py"
        path.write_text(code)
        return {"name": safe, "path": f"extractors/{safe}.py", "bytes": len(code)}

    def list_extractors(self) -> list[str]:
        return sorted(
            p.stem for p in self.extractors_dir.glob("*.py") if not p.name.startswith("_")
        )

    def get_extractor_code(self, name: str) -> str:
        safe = self._sanitize_extractor_name(name)
        path = self.extractors_dir / f"{safe}.py"
        if not path.exists():
            raise FileNotFoundError(f"extractor '{safe}' not found")
        return path.read_text()

    def apply_extractor(
        self,
        name: str,
        files: list[str],
        *,
        timeout: int = 120,
        workers: int = 4,
        append: bool = False,
    ) -> dict:
        """Run ``extract(path)`` over each file in parallel via subprocess.

        Writes one NDJSON line per file to ``extractions/<name>.jsonl``.
        Returns a summary ``{extractor, total, rows_written, success,
        error, out_path, sample}``. Sample is up to 3 rows for the
        agent to inspect; the full set stays on disk.
        """
        safe = self._sanitize_extractor_name(name)
        ext_path = self.extractors_dir / f"{safe}.py"
        if not ext_path.exists():
            raise FileNotFoundError(f"extractor '{safe}' not found")
        if not files:
            return {
                "extractor": safe,
                "total": 0,
                "rows_written": 0,
                "success": 0,
                "error": 0,
                "out_path": f"extractions/{safe}.jsonl",
                "sample": [],
            }

        # Map files to their source_urls from the manifest for enrichment.
        url_map = {r["path"]: r.get("source_url", "") for r in self.read_manifest()}

        runner = _build_runner_script(safe, files, workers)
        result = self._run(
            [self.python_bin, "-c", runner],
            cwd=self.root,
            timeout=timeout,
            env=None,
            label=f"extractor/{safe}",
        )
        rows: list[dict] = []
        for line in (result.stdout or "").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("file") in url_map:
                row["source_url"] = url_map[row["file"]]
            rows.append(row)
        out_path = self.extractions_dir / f"{safe}.jsonl"
        mode = "a" if append else "w"
        with out_path.open(mode) as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        success = sum(1 for r in rows if "error" not in r)
        error = len(rows) - success
        summary: dict = {
            "extractor": safe,
            "total": len(files),
            "rows_written": len(rows),
            "success": success,
            "error": error,
            "out_path": f"extractions/{safe}.jsonl",
            "sample": rows[:3],
        }
        if result.returncode != 0 and not rows:
            summary["runner_stderr"] = (result.stderr or "")[:1000]
        return summary

    def read_extraction(
        self,
        name: str,
        *,
        limit: int = 50,
        columns: list[str] | None = None,
    ) -> list[dict]:
        """Read back ``extractions/<name>.jsonl`` — up to ``limit`` rows."""
        safe = self._sanitize_extractor_name(name)
        path = self.extractions_dir / f"{safe}.jsonl"
        if not path.exists():
            return []
        out: list[dict] = []
        with path.open() as f:
            for i, line in enumerate(f):
                if i >= limit:
                    break
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if columns:
                    flat = {"file": row.get("file", "")}
                    data = row.get("extracted") or {}
                    for c in columns:
                        flat[c] = data.get(c)
                    if "error" in row:
                        flat["error"] = row["error"]
                    out.append(flat)
                else:
                    out.append(row)
        return out

    # ── Bindings (auto-apply extractors on matching new files) ─────

    def _load_bindings(self) -> dict[str, str]:
        if not self.bindings_path.exists():
            return {}
        try:
            data = json.loads(self.bindings_path.read_text())
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
        except (json.JSONDecodeError, OSError):
            pass
        return {}

    def _save_bindings(self, bindings: dict[str, str]) -> None:
        self.bindings_path.write_text(json.dumps(bindings, indent=2))

    def bind_extractor(self, group: str, name: str) -> None:
        """Register: whenever a new file's group or template_hint matches
        ``group``, auto-run extractor ``name`` on that single file and
        append the row to ``extractions/<name>.jsonl``."""
        safe = self._sanitize_extractor_name(name)
        with self._lock:
            b = self._load_bindings()
            b[group] = safe
            self._save_bindings(b)

    def unbind_extractor(self, group: str) -> bool:
        with self._lock:
            b = self._load_bindings()
            existed = group in b
            if existed:
                del b[group]
                self._save_bindings(b)
            return existed

    def list_bindings(self) -> dict[str, str]:
        return self._load_bindings()

    def _maybe_auto_apply(self, record: dict) -> list[dict]:
        """If this record's group/template_hint has a binding, run the
        bound extractor on just this file and append to the jsonl.

        Runs *outside* the sandbox lock — the subprocess is slow and
        we don't want to block other writes. Appending to the jsonl is
        atomic for small records on POSIX.
        """
        bindings = self._load_bindings()
        if not bindings:
            return []
        seen: set[str] = set()
        results: list[dict] = []
        for key in (record.get("group"), record.get("template_hint")):
            if not key:
                continue
            name = bindings.get(key)
            if not name or name in seen:
                continue
            seen.add(name)
            try:
                summary = self.apply_extractor(
                    name, [record["path"]], timeout=60, append=True
                )
                results.append(
                    {
                        "extractor": name,
                        "trigger": key,
                        "success": summary.get("success", 0),
                        "error": summary.get("error", 0),
                    }
                )
                # Lazy import to avoid core/sandbox circular coupling.
                try:
                    from ds.agents.sundae.core.eventbus import Event, bus

                    bus.emit(
                        Event(
                            "sandbox.auto_extract",
                            {
                                "extractor": name,
                                "file": record["path"],
                                "trigger": key,
                                "success": summary.get("success", 0),
                                "error": summary.get("error", 0),
                            },
                        )
                    )
                except Exception:  # noqa: BLE001
                    pass
            except Exception as e:  # noqa: BLE001
                results.append(
                    {"extractor": name, "trigger": key, "error": f"{type(e).__name__}: {e}"}
                )
        return results

    # ── Cleanup ────────────────────────────────────────────────────

    def close(self) -> None:
        if self.cleanup_on_close and self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)


# ── Helpers ────────────────────────────────────────────────────────


def _derive_template(url: str, prior_urls: list[str]) -> str:
    """Fingerprint a URL against prior downloads.

    Returns a pattern like ``"oecd.org/country/*"`` when the new URL
    shares ``scheme + host + a path-prefix`` with at least one prior
    download but differs on some later segment. Returns ``""`` when
    there's no sibling yet.
    """
    new = urlparse(url)
    if not new.netloc:
        return ""
    new_segs = [p for p in new.path.split("/") if p]
    best_prefix = 0
    for prev in prior_urls:
        p = urlparse(prev)
        if p.netloc != new.netloc:
            continue
        prev_segs = [s for s in p.path.split("/") if s]
        common = 0
        for a, b in zip(new_segs, prev_segs):
            if a == b:
                common += 1
            else:
                break
        # Need at least one common segment AND some differing tail on
        # either side — otherwise it's the same URL.
        if common >= 1 and (common < len(new_segs) or common < len(prev_segs)):
            if common > best_prefix:
                best_prefix = common
    if best_prefix == 0:
        return ""
    prefix = "/".join(new_segs[:best_prefix])
    return f"{new.netloc}/{prefix}/*"


def _build_runner_script(name: str, files: list[str], workers: int) -> str:
    """Build a Python snippet that imports ``extractors/<name>.py`` and
    runs ``extract(path)`` over each file. One NDJSON line per file to
    stdout. Errors are captured per file — one failure doesn't stop the
    run.
    """
    import json as _json

    payload = _json.dumps(files)
    worker_count = max(1, min(int(workers), 16))
    return f"""
import json, traceback, importlib.util, sys
from concurrent.futures import ThreadPoolExecutor

spec = importlib.util.spec_from_file_location("ext_{name}", "extractors/{name}.py")
if spec is None or spec.loader is None:
    print(json.dumps({{"error": "could not load extractor"}}), flush=True)
    sys.exit(1)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if not hasattr(mod, "extract"):
    print(json.dumps({{"error": "extractor missing extract()"}}), flush=True)
    sys.exit(1)

_FILES = {payload}

def run_one(p):
    try:
        result = mod.extract(p)
        if not isinstance(result, dict):
            return {{"file": p, "error": f"extract() must return dict, got {{type(result).__name__}}"}}
        return {{"file": p, "extracted": result}}
    except Exception as e:
        tb = traceback.format_exc()
        return {{"file": p, "error": f"{{type(e).__name__}}: {{e}}", "traceback": tb[-400:]}}

with ThreadPoolExecutor(max_workers={worker_count}) as pool:
    for row in pool.map(run_one, _FILES):
        sys.stdout.write(json.dumps(row) + "\\n")
        sys.stdout.flush()
"""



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
