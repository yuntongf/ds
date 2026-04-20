"""Runtime-maintained candidate state.

The agent emits one-line mutation commands in its prose:

    requirement(C1, "resilience > 0 per OECD 2023")
    preliminary(Iceland, "WPR 0.04, need C2 check")
    finalize(Singapore, "WPR 2023 = 0.02/100k, confirmed")
    reject(Switzerland, "resilience -0.09, fails C1")
    drop(Austria)

The loop parses each turn's content, applies the commands to a
:class:`TurnState` owned by the run, and injects the rendered snapshot
as a system message before the next LLM call. The agent never
re-emits the full list.

Rejection reasons are consumed at apply time (they appear in the
agent's own message + the ``turn.state`` event for the log) and are
NOT persisted — the maintained ``Rejected`` bucket is a name list.
Preliminaries and Finalists retain their rationale because the agent
needs it to pick the next step.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Command:
    op: str
    args: tuple[str, ...]
    raw: str


@dataclass
class TurnState:
    requirements: dict[str, str] = field(default_factory=dict)  # "C1" -> text
    preliminaries: dict[str, str] = field(default_factory=dict)  # name -> reason
    finalists: dict[str, str] = field(default_factory=dict)  # name -> evidence
    rejected: list[str] = field(default_factory=list)  # names only, insertion order

    _VALID_OPS = frozenset({"requirement", "preliminary", "finalize", "reject", "drop"})

    def apply(self, commands: list[Command]) -> list[Command]:
        """Apply commands in order. Returns the ones that changed state."""
        applied: list[Command] = []
        for cmd in commands:
            if cmd.op not in self._VALID_OPS:
                continue
            if cmd.op == "requirement":
                if len(cmd.args) < 2:
                    continue
                key, text = cmd.args[0], cmd.args[1]
                if self.requirements.get(key) == text:
                    continue
                self.requirements[key] = text
            elif cmd.op == "preliminary":
                if not cmd.args:
                    continue
                name = cmd.args[0]
                reason = cmd.args[1] if len(cmd.args) > 1 else ""
                if self.preliminaries.get(name) == reason and name not in self.finalists and name not in self.rejected:
                    continue
                self._remove_everywhere(name)
                self.preliminaries[name] = reason
            elif cmd.op == "finalize":
                if not cmd.args:
                    continue
                name = cmd.args[0]
                evidence = cmd.args[1] if len(cmd.args) > 1 else ""
                if self.finalists.get(name) == evidence and name not in self.preliminaries and name not in self.rejected:
                    continue
                self._remove_everywhere(name)
                self.finalists[name] = evidence
            elif cmd.op == "reject":
                if not cmd.args:
                    continue
                name = cmd.args[0]
                # reason (cmd.args[1] if any) is intentionally discarded —
                # it lives in the event log, not the maintained state.
                if name in self.rejected and not self.preliminaries.get(name) and not self.finalists.get(name):
                    continue
                self._remove_everywhere(name)
                self.rejected.append(name)
            elif cmd.op == "drop":
                if not cmd.args:
                    continue
                name = cmd.args[0]
                if not self._present(name):
                    continue
                self._remove_everywhere(name)
            applied.append(cmd)
        return applied

    def _remove_everywhere(self, name: str) -> None:
        self.preliminaries.pop(name, None)
        self.finalists.pop(name, None)
        if name in self.rejected:
            self.rejected.remove(name)

    def _present(self, name: str) -> bool:
        return (
            name in self.preliminaries
            or name in self.finalists
            or name in self.rejected
        )

    def is_empty(self) -> bool:
        return not (
            self.requirements
            or self.preliminaries
            or self.finalists
            or self.rejected
        )

    def render(self) -> str:
        """Compact snapshot. Empty string when there's nothing to show."""
        if self.is_empty():
            return ""
        lines: list[str] = []
        if self.requirements:
            lines.append("=== Requirements ===")
            for key in sorted(self.requirements.keys(), key=_req_key):
                lines.append(f"{key}: {self.requirements[key]}")
            lines.append("")
        lines.append("=== CANDIDATE STATE ===")
        lines.append("Preliminaries:")
        if self.preliminaries:
            for name, reason in self.preliminaries.items():
                lines.append(f"  - {name} ({reason})" if reason else f"  - {name}")
        lines.append("Finalists:")
        if self.finalists:
            for name, ev in self.finalists.items():
                lines.append(f"  - {name} ({ev})" if ev else f"  - {name}")
        lines.append(
            f"Rejected: {', '.join(self.rejected)}" if self.rejected else "Rejected:"
        )
        return "\n".join(lines)


def _req_key(s: str) -> tuple[int, str]:
    """Sort C1, C2, ..., C10 numerically; non-numeric keys come last."""
    m = re.match(r"^C(\d+)$", s)
    if m:
        return (int(m.group(1)), "")
    return (10**9, s)


# ── Parsing ────────────────────────────────────────────────────────

_COMMAND_RE = re.compile(
    r"^[ \t]*(?P<op>requirement|preliminary|finalize|reject|drop)"
    r"\s*\((?P<body>[^\n]*)\)[ \t]*$",
    re.MULTILINE,
)


def parse_commands(text: str) -> list[Command]:
    """Pick out ``op(...)`` calls appearing on their own lines."""
    if not text:
        return []
    out: list[Command] = []
    for m in _COMMAND_RE.finditer(text):
        op = m.group("op")
        body = m.group("body")
        args = _split_args(body)
        out.append(Command(op=op, args=tuple(args), raw=m.group(0)))
    return out


def _split_args(body: str) -> list[str]:
    """Split comma-separated args, respecting double/single-quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    i = 0
    while i < len(body):
        c = body[i]
        if quote:
            if c == "\\" and i + 1 < len(body):
                buf.append(body[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
            else:
                buf.append(c)
        else:
            if c in ('"', "'"):
                quote = c
            elif c == ",":
                parts.append("".join(buf).strip())
                buf = []
            else:
                buf.append(c)
        i += 1
    tail = "".join(buf).strip()
    if tail or parts:
        parts.append(tail)
    # Strip a single pair of enclosing quotes from any unquoted remnant.
    return [_strip_outer_quotes(p) for p in parts if p]


def _strip_outer_quotes(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        return s[1:-1]
    return s
