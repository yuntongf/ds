"""Terminal + file sinks for the event bus.

* :class:`StderrSink` — compact, colored, terminal-optimized (the one
  you see during a run). Truncates tool results, args, etc. for
  scannability.
* :class:`TextFileSink` — the same rendering but **no truncation, no
  color, ASCII only, no emoji** — written to disk as the human-readable
  copy of the run.

The companion :class:`FileSink` in ``core/eventbus.py`` writes the raw
JSONL for programmatic analysis.

Each event category has a dedicated one-line renderer. The goal is
that a full agent run reads like a trace, not like a log dump:

    11:02:34.123  Q: what's the population of Luxembourg
    11:02:34.890  .. I'll pull the CIA factbook page and extract it
    11:02:34.891  >  extract_from_url(url="https://cia.gov/…", regex="Pop…")   [#1]
    11:02:35.142  <  extract_from_url ok 1 regex match (623 chars)
    11:02:35.142  llm in=2647 out=83  $0.0093  [call #1]
    11:02:36.530  =  2 calls · 4,126 tokens · $0.012

No emoji characters — just plain ASCII glyphs. Colors drop
automatically when stderr isn't a tty (pipe / log file).
"""

from __future__ import annotations

import json
import re
import sys
import threading
from typing import Any

from ds.agents.sundae.core.eventbus import Event, Sink


_RESET = "\033[0m"
_DIM = "\033[2m"
_BOLD = "\033[1m"
_CYAN = "\033[36m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_RED = "\033[31m"
_MAGENTA = "\033[35m"
_BLUE = "\033[34m"
_GREY = "\033[90m"
_WHITE = "\033[37m"


class StderrSink(Sink):
    """Render events to stderr with compact, colored, ASCII-only formatting."""

    # How much body detail to show under a tool result.
    _BODY_MAX_LINES = 6
    _BODY_LINE_MAX = 180
    _BODY_TOTAL_MAX = 800

    # Tools whose result body is pure boilerplate for a human reader —
    # the headline ("N results") already carries the useful signal, and
    # the JSON payload just clogs the trace. Suppressed in both sinks.
    _SUPPRESS_BODY_TOOLS = frozenset({"search"})

    def __init__(self, *, color: bool | None = None) -> None:
        if color is None:
            color = sys.stderr.isatty()
        self.color = color
        self._tool_n = 0
        self._lock = threading.Lock()

    def _next_tool_n(self) -> int:
        with self._lock:
            self._tool_n += 1
            return self._tool_n

    def _reset_tool_n(self) -> None:
        with self._lock:
            self._tool_n = 0

    # ── Entry point ────────────────────────────────────────────────

    def handle(self, event: Event) -> None:
        try:
            line = self._render(event.category, event.data or {}, event.timestamp)
        except Exception:  # noqa: BLE001
            return
        if line is None:
            return
        sys.stderr.write(line + "\n")
        sys.stderr.flush()

    def flush(self) -> None:
        try:
            sys.stderr.flush()
        except Exception:  # noqa: BLE001
            pass

    # ── Dispatch ───────────────────────────────────────────────────

    def _render(self, cat: str, d: dict, ts: str) -> str | None:
        if cat == "chat.delta":
            return None
        if cat == "sandbox.exec":
            return None  # subsumed by tool.call / tool.result

        ts_col = self._c(_GREY, ts)

        if cat == "thinking":
            # New question — reset the tool counter.
            self._reset_tool_n()
            return self._render_question(d, ts_col)

        if cat == "llm.thought":
            return self._render_thought(d, ts_col)

        if cat == "llm.call":
            p = int(d.get("prompt_tokens", 0) or 0)
            c = int(d.get("completion_tokens", 0) or 0)
            cost = float(d.get("cost", 0.0) or 0.0)
            n = int(d.get("call_number", 0) or 0)
            body = f"llm  in={p:,} out={c:,}  ${cost:.4f}  [call #{n}]"
            caller = d.get("caller", "")
            tag = (
                f" {self._c(_DIM, '[' + caller + ']')}"
                if caller and caller != "sundae"
                else ""
            )
            return f"{ts_col}  {self._c(_YELLOW, body)}{tag}"

        if cat == "tool.call":
            return self._render_tool_call(d, ts_col)

        if cat == "tool.result":
            return self._render_tool_result(d, ts_col)

        if cat == "cost.summary":
            calls = d.get("calls", 0)
            toks = d.get("total_tokens", 0)
            cost = d.get("total_cost", 0.0)
            body = f"=  {calls} calls * {toks:,} tokens * ${cost:.4f}"
            return f"{ts_col}  {self._c(_YELLOW, body)}"

        if cat == "error":
            msg = self._clip(d.get("message", ""), 220)
            caller = d.get("caller", "")
            tag = f" {self._c(_DIM, '[' + caller + ']')}" if caller else ""
            return f"{ts_col}  {self._c(_RED, '!  ERROR  ' + msg)}{tag}"

        if cat == "warning":
            msg = self._clip(d.get("message", ""), 220)
            return f"{ts_col}  {self._c(_YELLOW, '!  warn  ' + msg)}"

        if cat == "sandbox.cache_hit":
            url = self._clip(d.get("url", ""), 90)
            return f"{ts_col}  {self._c(_DIM + _BLUE, '*  cache hit  ' + url)}"

        if cat == "sandbox.write":
            path = d.get("path", "")
            nbytes = d.get("bytes", 0)
            return f"{ts_col}  {self._c(_BLUE, f'+  wrote {path} ({nbytes:,} bytes)')}"

        if cat == "sandbox.auto_extract":
            ext = d.get("extractor", "?")
            f = d.get("file", "")
            ok = d.get("error", 0) == 0
            icon = "ok" if ok else "fail"
            body = f"@  auto-extract {ext} {icon}  {f}"
            color = _MAGENTA if ok else _RED
            return f"{ts_col}  {self._c(color, body)}"

        if cat == "sub.dispatch":
            sub = d.get("sub_id", "")
            role = d.get("role", "")
            return f"{ts_col}  {self._c(_MAGENTA, f'>> {sub} ({role})')}"

        if cat == "sub.result":
            sub = d.get("sub_id", "")
            if "error" in d:
                return f"{ts_col}  {self._c(_RED, f'<< {sub} FAIL ' + self._clip(d['error'], 140))}"
            chars = d.get("chars", 0)
            return f"{ts_col}  {self._c(_MAGENTA, f'<< {sub} ok ({chars:,} chars)')}"

        if cat == "ask_url.fetch":
            url = self._clip(d.get("url", ""), 80)
            src = d.get("source", "")
            return f"{ts_col}  {self._c(_DIM + _BLUE, f'.> ask_url fetch [{src}] {url}')}"

        if cat == "store.project":
            return self._render_projection(d, ts_col)

        if cat == "store.project.delta":
            return self._render_projection_delta(d, ts_col)

        if cat == "store.absorb":
            n = int(d.get("count", 0) or 0)
            types = d.get("types") or {}
            type_str = ", ".join(f"{k}+{v}" for k, v in types.items())
            return f"{ts_col}  {self._c(_MAGENTA, f'@  absorb {n}  ({type_str})')}"

        if cat == "execution.plan":
            calls = int(d.get("calls", 0) or 0)
            execs = int(d.get("executions", 0) or 0)
            saved = int(d.get("calls_saved", 0) or 0)
            cgroups = int(d.get("coalesced_groups", 0) or 0)
            dgroups = int(d.get("deduped_groups", 0) or 0)
            if saved > 0:
                # An optimization actually fired — make it loud.
                body = (
                    f"~  exec  {calls} calls -> {execs} runs  "
                    f"(saved {saved}; coalesce={cgroups} dedupe={dgroups})"
                )
                return f"{ts_col}  {self._c(_BOLD + _CYAN, body)}"
            # Engine ran, nothing to do — keep the trace honest, dim it.
            body = f"~  exec  {calls} calls -> {execs} runs  (no opt)"
            return f"{ts_col}  {self._c(_DIM, body)}"

        if cat == "execution.coalesce_fetch":
            pat = d.get("pattern", "")
            n = int(d.get("n_calls", 0) or 0)
            body = f"~  coalesce {n} fetch -> 1 batch  pat={self._clip(pat, 80)}"
            return f"{ts_col}  {self._c(_BOLD + _CYAN, body)}"

        if cat == "execution.coalesce_result":
            pat = d.get("pattern", "")
            n = int(d.get("n_calls", 0) or 0)
            ok = int(d.get("via_extractor", 0) or 0)
            fb = int(d.get("via_fallback", 0) or 0)
            body = (
                f"~  coalesce done  {ok}/{n} via extractor"
                + (f", {fb} fallback" if fb else "")
                + f"  pat={self._clip(pat, 60)}"
            )
            color = _CYAN if fb == 0 else _YELLOW
            return f"{ts_col}  {self._c(color, body)}"

        if cat == "execution.dedupe":
            tn = d.get("tool_name", "?")
            n = int(d.get("n_dupes", 0) or 0)
            body = f"~  dedupe  {tn} x{n + 1} -> 1"
            return f"{ts_col}  {self._c(_BOLD + _CYAN, body)}"

        # ── Ensemble pipeline events ───────────────────────────────
        if cat == "ensemble.start":
            n = int(d.get("n_workers", 0) or 0)
            q = self._clip(d.get("question", ""), 140)
            body = f"E> ensemble start  n_workers={n}  q={q}"
            return f"{ts_col}  {self._c(_BOLD + _MAGENTA, body)}"

        if cat == "ensemble.scout.start":
            return f"{ts_col}  {self._c(_BOLD + _CYAN, 'E> scout start')}"

        if cat == "ensemble.scout.end":
            err = d.get("error", "")
            if err:
                return f"{ts_col}  {self._c(_RED, f'E< scout FAIL  {self._clip(err, 200)}')}"
            preview = self._clip(d.get("answer_preview", ""), 200)
            body = f"E< scout done  draft={preview}"
            return f"{ts_col}  {self._c(_BOLD + _CYAN, body)}"

        if cat == "ensemble.planner.start":
            return f"{ts_col}  {self._c(_BOLD + _CYAN, 'E> planner start')}"

        if cat == "ensemble.planner.end":
            return self._render_planner_end(d, ts_col)

        if cat == "ensemble.synthesis":
            return self._render_synthesis(d, ts_col)

        if cat == "ensemble.actor.start":
            idx = d.get("index", "?")
            label = str(d.get("label") or f"actor_{idx}")
            q = self._clip(d.get("query", ""), 140)
            instruction = self._clip(d.get("instruction", "") or "", 140)
            resumed = bool(d.get("resumed"))
            tag = " (RESUMED from scout)" if resumed else ""
            body = f">> {label} start{tag}  q={q}"
            lines = [f"{ts_col}  {self._c(_MAGENTA, body)}"]
            if instruction:
                indent = " " * (12 + 2 + 3)
                lines.append(f"{indent}{self._c(_CYAN, f'instruction: {instruction}')}")
            return "\n".join(lines)

        if cat == "ensemble.actor.end":
            idx = d.get("index", "?")
            label = str(d.get("label") or f"actor_{idx}")
            err = d.get("error", "")
            if err:
                return f"{ts_col}  {self._c(_RED, f'<< {label} FAIL  {self._clip(err, 200)}')}"
            preview = self._clip(d.get("answer_preview", ""), 160)
            cost = (d.get("cost") or {}).get("total_cost", 0.0)
            toks = (d.get("cost") or {}).get("total_tokens", 0)
            resumed_tag = " (resumed)" if d.get("resumed") else ""
            body = (
                f"<< {label} done{resumed_tag}  ${float(cost):.4f}  "
                f"{int(toks):,} tok  ans={preview}"
            )
            return f"{ts_col}  {self._c(_MAGENTA, body)}"

        if cat == "ensemble.critique":
            return self._render_critique(d, ts_col)

        if cat == "ensemble.cost.summary":
            return self._render_cost_summary(d, ts_col)

        if cat == "ensemble.end":
            # ``n`` is the worker count; the scout is always there so
            # the actor total is worker_count + 1. We report both.
            workers = int(d.get("n_workers", 0) or 0)
            errs = int(d.get("n_errored", 0) or 0)
            total = d.get("total_cost") or {}
            cost = float(total.get("total_cost", 0.0) or 0.0)
            toks = int(total.get("total_tokens", 0) or 0)
            ans = self._clip(d.get("answer_preview", ""), 120)
            body = (
                f"E< ensemble done  scout+workers={1 + workers} err={errs}  "
                f"${cost:.4f}  {toks:,} tok  ans={ans}"
            )
            return f"{ts_col}  {self._c(_BOLD + _MAGENTA, body)}"

        # Fallback: compact generic
        return f"{ts_col}  {self._c(_DIM, cat)} {self._c(_DIM, self._fmt_generic(d))}"

    # ── Ensemble event renderers ───────────────────────────────────

    def _render_planner_end(self, d: dict, ts_col: str) -> str:
        """Print the planner's strategy + each worker assignment.

        Full text — no clipping — because this drives the rest of the
        run. Readers need to see exactly what each worker was asked.
        """
        strategy = str(d.get("strategy", "") or "").strip()
        workers = d.get("workers") or []
        ts_width = 12
        indent_first = "  "
        indent_cont = " " * (ts_width + len(indent_first) + 3)
        header = self._c(
            _BOLD + _CYAN,
            f"E< planner done  n_workers_planned={len(workers)}",
        )
        lines = [f"{ts_col}{indent_first}{header}"]
        if strategy:
            for ln in strategy.splitlines() or [strategy]:
                lines.append(f"{indent_cont}{self._c(_DIM, '~ ' + ln)}")
        for w in workers:
            slot = w.get("slot", "?")
            sub = str(w.get("sub_question", "") or "").strip()
            rat = str(w.get("rationale", "") or "").strip()
            crit = str(w.get("success_criteria", "") or "").strip()
            lines.append(
                f"{indent_cont}{self._c(_BOLD + _CYAN, f'→ worker_{slot}:')}"
            )
            if sub:
                lines.append(f"{indent_cont}    {self._c(_CYAN, 'Q: ' + sub)}")
            if rat:
                lines.append(f"{indent_cont}    {self._c(_DIM, 'why: ' + rat)}")
            if crit:
                lines.append(
                    f"{indent_cont}    {self._c(_DIM, 'done when: ' + crit)}"
                )
        return "\n".join(lines)

    def _render_critique(self, d: dict, ts_col: str) -> str:
        """Print the critic's assessment — per-actor scores, failed
        verifications, and cross-actor inconsistencies.

        The critic no longer emits a recommendation (the synthesizer
        makes that call). Successful verifications are also suppressed
        — ``concerns`` lists only FAILED verifications, and empty
        ``concerns`` is the positive signal.
        """
        crit = d.get("critique") or {}
        ts_width = 12
        indent_first = "  "
        indent_cont = " " * (ts_width + len(indent_first) + 3)
        header = self._c(_BOLD + _MAGENTA, "E> critique")
        lines = [f"{ts_col}{indent_first}{header}"]

        per_actor = crit.get("per_actor") or []
        for row in per_actor:
            idx = row.get("index", "?")
            score = row.get("score", "?")
            answer = str(row.get("answer", "") or "").strip()
            strengths = str(row.get("strengths", "") or "").strip()
            concerns = str(row.get("concerns", "") or "").strip()
            head = self._c(_MAGENTA, f"actor_{idx}  score={score}")
            lines.append(f"{indent_cont}{head}")
            # Inline the actor's answer under the score so a reader
            # can see, in one scan, WHAT each actor said AND how the
            # critic judged it. Clipped on stderr; TextFileSink shows
            # it in full (no clip budget there).
            if answer:
                answer_lines = answer.splitlines() or [answer]
                if len(answer_lines) == 1:
                    shown = self._clip(answer_lines[0], 200)
                    lines.append(f"{indent_cont}  {self._c(_WHITE, f'A: {shown}')}")
                else:
                    lines.append(f"{indent_cont}  {self._c(_WHITE, 'A:')}")
                    for ln in answer_lines:
                        lines.append(
                            f"{indent_cont}    {self._c(_WHITE, self._clip(ln, 200))}"
                        )
            if strengths:
                for ln in strengths.splitlines() or [strengths]:
                    lines.append(f"{indent_cont}  {self._c(_GREEN, '+ ' + ln)}")
            if concerns:
                for ln in concerns.splitlines() or [concerns]:
                    lines.append(f"{indent_cont}  {self._c(_YELLOW, '- ' + ln)}")

        inconsistencies = crit.get("inconsistencies") or []
        if inconsistencies:
            lines.append(f"{indent_cont}{self._c(_YELLOW, 'inconsistencies:')}")
            for inc in inconsistencies:
                for ln in str(inc).splitlines() or [str(inc)]:
                    lines.append(f"{indent_cont}  {self._c(_YELLOW, '! ' + ln)}")

        return "\n".join(lines)

    def _render_synthesis(self, d: dict, ts_col: str) -> str:
        """Print the synthesizer's final answer + one-line reasoning."""
        reasoning = str(d.get("reasoning", "") or "").strip()
        ans = self._clip(d.get("answer_preview", ""), 200)

        ts_width = 12
        indent_first = "  "
        indent_cont = " " * (ts_width + len(indent_first) + 3)

        header = self._c(_BOLD + _GREEN, "E> synthesis EMIT")
        lines = [f"{ts_col}{indent_first}{header}"]
        if reasoning:
            for ln in reasoning.splitlines() or [reasoning]:
                lines.append(f"{indent_cont}{self._c(_DIM, '~ ' + ln)}")
        if ans:
            lines.append(f"{indent_cont}{self._c(_WHITE, f'A: {ans}')}")
        return "\n".join(lines)

    def _render_cost_summary(self, d: dict, ts_col: str) -> str:
        """Roll-up of actors + aux token/cost totals for the ensemble turn."""
        total = d.get("total") or {}
        actors = d.get("actors") or {}
        aux = d.get("aux") or {}
        ts_width = 12
        indent_first = "  "
        indent_cont = " " * (ts_width + len(indent_first) + 3)
        t_cost = float(total.get("total_cost", 0.0) or 0.0)
        t_tok = int(total.get("total_tokens", 0) or 0)
        t_calls = int(total.get("calls", 0) or 0)
        a_cost = float(actors.get("total_cost", 0.0) or 0.0)
        a_tok = int(actors.get("total_tokens", 0) or 0)
        x_cost = float(aux.get("total_cost", 0.0) or 0.0)
        x_tok = int(aux.get("total_tokens", 0) or 0)
        header = self._c(
            _BOLD + _YELLOW,
            f"=  ensemble cost  {t_calls} calls * {t_tok:,} tok * ${t_cost:.4f}",
        )
        det = self._c(
            _DIM,
            f"actors: {a_tok:,} tok / ${a_cost:.4f}    "
            f"aux: {x_tok:,} tok / ${x_cost:.4f}",
        )
        return f"{ts_col}{indent_first}{header}\n{indent_cont}{det}"

    # ── Question renderer (overridden in TextFileSink) ─────────────

    def _render_question(self, d: dict, ts_col: str) -> str:
        """One-line question on stderr — clipped to fit the terminal."""
        q = self._clip(d.get("question", ""), 140)
        return f"{ts_col}  {self._c(_BOLD, 'Q:')} {self._c(_WHITE, q)}"

    # ── Projection renderers (overridden in TextFileSink) ──────────

    def _render_projection(self, d: dict, ts_col: str) -> str | None:
        """Compact one-liner for stderr — totals only.

        TextFileSink overrides this to dump the full projection text.
        """
        round_n = d.get("round", 0)
        chars = int(d.get("projection_chars", 0) or 0)
        win_rounds = int(d.get("window_rounds", 0) or 0)
        win_chars = int(d.get("window_chars", 0) or 0)
        msgs = int(d.get("prompt_messages", 0) or 0)
        totals = d.get("totals") or {}
        # Drop zero buckets to keep the line readable.
        compact = {k: v for k, v in totals.items() if v}
        tstr = " ".join(f"{k}={v}" for k, v in compact.items()) or "(empty)"
        body = (
            f"^  state r{round_n}  proj={chars}c  "
            f"win={win_rounds}r/{win_chars}c  msgs={msgs}  | {tstr}"
        )
        return f"{ts_col}  {self._c(_DIM + _MAGENTA, body)}"

    def _render_projection_delta(self, d: dict, ts_col: str) -> str | None:
        """Compact diff summary for stderr."""
        round_n = d.get("round", 0)
        added = int(d.get("added_count", 0) or 0)
        removed = int(d.get("removed_count", 0) or 0)
        return f"{ts_col}  {self._c(_DIM + _MAGENTA, f'^  delta r{round_n}  +{added} -{removed}')}"

    # ── Per-category renderers ─────────────────────────────────────

    def _render_tool_call(self, d: dict, ts_col: str) -> str:
        tool = d.get("tool", "?")
        caller = d.get("caller", "")
        n = self._next_tool_n()
        tag = (
            f" {self._c(_DIM, '[' + caller + ']')}"
            if caller and caller != "sundae"
            else ""
        )
        args = self._fmt_args(d.get("args") or {})
        counter = self._c(_DIM, f"[#{n}]")
        call = self._c(_CYAN, f">  {tool}({args})")
        return f"{ts_col}  {call}  {counter}{tag}"

    def _render_tool_result(self, d: dict, ts_col: str) -> str:
        """Render a tool result: short headline + condensed body beneath."""
        tool = d.get("tool", "?")
        ok = bool(d.get("success", False))
        icon = "ok" if ok else "FAIL"
        output = d.get("output", "") or ""
        summary, body = self._summarize_result(output, ok)
        if ok and tool in self._SUPPRESS_BODY_TOOLS:
            body = []
        color = _GREEN if ok else _RED

        ts_width = 12
        indent_first = "  "
        indent_cont = " " * (ts_width + len(indent_first) + 3)

        caller = d.get("caller", "")
        tag = (
            f" {self._c(_DIM, '[' + caller + ']')}"
            if caller and caller != "sundae"
            else ""
        )
        headline = self._c(color, f"<  {tool} {icon}  {summary}") + tag
        lines = [f"{ts_col}{indent_first}{headline}"]
        for line in body:
            lines.append(f"{indent_cont}{self._c(_DIM, line)}")
        return "\n".join(lines)

    def _render_thought(self, d: dict, ts_col: str) -> str:
        """Render the model's mid-turn reasoning verbatim across lines."""
        text = str(d.get("text", ""))
        if not text.strip():
            return ""
        lines = text.splitlines() or [text]
        while lines and not lines[-1].strip():
            lines.pop()

        ts_width = 12
        indent_first = "  "
        indent_cont = " " * (ts_width + len(indent_first) + 3)

        out = [f"{ts_col}{indent_first}{self._c(_DIM + _WHITE, '.. ' + lines[0])}"]
        for line in lines[1:]:
            body = self._c(_DIM + _WHITE, line) if line.strip() else ""
            out.append(f"{indent_cont}{body}")
        return "\n".join(out)

    # ── Helpers ────────────────────────────────────────────────────

    def _c(self, code: str, s: str) -> str:
        return f"{code}{s}{_RESET}" if self.color else s

    @staticmethod
    def _clip(s: Any, n: int) -> str:
        s = "" if s is None else str(s)
        s = s.strip()
        return s[: n - 1] + "…" if len(s) > n else s

    @staticmethod
    def _collapse(s: str, n: int) -> str:
        if not s:
            return ""
        flat = re.sub(r"\s+", " ", s).strip()
        return flat[: n - 1] + "…" if len(flat) > n else flat

    @staticmethod
    def _fmt_generic(d: dict) -> str:
        return " ".join(f"{k}={StderrSink._collapse(str(v), 60)}" for k, v in d.items())

    @staticmethod
    def _fmt_args(args: dict, *, total: int = 240) -> str:
        parts = []
        for k, v in args.items():
            if isinstance(k, str) and k.startswith("_"):
                continue
            if isinstance(v, str):
                sv = StderrSink._fmt_str_arg(k, v)
            else:
                try:
                    sv = json.dumps(v, default=str, ensure_ascii=False)
                except Exception:  # noqa: BLE001
                    sv = repr(v)
                sv = sv.replace("\n", "\\n")
                if len(sv) > 60:
                    sv = sv[:58] + "…"
            parts.append(f"{k}={sv}")
        body = ", ".join(parts)
        if len(body) > total:
            body = body[: total - 1] + "…"
        return body

    @staticmethod
    def _fmt_str_arg(key: str, value: str) -> str:
        flat = value.replace("\n", "\\n")
        is_urlish = key == "url" or flat.startswith(("http://", "https://"))
        max_len = 140 if is_urlish else 120
        if len(flat) <= max_len:
            return json.dumps(flat, ensure_ascii=False)
        if is_urlish:
            head = 28
            tail = max_len - head - 1
            if tail < 10:
                tail = 10
            shown = flat[:head] + "…" + flat[-tail:]
        else:
            shown = flat[: max_len - 1] + "…"
        return '"' + shown + '"'

    # ── Result summarization ───────────────────────────────────────

    @staticmethod
    def _summarize_result(output: str, ok: bool) -> tuple[str, list[str]]:
        if not output:
            return "(empty)", []

        first = ""
        for line in output.splitlines():
            if line.strip():
                first = line.strip()
                break

        low = first.lower()
        if low.startswith(("error:", "rejected:", "refused:")):
            return first[:200], StderrSink._body_lines(output, skip_first=True)

        # subprocess wrapper (python_exec / bash_exec / extractor)
        m = re.match(r"\[([^\]]+)\]\s*exit=(\d+)\s+duration=([\d.]+)s", first)
        if m:
            hdr = f"exit={m.group(2)} ({m.group(3)}s)"
            stripped = re.sub(
                r"^\[[^\]]+\]\s*exit=\d+\s+duration=[\d.]+s\s*cwd=\S+\s*", "", output
            )
            return hdr, StderrSink._body_lines(stripped)

        if len(output.strip()) <= 180 and "\n" not in output.strip():
            return output.strip(), []

        if first.startswith("{") or first.startswith("["):
            try:
                obj = json.loads(output)
                return (
                    StderrSink._json_headline(obj, output),
                    StderrSink._body_lines(json.dumps(obj, indent=1, default=str)),
                )
            except (json.JSONDecodeError, ValueError):
                pass

        m = re.match(r"(\d+)\s+results?\b", first)
        if m:
            return first, StderrSink._body_lines(output, skip_first=True)

        m = re.match(r"(\d+)\s+regex match", first)
        if m:
            return first, StderrSink._body_lines(output, skip_first=True)

        # read_url / fetch_js: first line "URL: …", second "Bytes: N",
        # then a blank line, then content. Pull both from the prefix.
        m = re.search(
            r"^URL:\s*(\S+)\s*\n\s*Bytes:\s*(\d+)",
            output,
            re.MULTILINE,
        )
        if m:
            summary = f"{int(m.group(2)):,} bytes from {m.group(1)[-60:]}"
            body_text = output[m.end():].lstrip("\n")
            return summary, StderrSink._body_lines(body_text)

        summary = StderrSink._collapse(first, 180) if ok else first[:180]
        return summary, StderrSink._body_lines(output, skip_first=True)

    @staticmethod
    def _json_headline(obj: Any, output: str) -> str:
        if isinstance(obj, dict):
            path = obj.get("path")
            if path:
                bits = [path]
                if obj.get("cached"):
                    bits.append("(cached)")
                if "bytes" in obj:
                    bits.append(f"{obj['bytes']:,}B")
                auto = obj.get("auto_extracted") or []
                if auto:
                    names = ", ".join(x.get("extractor", "?") for x in auto)
                    bits.append(f"auto->{names}")
                return " ".join(bits)
            if "extractor" in obj and "total" in obj:
                s = obj.get("success", 0)
                e = obj.get("error", 0)
                return f"{obj['extractor']}: {s}/{obj['total']} ok, {e} err"
        elif isinstance(obj, list):
            return f"list * {len(obj)} items * {len(output):,}B"
        return f"json ({len(output):,} bytes)"

    @classmethod
    def _body_lines(cls, text: str, *, skip_first: bool = False) -> list[str]:
        out: list[str] = []
        running = 0
        skipped = not skip_first
        for raw in text.splitlines():
            line = raw.rstrip()
            if not line.strip():
                if out and len(out) < cls._BODY_MAX_LINES and running < cls._BODY_TOTAL_MAX:
                    out.append("")
                continue
            if not skipped:
                skipped = True
                continue
            if len(line) > cls._BODY_LINE_MAX:
                line = line[: cls._BODY_LINE_MAX - 1] + "…"
            out.append(line)
            running += len(line)
            if len(out) >= cls._BODY_MAX_LINES or running >= cls._BODY_TOTAL_MAX:
                out.append(f"... ({cls._BODY_MAX_LINES}+ more lines truncated)")
                break
        while out and not out[-1].strip():
            out.pop()
        return out


class TextFileSink(StderrSink):
    """Plain-text copy of the event stream — no color, no truncation.

    Written to disk alongside the JSONL sink so you can eyeball a run
    without pulling it into a viewer. Tool results and thoughts are
    kept verbatim; args are rendered in full. ASCII-only, no emoji.
    """

    # No caps — this is the "everything" log.
    _BODY_MAX_LINES = 10_000
    _BODY_LINE_MAX = 100_000
    _BODY_TOTAL_MAX = 10_000_000

    def __init__(self, path: "str | Any", *, buffering: int = 1) -> None:
        super().__init__(color=False)
        from pathlib import Path

        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Line-buffered (buffering=1) so tail -f works in real time.
        self._file = open(self._path, "a", buffering=buffering)

    # Override arg formatter: no length caps.
    @staticmethod
    def _fmt_args(args: dict, *, total: int = 1_000_000) -> str:
        parts = []
        for k, v in args.items():
            if isinstance(k, str) and k.startswith("_"):
                continue
            if isinstance(v, str):
                sv = json.dumps(v, ensure_ascii=False)
            else:
                try:
                    sv = json.dumps(v, default=str, ensure_ascii=False)
                except Exception:  # noqa: BLE001
                    sv = repr(v)
            parts.append(f"{k}={sv}")
        return ", ".join(parts)

    def handle(self, event: Event) -> None:
        try:
            line = self._render(event.category, event.data or {}, event.timestamp)
        except Exception:  # noqa: BLE001
            return
        if line is None:
            return
        try:
            self._file.write(line + "\n")
        except Exception:  # noqa: BLE001
            pass

    def flush(self) -> None:
        try:
            self._file.flush()
            self._file.close()
        except Exception:  # noqa: BLE001
            pass

    # ── Full-question dump ─────────────────────────────────────────

    def _render_question(self, d: dict, ts_col: str) -> str:
        """Dump the full question verbatim across lines on disk."""
        text = str(d.get("question", ""))
        if not text.strip():
            return ""
        lines = text.splitlines() or [text]
        while lines and not lines[-1].strip():
            lines.pop()

        ts_width = 12
        indent_first = "  "
        indent_cont = " " * (ts_width + len(indent_first) + 3)

        out = [f"{ts_col}{indent_first}Q: {lines[0]}"]
        for line in lines[1:]:
            out.append(f"{indent_cont}{line}")
        return "\n".join(out)

    # ── Verbose projection dump ────────────────────────────────────

    def _render_projection(self, d: dict, ts_col: str) -> str | None:
        """Dump the full projection text under a one-line header.

        On disk, context space is cheap and the projection is the
        single most useful artifact for understanding why the LLM
        decided what it did on a given turn.
        """
        header = super()._render_projection(d, ts_col) or ""
        proj = str(d.get("projection") or "").rstrip()
        if not proj:
            return header or None
        ts_width = 12
        indent = " " * (ts_width + 2 + 3)
        body = "\n".join(indent + ln for ln in proj.splitlines())
        return f"{header}\n{body}"

    def _render_projection_delta(self, d: dict, ts_col: str) -> str | None:
        """Show the actual added/removed lines on disk."""
        header = super()._render_projection_delta(d, ts_col) or ""
        added = d.get("added") or []
        removed = d.get("removed") or []
        if not added and not removed:
            return header or None
        ts_width = 12
        indent = " " * (ts_width + 2 + 3)
        parts: list[str] = [header]
        for ln in removed:
            parts.append(f"{indent}- {ln}")
        for ln in added:
            parts.append(f"{indent}+ {ln}")
        return "\n".join(parts)
