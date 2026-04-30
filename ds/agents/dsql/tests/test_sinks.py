from io import StringIO

from ds.agents.dsql.sinks import (
    FileSink,
    LogEvent,
    MultiSink,
    StreamSink,
    format_event,
)


def test_format_run_start():
    text = format_event(LogEvent(kind="run_start", data={"question": "Who?"}))
    assert text == "[run] Who?"


def test_format_scope_enter_indented():
    text = format_event(
        LogEvent(kind="scope_enter", depth=2, data={"name": "s1", "goal": "g"})
    )
    # Default indent unit is 4 spaces; depth=2 → 8-space prefix.
    assert text.startswith("        [scope d=2 s1]")


def test_format_turn_renders_code_only_no_think_section():
    text = format_event(
        LogEvent(
            kind="turn",
            depth=1,
            data={
                "call_num": 2,
                "max_calls": 10,
                "code": "# reasoning as a comment\n"
                        'a = web_search("x")\n'
                        "return a",
            },
        )
    )
    assert "[turn d=1 call 2/10]" in text
    assert "THINK:" not in text
    assert "CODE:" not in text
    assert "# reasoning as a comment" in text
    assert 'a = web_search("x")' in text
    assert "return a" in text


def test_format_result_is_suppressed_from_terminal_output():
    """Primitive `result` events still emit (so JSON / file sinks and
    test-side `_capture_*` helpers see them) but are suppressed from
    human-readable rendering — the surrounding `[exec]` / `[bind]` lines
    plus `[code_gen_prompt]` are sufficient for terminal debugging."""
    text = format_event(
        LogEvent(
            kind="result",
            depth=0,
            data={
                "success": True,
                "summary": "1 results:\n[0] https://a.test\n    snippet here",
                "error": "",
            },
        )
    )
    assert text == ""


def test_format_code_gen_prompt_is_suppressed_from_terminal_output():
    """The `code_gen_prompt` event is suppressed from terminal rendering
    — the prompt body is too large to scan and clutters the trace. The
    event still emits with both `prompt` (full LLM input) and `dynamic`
    (per-turn view), so JSON / file sinks and tests that inspect
    `sink.events` still see the data; only the human-readable terminal
    skips it."""
    text = format_event(
        LogEvent(
            kind="code_gen_prompt",
            depth=2,
            data={
                "goal": "find the band",
                "prompt": "anything",
                "dynamic": "anything",
            },
        )
    )
    assert text == ""


def test_format_llm_call_is_dimmed_end_to_end():
    """The LLM-call telemetry line is rendered fully dimmed so it sits
    visually below execution events. The body still contains the token
    counts, cost, caller, and model — just wrapped in a single DIM
    paint."""
    from ds.agents.dsql.sinks import DIM, RESET

    text = format_event(
        LogEvent(
            kind="llm_call",
            data={
                "prompt_tokens": 2085,
                "completion_tokens": 105,
                "cost": 0.0068,
                "caller": "code_gen",
                "model": "openrouter/openai/gpt-5.4",
                "call_num": 43,
            },
        ),
        color=True,
    )
    assert text.startswith(DIM)
    assert text.endswith(RESET)
    # Body content all between the single dim wrap.
    assert "[llm] in=2,085 out=105" in text
    assert "$0.0068" in text
    assert "[call #43 code_gen]" in text
    assert "openrouter/openai/gpt-5.4" in text
    # Single ANSI sequence — not nested per-segment colors.
    assert text.count(DIM) == 1
    assert text.count(RESET) == 1


def test_stream_sink_writes_lines():
    buf = StringIO()
    sink = StreamSink(stream=buf)
    sink.emit(LogEvent(kind="run_start", data={"question": "Q"}))
    sink.emit(LogEvent(kind="run_end", data={"answer": "A"}))
    assert buf.getvalue().splitlines() == ["[run] Q", "[done] A"]


def test_multi_sink_fans_out():
    a, b = StringIO(), StringIO()
    sink = MultiSink([StreamSink(a), StreamSink(b)])
    sink.emit(LogEvent(kind="run_start", data={"question": "Q"}))
    assert a.getvalue() == b.getvalue() == "[run] Q\n"


def test_file_sink_appends(tmp_path):
    path = tmp_path / "log.txt"
    sink = FileSink(path)
    sink.emit(LogEvent(kind="run_start", data={"question": "Q"}))
    sink.close()
    assert path.read_text().strip() == "[run] Q"
