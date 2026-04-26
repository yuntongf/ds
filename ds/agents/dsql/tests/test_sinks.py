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
    assert text.startswith("    [scope d=2 s1]")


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


def test_format_result_includes_multiline_summary():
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
    assert "[ok]" in text
    assert "https://a.test" in text
    assert "snippet here" in text


def test_format_result_renders_warn_when_success_with_warning():
    """A `result` event with success=True AND a non-empty `warning`
    should render `[warn]` (not `[ok]`) and surface the warning text
    inline so the LLM sees it in EXECUTION SO FAR."""
    text = format_event(
        LogEvent(
            kind="result",
            depth=0,
            data={
                "success": True,
                "summary": "fetch warning for https://x.test: Website Not Supported",
                "error": "",
                "warning": "fetch warning for https://x.test: Website Not Supported",
            },
        )
    )
    assert "[warn]" in text
    assert "[ok]" not in text
    assert "[FAIL]" not in text
    assert "Website Not Supported" in text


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
