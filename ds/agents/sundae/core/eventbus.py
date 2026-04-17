"""Event bus — structured logging for execution tracing.

Ported from friday.eventbus. ``Event``, ``Sink``, ``EventBus`` are
unchanged. ``FileSink`` writes JSON-lines to any user-chosen path
(the friday version defaulted to a friday-specific LOG_FILE).

A sundae run wires a :class:`StderrSink` (see ``sinks.py``) by default.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Event:
    """A single structured log event."""

    category: str
    data: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now().strftime("%H:%M:%S.%f")[:-3]
    )

    def __str__(self) -> str:
        parts = [f"[{self.timestamp}] {self.category}"]
        for k, v in self.data.items():
            val = str(v)
            if len(val) > 120:
                val = val[:120] + "…"
            parts.append(f"  {k}={val}")
        return " | ".join(parts)


class Sink:
    """Base class for event consumers. Subclass and override ``handle``."""

    def handle(self, event: Event) -> None:
        raise NotImplementedError

    def flush(self) -> None:
        pass


class FileSink(Sink):
    """Appends JSON-lines to a log file. One event per line."""

    def __init__(self, path: str | Path) -> None:
        import json

        self._json = json
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._path.open("a")

    def handle(self, event: Event) -> None:
        line = self._json.dumps(
            {
                "timestamp": event.timestamp,
                "category": event.category,
                "data": event.data,
            }
        )
        self._file.write(line + "\n")

    def flush(self) -> None:
        try:
            self._file.flush()
            self._file.close()
        except Exception:  # noqa: BLE001
            pass


class EventBus:
    """Central event dispatcher. Thread-safe."""

    def __init__(self) -> None:
        self._sinks: list[Sink] = []
        self._lock = threading.Lock()

    def add_sink(self, sink: Sink) -> None:
        with self._lock:
            self._sinks.append(sink)

    def remove_sink(self, sink: Sink) -> None:
        with self._lock:
            self._sinks = [s for s in self._sinks if s is not sink]

    def emit(self, event: Event) -> None:
        """Dispatch an event to all registered sinks. Thread-safe."""
        with self._lock:
            for sink in self._sinks:
                try:
                    sink.handle(event)
                except Exception:  # noqa: BLE001
                    pass  # sinks must not crash the execution layer

    def shutdown(self) -> None:
        with self._lock:
            for sink in self._sinks:
                try:
                    sink.flush()
                except Exception:  # noqa: BLE001
                    pass


bus = EventBus()
