"""Sundae core infrastructure — ported from friday.

Exposes the agentic loop, tool registry, event bus, and cost tracker.
"""

from ds.agents.sundae.core.tool import Tool, ToolRegistry, ToolResult, tool, registry
from ds.agents.sundae.core.eventbus import Event, Sink, EventBus, FileSink, bus
from ds.agents.sundae.core.sinks import StderrSink
from ds.agents.sundae.core.cost import CostTracker

__all__ = [
    "Tool",
    "ToolRegistry",
    "ToolResult",
    "tool",
    "registry",
    "Event",
    "Sink",
    "EventBus",
    "FileSink",
    "StderrSink",
    "bus",
    "CostTracker",
]
