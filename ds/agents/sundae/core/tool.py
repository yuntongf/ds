"""Tool base class, registry, and @tool decorator.

Ported from friday.tool. Dropped friday-specific bits:
- approval config loaded from disk (DATA_DIR / tool_approvals.json)
- auto-install of missing dependencies on ModuleNotFoundError

Kept:
- Tool ABC + OpenAI schema generation
- ToolRegistry with name/path lookup
- @tool decorator with automatic schema inference from type hints
- ToolResult normalization
- Per-tool ``requires_approval`` flag (respected via optional ``_confirm`` kwarg)
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, get_type_hints


@dataclass
class ToolResult:
    """Structured tool result.

    Tools are NOT required to return this — they can return any type.
    The registry normalises all returns to ToolResult internally.
    """

    success: bool
    output: str
    error: str = ""


class Tool(ABC):
    name: str
    description: str
    parameters: dict
    # Category path set by the registry on registration (e.g. "web/search").
    path: str = ""
    # If True, the registry will require user approval before execution.
    requires_approval: bool = False
    # Scope: "main" — main-agent only; "retrieval" — retrieval sub-agents
    # only; "both" — available everywhere. Read via
    # ``ToolRegistry.names_for_scope`` when building the schemas for an
    # agent's tool loop.
    scope: str = "both"

    @abstractmethod
    def execute(self, *args: Any, **kwargs: Any) -> Any:
        ...

    def to_openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._path_to_name: dict[str, str] = {}

    def register(self, tool_instance: Tool, path: str = "") -> None:
        if path:
            tool_instance.path = path
        self._tools[tool_instance.name] = tool_instance
        if tool_instance.path:
            self._path_to_name[tool_instance.path] = tool_instance.name

    def get(self, name: str) -> Tool | None:
        t = self._tools.get(name)
        if t:
            return t
        resolved = self._path_to_name.get(name)
        if resolved:
            return self._tools.get(resolved)
        return None

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def names_for_scope(self, scope: str) -> list[str]:
        """Tools available in a given scope.

        ``scope='main'``: tools whose ``scope`` is ``'main'`` or ``'both'``.
        ``scope='retrieval'``: tools whose ``scope`` is ``'retrieval'`` or ``'both'``.

        Used by the main agent to filter its tool schemas (so it can
        only delegate for retrieval) and by :func:`delegate` to pick
        the default toolset handed to sub-agents.
        """
        if scope not in ("main", "retrieval"):
            raise ValueError(
                f"scope must be 'main' or 'retrieval', got {scope!r}"
            )
        out: list[str] = []
        for name, tool in self._tools.items():
            t_scope = getattr(tool, "scope", "both") or "both"
            if t_scope in ("both", scope):
                out.append(name)
        return out

    def get_schemas(self, names: list[str]) -> list[dict]:
        out = []
        for n in names:
            t = self.get(n)
            if t:
                out.append(t.to_openai_schema())
        return out

    def execute(self, tool_name: str, **kwargs: Any) -> ToolResult:
        """Execute a tool and return a normalised ToolResult.

        Tools with ``requires_approval=True`` must pass an approval check
        via the ``_confirm`` callback before running.
        """
        t = self.get(tool_name)
        if not t:
            return ToolResult(success=False, output="", error=f"Unknown tool: {tool_name}")

        if t.requires_approval:
            confirm_fn = kwargs.get("_confirm")
            visible_args = {k: v for k, v in kwargs.items() if not k.startswith("_")}
            preview = _approval_preview(tool_name, t.description, visible_args)
            if confirm_fn is None:
                return ToolResult(
                    success=False,
                    output="",
                    error=(
                        f"Tool '{tool_name}' requires approval but no confirmation "
                        f"channel is available. Action blocked:\n{preview}"
                    ),
                )
            if not confirm_fn(preview):
                return ToolResult(
                    success=False,
                    output="",
                    error=f"Tool '{tool_name}' was denied by user.",
                )

        try:
            raw = t.execute(**kwargs)
            return _normalise(raw)
        except Exception as e:  # noqa: BLE001
            return ToolResult(success=False, output="", error=f"{type(e).__name__}: {e}")


# Module-level registry singleton — tools register on import.
registry = ToolRegistry()


def _approval_preview(tool_name: str, description: str, args: dict) -> str:
    lines = [f"Tool: {tool_name}", f"Description: {description}", "Arguments:"]
    for k, v in args.items():
        val = str(v)
        if len(val) > 200:
            val = val[:200] + "..."
        lines.append(f"  {k}: {val}")
    return "\n".join(lines)


def _normalise(value: Any) -> ToolResult:
    """Convert an arbitrary tool return value to a ToolResult."""
    if isinstance(value, ToolResult):
        return value
    if value is None:
        return ToolResult(success=True, output="")
    if isinstance(value, str):
        return ToolResult(success=True, output=value)
    if isinstance(value, dict):
        import json
        return ToolResult(success=True, output=json.dumps(value, default=str))
    if isinstance(value, (list, tuple)):
        import json
        return ToolResult(success=True, output=json.dumps(list(value), default=str))
    return ToolResult(success=True, output=str(value))


# ── @tool decorator ─────────────────────────────────────────────────────

_TYPE_MAP: dict[type, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


def _json_type_for(hint: Any) -> str:
    """Map a Python type hint (incl. ``list[str]``/``dict[…]``) to a JSON type."""
    if hint is None:
        return "string"
    if hint in _TYPE_MAP:
        return _TYPE_MAP[hint]
    origin = getattr(hint, "__origin__", None)
    if origin in _TYPE_MAP:
        return _TYPE_MAP[origin]
    return "string"


def _array_item_type(hint: Any) -> str:
    """Extract the element type from ``list[T]``; default to ``"string"``."""
    args = getattr(hint, "__args__", None) or ()
    if args:
        return _json_type_for(args[0])
    return "string"


def _build_parameters(fn: Callable) -> dict:
    """Build an OpenAI-compatible parameter schema from function signature."""
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:  # noqa: BLE001
        hints = {}

    properties: dict[str, dict] = {}
    required: list[str] = []

    for name, param in sig.parameters.items():
        if name in ("self", "cls"):
            continue
        if name.startswith("_"):
            continue
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            continue
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            continue

        prop: dict[str, Any] = {}
        hint = hints.get(name)
        json_type = _json_type_for(hint)
        prop["type"] = json_type
        # OpenAI requires ``items`` on arrays — default to strings since
        # that's the overwhelmingly common case in tool-call args.
        if json_type == "array":
            prop["items"] = {"type": _array_item_type(hint)}

        if param.default is not inspect.Parameter.empty:
            prop["default"] = param.default
        else:
            required.append(name)

        doc_desc = _extract_param_doc(fn, name)
        if doc_desc:
            prop["description"] = doc_desc

        properties[name] = prop

    schema: dict = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def _extract_param_doc(fn: Callable, param_name: str) -> str | None:
    """Try to extract a parameter description from the function docstring."""
    doc = fn.__doc__
    if not doc:
        return None
    for line in doc.split("\n"):
        stripped = line.strip()
        if stripped.startswith(f"{param_name}:") or stripped.startswith(f"{param_name} ("):
            _, _, desc = stripped.partition(":")
            return desc.strip() or None
    return None


def tool(
    description: str,
    name: str | None = None,
    requires_approval: bool = False,
    scope: str = "both",
) -> Callable:
    """Decorator that turns a plain function into a sundae Tool.

    The decorator infers the tool name from the function name, builds
    the OpenAI parameter schema from type hints and defaults, and
    wraps the function in a Tool subclass.

    ``scope`` controls which agent tier gets the tool:
    - ``"main"``       — only the main agent sees it (orchestration,
                          synthesis, compute over already-gathered claims).
    - ``"retrieval"``  — only retrieval sub-agents see it (web I/O:
                          search, fetch, download, URL extraction).
    - ``"both"``       — both tiers see it (default). Use for tools
                          that are useful in either role, e.g.
                          sandbox compute, scratchpad, fact recording.

    Private kwargs (names starting with ``_``) are injected by the
    registry's caller (e.g. ``_sandbox``, ``_state``) and are filtered
    to the subset the function actually declares.
    """
    if scope not in ("main", "retrieval", "both"):
        raise ValueError(
            f"scope must be 'main', 'retrieval', or 'both', got {scope!r}"
        )

    def decorator(fn: Callable) -> type:
        tool_name = name or fn.__name__
        params = _build_parameters(fn)

        fn_params = set(inspect.signature(fn).parameters.keys())
        private_params = {p for p in fn_params if p.startswith("_")}

        def execute(self_inner, **kwargs) -> Any:  # noqa: ARG001
            clean: dict[str, Any] = {}
            for k, v in kwargs.items():
                if k.startswith("_"):
                    if k in private_params:
                        clean[k] = v
                else:
                    clean[k] = v
            return fn(**clean)

        DecoratedTool = type(
            fn.__name__,
            (Tool,),
            {
                "name": tool_name,
                "description": description,
                "parameters": params,
                "execute": execute,
                "requires_approval": requires_approval,
                "scope": scope,
                "_fn": fn,
            },
        )
        return DecoratedTool

    return decorator
