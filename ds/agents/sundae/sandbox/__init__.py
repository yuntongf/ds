"""Per-agent sandbox: a scratch filesystem + subprocess runner.

The sandbox is the key capability that lets sundae fetch large files
(xlsx, PDF, HTML archives) into a scratch dir and run code against them
without the raw bytes ever entering the LLM's context — only computed
answers return to the chat.
"""

from ds.agents.sundae.sandbox.sandbox import Sandbox, SandboxExecResult

__all__ = ["Sandbox", "SandboxExecResult"]
