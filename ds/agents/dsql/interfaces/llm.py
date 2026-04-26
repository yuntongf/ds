from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Callable

from ..cost import CostTracker

DEFAULT_MODEL = "openai/gpt-4o-mini"
UNKNOWN = "UNKNOWN"


def is_unknown(text: str) -> bool:
    stripped = text.strip().upper()
    return (
        stripped == UNKNOWN
        or stripped.startswith(f"{UNKNOWN}.")
        or stripped.startswith(f"{UNKNOWN}:")
    )


_NOISY_LOGGERS = (
    "LiteLLM",
    "LiteLLM Router",
    "LiteLLM Proxy",
    "LiteLLM Caching",
    "litellm",
    "litellm.router",
    "litellm.utils",
    "litellm.llms",
    "httpx",
    "httpcore",
    "openai",
    "anthropic",
)


def _quiet_litellm() -> None:
    try:
        import litellm

        litellm.suppress_debug_info = True
        litellm.set_verbose = False
        for attr in ("telemetry", "_logging_turn_off"):
            if hasattr(litellm, attr):
                try:
                    setattr(litellm, attr, False)
                except Exception:  # noqa: BLE001
                    pass
    except Exception:  # noqa: BLE001
        pass
    for name in _NOISY_LOGGERS:
        logger = logging.getLogger(name)
        logger.setLevel(logging.WARNING)
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
        logger.propagate = False


_quiet_litellm()


class LLMInterface(ABC):
    @abstractmethod
    def ask(
        self, question: str, documents: list[str], *, caller: str = "dsql"
    ) -> str: ...

    @abstractmethod
    def generate(self, prompt: str, *, caller: str = "dsql") -> str: ...

    @abstractmethod
    def judge(self, claim: str, evidence: str, *, caller: str = "dsql") -> str: ...


_ROLE_ENV: dict[str, str] = {
    "code_gen": "DSQL_CODE_GEN_MODEL",
    "semantic": "DSQL_SEMANTIC_MODEL",
}


def resolve_model(spec: str | None = None, role: str | None = None) -> str:
    """Resolve the model id for a given role.

    Priority (first non-empty wins):
      1. Explicit `spec` argument
      2. Role-specific env var (`DSQL_CODE_GEN_MODEL` for `role="code_gen"`,
         `DSQL_SEMANTIC_MODEL` for `role="semantic"`)
      3. `DSQL_MODEL` (shared default for both roles)
      4. `SUNDAE_MODEL`
      5. `DEFAULT_MODEL` constant

    If `OPENROUTER_API_KEY` is set, EVERY resolved model is routed through
    OpenRouter (prefixed `openrouter/`) unless it's already `openrouter/`-
    prefixed. This is unconditional: vendor-prefixed (`openai/gpt-4o-mini`),
    bare (`gpt-4o-mini`), and provider-qualified (`anthropic/claude-...`)
    ids all become `openrouter/...`. Direct-provider routing requires
    unsetting `OPENROUTER_API_KEY`.
    """
    role_env = _ROLE_ENV.get(role or "", "")
    role_value = os.environ.get(role_env) if role_env else None
    base = (
        spec
        or role_value
        or os.environ.get("DSQL_MODEL")
        or os.environ.get("SUNDAE_MODEL")
        or DEFAULT_MODEL
    )
    if base.startswith("openrouter/"):
        return base
    if os.environ.get("OPENROUTER_API_KEY"):
        return f"openrouter/{base}"
    return base


class LiteLLMClient(LLMInterface):
    def __init__(
        self,
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        cost_tracker: CostTracker | None = None,
        on_call: Callable[[dict], None] | None = None,
    ) -> None:
        self.model = resolve_model(model)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.cost_tracker = cost_tracker
        self.on_call = on_call
        self._completion: Any = None

    def _ensure_completion(self) -> None:
        if self._completion is None:
            import litellm

            _quiet_litellm()
            self._completion = litellm.completion

    def _chat(
        self,
        system: str,
        user: str,
        caller: str,
        max_tokens: int | None = None,
    ) -> str:
        self._ensure_completion()
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if self.model.startswith("openrouter/"):
            kwargs["extra_body"] = {"usage": {"include": True}}
        resp = self._completion(**kwargs)
        if self.cost_tracker is not None:
            info = self.cost_tracker.record(resp, self.model, caller=caller)
            if self.on_call is not None:
                self.on_call(info)
        return resp.choices[0].message.content or ""

    def ask(self, question: str, documents: list[str], *, caller: str = "dsql") -> str:
        if not documents:
            return UNKNOWN
        enumerated = "\n\n".join(
            f"[DOC {i + 1}]\n{doc}" for i, doc in enumerate(documents)
        )
        count = len(documents)
        system = (
            f"Answer the QUESTION using ONLY the {count} DOCUMENT(S) below.\n\n"
            "RULES\n"
            "- Be terse. Give just the value or phrase the document supports. "
            "No preamble, no hedging, no meta-commentary.\n"
            "- SCAN THE WHOLE DOCUMENT. The answer may appear in a heading, "
            "list item, caption, table, sidebar, or inline prose — not always "
            "in the opening paragraphs.\n"
            f"- If the document genuinely does not support an answer, reply "
            f"with EXACTLY '{UNKNOWN}' and nothing else.\n"
            "- NEVER invent values, guess, or draw on outside knowledge.\n"
            "- If the answer is a SET or LIST of values, return a valid JSON "
            'array of strings, e.g. ["value one", "value two"]. The caller '
            "parses this shape and binds a list; return a single scalar "
            "otherwise.\n\n"
            "SELF-CHECK BEFORE REPLYING\n"
            "1. Is the value I am about to report supported by the document? "
            f"If not, reply '{UNKNOWN}'.\n"
            "2. Am I drawing on outside knowledge because the document was "
            f"silent? If yes, reply '{UNKNOWN}'."
        )
        user = f"DOCUMENTS:\n{enumerated}\n\nQUESTION: {question}"
        return self._chat(system, user, caller=caller, max_tokens=1024).strip()

    def generate(self, prompt: str, *, caller: str = "dsql") -> str:
        return self._chat("", prompt, caller=caller)

    def judge(self, claim: str, evidence: str, *, caller: str = "dsql") -> str:
        system = (
            "Judge whether the CLAIM is supported by the EVIDENCE. "
            "Reply with exactly one word: 'supported' or 'not supported', "
            "followed by a one-sentence reason. "
            "If the EVIDENCE is insufficient, reply 'not supported'."
        )
        user = f"CLAIM: {claim}\n\nEVIDENCE:\n{evidence}"
        return self._chat(system, user, caller=caller, max_tokens=256).strip()


class CallableLLM(LLMInterface):
    def __init__(
        self,
        ask_fn: Callable[[str, list[str]], str],
        generate_fn: Callable[[str], str],
        judge_fn: Callable[[str, str], str],
    ) -> None:
        self._ask = ask_fn
        self._generate = generate_fn
        self._judge = judge_fn

    def ask(self, question: str, documents: list[str], *, caller: str = "dsql") -> str:
        del caller
        return self._ask(question, documents)

    def generate(self, prompt: str, *, caller: str = "dsql") -> str:
        del caller
        return self._generate(prompt)

    def judge(self, claim: str, evidence: str, *, caller: str = "dsql") -> str:
        del caller
        return self._judge(claim, evidence)
