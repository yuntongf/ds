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

    @abstractmethod
    def return_judge(
        self,
        goal: str,
        answer: str,
        evidence: str,
        *,
        caller: str = "dsql",
    ) -> str:
        """Specialized judge for the implicit return-check.

        Distinct from `judge` because the framing is different: the
        return-judge always sees a (goal, answer) pair plus structured
        evidence blocks (`=== SOURCE PASSAGES ===` for the verbatim
        excerpts an upstream `sem_extract` committed to, and
        `=== CODE PIPELINE ===` for the sequence of DSQL operations
        that produced the value). The system prompt teaches the model
        how to weigh both blocks together. Reply shape stays binary —
        `'supported' / 'not supported' + one-sentence reason` — so the
        downstream parser is unchanged.
        """
        ...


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

    Conversely, when `OPENROUTER_API_KEY` is NOT set but a configured
    model id still carries an `openrouter/` prefix (e.g. a stale
    `DSQL_MODEL=openrouter/openai/gpt-4o-mini` from a previous run),
    the prefix is stripped so litellm routes through the inner provider
    directly — `openrouter/openai/gpt-4o-mini` → `openai/gpt-4o-mini`.
    This makes the openrouter→direct-provider transition work without
    re-editing every env var.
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
    has_openrouter_key = bool(os.environ.get("OPENROUTER_API_KEY"))
    if base.startswith("openrouter/"):
        if has_openrouter_key:
            return base
        return base[len("openrouter/"):]
    if has_openrouter_key:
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
            "OUTPUT FORMAT (mandatory JSON)\n"
            "Single answer:\n"
            '  {"answer": "<the answer>", "excerpt": "<verbatim quote from '
            'the document that supports the answer>"}\n'
            "Set / list answer:\n"
            '  [{"answer": "...", "excerpt": "..."}, '
            '{"answer": "...", "excerpt": "..."}]\n'
            "No-answer:\n"
            f'  {{"answer": "{UNKNOWN}", "excerpt": ""}}\n\n'
            "RULES\n"
            "- The `excerpt` MUST be a literal substring copied verbatim "
            "from the document. Do not paraphrase, summarize, or correct "
            "typos. Whitespace is normalized for verification, but the "
            "wording must match what's on the page.\n"
            "- Keep the excerpt focused: the smallest span that supports "
            "the answer (typically a sentence or two; cap around 1500 chars).\n"
            "- Be terse on the `answer` field. Just the value the document "
            "supports — no preamble, no hedging.\n"
            "- SCAN THE WHOLE DOCUMENT. The answer may appear in a heading, "
            "list item, caption, table, sidebar, or inline prose — not always "
            "in the opening paragraphs.\n"
            f"- If the document genuinely does not support an answer, reply "
            f'with `{{"answer": "{UNKNOWN}", "excerpt": ""}}` and nothing '
            f"else.\n"
            "- NEVER invent values, guess, or draw on outside knowledge. "
            "If you cannot quote the document for it, do not answer it.\n\n"
            "SELF-CHECK BEFORE REPLYING\n"
            "1. Is the value I am about to report supported by the document? "
            f'If not, reply with answer="{UNKNOWN}", excerpt="".\n'
            "2. Am I drawing on outside knowledge because the document was "
            f'silent? If yes, reply with answer="{UNKNOWN}", excerpt="".\n'
            "3. Did I copy the excerpt VERBATIM from the document — not a "
            "paraphrase or a clean-up? If not, fix it before replying."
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

    def return_judge(
        self,
        goal: str,
        answer: str,
        evidence: str,
        *,
        caller: str = "dsql",
    ) -> str:
        system = (
            "Decide whether the ANSWER satisfies the GOAL, using the "
            "EVIDENCE provided. Reply with a SINGLE LINE in the form "
            "`<verdict>: <reason>` where <verdict> is either "
            "`supported` or `not supported` and <reason> is a "
            "one-sentence justification on the SAME line, immediately "
            "after the colon. Do not put the reason on a new line. If "
            "the EVIDENCE is insufficient, reply `not supported`.\n\n"
            "When the verdict is `not supported`, make the reason "
            "ACTIONABLE: name what is wrong (e.g. the pipeline "
            "searched for a different thing, the extraction targeted "
            "the wrong field, the operation is off-goal) and, where "
            "relevant, what would be needed (a more specific search, "
            "a different source, a re-extraction).\n\n"
            "EVIDENCE is the CODE PIPELINE — the flat sequence of "
            "DSQL statements in the CURRENT SCOPE that produced the "
            "ANSWER (which queries were searched, which sources were "
            "fetched, which questions were asked of `sem_extract`, "
            "which subroutines were dispatched via `sub`). Read it as "
            "the PROCEDURAL trace and check whether the operations "
            "are actually targeted at the GOAL — not a different "
            "question, not a stale search. The pipeline does NOT "
            "include the source passages themselves; you are judging "
            "the procedure, not re-reading the documents.\n\n"
            "TRUST THE SUBROUTINES. ASSUME any value returned by a "
            "`sub \"...\"` call in the pipeline is ACCURATE — that "
            "child scope already had its own return judged on its "
            "own goal. Do NOT second-guess what a sub returned, do "
            "NOT demand evidence for it, and do NOT mark `not "
            "supported` because you can't see inside the sub. Your "
            "ONLY concern is whether the CURRENT SCOPE's pipeline "
            "(its searches, fetches, extractions, sub dispatches, "
            "and final composition) is structured to answer THIS "
            "scope's GOAL.\n\n"
            "Mark `supported` when the CURRENT SCOPE's pipeline is "
            "on-goal and the ANSWER is what that pipeline would "
            "produce. No outside knowledge."
        )
        user = (
            f"GOAL:\n{goal}\n\n"
            f"ANSWER:\n{answer}\n\n"
            f"EVIDENCE:\n{evidence}"
        )
        return self._chat(system, user, caller=caller, max_tokens=256).strip()


class CallableLLM(LLMInterface):
    def __init__(
        self,
        ask_fn: Callable[[str, list[str]], str],
        generate_fn: Callable[[str], str],
        judge_fn: Callable[[str, str], str],
        return_judge_fn: Callable[[str, str, str], str] | None = None,
    ) -> None:
        self._ask = ask_fn
        self._generate = generate_fn
        self._judge = judge_fn
        # Default `return_judge` synthesizes from `judge_fn` by packing
        # (goal, answer) into the legacy CLAIM shape — existing tests
        # that only set `judge_fn` keep working.
        if return_judge_fn is None:
            self._return_judge = self._default_return_judge
        else:
            self._return_judge = return_judge_fn

    def _default_return_judge(self, goal: str, answer: str, evidence: str) -> str:
        return self._judge(f"Q: {goal}\nA: {answer}", evidence)

    def ask(self, question: str, documents: list[str], *, caller: str = "dsql") -> str:
        del caller
        return self._ask(question, documents)

    def generate(self, prompt: str, *, caller: str = "dsql") -> str:
        del caller
        return self._generate(prompt)

    def judge(self, claim: str, evidence: str, *, caller: str = "dsql") -> str:
        del caller
        return self._judge(claim, evidence)

    def return_judge(
        self,
        goal: str,
        answer: str,
        evidence: str,
        *,
        caller: str = "dsql",
    ) -> str:
        del caller
        return self._return_judge(goal, answer, evidence)
