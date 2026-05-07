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


def _format_litellm_error(exc: Exception, model: str, caller: str) -> str:
    """Build a verbose error message from a litellm exception.

    The default `str(exc)` for litellm errors often collapses to
    `APIError: OpenrouterException - ` with the actual provider body
    dropped. This pulls every diagnostic attribute we can find
    (status, provider, response body, headers) so the trace shows
    what actually went wrong instead of an empty wrapper."""
    parts: list[str] = [f"{type(exc).__name__}: {exc}"]
    parts.append(f"caller={caller!r}")
    parts.append(f"model={model!r}")
    for attr in (
        "status_code",
        "llm_provider",
        "message",
    ):
        val = getattr(exc, attr, None)
        if val is not None:
            parts.append(f"{attr}={val!r}")
    body = getattr(exc, "body", None) or getattr(exc, "response", None)
    if body is not None:
        body_text = ""
        for accessor in ("text", "content"):
            v = getattr(body, accessor, None)
            if isinstance(v, (bytes, bytearray)):
                v = v.decode("utf-8", errors="replace")
            if v:
                body_text = str(v)
                break
        if not body_text:
            try:
                body_text = repr(body)
            except Exception:  # noqa: BLE001
                body_text = "<unrepresentable>"
        parts.append(f"response_body={body_text[:2000]!r}")
    headers = getattr(exc, "headers", None) or getattr(exc, "response_headers", None)
    if headers:
        try:
            parts.append(f"response_headers={dict(headers)!r}")
        except Exception:  # noqa: BLE001
            pass
    return " | ".join(parts)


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
        return base[len("openrouter/") :]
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
        try:
            resp = self._completion(**kwargs)
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(_format_litellm_error(e, self.model, caller)) from e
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
            "Set / list answer (multiple items):\n"
            '  [{"answer": "<item 1>", "excerpt": "<quote backing item 1>"}, '
            '{"answer": "<item 2>", "excerpt": "<quote backing item 2>"}]\n'
            "No-answer:\n"
            f'  {{"answer": "{UNKNOWN}", "excerpt": ""}}\n\n'
            "OUTER-SHAPE RULES (read carefully)\n"
            "- If the question asks for ONE item: emit ONE object — "
            '`{"answer": ..., "excerpt": ...}`.\n'
            "- If the question asks for MULTIPLE items (a list, set, "
            "the top N, the two X's, etc.): emit a JSON ARRAY at the "
            "TOP LEVEL, with one object per item. Each item gets its "
            "own answer AND its own excerpt.\n"
            "- DO NOT pack a list of items INTO the `answer` field of "
            "a single object. The `answer` field is always a single "
            "scalar value (a name, number, string), NEVER a "
            "stringified list of {answer, excerpt} objects. If you "
            "have multiple items, the LIST shape is the array "
            "wrapper — not a string inside `answer`.\n\n"
            "FIELD RULES\n"
            "- The `excerpt` MUST be a literal substring copied verbatim "
            "from the document. Do not paraphrase, summarize, or correct "
            "typos. Whitespace is normalized for verification, but the "
            "wording must match what's on the page.\n"
            "- Keep each excerpt focused: the smallest span that "
            "supports its answer (typically a sentence or two; cap "
            "around 1500 chars).\n"
            "- Be terse on each `answer`. Just the value the document "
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
            "1. If I have multiple items, is my OUTER shape an ARRAY "
            "of objects (not a single object whose `answer` is a "
            "stringified list)? If wrong, fix it.\n"
            "2. Is the value I am about to report supported by the document? "
            f'If not, reply with answer="{UNKNOWN}", excerpt="".\n'
            "3. Am I drawing on outside knowledge because the document was "
            f'silent? If yes, reply with answer="{UNKNOWN}", excerpt="".\n'
            "4. Did I copy the excerpt VERBATIM from the document — not a "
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
            "Decide whether the ANSWER satisfies the GOAL in its entirety, using the "
            "EVIDENCE provided. "
            "Note: if there's a source specified in the question, it is merely a"
            "RECOMMENDATION and NOT a requirement."
            "Reply with a SINGLE LINE in the form "
            "`<verdict>: <reason>` where <verdict> is either "
            "`supported` or `not supported` and <reason> is a "
            "one-sentence justification, immediately "
            "after the colon.\n\n"
            """
            STEP 1 — TYPE CHECK (hard gate).

            First, identify the EXPECTED ANSWER TYPE from the question.
            If the expected type and actual type don't match — for
            example, the question asks for a UNIVERSITY but the answer is a CITY,
            or asks for a LIST OF 5 but the answer is a single value, or asks for
            a NUMBER but the answer is a name — reply `not supported` immediately
            with reason "type mismatch: question expects <X>, answer is <Y>". Do
            not proceed to step 2.

            """
            """
            STEP 2 SANITY CHECK
            You should also sanity-check value ranges
            against the field name using your common sense knowledge about the
            field name.
            """
            "STEP 3 -- EVIDENCE CHECK (hard gate)"
            "Check if the EVIDENCE FULLY supports the answer to the question"
            "the EVIDENCE is insufficient, reply `not supported`.\n\n"
            "When the verdict is `not supported`, make the reason "
            "ACTIONABLE: name what is wrong (e.g. the pipeline "
            "searched for a different thing, the extraction targeted "
            "the wrong field, the operation is off-goal) and, where "
            "relevant, what would be needed (a more specific search, "
            "a different source, a re-extraction).\n\n"
            "EVIDENCE has up to two blocks:\n"
            "  - `=== SCOPE CODE (every successful line) ===` — the "
            "flat sequence of EVERY DSQL line the current scope "
            "executed successfully (not just the lines that fed the "
            "returned variable). Includes web_searches, fetches, "
            "sem_extracts, subroutine dispatches, list compositions, "
            "and the final return. Read it as the PROCEDURAL trace "
            "of the whole scope and check whether the work is "
            "actually targeted at the GOAL — not a different "
            "question, not a stale search. Lines whose output isn't "
            "used by the returned variable are STILL part of the "
            "scope's reasoning and contribute to the verdict.\n"
            "  - `=== VARIABLES ===` — the current values of the "
            "variables referenced in the scope code, in the same "
            "view the scope itself sees them (just values, no "
            "source URLs). Use this block to confirm that "
            "intermediate values look right for the GOAL — e.g., "
            "the items in a list match what was asked for, a "
            "numeric value is in range, etc. List bindings appear "
            "as `name[0]`, `name[1]`, ... so per-slot values are "
            "visible.\n\n"
            "The code block does NOT "
            "include the source passages themselves; you are judging "
            "the procedure, not re-reading the documents.\n\n"
            "TRUST THE SUBROUTINES. ASSUME any value returned by a "
            '`sub "..."` call in the pipeline is ACCURATE — that '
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
        user = f"GOAL:\n{goal}\n\nANSWER:\n{answer}\n\nEVIDENCE:\n{evidence}"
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
