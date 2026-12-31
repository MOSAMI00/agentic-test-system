"""
LiteLLM adapter service implementing LLMService protocol for cognitive synthesis.
Stage 3 Section 4.4.2.3 Listing 4.3 and Iteration 1.4 Component Architecture.
"""

from collections.abc import Mapping
import json
import math
import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Type, TypeVar, Union

# Enforce local offline cost map and disable background telemetry before import
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

import litellm
from litellm.exceptions import (
    APIConnectionError,
    AuthenticationError,
    BadRequestError,
    ContentPolicyViolationError,
    ContextWindowExceededError,
    InternalServerError,
    NotFoundError,
    PermissionDeniedError,
    RateLimitError,
    Timeout,
    UnsupportedParamsError,
)
from pydantic import BaseModel, SecretStr

from agentic_test.core.protocols.llm import LLMService
from agentic_test.core.redaction import mask_secrets
from agentic_test.generation.exceptions import (
    LLMCommunicationError,
    LLMNonRetryableRequestError,
    LLMRefusalError,
    LLMRunAbortError,
    LLMTransportError,
    SchemaValidationError,
)

_NON_RETRYABLE_CLIENT_ERRORS = (
    BadRequestError,
    NotFoundError,
    ContextWindowExceededError,
    UnsupportedParamsError,
    ContentPolicyViolationError,
)

_OUTER_JSON_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\r?\n(.*?)\r?\n```\s*$",
    re.DOTALL | re.IGNORECASE,
)


def _strip_outer_json_fence(content: str) -> str:
    """Strips a single outer Markdown JSON code fence if present."""
    match = _OUTER_JSON_FENCE_RE.match(content)
    return match.group(1) if match else content


def _is_strict_schema_rejection(err: Exception) -> bool:
    """Returns True narrowly when exact BadRequestError or UnsupportedParamsError rejects response_format."""
    if type(err) not in (BadRequestError, UnsupportedParamsError):
        return False
    msg = str(err).lower()
    return "response_format" in msg or "json_schema" in msg or "strict" in msg


BACKOFF_BASE_SECONDS: float = 1.0
BACKOFF_FACTOR: float = 2.0
BACKOFF_CAP_SECONDS: float = 8.0


def _validate_int_min(name: str, value: object, min_value: int) -> int:
    """Validates value is a non-bool int >= min_value."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}.")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    return value


def _validate_finite_float_range(
    name: str,
    value: object,
    *,
    min_value: Optional[float] = None,
    max_value: Optional[float] = None,
    strict_min: bool = False,
) -> float:
    """Validates value is a finite non-bool int/float within the specified range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number (not bool), got {type(value).__name__}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value}.")
    if min_value is not None:
        if (strict_min and fval <= min_value) or (not strict_min and fval < min_value):
            op = ">" if strict_min else ">="
            raise ValueError(f"{name} must be {op} {min_value}, got {value}.")
    if max_value is not None and fval > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}.")
    return fval


def _backoff_delay(attempt_index: int) -> float:
    """Deterministic exponential backoff capped at BACKOFF_CAP_SECONDS (no jitter)."""
    delay = BACKOFF_BASE_SECONDS * (BACKOFF_FACTOR ** (attempt_index - 1))
    return min(BACKOFF_CAP_SECONDS, delay)


def _retry_after_delay(err: BaseException, fallback: float) -> float:
    """Honors numeric Retry-After header when present, capped at BACKOFF_CAP_SECONDS."""
    response = getattr(err, "response", None)
    headers = getattr(response, "headers", None) if response is not None else None
    if not isinstance(headers, Mapping):
        headers = getattr(err, "headers", None)
    if isinstance(headers, Mapping):
        for k, v in headers.items():
            if str(k).lower() == "retry-after":
                try:
                    parsed = float(str(v).strip())
                except (TypeError, ValueError):
                    return fallback
                if math.isfinite(parsed) and parsed >= 0.0:
                    return min(BACKOFF_CAP_SECONDS, parsed)
                return fallback
    return fallback


T = TypeVar("T", bound=BaseModel)


class RunBudgetTracker:
    """
    Run-scoped request budget counter.
    Tracks outbound attempts across generation calls to prevent runaway API spend.
    Enforces pre-dispatch counting for every outbound attempt.
    """

    def __init__(self, max_requests: int = 5) -> None:
        self._max_requests: int = _validate_int_min("max_requests", max_requests, 1)
        self._total_requests: int = 0

    @property
    def max_requests(self) -> int:
        """Maximum allowable request attempts for the run."""
        return self._max_requests

    @property
    def total_requests(self) -> int:
        """Total outbound request attempts recorded so far."""
        return self._total_requests

    @property
    def diagnosis_reserve(self) -> int:
        """Number of budget slots reserved for diagnosis (DFR-WP-12 / row 11)."""
        return max(1, self._max_requests // 5) if self._max_requests > 1 else 0

    def record_preflight(self, *, purpose: str = "general") -> None:
        """
        Records an outbound request attempt before dispatch.
        Generation cannot consume the diagnosis reserve (DFR-WP-12 / row 11).
        Raises LLMRunAbortError if budget would be exceeded.
        """
        if (
            purpose == "generation"
            and self._max_requests > 1
            and self._total_requests >= (self._max_requests - self.diagnosis_reserve)
        ):
            raise LLMRunAbortError(
                f"Run-scoped LLM generation budget exceeded: {self.diagnosis_reserve} of "
                f"{self._max_requests} slots reserved for diagnosis."
            )
        if self._total_requests >= self._max_requests:
            raise LLMRunAbortError(
                f"Run-scoped LLM request budget exceeded: cap is {self._max_requests}, "
                f"attempted {self._total_requests + 1}."
            )
        self._total_requests += 1

    def reset(self) -> None:
        """Resets the recorded request count to zero."""
        self._total_requests = 0


class LiteLLMService(LLMService):
    """
    Adapter implementing LLMService protocol via LiteLLM.
    Enforces privacy boundary, SecretStr credentials, run budget caps,
    structured output schema enforcement, refusal detection, and bounded retries.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: Optional[Union[SecretStr, str]] = None,
        allow_external_transmission: bool = False,
        budget_tracker: Optional[RunBudgetTracker] = None,
        max_retries: int = 2,
        timeout: float = 30.0,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
        budget_purpose: str = "general",
    ) -> None:
        self._model: str = model
        self._allow_external_transmission: bool = allow_external_transmission
        if isinstance(api_key, str):
            self._api_key: Optional[SecretStr] = SecretStr(api_key)
        else:
            self._api_key = api_key
        self._budget_tracker: RunBudgetTracker = (
            budget_tracker if budget_tracker is not None else RunBudgetTracker(max_requests=20)
        )
        self._budget_purpose: str = budget_purpose
        self._max_retries: int = _validate_int_min("max_retries", max_retries, 0)
        self._timeout: float = _validate_finite_float_range(
            "timeout", timeout, min_value=0.0, strict_min=True
        )
        self._sleep_fn: Callable[[float], None] = sleep_fn
        self._response_format_mode: str = "json_schema"

        # Suppress LiteLLM console output and telemetry
        litellm.telemetry = False
        litellm.suppress_debug_info = True
        setattr(litellm, "set_verbose", False)

    @property
    def model(self) -> str:
        """Configured model name."""
        return self._model

    @property
    def allow_external_transmission(self) -> bool:
        """Whether external provider network transmission is authorized."""
        return self._allow_external_transmission

    @property
    def budget_tracker(self) -> RunBudgetTracker:
        """Run-scoped budget tracker."""
        return self._budget_tracker

    @property
    def timeout(self) -> float:
        """Configured request timeout in seconds."""
        return self._timeout

    @staticmethod
    def _is_local_model(model: str) -> bool:
        """Determines if the target model is hosted locally without external network transit."""
        local_prefixes = ("ollama/", "ollama_chat/", "vllm/", "local/", "hosted_vllm/")
        return model.lower().startswith(local_prefixes)

    @staticmethod
    def _get_provider_env_var(model: str) -> str:
        """Maps model name to expected provider environment variable."""
        m = model.lower()
        if m.startswith("openrouter/") or "openrouter" in m:
            return "OPENROUTER_API_KEY"
        if m.startswith("anthropic/") or "claude" in m:
            return "ANTHROPIC_API_KEY"
        if m.startswith("gemini/") or "gemini" in m:
            return "GEMINI_API_KEY"
        return "OPENAI_API_KEY"

    def _resolve_api_key(self) -> Optional[str]:
        """Resolves API key string from SecretStr or environment, sanitizing exceptions."""
        if self._api_key is not None:
            return self._api_key.get_secret_value()

        if self._is_local_model(self._model):
            return None

        env_var = self._get_provider_env_var(self._model)
        candidates = [env_var]
        if env_var == "GEMINI_API_KEY":
            candidates.append("GOOGLE_API_KEY")
        candidates.append("AGENTIC_TEST_API_KEY")
        for candidate_var in candidates:
            key_from_env = os.environ.get(candidate_var)
            if key_from_env:
                return key_from_env
        raise LLMRunAbortError(
            f"Missing credentials: No API key provided for model '{self._model}'. "
            f"Pass api_key as SecretStr or configure environment variable {env_var}."
        )

    @staticmethod
    def _extract_choice_data(choice: Any) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        """Extracts content, finish_reason, and refusal from a choice object or dict."""
        finish_reason = getattr(choice, "finish_reason", None)
        if finish_reason is None and isinstance(choice, dict):
            finish_reason = choice.get("finish_reason")

        message = getattr(choice, "message", None)
        if message is None and isinstance(choice, dict):
            message = choice.get("message")

        content: Optional[str] = None
        refusal: Optional[str] = None
        if message is not None:
            content = getattr(message, "content", None)
            refusal = getattr(message, "refusal", None)
            if isinstance(message, dict):
                if content is None:
                    content = message.get("content")
                if refusal is None:
                    refusal = message.get("refusal")

        return content, finish_reason, refusal

    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        response_schema: Type[T],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> T:
        """
        Transmits prompt to cognitive model via LiteLLM and parses response into validated schema.
        Enforces privacy gate, request cap, structured schema, refusal abort, and bounded retries.
        """
        validated_temperature = _validate_finite_float_range(
            "temperature", temperature, min_value=0.0, max_value=2.0
        )
        validated_max_tokens = _validate_int_min("max_tokens", max_tokens, 1)

        # 1. Privacy Pre-flight Gate
        if not self._allow_external_transmission and not self._is_local_model(self._model):
            raise LLMRunAbortError(
                f"External LLM transmission disallowed (allow_external_transmission=False) for model '{self._model}'."
            )

        # 2. Credential Resolution
        api_key_str = self._resolve_api_key()

        # 3. Payload Construction (defensive gateway redaction per CC-GE-02, Option A)
        safe_system_instruction = mask_secrets(system_instruction)
        safe_prompt = mask_secrets(prompt)

        def _build_messages_and_format(mode: str) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
            if mode == "json_object":
                schema_hint = json.dumps(response_schema.model_json_schema())
                user_content = (
                    f"{safe_prompt}\n\n"
                    f"Respond with a single JSON object matching this schema:\n{schema_hint}"
                )
                fmt: Dict[str, Any] = {"type": "json_object"}
            else:
                user_content = safe_prompt
                fmt = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_schema.__name__,
                        "schema": response_schema.model_json_schema(),
                        "strict": True,
                    },
                }
            return (
                [
                    {"role": "system", "content": safe_system_instruction},
                    {"role": "user", "content": user_content},
                ],
                fmt,
            )

        messages, response_format = _build_messages_and_format(self._response_format_mode)

        # 4. Dispatch with Pre-flight Counting and Bounded Transport Retries
        attempts = 0
        max_attempts = 1 + self._max_retries
        fallback_used = self._response_format_mode == "json_object"
        response: Any = None

        while attempts < max_attempts:
            # Pre-dispatch budget gate (increments attempt count before network call)
            self._budget_tracker.record_preflight(purpose=self._budget_purpose)
            attempts += 1

            try:
                response = litellm.completion(
                    model=self._model,
                    messages=messages,
                    temperature=validated_temperature,
                    max_tokens=validated_max_tokens,
                    response_format=response_format,
                    api_key=api_key_str,
                    timeout=self._timeout,
                    num_retries=0,
                    drop_params=True,
                    **{"no-log": True},
                )
                break
            except (AuthenticationError, PermissionDeniedError) as err:
                status = getattr(err, "status_code", 401)
                raise LLMRunAbortError(
                    f"Provider authentication/permission failure for model '{self._model}' (HTTP {status})."
                ) from None
            except _NON_RETRYABLE_CLIENT_ERRORS as err:
                if (
                    self._response_format_mode == "json_schema"
                    and not fallback_used
                    and _is_strict_schema_rejection(err)
                ):
                    # Remember json_object fallback for this service instance; try once.
                    self._response_format_mode = "json_object"
                    fallback_used = True
                    messages, response_format = _build_messages_and_format("json_object")
                    if attempts >= max_attempts:
                        max_attempts += 1
                    continue
                status = getattr(err, "status_code", 400)
                raise LLMNonRetryableRequestError(
                    f"Non-retryable client error for model '{self._model}' ({type(err).__name__}, HTTP {status})."
                ) from None
            except (RateLimitError, Timeout, InternalServerError, APIConnectionError) as err:
                if attempts >= max_attempts:
                    raise LLMTransportError(
                        f"LLM transport error after {attempts} attempts for model '{self._model}': {type(err).__name__}"
                    ) from None
                self._sleep_fn(_retry_after_delay(err, _backoff_delay(attempts)))
                continue
            except Exception as err:
                status_code = getattr(err, "status_code", None)
                if isinstance(status_code, int) and status_code in (401, 403):
                    raise LLMRunAbortError(
                        f"Provider authentication/permission failure for model '{self._model}' (HTTP {status_code})."
                    ) from None
                if isinstance(status_code, int) and 400 <= status_code < 500 and status_code != 429:
                    raise LLMNonRetryableRequestError(
                        f"Non-retryable client error for model '{self._model}' ({type(err).__name__}, HTTP {status_code})."
                    ) from None
                if attempts >= max_attempts:
                    raise LLMTransportError(
                        f"LLM communication error after {attempts} attempts for model '{self._model}': {type(err).__name__}"
                    ) from None
                self._sleep_fn(_retry_after_delay(err, _backoff_delay(attempts)))
                continue

        # 5. Response Validation and Structure Parsing
        choices = getattr(response, "choices", None)
        if not choices or len(choices) == 0:
            raise SchemaValidationError("LLM response contained no choices.")

        choice = choices[0]
        content, finish_reason, refusal = self._extract_choice_data(choice)

        # Refusal is a non-repairable terminal abort
        if refusal:
            raise LLMRefusalError(
                f"Model refused generation request: {refusal}"
            )

        # Truncation is a schema validation defect
        if finish_reason == "length":
            raise SchemaValidationError(
                "LLM output truncated: response exceeded max_tokens (finish_reason='length')."
            )

        if not content or not content.strip():
            raise SchemaValidationError("LLM response contained empty content.")

        # Local Pydantic schema validation (strip outer Markdown JSON fence first)
        cleaned_content = _strip_outer_json_fence(content)
        try:
            return response_schema.model_validate_json(cleaned_content)
        except Exception as err:
            raise SchemaValidationError(
                f"LLM response failed schema validation for {response_schema.__name__}: {err}"
            ) from err

    def estimate_tokens(self, text: str) -> int:
        """
        Computes estimated token count for text using target model tokenizers.
        Falls back to deterministic offline character heuristic (~4 chars/token).
        """
        if not text:
            return 0
        try:
            return int(litellm.token_counter(model=self._model, text=text))
        except Exception:
            return max(1, len(text) // 4)
