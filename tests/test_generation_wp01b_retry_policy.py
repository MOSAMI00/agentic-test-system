"""
Regression tests for GEN-WP-01B (GE-01 / OD-GE-01 Option A):
retry policy, deterministic 4xx non-retry, and run-wide vs per-symbol handling.

Uses fakes and mocks only (no live LLM provider, Docker, or network).
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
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
from pydantic import SecretStr

from agentic_test.core.models import (
    ExecutionPlan,
    SymbolContract,
    SymbolType,
    ValidationStatus,
    WorkflowRoute,
)
from agentic_test.generation.exceptions import (
    LLMCommunicationError,
    LLMNonRetryableRequestError,
    LLMRunAbortError,
    LLMTransportError,
    SchemaValidationError,
)
from agentic_test.generation.litellm_service import LiteLLMService, RunBudgetTracker
from agentic_test.generation.mock_llm import MockLLMService
from agentic_test.generation.schemas import CandidateSynthesisSchema
from agentic_test.generation.service import GenerationService


def _make_symbol(name: str = "pkg.mod.fn", file_name: str = "src/pkg/mod.py") -> SymbolContract:
    return SymbolContract(
        qualified_name=name,
        symbol_type=SymbolType.FUNCTION,
        file_path=Path(file_name),
        line_range=(1, 4),
        signature=f"def {name.split('.')[-1]}() -> int",
        docstring="Synthetic symbol.",
        dependencies=(),
        is_affected=True,
    )


def _make_plan(*symbols: SymbolContract) -> ExecutionPlan:
    return ExecutionPlan(
        plan_id="plan-wp01b",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        target_symbols=tuple(symbols),
        existing_tests_to_run=(),
        rationale="GE-01 test plan",
        decision_hash="hash-wp01b",
    )


def _ok_synthesis(name: str = "fn") -> CandidateSynthesisSchema:
    return CandidateSynthesisSchema(
        imports=("from pkg.mod import " + name,),
        test_code=f"def test_{name}():\n    assert True\n",
        rationale="ok",
    )


def _make_mock_completion_response(content: str = "", refusal: str | None = None) -> MagicMock:
    resp = MagicMock()
    choice = MagicMock()
    choice.finish_reason = "stop"
    choice.message.content = content
    choice.message.refusal = refusal
    resp.choices = [choice]
    return resp


def _httpx_resp(status: int) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("POST", "https://api.example.invalid/v1"))


def test_ge01_llm_communication_error_triggers_no_repair_prompt() -> None:
    """Plain LLMCommunicationError quarantines the symbol with zero repair prompts."""
    s1 = _make_symbol("pkg.mod.first")
    s2 = _make_symbol("pkg.mod.second")
    mock_llm = MockLLMService(canned_responses=[_ok_synthesis("second")])
    mock_llm.enqueue_error(LLMCommunicationError("transient exhausted"))
    service = GenerationService(llm_service=mock_llm)

    cands = service.generate(_make_plan(s1, s2))

    assert mock_llm.call_count == 2  # 1 call for s1 (no repairs), 1 call for s2
    assert cands[0].validation_status == ValidationStatus.QUARANTINED
    assert cands[0].retry_count == 0
    assert "=== REPAIR INSTRUCTION ===" not in mock_llm.calls[1]["prompt"]
    assert cands[1].validation_status == ValidationStatus.PENDING


def test_ge01_old_3x3_amplification_capped_at_single_transport_cycle() -> None:
    """Retryable RateLimitError stops at 1 + max_retries (3), never 3 x 3 = 9."""
    s1 = _make_symbol("pkg.mod.rate_limited")
    llm = LiteLLMService(
        api_key=SecretStr("sk-dummy"),
        allow_external_transmission=True,
        max_retries=2,
        sleep_fn=lambda _: None,
    )
    service = GenerationService(llm_service=llm)
    rate_err = RateLimitError(message="429", llm_provider="openai", model="gpt-4o-mini")

    with patch("litellm.completion", side_effect=rate_err) as mock_completion:
        cands = service.generate(_make_plan(s1))

    assert mock_completion.call_count == 3  # 1 initial + 2 transport retries, 0 code repairs
    assert len(cands) == 1
    assert cands[0].validation_status == ValidationStatus.QUARANTINED
    assert cands[0].retry_count == 0


def test_ge01_refusal_quarantines_only_affected_symbol_without_repair() -> None:
    """Model refusal quarantines only that symbol (0 repairs) and continues to next."""
    s1 = _make_symbol("pkg.mod.refused")
    s2 = _make_symbol("pkg.mod.ok")
    llm = LiteLLMService(
        api_key=SecretStr("sk-dummy"),
        allow_external_transmission=True,
        max_retries=2,
    )
    service = GenerationService(llm_service=llm)
    refusal_resp = _make_mock_completion_response(content="", refusal="Policy refusal")
    ok_resp = _make_mock_completion_response(
        content='{"imports":["from pkg.mod import ok"],"test_code":"def test_ok():\\n    assert True\\n","rationale":"ok","mock_targets":[]}',
    )

    with patch("litellm.completion", side_effect=[refusal_resp, ok_resp]) as mock_completion:
        cands = service.generate(_make_plan(s1, s2))

    assert mock_completion.call_count == 2
    assert cands[0].validation_status == ValidationStatus.QUARANTINED
    assert cands[0].retry_count == 0
    assert cands[1].validation_status == ValidationStatus.PENDING


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: BadRequestError(message="bad", llm_provider="openai", model="gpt-4o-mini", response=_httpx_resp(400)),
        lambda: NotFoundError(message="missing", llm_provider="openai", model="gpt-4o-mini", response=_httpx_resp(404)),
        lambda: ContextWindowExceededError(message="too long", llm_provider="openai", model="gpt-4o-mini", response=_httpx_resp(400)),
        lambda: UnsupportedParamsError(message="bad param", llm_provider="openai", model="gpt-4o-mini", response=_httpx_resp(400)),
        lambda: ContentPolicyViolationError(message="blocked", llm_provider="openai", model="gpt-4o-mini", response=_httpx_resp(400)),
    ],
)
def test_ge01_deterministic_4xx_not_retried(exc_factory: object) -> None:
    """Deterministic 4xx / policy errors must fail on attempt 1 with 0 transport retries."""
    assert callable(exc_factory)
    err = exc_factory()
    llm = LiteLLMService(
        api_key=SecretStr("sk-dummy"),
        allow_external_transmission=True,
        max_retries=2,
    )
    with patch("litellm.completion", side_effect=err) as mock_completion:
        with pytest.raises(LLMCommunicationError):
            llm.generate_structured("prompt", "sys", CandidateSynthesisSchema)
    assert mock_completion.call_count == 1


@pytest.mark.parametrize(
    "mode",
    ["privacy", "missing_key", "auth_401", "perm_403", "budget"],
)
def test_ge01_od_ge_01_option_a_run_wide_failures_abort_whole_run(
    mode: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Option A: privacy, missing key, 401, 403, and budget abort the entire run (0 repairs)."""
    s1 = _make_symbol("pkg.mod.first")
    s2 = _make_symbol("pkg.mod.second")
    plan = _make_plan(s1, s2)

    if mode == "privacy":
        llm = LiteLLMService(api_key=SecretStr("sk-dummy"), allow_external_transmission=False)
        side_effect: object = None
    elif mode == "missing_key":
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        llm = LiteLLMService(api_key=None, allow_external_transmission=True)
        side_effect = None
    elif mode == "auth_401":
        llm = LiteLLMService(api_key=SecretStr("sk-dummy"), allow_external_transmission=True, max_retries=2)
        side_effect = AuthenticationError(message="bad key", llm_provider="openai", model="gpt-4o-mini")
    elif mode == "perm_403":
        llm = LiteLLMService(api_key=SecretStr("sk-dummy"), allow_external_transmission=True, max_retries=2)
        side_effect = PermissionDeniedError(
            message="denied", llm_provider="openai", model="gpt-4o-mini", response=_httpx_resp(403)
        )
    else:
        tracker = RunBudgetTracker(max_requests=1)
        tracker.record_preflight()  # exhausted before dispatch
        llm = LiteLLMService(
            api_key=SecretStr("sk-dummy"),
            allow_external_transmission=True,
            budget_tracker=tracker,
            max_retries=2,
        )
        side_effect = None

    service = GenerationService(llm_service=llm)
    with patch("litellm.completion", side_effect=side_effect) as mock_completion:
        with pytest.raises(LLMCommunicationError):
            service.generate(plan)

    expected_calls = 1 if mode in ("auth_401", "perm_403") else 0
    assert mock_completion.call_count == expected_calls


def test_ge01_schema_and_syntax_repair_still_works() -> None:
    """Guard: SchemaValidationError and SyntaxError continue to enter R_MAX_REPAIRS."""
    s1 = _make_symbol("pkg.mod.schema_then_syntax")
    mock_llm = MockLLMService(
        canned_responses=[
            CandidateSynthesisSchema(imports=(), test_code="def broken(:", rationale="bad syntax"),
            _ok_synthesis("schema_then_syntax"),
        ]
    )
    mock_llm.enqueue_error(SchemaValidationError("invalid json"))
    service = GenerationService(llm_service=mock_llm)

    cands = service.generate(_make_plan(s1))

    assert mock_llm.call_count == 3  # schema fail -> syntax fail -> valid
    assert cands[0].validation_status == ValidationStatus.PENDING
    assert cands[0].retry_count == 2


class _SyntheticStatusError(Exception):
    """Non-named exception carrying an integer HTTP status_code attribute."""

    def __init__(self, status_code: int, message: str = "synthetic") -> None:
        super().__init__(message)
        self.status_code = status_code


def test_ge01_quarantine_reason_omits_provider_message_secret_and_url() -> None:
    """quarantine_reason stores only the exception type name; no secret or URL leaks."""
    secret = "sk-live-secret-token-987654321"
    url = "https://internal.provider.invalid/v1/chat/completions?key=leak"
    s1 = _make_symbol("pkg.mod.secret_err")
    mock_llm = MockLLMService(canned_responses=[])
    mock_llm.enqueue_error(LLMCommunicationError(f"failed calling {url} with {secret}"))
    service = GenerationService(llm_service=mock_llm)

    cands = service.generate(_make_plan(s1))

    assert len(cands) == 1
    cand = cands[0]
    assert cand.validation_status == ValidationStatus.QUARANTINED
    assert cand.quarantine_reason == "LLMCommunicationError"
    serialized = cand.model_dump_json()
    assert secret not in (cand.quarantine_reason or "")
    assert url not in (cand.quarantine_reason or "")
    assert secret not in serialized
    assert url not in serialized


@pytest.mark.parametrize("status_code", [401, 403])
def test_ge01_generic_status_code_401_403_aborts_run_on_first_attempt(status_code: int) -> None:
    """Non-named exception with integer status_code 401/403 raises LLMRunAbortError (1 attempt)."""
    llm = LiteLLMService(
        api_key=SecretStr("sk-dummy"),
        allow_external_transmission=True,
        max_retries=2,
    )
    err = _SyntheticStatusError(status_code=status_code)
    with patch("litellm.completion", side_effect=err) as mock_completion:
        with pytest.raises(LLMRunAbortError):
            llm.generate_structured("prompt", "sys", CandidateSynthesisSchema)
    assert mock_completion.call_count == 1


@pytest.mark.parametrize("status_code", [400, 404, 422])
def test_ge01_generic_status_code_4xx_except_429_not_retried(status_code: int) -> None:
    """Non-named exception with integer 4xx (except 429) raises LLMNonRetryableRequestError (1 attempt)."""
    llm = LiteLLMService(
        api_key=SecretStr("sk-dummy"),
        allow_external_transmission=True,
        max_retries=2,
    )
    err = _SyntheticStatusError(status_code=status_code)
    with patch("litellm.completion", side_effect=err) as mock_completion:
        with pytest.raises(LLMNonRetryableRequestError):
            llm.generate_structured("prompt", "sys", CandidateSynthesisSchema)
    assert mock_completion.call_count == 1


def test_ge01_generic_status_code_429_retries_to_cap_and_raises_transport_error() -> None:
    """Non-named exception with integer status_code 429 retries up to 1 + max_retries."""
    llm = LiteLLMService(
        api_key=SecretStr("sk-dummy"),
        allow_external_transmission=True,
        max_retries=2,
        sleep_fn=lambda _: None,
    )
    err = _SyntheticStatusError(status_code=429)
    with patch("litellm.completion", side_effect=err) as mock_completion:
        with pytest.raises(LLMTransportError):
            llm.generate_structured("prompt", "sys", CandidateSynthesisSchema)
    assert mock_completion.call_count == 3  # 1 + max_retries (2)


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: RateLimitError(message="429", llm_provider="openai", model="gpt-4o-mini"),
        lambda: Timeout(message="timeout", model="gpt-4o-mini", llm_provider="openai"),
        lambda: APIConnectionError(message="conn", llm_provider="openai", model="gpt-4o-mini"),
        lambda: InternalServerError(message="500", llm_provider="openai", model="gpt-4o-mini"),
    ],
)
def test_ge01_retryable_transport_errors_cap_and_raise_transport_error(exc_factory: object) -> None:
    """429, Timeout, APIConnectionError, and 5xx cap at 1 + max_retries and raise LLMTransportError."""
    assert callable(exc_factory)
    err = exc_factory()
    llm = LiteLLMService(
        api_key=SecretStr("sk-dummy"),
        allow_external_transmission=True,
        max_retries=2,
        sleep_fn=lambda _: None,
    )
    with patch("litellm.completion", side_effect=err) as mock_completion:
        with pytest.raises(LLMTransportError):
            llm.generate_structured("prompt", "sys", CandidateSynthesisSchema)
    assert mock_completion.call_count == 3  # 1 + max_retries (2)
