"""
Regression tests for GEN-WP-07 (GE-11, OD-GE-06 = Option A):
- Sanitized EXHAUSTED_GENERATION_REPAIRS quarantine detail (mask first, strip controls, collapse ws, cap 300)
- Shared helper used by both generation loop and repair_candidate
- Pydantic ValidationError detail uses field locations and messages only (never input values)
- LLMCommunicationError and CONTEXT_BUDGET_EXCEEDED formats unchanged
- generate() returns immutable Tuple[TestCandidate, ...] preserving order and content
- CandidateSynthesisSchema keeps rationale (default "") and mock_targets (default ()) backward-compatible
  while strict JSON schema still lists both fields as required
- Layer-3 isolation intact

Uses fakes only (no live LLM provider, Docker, or network).
"""

from pathlib import Path

from pydantic import ValidationError

from agentic_test.core.models import (
    ExecutionPlan,
    FailureCategory,
    SymbolContract,
    SymbolType,
    TestCandidate,
    ValidationStatus,
    WorkflowRoute,
)
from agentic_test.generation.context import ContextAssembler
from agentic_test.generation.exceptions import LLMCommunicationError, SchemaValidationError
from agentic_test.generation.mock_llm import MockLLMService
from agentic_test.generation.schemas import CandidateSynthesisSchema
from agentic_test.generation.service import GenerationService


def _make_symbol(name: str = "pkg.mod.fn") -> SymbolContract:
    return SymbolContract(
        qualified_name=name,
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg/mod.py"),
        line_range=(1, 4),
        signature=f"def {name.split('.')[-1]}() -> int",
        docstring="Synthetic symbol.",
        dependencies=(),
        is_affected=True,
    )


def _make_plan(*symbols: SymbolContract) -> ExecutionPlan:
    return ExecutionPlan(
        plan_id="plan-wp07",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        target_symbols=tuple(symbols),
        existing_tests_to_run=(),
        rationale="GE-11 test plan",
        decision_hash="hash-wp07",
    )


def test_ge11_exhausted_reason_carries_masked_sanitized_detail_and_cap() -> None:
    """EXHAUSTED_GENERATION_REPAIRS appends masked, control-stripped, ws-collapsed detail capped at 300 chars."""
    from agentic_test.generation.service import (
        QUARANTINE_DETAIL_MAX_CHARS,
        _format_exhausted_quarantine_reason,
    )

    assert QUARANTINE_DETAIL_MAX_CHARS == 300
    straddling = "sk-live-STRADDLEDETAIL9876543210ABCDEF"
    raw = (
        "SyntaxError:\x00\x07\x1b[31m  line   1\n\t"
        + ("A" * (QUARANTINE_DETAIL_MAX_CHARS - 8))
        + straddling
        + ("Z" * 200)
    )
    reason = _format_exhausted_quarantine_reason(raw)

    assert reason.startswith("EXHAUSTED_GENERATION_REPAIRS: ")
    detail = reason[len("EXHAUSTED_GENERATION_REPAIRS: ") :]
    assert "STRADDLEDETAIL" not in detail
    assert "sk-live-" not in detail
    assert "\x00" not in detail
    assert "\x07" not in detail
    assert "\x1b" not in detail
    assert "\n" not in detail
    assert "\t" not in detail
    assert "  " not in detail
    assert len(detail) <= QUARANTINE_DETAIL_MAX_CHARS


def test_ge11_empty_detail_keeps_bare_code() -> None:
    """Empty or control-only detail keeps the bare EXHAUSTED_GENERATION_REPAIRS code."""
    from agentic_test.generation.service import _format_exhausted_quarantine_reason

    assert _format_exhausted_quarantine_reason("") == "EXHAUSTED_GENERATION_REPAIRS"
    assert _format_exhausted_quarantine_reason("  \n\t\x00\x07  ") == "EXHAUSTED_GENERATION_REPAIRS"


def test_ge11_generation_loop_and_repair_candidate_use_sanitized_detail() -> None:
    """Both generation exhaustion and repair_candidate quarantine include EXHAUSTED_GENERATION_REPAIRS: <detail>."""
    broken = CandidateSynthesisSchema(imports=(), test_code="def broken(:", rationale="bad")
    cands = GenerationService(MockLLMService([broken, broken, broken])).generate(_make_plan(_make_symbol()))
    assert cands[0].validation_status == ValidationStatus.QUARANTINED
    assert cands[0].quarantine_reason is not None
    assert cands[0].quarantine_reason.startswith("EXHAUSTED_GENERATION_REPAIRS: ")
    assert "SyntaxError" in cands[0].quarantine_reason

    incoming = TestCandidate(
        candidate_id="tc-wp07",
        run_id="run-wp07",
        target_symbol_name="pkg.mod.fn",
        test_file_path=Path("tests/test_pkg_mod__fn.py"),
        candidate_code="def test_old():\n    assert False\n",
        imports=(),
        validation_status=ValidationStatus.PENDING,
        retry_count=0,
    )
    repaired = GenerationService(MockLLMService([broken])).repair_candidate(
        incoming,
        _make_symbol(),
        "fix syntax",
        failure_category=FailureCategory.INVALID_GENERATED_TEST,
    )
    assert repaired.validation_status == ValidationStatus.QUARANTINED
    assert repaired.quarantine_reason is not None
    assert repaired.quarantine_reason.startswith("EXHAUSTED_GENERATION_REPAIRS: ")
    assert "SyntaxError" in repaired.quarantine_reason


def test_ge11_pydantic_validation_error_omits_input_values() -> None:
    """When the error wraps a Pydantic ValidationError, only field locations and messages appear (never input values)."""
    from agentic_test.generation.service import _format_exhausted_quarantine_reason

    secret_val = "sk-live-PYDANTICINPUTSECRET9876543210"
    try:
        CandidateSynthesisSchema.model_validate({"test_code": 12345, "extra_field": secret_val})
        raise AssertionError("Expected ValidationError")
    except ValidationError as ve:
        wrapped = SchemaValidationError("Schema failed")
        wrapped.__cause__ = ve

    reason = _format_exhausted_quarantine_reason(wrapped)
    assert reason.startswith("EXHAUSTED_GENERATION_REPAIRS: ")
    assert secret_val not in reason
    assert "12345" not in reason
    assert "test_code" in reason


def test_ge11_llm_communication_and_budget_reasons_unchanged() -> None:
    """Guard: LLMCommunicationError stays bare type name and CONTEXT_BUDGET_EXCEEDED format unchanged."""

    class _FailLLM(MockLLMService):
        def generate_structured(self, prompt: str, system_instruction: str, response_schema: type) -> object:  # type: ignore[override]
            raise LLMCommunicationError("secret sk-live-COMMSECRET1234567890ABCD")

    c_comm = GenerationService(_FailLLM()).generate(_make_plan(_make_symbol()))[0]
    assert c_comm.quarantine_reason == "LLMCommunicationError"

    tight = ContextAssembler(max_token_budget=10)
    c_budget = GenerationService(MockLLMService(), context_assembler=tight).generate(_make_plan(_make_symbol()))[0]
    assert c_budget.quarantine_reason is not None
    assert c_budget.quarantine_reason.startswith("CONTEXT_BUDGET_EXCEEDED: ")


def test_ge11_generate_returns_immutable_tuple_preserving_order() -> None:
    """generate() returns an immutable tuple preserving plan.target_symbols order and content."""
    s1 = _make_symbol("pkg.mod.alpha")
    s2 = _make_symbol("pkg.mod.beta")
    r1 = CandidateSynthesisSchema(imports=(), test_code="def test_alpha():\n    assert True\n", rationale="r1")
    r2 = CandidateSynthesisSchema(imports=(), test_code="def test_beta():\n    assert True\n", rationale="r2")

    result = GenerationService(MockLLMService([r1, r2])).generate(_make_plan(s1, s2))

    assert isinstance(result, tuple)
    assert [c.target_symbol_name for c in result] == ["pkg.mod.alpha", "pkg.mod.beta"]
    assert "def test_alpha():" in result[0].candidate_code
    assert "def test_beta():" in result[1].candidate_code


def test_ge11_schema_defaults_and_strict_json_schema_required() -> None:
    """rationale defaults to '', mock_targets defaults to (), and strict JSON schema still requires both."""
    parsed = CandidateSynthesisSchema(test_code="def test_ok():\n    assert True\n")
    assert parsed.rationale == ""
    assert parsed.mock_targets == ()

    schema = CandidateSynthesisSchema.model_json_schema()
    required = set(schema.get("required", ()))
    assert "rationale" in required
    assert "mock_targets" in required
    assert "test_code" in required
    assert "imports" in required
