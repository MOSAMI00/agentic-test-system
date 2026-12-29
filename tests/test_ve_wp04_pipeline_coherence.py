"""
Tests for VE-WP-04 (decision-independent scope):
- VA-14: ValidationResult passed/status coherence, terminal REJECTED_* short-circuit,
         and blocking validators=[] from reaching Gate 3 (or silently passing).
- VA-08 (Tuple portion): ValidationPipeline.validators and validate_candidates return tuples.
- VA-05 (decision-independent portion): stale quarantine_reason cleared when status is PASSED.
Note: OD-VA-03 (allow_static_only policy) is DEFERRED (AWAITING OWNER DECISION).
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

from agentic_test.core.models import TestCandidate, ValidationStatus
from agentic_test.validation.models import ValidationResult
from agentic_test.validation.pipeline import ValidationPipeline


def _make_candidate(
    code: str = "def test_ok():\n    assert 1 == 1\n",
    status: ValidationStatus = ValidationStatus.PENDING,
    quarantine_reason: str | None = None,
    candidate_id: str = "tc-ve-wp04-001",
) -> TestCandidate:
    return TestCandidate(
        candidate_id=candidate_id,
        run_id="run-ve-wp04",
        target_symbol_name="pkg.mod.fn",
        test_file_path=Path("tests/test_mod.py"),
        candidate_code=code,
        imports=("import pytest",),
        validation_status=status,
        quarantine_reason=quarantine_reason,
    )


# ---------------------------------------------------------------------------
# VA-14: ValidationResult coherence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status,passed",
    [
        (ValidationStatus.PASSED, False),
        (ValidationStatus.PENDING, True),
        (ValidationStatus.REJECTED_SYNTAX, True),
        (ValidationStatus.REJECTED_SECURITY, True),
        (ValidationStatus.REJECTED_COLLECTION, True),
        (ValidationStatus.QUARANTINED, True),
    ],
)
def test_va14_validation_result_rejects_incoherent_status_and_passed(
    status: ValidationStatus, passed: bool
) -> None:
    """ValidationResult enforces passed == (status == ValidationStatus.PASSED)."""
    with pytest.raises(ValidationError):
        ValidationResult(
            candidate_id="tc-1",
            status=status,
            gate="TEST_GATE",
            passed=passed,
        )


def test_va14_validation_result_accepts_coherent_pairs() -> None:
    """Coherent passed/status pairs construct cleanly."""
    r_ok = ValidationResult(
        candidate_id="tc-1",
        status=ValidationStatus.PASSED,
        gate="TEST_GATE",
        passed=True,
    )
    r_fail = ValidationResult(
        candidate_id="tc-1",
        status=ValidationStatus.REJECTED_SECURITY,
        gate="TEST_GATE",
        passed=False,
    )
    assert r_ok.passed is True
    assert r_fail.passed is False


# ---------------------------------------------------------------------------
# VA-14: Terminal REJECTED_* short-circuit & empty validators guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "terminal_status",
    [
        ValidationStatus.QUARANTINED,
        ValidationStatus.REJECTED_SYNTAX,
        ValidationStatus.REJECTED_SECURITY,
        ValidationStatus.REJECTED_COLLECTION,
    ],
)
def test_va14_pipeline_short_circuits_pre_rejected_and_quarantined(
    terminal_status: ValidationStatus,
) -> None:
    """Candidates already in QUARANTINED or REJECTED_* are never re-evaluated."""
    mock_gate = MagicMock()
    mock_coll = MagicMock()
    pipeline = ValidationPipeline(validators=[mock_gate], collection_validator=mock_coll)
    cand = _make_candidate(
        status=terminal_status,
        quarantine_reason="prior failure",
    )

    out_cand, result = pipeline.validate_candidate(cand)

    assert out_cand.validation_status == terminal_status
    assert result.status == terminal_status
    assert result.passed is False
    assert result.gate == "PRE_VALIDATION"
    assert result.error_message == "prior failure"
    mock_gate.validate.assert_not_called()
    mock_coll.validate.assert_not_called()


def test_va14_pipeline_blocks_empty_validators_before_gate_3() -> None:
    """Passing validators=[] must not dispatch to Gate 3 collection or emit PASSED."""
    mock_coll = MagicMock()
    pipeline = ValidationPipeline(validators=[], collection_validator=mock_coll)
    cand = _make_candidate()

    out_cand, result = pipeline.validate_candidate(cand)

    assert result.passed is False
    assert result.status == ValidationStatus.QUARANTINED
    assert out_cand.validation_status == ValidationStatus.QUARANTINED
    mock_coll.validate.assert_not_called()


def test_va14_pipeline_blocks_empty_validators_without_gate_3() -> None:
    """Passing validators=[] without Gate 3 must not emit PASSED."""
    pipeline = ValidationPipeline(validators=[])
    cand = _make_candidate()

    out_cand, result = pipeline.validate_candidate(cand)

    assert result.passed is False
    assert result.status == ValidationStatus.QUARANTINED
    assert out_cand.validation_status == ValidationStatus.QUARANTINED


# ---------------------------------------------------------------------------
# VA-08 (Tuple returns)
# ---------------------------------------------------------------------------


def test_va08_pipeline_validators_and_validate_candidates_return_tuples() -> None:
    """ValidationPipeline.validators and validate_candidates return immutable tuples."""
    pipeline = ValidationPipeline()
    assert isinstance(pipeline.validators, tuple)

    c1 = _make_candidate(candidate_id="tc-1")
    c2 = _make_candidate(candidate_id="tc-2")
    results = pipeline.validate_candidates([c1, c2])
    assert isinstance(results, tuple)
    assert len(results) == 2


# ---------------------------------------------------------------------------
# VA-05 (decision-independent part): clear quarantine_reason on PASSED
# ---------------------------------------------------------------------------


def test_va05_pipeline_clears_stale_quarantine_reason_on_passed() -> None:
    """Transitioning a candidate to PASSED unconditionally clears quarantine_reason."""
    cand = _make_candidate(
        status=ValidationStatus.PENDING,
        quarantine_reason="stale previous reason",
    )
    pipeline = ValidationPipeline(allow_static_only=True)
    out_cand, result = pipeline.validate_candidate(cand)

    assert result.passed is True
    assert result.status == ValidationStatus.PASSED
    assert out_cand.validation_status == ValidationStatus.PASSED
    assert out_cand.quarantine_reason is None


# ---------------------------------------------------------------------------
# OD-VA-03 = A (VA-05): allow_static_only default False
# ---------------------------------------------------------------------------


def test_od_va03_default_without_collection_validator_quarantines() -> None:
    """Without a CollectionValidator and allow_static_only=False (default), never emit PASSED."""
    pipeline = ValidationPipeline()
    cand = _make_candidate(status=ValidationStatus.PENDING)

    out_cand, result = pipeline.validate_candidate(cand)

    assert result.passed is False
    assert result.status == ValidationStatus.QUARANTINED
    assert result.gate == "COLLECTION"
    assert (
        result.error_message
        == "Gate 3 collection validator not configured; static-only validation is not allowed"
    )
    assert out_cand.validation_status == ValidationStatus.QUARANTINED
    assert out_cand.quarantine_reason == result.error_message


def test_od_va03_allow_static_only_true_emits_static_pipeline_passed() -> None:
    """Explicit allow_static_only=True allows static-only PASSED result."""
    pipeline = ValidationPipeline(allow_static_only=True)
    cand = _make_candidate(status=ValidationStatus.PENDING)

    out_cand, result = pipeline.validate_candidate(cand)

    assert result.passed is True
    assert result.status == ValidationStatus.PASSED
    assert result.gate == "STATIC_PIPELINE"
    assert out_cand.validation_status == ValidationStatus.PASSED
    assert out_cand.quarantine_reason is None
