"""
DI-WP-04 tests: FailureDiagnosis model coherence (DI-08) and
OD-DI-04 Option A low-confidence policy (DI-12).
"""

from typing import Any, Optional, Sequence, Type, TypeVar
import pytest
from pydantic import BaseModel, ValidationError

_T = TypeVar("_T", bound=BaseModel)

from agentic_test.core.models import (
    ExecutionEvidence,
    FailureCategory,
    FailureDiagnosis,
    TriageEngine,
)
from agentic_test.core.protocols.llm import LLMCommunicationError
from agentic_test.diagnosis.llm_classifier import (
    CognitiveLLMClassifier,
    DiagnosisResponseSchema,
)
from agentic_test.diagnosis.rules import (
    DeterministicRuleClassifier,
    RuleClassificationResult,
)
from agentic_test.diagnosis.service import DiagnosisService


def _make_evidence(
    evidence_id: str = "ev-wp04",
    candidate_id: Optional[str] = "cand-1",
    exit_code: int = 1,
    traceback: str = "AssertionError: boom",
) -> ExecutionEvidence:
    return ExecutionEvidence(
        evidence_id=evidence_id,
        run_id="run-wp04",
        candidate_id=candidate_id,
        exit_code=exit_code,
        stdout="",
        stderr="",
        duration_sec=0.1,
        traceback=traceback,
    )


class _StubCognitiveClassifier(CognitiveLLMClassifier):
    """Stub Engine-2 classifier returning a fixed DiagnosisResponseSchema."""

    def __init__(self, response: DiagnosisResponseSchema) -> None:
        self._response = response

    def classify(
        self,
        evidence: ExecutionEvidence,
        candidate: Any = None,
        candidate_code: Optional[str] = None,
        target_symbol: Any = None,
        target_source: Optional[str] = None,
        diff_hunk: Any = None,
        diff_content: Optional[str] = None,
        contract_changes: Sequence[Any] = (),
    ) -> DiagnosisResponseSchema:
        return self._response


class _StubRuleClassifier(DeterministicRuleClassifier):
    """Stub Engine-1 classifier returning a fixed RuleClassificationResult."""

    def __init__(self, result: Optional[RuleClassificationResult]) -> None:
        self._result = result

    def classify(self, evidence: ExecutionEvidence) -> Optional[RuleClassificationResult]:
        return self._result


class _FailingLLMService:
    """Fake LLMService that always raises LLMCommunicationError."""

    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        response_schema: Type[_T],
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> _T:
        raise LLMCommunicationError("Synthetic gateway failure")


# ---------------------------------------------------------------------------
# DI-08: FailureDiagnosis model validation & coherence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad_confidence", [True, False, float("nan"), float("inf"), float("-inf"), -0.0001, -1.0, 1.0000001, 1.5])
def test_failure_diagnosis_rejects_invalid_confidence(bad_confidence: object) -> None:
    with pytest.raises(ValidationError):
        FailureDiagnosis(
            diagnosis_id="diag-1",
            evidence_id="ev-1",
            canonical_category=FailureCategory.UNKNOWN,
            confidence=bad_confidence,  # type: ignore[arg-type]
            triage_engine=TriageEngine.COGNITIVE_LLM,
            explanation="test",
            is_application_bug=False,
        )


@pytest.mark.parametrize("good_confidence", [0.0, -0.0, 0.69, 0.70, 0.71, 1.0])
def test_failure_diagnosis_accepts_valid_confidence(good_confidence: float) -> None:
    diag = FailureDiagnosis(
        diagnosis_id="diag-1",
        evidence_id="ev-1",
        canonical_category=FailureCategory.UNKNOWN,
        confidence=good_confidence,
        triage_engine=TriageEngine.COGNITIVE_LLM,
        explanation="valid confidence",
        is_application_bug=False,
    )
    assert diag.confidence == good_confidence


@pytest.mark.parametrize("blank_id", ["", "   ", "\t\n"])
def test_failure_diagnosis_rejects_blank_diagnosis_id(blank_id: str) -> None:
    with pytest.raises(ValidationError):
        FailureDiagnosis(
            diagnosis_id=blank_id,
            evidence_id="ev-1",
            canonical_category=FailureCategory.UNKNOWN,
            confidence=0.5,
            triage_engine=TriageEngine.COGNITIVE_LLM,
            explanation="blank diag id",
            is_application_bug=False,
        )


@pytest.mark.parametrize("blank_id", ["", "   ", "\t\n"])
def test_failure_diagnosis_rejects_blank_evidence_id(blank_id: str) -> None:
    with pytest.raises(ValidationError):
        FailureDiagnosis(
            diagnosis_id="diag-1",
            evidence_id=blank_id,
            canonical_category=FailureCategory.UNKNOWN,
            confidence=0.5,
            triage_engine=TriageEngine.COGNITIVE_LLM,
            explanation="blank ev id",
            is_application_bug=False,
        )


@pytest.mark.parametrize(
    "category,flag",
    [
        (FailureCategory.APPLICATION_BUG, False),
        (FailureCategory.TEST_OUTDATED, True),
        (FailureCategory.INVALID_GENERATED_TEST, True),
        (FailureCategory.ENVIRONMENT_FAILURE, True),
        (FailureCategory.CONFIGURATION_ERROR, True),
        (FailureCategory.LLM_FAILURE, True),
        (FailureCategory.UNKNOWN, True),
    ],
)
def test_failure_diagnosis_rejects_inconsistent_is_application_bug(
    category: FailureCategory, flag: bool
) -> None:
    with pytest.raises(ValidationError):
        FailureDiagnosis(
            diagnosis_id="diag-1",
            evidence_id="ev-1",
            canonical_category=category,
            confidence=0.8,
            triage_engine=TriageEngine.COGNITIVE_LLM,
            explanation="inconsistent flag",
            is_application_bug=flag,
        )


def test_failure_diagnosis_accepts_empty_explanation() -> None:
    diag = FailureDiagnosis(
        diagnosis_id="diag-1",
        evidence_id="ev-1",
        canonical_category=FailureCategory.UNKNOWN,
        confidence=0.5,
        triage_engine=TriageEngine.COGNITIVE_LLM,
        explanation="",
        is_application_bug=False,
    )
    assert diag.explanation == ""


# ---------------------------------------------------------------------------
# DI-12 (OD-DI-04 = Option A): Low-confidence policy matrix
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("confidence", [0.0, 0.69, 0.70, 0.71, 1.0])
def test_od_di_04_application_bug_preserved_at_all_confidences(confidence: float) -> None:
    response = DiagnosisResponseSchema(
        category=FailureCategory.APPLICATION_BUG,
        confidence=confidence,
        explanation="Suspected app bug.",
    )
    service = DiagnosisService(
        rule_classifier=_StubRuleClassifier(None),
        cognitive_classifier=_StubCognitiveClassifier(response),
    )
    diag = service.diagnose(_make_evidence())
    assert diag.canonical_category == FailureCategory.APPLICATION_BUG
    assert diag.is_application_bug is True
    assert diag.confidence == confidence


@pytest.mark.parametrize(
    "category",
    [FailureCategory.TEST_OUTDATED, FailureCategory.INVALID_GENERATED_TEST],
)
@pytest.mark.parametrize(
    "confidence,expect_downgrade",
    [
        (0.0, True),
        (0.69, True),
        (0.70, False),
        (0.71, False),
        (1.0, False),
    ],
)
def test_od_di_04_speculative_categories_downgraded_below_0_70(
    category: FailureCategory,
    confidence: float,
    expect_downgrade: bool,
) -> None:
    response = DiagnosisResponseSchema(
        category=category,
        confidence=confidence,
        explanation="Original explanation.",
    )
    service = DiagnosisService(
        rule_classifier=_StubRuleClassifier(None),
        cognitive_classifier=_StubCognitiveClassifier(response),
    )
    diag = service.diagnose(_make_evidence())
    assert diag.confidence == confidence
    assert diag.is_application_bug is False
    if expect_downgrade:
        assert diag.canonical_category == FailureCategory.UNKNOWN
        assert category.value in diag.explanation
        assert "UNKNOWN" in diag.explanation
    else:
        assert diag.canonical_category == category
        assert diag.explanation == "Original explanation."


@pytest.mark.parametrize(
    "category",
    [
        FailureCategory.UNKNOWN,
        FailureCategory.ENVIRONMENT_FAILURE,
        FailureCategory.CONFIGURATION_ERROR,
    ],
)
def test_od_di_04_non_speculative_categories_not_downgraded_below_0_70(
    category: FailureCategory,
) -> None:
    response = DiagnosisResponseSchema(
        category=category,
        confidence=0.40,
        explanation="Keep category.",
    )
    service = DiagnosisService(
        rule_classifier=_StubRuleClassifier(None),
        cognitive_classifier=_StubCognitiveClassifier(response),
    )
    diag = service.diagnose(_make_evidence())
    assert diag.canonical_category == category
    assert diag.confidence == 0.40
    assert diag.is_application_bug is False
    assert diag.explanation == "Keep category."


@pytest.mark.parametrize(
    "category",
    [FailureCategory.TEST_OUTDATED, FailureCategory.INVALID_GENERATED_TEST],
)
def test_od_di_04_engine_1_deterministic_result_never_downgraded(
    category: FailureCategory,
) -> None:
    rule_result = RuleClassificationResult(
        category=category,
        confidence=0.50,
        explanation="Deterministic rule match.",
    )
    service = DiagnosisService(
        rule_classifier=_StubRuleClassifier(rule_result),
        llm_service=_FailingLLMService(),  # type: ignore[arg-type]
    )
    diag = service.diagnose(_make_evidence())
    assert diag.triage_engine == TriageEngine.DETERMINISTIC_RULE
    assert diag.canonical_category == category
    assert diag.confidence == 0.50
    assert diag.explanation == "Deterministic rule match."


def test_od_di_04_internal_llm_failure_fallback_never_downgraded() -> None:
    service = DiagnosisService(
        rule_classifier=_StubRuleClassifier(None),
        llm_service=_FailingLLMService(),  # type: ignore[arg-type]
    )
    diag = service.diagnose(_make_evidence())
    assert diag.triage_engine == TriageEngine.COGNITIVE_LLM
    assert diag.canonical_category == FailureCategory.LLM_FAILURE
    assert diag.is_application_bug is False
