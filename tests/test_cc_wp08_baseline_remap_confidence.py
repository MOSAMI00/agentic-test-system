"""
CC-WP-08 regression tests (CC-DI-02 Option A: reset confidence to 0.0 on baseline remap).
"""

from unittest.mock import MagicMock

from agentic_test.core.models import ExecutionEvidence, FailureCategory
from agentic_test.diagnosis.llm_classifier import (
    CognitiveLLMClassifier,
    DiagnosisResponseSchema,
)


def test_cc_di02_baseline_remap_resets_confidence_to_zero() -> None:
    evidence = ExecutionEvidence(
        evidence_id="ev-cc-di02",
        run_id="run-cc-di02",
        candidate_id=None,
        exit_code=1,
        stdout="AssertionError: baseline failed",
        stderr="",
        traceback="",
        duration_sec=0.1,
    )
    fake_llm = MagicMock()
    fake_llm.generate_structured.return_value = DiagnosisResponseSchema(
        category=FailureCategory.INVALID_GENERATED_TEST,
        confidence=0.92,
        explanation="LLM thought test was invalid",
    )
    classifier = CognitiveLLMClassifier(fake_llm)
    result = classifier.classify(evidence, candidate=None)

    assert result.category == FailureCategory.UNKNOWN
    assert result.confidence == 0.0
    assert "Baseline regression run cannot be classified as INVALID_GENERATED_TEST" in result.explanation
