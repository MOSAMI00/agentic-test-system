"""DFR-WP-12 P2 tests: diagnosis budget reserve on RunBudgetTracker (row 11)."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from agentic_test.cli.service_factory import default_create_workflow_engine
from agentic_test.diagnosis.llm_classifier import DiagnosisResponseSchema
from agentic_test.generation.exceptions import LLMRunAbortError
from agentic_test.generation.litellm_service import LiteLLMService, RunBudgetTracker


def test_dfr_wp12_diagnosis_reserve_prevents_generation_starvation() -> None:
    tracker = RunBudgetTracker(max_requests=10)
    assert tracker.diagnosis_reserve == 2

    for _ in range(8):
        tracker.record_preflight(purpose="generation")

    with pytest.raises(LLMRunAbortError, match="reserved"):
        tracker.record_preflight(purpose="generation")

    # Diagnosis can still consume the reserved 2 slots
    tracker.record_preflight(purpose="diagnosis")
    tracker.record_preflight(purpose="diagnosis")
    assert tracker.total_requests == 10

    with pytest.raises(LLMRunAbortError):
        tracker.record_preflight(purpose="diagnosis")


def test_dfr_wp12_reserve_minimum_one_for_small_caps() -> None:
    tracker = RunBudgetTracker(max_requests=3)
    assert tracker.diagnosis_reserve == 1
    tracker.record_preflight(purpose="generation")
    tracker.record_preflight(purpose="generation")
    with pytest.raises(LLMRunAbortError, match="reserved"):
        tracker.record_preflight(purpose="generation")
    tracker.record_preflight(purpose="diagnosis")
    assert tracker.total_requests == 3


def test_diagnosis_budget_reserve_prevents_starvation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through default_create_workflow_engine live wiring, generation cannot consume diagnosis reserve."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key-for-unit-test-only")
    fake_validation = MagicMock()
    fake_execution = MagicMock()
    fake_execution._sandbox_manager = MagicMock()

    engine = default_create_workflow_engine(
        db_path=tmp_path / "test.db",
        repo_path=tmp_path,
        offline=False,
        model="gpt-4o-mini",
        validation_pipeline=fake_validation,
        execution_service=fake_execution,
    )
    assert engine.generation_service is not None
    assert engine.diagnosis_service is not None
    gen_llm = engine.generation_service._llm_service
    diag_llm = engine.diagnosis_service._cognitive_classifier._llm_service
    assert isinstance(gen_llm, LiteLLMService)
    assert isinstance(diag_llm, LiteLLMService)
    assert gen_llm.budget_tracker is diag_llm.budget_tracker

    tracker = gen_llm.budget_tracker
    assert tracker.max_requests == 20
    assert tracker.diagnosis_reserve == 4

    fake_resp = MagicMock()
    fake_resp.choices = [
        MagicMock(
            finish_reason="stop",
            message=MagicMock(
                content='{"category":"UNKNOWN","confidence":0.5,"explanation":"ok"}',
                refusal=None,
            ),
        )
    ]
    with patch("litellm.completion", return_value=fake_resp):
        for _ in range(16):
            gen_llm.generate_structured(
                prompt="p",
                system_instruction="s",
                response_schema=DiagnosisResponseSchema,
            )
        with pytest.raises(LLMRunAbortError, match="reserved"):
            gen_llm.generate_structured(
                prompt="p",
                system_instruction="s",
                response_schema=DiagnosisResponseSchema,
            )
        for _ in range(4):
            diag_llm.generate_structured(
                prompt="p",
                system_instruction="s",
                response_schema=DiagnosisResponseSchema,
            )
    assert tracker.total_requests == 20
