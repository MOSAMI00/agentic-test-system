"""DFR-WP-12 P2 tests: diagnosis budget reserve on RunBudgetTracker (row 11)."""

import pytest

from agentic_test.generation.exceptions import LLMRunAbortError
from agentic_test.generation.litellm_service import RunBudgetTracker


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
