"""
Tests for VE-WP-07 (EX-04, EX-05, EX-10, EX-11, EX-18).
Note: OD-EX-02 (EX-03, EX-07) adopted Option B (preserve existing percent_covered and empty '' contexts).
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from agentic_test.core.models import (
    ExecutionPlan,
    RepositorySnapshot,
    TestCandidate,
    ValidationStatus,
    WorkflowRoute,
)
from agentic_test.core.protocols.sandbox import ExecutionRawResult
from agentic_test.core.pytest_runner import PytestRunner
from agentic_test.execution.coverage import CoverageExtractor
from agentic_test.execution.mock_sandbox import MockSandboxManager
from agentic_test.execution.service import ExecutionService, SourceIntegrityError


def _make_plan(existing_tests: tuple[Path, ...] = ()) -> ExecutionPlan:
    return ExecutionPlan(
        plan_id="plan-wp07",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="VE-WP-07 test",
        decision_hash="hash-wp07",
        target_symbols=(),
        existing_tests_to_run=existing_tests,
    )


def _make_candidate() -> TestCandidate:
    return TestCandidate(
        candidate_id="cand-wp07",
        run_id="run-wp07",
        target_symbol_name="pkg.mod.fn",
        test_file_path=Path("tests/test_mod.py"),
        candidate_code="def test_ok():\n    assert True\n",
        imports=("import pytest",),
        validation_status=ValidationStatus.PASSED,
    )


# ---------------------------------------------------------------------------
# EX-04: execute_regression_baseline finally does NOT swallow SourceIntegrityError
# ---------------------------------------------------------------------------


def test_ex04_baseline_finally_does_not_swallow_source_integrity_error(tmp_path: Path) -> None:
    """SourceIntegrityError raised in execute_regression_baseline finally is never swallowed."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    (src_dir / "a.py").write_text("x = 1\n", encoding="utf-8")
    sandbox = MockSandboxManager()
    sandbox.enqueue_result(
        ExecutionRawResult(exit_code=0, stdout="1 passed in 0.01s\n", stderr="", duration_sec=0.1, timed_out=False, oom_killed=False)
    )
    svc = ExecutionService(
        sandbox_manager=sandbox,
        source_root=src_dir,
        scratch_root=tmp_path / "scratch",
    )
    plan = _make_plan(existing_tests=(Path("tests/test_a.py"),))

    with patch.object(svc, "_verify_source_integrity", side_effect=SourceIntegrityError("tampered")):
        with pytest.raises(SourceIntegrityError, match="tampered"):
            svc.execute_regression_baseline(plan=plan, run_id="run-wp07-bl")


# ---------------------------------------------------------------------------
# EX-05: raw_result.timed_out authoritative; no stderr false positives
# ---------------------------------------------------------------------------


def test_ex05_parse_test_outcomes_ignores_stderr_substring_false_positives() -> None:
    """Exit code 0 with 'timed out' or 'out of memory' in stderr is NOT timed_out/oom_killed."""
    runner = PytestRunner()
    summary = runner.parse_test_outcomes(
        stdout="1 passed in 0.05s\n",
        stderr="note: request timed out previously; out of memory check passed\n",
        exit_code=0,
    )
    assert summary.timed_out is False
    assert summary.oom_killed is False


def test_ex05_execute_uses_authoritative_raw_result_timed_out(tmp_path: Path) -> None:
    """ExecutionEvidence.timed_out comes from raw_result.timed_out, not stderr regex."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    sandbox = MockSandboxManager()
    sandbox.enqueue_result(
        ExecutionRawResult(
            exit_code=0,
            stdout="1 passed in 0.05s\n",
            stderr="warning: retry timed out once before succeeding\n",
            duration_sec=0.1,
            timed_out=False,
            oom_killed=False,
        )
    )
    svc = ExecutionService(
        sandbox_manager=sandbox,
        source_root=src_dir,
        staging_root=tmp_path / "staging",
        scratch_root=tmp_path / "scratch",
    )
    ev = svc.execute(plan=_make_plan(), candidates=[_make_candidate()], run_id="run-wp07-ex05")
    assert ev.timed_out is False


def test_ex05_execute_prefers_raw_result_timed_out_true_over_non_124_exit(tmp_path: Path) -> None:
    """When raw_result.timed_out is True and exit_code != 124, evidence.timed_out MUST be True."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    sandbox = MockSandboxManager()
    sandbox.enqueue_result(
        ExecutionRawResult(
            exit_code=1,
            stdout="0 passed\n",
            stderr="",
            duration_sec=30.0,
            timed_out=True,
            oom_killed=False,
        )
    )
    svc = ExecutionService(
        sandbox_manager=sandbox,
        source_root=src_dir,
        staging_root=tmp_path / "staging",
        scratch_root=tmp_path / "scratch",
    )
    ev = svc.execute(plan=_make_plan(), candidates=[_make_candidate()], run_id="run-wp07-ex05-true")
    assert ev.timed_out is True


# ---------------------------------------------------------------------------
# EX-10: anchored summary line & warnings summary stop
# ---------------------------------------------------------------------------


def test_ex10_find_summary_line_ignores_non_summary_in_seconds_line() -> None:
    """Lines like 'completed job in 2.5s' are not mistaken for pytest summary lines."""
    runner = PytestRunner()
    stdout = "3 passed in 0.12s\ncompleted cleanup in 2.5s\n"
    assert runner._find_summary_line(stdout) == "3 passed in 0.12s"


def test_ex10_extract_traceback_stops_before_warnings_summary() -> None:
    """Traceback extraction stops before === warnings summary ===."""
    runner = PytestRunner()
    stdout = (
        "=== FAILURES ===\n"
        "E   AssertionError: boom\n"
        "=== warnings summary ===\n"
        "SomeWarning: ignore me\n"
        "=== 1 failed, 1 warning in 0.10s ===\n"
    )
    tb = runner._extract_traceback(stdout, "", exit_code=1) or ""
    assert "AssertionError: boom" in tb
    assert "warnings summary" not in tb


# ---------------------------------------------------------------------------
# EX-11: calculate_deltas rejects bool; evidence_settings has threading.Lock
# ---------------------------------------------------------------------------


def test_ex11_calculate_deltas_rejects_bool() -> None:
    """calculate_deltas rejects bool values instead of treating True/False as 1/0."""
    ext = CoverageExtractor()
    with pytest.raises(ValueError, match="bool"):
        ext.calculate_deltas(True, 50.0)
    with pytest.raises(ValueError, match="bool"):
        ext.calculate_deltas(10.0, False)


def test_ex11_execution_service_has_evidence_settings_lock(tmp_path: Path) -> None:
    """ExecutionService guards _evidence_settings with a threading lock."""
    import threading

    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    svc = ExecutionService(sandbox_manager=MockSandboxManager(), source_root=src_dir)
    assert isinstance(svc._evidence_settings_lock, type(threading.Lock()))


# ---------------------------------------------------------------------------
# EX-18: reject leading '-' and control chars in pytest path tokens
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_path", ["-k", "--override-ini=x", "tests/a\x00b.py", "tests/a\nb.py"])
def test_ex18_validate_and_normalize_path_rejects_flags_and_control_chars(bad_path: str) -> None:
    """_validate_and_normalize_path rejects leading '-' and ASCII control characters."""
    with pytest.raises(ValueError):
        PytestRunner._validate_and_normalize_path(bad_path, "test_path")


# ---------------------------------------------------------------------------
# REV-VE-06: explicit exit_code == 2 outcome parsing test
# ---------------------------------------------------------------------------


def test_rev_ve_06_parse_test_outcomes_exit_code_2_reports_collection_interruption() -> None:
    """exit_code == 2 produces a collection/interruption diagnostic message."""
    runner = PytestRunner()
    summary = runner.parse_test_outcomes(
        stdout="collected 0 items / 1 error\n",
        stderr="",
        exit_code=2,
    )
    assert summary.exit_code == 2
    assert summary.errors == 1
    assert "interrupted" in summary.status_message.lower() or "collection" in summary.status_message.lower()
