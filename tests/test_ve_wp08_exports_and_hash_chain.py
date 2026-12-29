"""
Tests for VE-WP-08 (EX-12 lazy public exports, EX-13 chained INV-02 hashes).
Note: OD-EX-04 (EX-08) adopted Option B (preserve combined run; existing test unmodified).
"""

from pathlib import Path
from unittest.mock import patch

import pytest

import agentic_test.execution as exec_pkg
from agentic_test.core.models import (
    ExecutionPlan,
    TestCandidate,
    ValidationStatus,
    WorkflowRoute,
)
from agentic_test.core.protocols.sandbox import ExecutionRawResult
from agentic_test.execution.mock_sandbox import MockSandboxManager
from agentic_test.execution.service import ExecutionService, compute_tree_hash


def _make_plan() -> ExecutionPlan:
    return ExecutionPlan(
        plan_id="plan-wp08",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="VE-WP-08 test",
        decision_hash="hash-wp08",
        target_symbols=(),
        existing_tests_to_run=(),
    )


def _make_candidate(cid: str) -> TestCandidate:
    return TestCandidate(
        candidate_id=cid,
        run_id="run-wp08",
        target_symbol_name="pkg.mod.fn",
        test_file_path=Path(f"tests/test_{cid}.py"),
        candidate_code="def test_ok():\n    assert True\n",
        imports=("import pytest",),
        validation_status=ValidationStatus.PASSED,
    )


def _ok_result() -> ExecutionRawResult:
    return ExecutionRawResult(
        exit_code=0,
        stdout="1 passed in 0.01s\n",
        stderr="",
        duration_sec=0.1,
        timed_out=False,
        oom_killed=False,
    )


@pytest.mark.parametrize(
    "symbol",
    [
        "DockerSandboxManager",
        "is_docker_sdk_available",
        "CandidateStagingArea",
        "CollectionStagingArea",
        "format_candidate_artifact",
        "StagingError",
        "StagingPathError",
        "StagingValidationError",
        "CoverageSettings",
    ],
)
def test_ex12_execution_package_exports_lazy_symbols(symbol: str) -> None:
    """All EX-12 public symbols are listed in __all__ and resolvable lazily."""
    assert symbol in exec_pkg.__all__
    obj = getattr(exec_pkg, symbol)
    assert obj is not None


def test_ex13_execute_candidates_chains_inv02_hashes_n_plus_1(tmp_path: Path) -> None:
    """execute_candidates invokes compute_tree_hash N+1 times (not 2*N) for N=3 candidates."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    (src_dir / "mod.py").write_text("x = 1\n", encoding="utf-8")

    sandbox = MockSandboxManager()
    for _ in range(3):
        sandbox.enqueue_result(_ok_result())

    svc = ExecutionService(
        sandbox_manager=sandbox,
        source_root=src_dir,
        staging_root=tmp_path / "staging",
        scratch_root=tmp_path / "scratch",
    )
    candidates = [_make_candidate("c1"), _make_candidate("c2"), _make_candidate("c3")]

    with patch("agentic_test.execution.service.compute_tree_hash", wraps=compute_tree_hash) as mock_hash:
        evidences = svc.execute_candidates(plan=_make_plan(), candidates=candidates, run_id="run-wp08")

    assert len(evidences) == 3
    assert mock_hash.call_count == 4
