"""DFR-WP-16 W4-3 characterization test: empty existing_tests_to_run + failing baseline routes to diagnosis (row 42a)."""

from pathlib import Path

from agentic_test.core.models import ExecutionEvidence, ExecutionPlan, WorkflowRoute
from agentic_test.core.state import WorkflowState
from agentic_test.workflow.edges import route_after_validation


def test_dfr_wp16_42a_char_empty_existing_tests_failing_baseline_routes_to_diagnosis(
    tmp_path: Path,
) -> None:
    """Characterization (OD-DFR-42A): workflow/edges.py:103-107 routes failing baseline to diagnose_failure_node."""
    plan = ExecutionPlan(
        plan_id="p-42a",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        existing_tests_to_run=(),
        rationale="char",
        decision_hash="dh-42a",
    )
    ev = ExecutionEvidence(
        evidence_id="ev-b-42a",
        run_id="r-42a",
        candidate_id=None,
        exit_code=1,
        stdout="FAILED tests/test_unrelated.py::test_x",
        stderr="",
        duration_sec=0.1,
    )
    st = WorkflowState(
        run_id="r-42a",
        repo_path=tmp_path,
        plan=plan,
        baseline_evidence=ev,
    )
    assert route_after_validation(st) == "diagnose_failure_node"
