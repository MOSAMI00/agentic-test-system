"""
Deterministic conditional edge routers for the Agentic Test Generation System.
Adheres strictly to Stage 3 Section 4.4.3 (Listing 4.3) and WBS 1.6.3A.

All routers are pure functions taking an immutable WorkflowState and returning
the exact name of the destination node to execute next.
"""

import os
import posixpath
from pathlib import Path

from agentic_test.core.models import ValidationStatus, WorkflowRoute
from agentic_test.core.state import WorkflowState


def can_reuse_baseline_evidence(state: WorkflowState) -> bool:
    """
    WF-01 / WF-03 (OD-RC-02 = A): reuse pre-planning baseline_evidence only when:
    1. baseline_evidence is present,
    2. state.baseline_coverage is not None and not collection_failed, and
    3. snapshot existing_test_files minus ignored_test_files equals
       plan.existing_tests_to_run (normalized POSIX relative paths).
    """
    if state.baseline_evidence is None or state.plan is None:
        return False
    if state.baseline_coverage is None or state.baseline_coverage.collection_failed:
        return False
    if state.snapshot is None:
        return False

    def _norm(p: Path) -> str:
        s = posixpath.normpath(p.as_posix().replace("\\", "/"))
        while s.startswith("./"):
            s = s[2:]
        return s.lower() if os.name == "nt" else s

    ignored = {_norm(p) for p in state.baseline_coverage.ignored_test_files}
    executed = {_norm(p) for p in state.snapshot.existing_test_files} - ignored
    planned = {_norm(p) for p in state.plan.existing_tests_to_run}
    return executed == planned


def route_after_analysis(state: WorkflowState) -> str:
    """
    Evaluates repository snapshot validity after static analysis (A-07b).

    Transitions:
    - snapshot.is_valid is False -> report_node (stop before planning, generation, and execution)
    - snapshot is valid (or absent) -> plan_execution_node
    """
    if state.snapshot is not None and not state.snapshot.is_valid:
        return "report_node"
    return "plan_execution_node"


def route_after_planning(state: WorkflowState) -> str:
    """
    Evaluates execution plan route to determine next workflow node.

    Transitions:
    - ROUTE_NO_OP -> report_node
    - ROUTE_TO_DOCKER_EXECUTION -> execute_sandbox_node
    - ROUTE_TO_TEST_GENERATION -> generate_tests_node

    :param state: Current immutable WorkflowState containing plan.
    :return: Name of target node.
    :raises ValueError: If state.plan is missing or route is unrecognized.
    """
    if state.plan is None:
        raise ValueError("ExecutionPlan is required for route_after_planning")

    if state.plan.route == WorkflowRoute.ROUTE_NO_OP:
        return "report_node"
    elif state.plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION:
        return "execute_sandbox_node"
    elif state.plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION:
        return "generate_tests_node"
    else:
        raise ValueError(f"Unrecognized WorkflowRoute: {state.plan.route}")


def route_after_validation(state: WorkflowState) -> str:
    """
    Evaluates multi-gate validation outcomes across test candidates.

    Transitions:
    - At least one candidate has validation_status == PASSED -> execute_sandbox_node
    - Pending regression tests with no baseline evidence yet -> execute_sandbox_node (WF-03)
    - Baseline evidence already failed or timed out -> diagnose_failure_node (WF-03)
    - Otherwise -> report_node

    :param state: Current immutable WorkflowState containing candidates.
    :return: Name of target node.
    """
    if any(c.validation_status == ValidationStatus.PASSED for c in state.candidates):
        return "execute_sandbox_node"
    if (
        state.plan is not None
        and state.plan.existing_tests_to_run
        and not can_reuse_baseline_evidence(state)
    ):
        return "execute_sandbox_node"
    if state.baseline_evidence is not None and (
        state.baseline_evidence.exit_code != 0 or state.baseline_evidence.timed_out
    ):
        return "diagnose_failure_node"
    return "report_node"


def route_after_execution(state: WorkflowState) -> str:
    """
    Evaluates sandbox execution outcomes across baseline and candidate evidences.

    Transitions:
    - Baseline evidence or any candidate evidence has exit_code != 0 or timed_out -> diagnose_failure_node
    - All evidences succeeded (exit_code == 0 and not timed_out) -> report_node

    :param state: Current immutable WorkflowState containing evidences.
    :return: Name of target node.
    """
    if state.baseline_evidence is not None and (
        state.baseline_evidence.exit_code != 0 or state.baseline_evidence.timed_out
    ):
        return "diagnose_failure_node"
    if any(ev.exit_code != 0 or ev.timed_out for ev in state.evidences):
        return "diagnose_failure_node"
    return "report_node"
