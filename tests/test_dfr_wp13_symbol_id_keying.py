"""DFR-WP-13 C3 tests: key workflow/nodes.py symbol lookup by compute_symbol_id (row 16e)."""

from pathlib import Path

from agentic_test.core.models import (
    ChangeType,
    DiffHunk,
    ExecutionEvidence,
    ExecutionPlan,
    FailureCategory,
    RepositorySnapshot,
    SymbolContract,
    SymbolType,
    TestCandidate,
    WorkflowRoute,
)
from agentic_test.core.state import WorkflowState
from agentic_test.diagnosis.llm_classifier import DiagnosisResponseSchema
from agentic_test.diagnosis.service import DiagnosisService
from agentic_test.generation.mock_llm import MockLLMService
from agentic_test.workflow.nodes import diagnose_failure_node


def test_dfr_wp13_duplicate_qualified_name_does_not_collide_in_diagnosis(tmp_path: Path) -> None:
    s1 = SymbolContract(
        qualified_name="helper",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("pkg_a/mod.py"),
        line_range=(1, 2),
        signature="def helper():",
    )
    s2 = SymbolContract(
        qualified_name="helper",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("pkg_b/mod.py"),
        line_range=(1, 2),
        signature="def helper():",
    )
    h_b = DiffHunk(
        file_path=Path("pkg_b/mod.py"),
        old_start=1,
        old_lines=1,
        new_start=1,
        new_lines=1,
        change_type=ChangeType.MODIFIED,
        content="+ # UNIQUE_MARKER_PKG_B",
    )
    snap = RepositorySnapshot(
        repo_path=tmp_path,
        current_commit="c1",
        base_commit="b1",
        branch_name="main",
        diff_hunks=(h_b,),
        affected_symbols=(s1, s2),
        source_tree_hash="h1",
        is_valid=True,
    )
    plan = ExecutionPlan(
        plan_id="p1",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        target_symbols=(s1, s2),
        rationale="test",
        decision_hash="dh",
    )
    cand = TestCandidate(
        candidate_id="cand-1",
        run_id="r-16e",
        target_symbol_name="helper",
        test_file_path=Path("tests/test_helper.py"),
        candidate_code="def test_helper(): assert False\n",
    )
    ev = ExecutionEvidence(
        evidence_id="ev-1",
        run_id="r-16e",
        candidate_id="cand-1",
        exit_code=1,
        stdout="ambiguous failure",
        stderr="",
        duration_sec=0.1,
    )
    st = WorkflowState(
        run_id="r-16e",
        repo_path=tmp_path,
        snapshot=snap,
        plan=plan,
        candidates=(cand,),
        evidences=(ev,),
    )
    mock_llm = MockLLMService(
        canned_responses=[
            DiagnosisResponseSchema(
                category=FailureCategory.UNKNOWN,
                confidence=0.2,
                explanation="unclear",
            )
        ]
    )
    svc = DiagnosisService(llm_service=mock_llm)
    diagnose_failure_node(st, svc)
    prompt = mock_llm.calls[0]["prompt"]
    # When two distinct symbols share qualified_name 'helper', node must NOT
    # silently misattribute candidate failure to pkg_b/mod.py (the last writer).
    assert "UNIQUE_MARKER_PKG_B" not in prompt
