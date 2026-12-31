"""DFR-WP-12 P3 characterization test: joined baseline diff is capped by Engine-2 budget (rows 33a, 33b)."""

from pathlib import Path

from agentic_test.core.models import (
    ChangeType,
    DiffHunk,
    ExecutionEvidence,
    FailureCategory,
    RepositorySnapshot,
)
from agentic_test.core.state import WorkflowState
from agentic_test.diagnosis.llm_classifier import DiagnosisResponseSchema
from agentic_test.diagnosis.service import DiagnosisService
from agentic_test.generation.mock_llm import MockLLMService
from agentic_test.workflow.nodes import diagnose_failure_node


def test_dfr_wp12_joined_diff_capped_by_engine2_budget(tmp_path: Path) -> None:
    huge = "x" * 20_000
    h1 = DiffHunk(file_path=Path("a.py"), old_start=1, old_lines=1, new_start=1, new_lines=1, change_type=ChangeType.MODIFIED, content=huge)
    h2 = DiffHunk(file_path=Path("b.py"), old_start=1, old_lines=1, new_start=1, new_lines=1, change_type=ChangeType.MODIFIED, content=huge)
    snap = RepositorySnapshot(
        repo_path=tmp_path,
        current_commit="c1",
        base_commit="b1",
        branch_name="main",
        diff_hunks=(h1, h2),
        source_tree_hash="h1",
        is_valid=True,
    )
    ev = ExecutionEvidence(evidence_id="ev-b", run_id="r-33", candidate_id=None, exit_code=1, stdout="ambiguous", stderr="", duration_sec=0.1)
    st = WorkflowState(run_id="r-33", repo_path=tmp_path, snapshot=snap, baseline_evidence=ev)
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
    assert "truncated" in prompt
    assert len(prompt) < 35_000
