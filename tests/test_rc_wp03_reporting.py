"""
Regression and acceptance tests for RC-WP-03 (Reporting: RP-01 through RP-04).
Uses synthetic secrets and isolated temporary paths only.
"""

from pathlib import Path
import pytest

from agentic_test.core.models import (
    ExecutionEvidence,
    FailureCategory,
    FailureDiagnosis,
    TestCandidate,
    TriageEngine,
    ValidationStatus,
)
from agentic_test.core.state import WorkflowState
from agentic_test.reporting.exporter import export_run_artifacts


def _make_candidate(
    candidate_id: str = "cand-1",
    target_symbol_name: str = "pkg.mod.fn",
    code: str = "def test_ok():\n    assert True\n",
    imports: tuple[str, ...] = (),
    status: ValidationStatus = ValidationStatus.PASSED,
    quarantine_reason: str | None = None,
) -> TestCandidate:
    return TestCandidate(
        candidate_id=candidate_id,
        run_id="run-safe-1",
        target_symbol_name=target_symbol_name,
        test_file_path=Path("tests/test_ok.py"),
        candidate_code=code,
        imports=imports,
        validation_status=status,
        quarantine_reason=quarantine_reason,
    )


def test_rp01_rejects_run_id_traversal_without_writing_outside(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "escape"
    state = WorkflowState(run_id="../../escape", repo_path=repo)
    with pytest.raises(ValueError, match="run_id"):
        export_run_artifacts(state)
    assert not outside.exists()
    assert not (repo / ".agentic_test" / "escape").exists()


def test_rp01_rejects_symlink_escape_for_run_dir(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    runs_dir = repo / ".agentic_test" / "runs"
    runs_dir.mkdir(parents=True)
    target = tmp_path / "outside_target"
    target.mkdir()
    link = runs_dir / "run-sym-1"
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Symlinks not permitted in this Windows environment")

    state = WorkflowState(run_id="run-sym-1", repo_path=repo)
    with pytest.raises(ValueError, match="symlink|containment"):
        export_run_artifacts(state)
    assert not (target / "report.md").exists()


def test_rp02_passed_export_compiles_and_future_precedes_ordinary_import(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    cand = _make_candidate(
        candidate_id="cand-future",
        imports=("import os", "from __future__ import annotations"),
        code="def test_future_ok() -> None:\n    assert os is not None\n",
        status=ValidationStatus.PASSED,
    )
    state = WorkflowState(run_id="run-rp02", repo_path=repo, candidates=(cand,))
    run_dir = export_run_artifacts(state)
    assert run_dir is not None
    exported = list((run_dir / "candidates").glob("*.py"))
    assert len(exported) == 1
    src = exported[0].read_text(encoding="utf-8")
    compile(src, str(exported[0]), "exec")
    assert src.index("from __future__ import annotations") < src.index("import os")


def test_rp02_quarantine_preserves_py_txt_suffix_and_warning(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    cand = _make_candidate(
        candidate_id="cand-q",
        status=ValidationStatus.REJECTED_SECURITY,
        quarantine_reason="Blocked import",
    )
    state = WorkflowState(run_id="run-rp02-q", repo_path=repo, candidates=(cand,))
    run_dir = export_run_artifacts(state)
    assert run_dir is not None
    q_files = list((run_dir / "quarantine").glob("*.py.txt"))
    assert len(q_files) == 1
    content = q_files[0].read_text(encoding="utf-8")
    assert "non-executable artifact (.py.txt)" in content


def test_rp03_redacts_synthetic_secrets_in_report_and_quarantine(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    fake_secret = "sk-proj-SYNTHETICFAKEKEY1234567890ABCDEF"
    cand = _make_candidate(
        candidate_id="cand-sec",
        status=ValidationStatus.QUARANTINED,
        quarantine_reason=f"Header leak Bearer {fake_secret}",
    )
    ev = ExecutionEvidence(
        evidence_id="ev-sec",
        run_id="run-rp03",
        candidate_id="cand-sec",
        exit_code=1,
        stdout="",
        stderr=f"Authorization: Bearer {fake_secret}",
        traceback=f"RuntimeError: token={fake_secret}",
        duration_sec=0.5,
    )
    diag = FailureDiagnosis(
        diagnosis_id="diag-sec",
        evidence_id="ev-sec",
        canonical_category=FailureCategory.INVALID_GENERATED_TEST,
        confidence=0.9,
        triage_engine=TriageEngine.DETERMINISTIC_RULE,
        explanation=f"Leak detected: Bearer {fake_secret}",
        is_application_bug=False,
    )
    state = WorkflowState(
        run_id="run-rp03",
        repo_path=repo,
        candidates=(cand,),
        evidences=(ev,),
        diagnoses=(diag,),
        error_message=f"Fatal Bearer {fake_secret}",
    )
    run_dir = export_run_artifacts(state)
    assert run_dir is not None
    report_text = (run_dir / "report.md").read_text(encoding="utf-8")
    assert fake_secret not in report_text
    assert "[REDACTED_SECRET]" in report_text
    q_file = next((run_dir / "quarantine").glob("*.py.txt"))
    assert fake_secret not in q_file.read_text(encoding="utf-8")


def test_rp04_escapes_table_pipes_sizes_fences_and_handles_timed_out_exit_zero(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    cand = _make_candidate(
        candidate_id="cand-to",
        status=ValidationStatus.QUARANTINED,
        quarantine_reason="col1 | col2\nline2",
    )
    ev = ExecutionEvidence(
        evidence_id="ev-to",
        run_id="run-rp04",
        candidate_id="cand-to",
        exit_code=0,
        timed_out=True,
        stdout="",
        stderr="nested ``` fence\nline2",
        duration_sec=1.25,
    )
    state = WorkflowState(
        run_id="run-rp04",
        repo_path=repo,
        candidates=(cand,),
        evidences=(ev,),
    )
    run_dir = export_run_artifacts(state)
    assert run_dir is not None
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "col1 \\| col2" in report
    assert "TIMED OUT" in report
    assert "**YES**" in report
    assert "````text" in report
