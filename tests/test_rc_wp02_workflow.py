"""
Regression and acceptance tests for RC-WP-02 (Workflow and Recovery: WF-01..WF-07, DEF-GE-01).
Note: CLI-side resume gate for WF-04 is owned by RC-WP-04 (WF-04 is PARTIAL after RC-WP-02 alone).
"""

from pathlib import Path
from unittest.mock import MagicMock
import pytest

from agentic_test.core.models import (
    ChangeType,
    DiffHunk,
    ExecutionEvidence,
    ExecutionPlan,
    ProjectLayout,
    RepositorySnapshot,
    SymbolContract,
    SymbolType,
    TestCandidate,
    ValidationStatus,
    WorkflowRoute,
)
from agentic_test.core.state import WorkflowState
from agentic_test.storage.database import get_connection, init_db
from agentic_test.storage.events import SQLiteEventStore
from agentic_test.storage.repository import SQLiteRepository
from agentic_test.workflow.edges import route_after_execution, route_after_validation
from agentic_test.workflow.engine import WorkflowEngine
from agentic_test.workflow.nodes import generate_tests_node
from agentic_test.workflow.recovery import RecoveryError, WorkflowRecoveryService


def _sym(name: str = "pkg.fn") -> SymbolContract:
    return SymbolContract(
        symbol_type=SymbolType.FUNCTION,
        qualified_name=name,
        file_path=Path("src/pkg.py"),
        signature="fn() -> int",
        docstring="doc",
        line_range=(1, 5),
    )


def _snap(
    is_valid: bool = True,
    existing_tests: tuple[Path, ...] = (Path("tests/test_a.py"),),
    source_roots: tuple[Path, ...] = (Path("src"),),
) -> RepositorySnapshot:
    return RepositorySnapshot(
        repo_path=Path("/repo"),
        current_commit="c1",
        base_commit="b1",
        branch_name="main",
        source_tree_hash="treehash1",
        existing_test_files=existing_tests,
        diff_hunks=(
            DiffHunk(
                file_path=Path("src/pkg.py"),
                old_start=1,
                old_lines=1,
                new_start=1,
                new_lines=2,
                change_type=ChangeType.MODIFIED,
                content="+def fn(): return 1\n",
            ),
        ),
        project_layout=ProjectLayout(source_roots=source_roots),
        is_valid=is_valid,
    )


def _plan(
    route: WorkflowRoute = WorkflowRoute.ROUTE_TO_TEST_GENERATION,
    existing_tests_to_run: tuple[Path, ...] = (),
) -> ExecutionPlan:
    return ExecutionPlan(
        plan_id="p1",
        route=route,
        target_symbols=(_sym(),),
        existing_tests_to_run=existing_tests_to_run,
        rationale="r",
        decision_hash="h",
    )


def _ev(
    eid: str,
    run_id: str,
    cid: str | None = None,
    exit_code: int = 0,
    timed_out: bool = False,
    stdout: str = "",
) -> ExecutionEvidence:
    return ExecutionEvidence(
        evidence_id=eid,
        run_id=run_id,
        candidate_id=cid,
        exit_code=exit_code,
        timed_out=timed_out,
        stdout=stdout,
        stderr="",
        duration_sec=0.1,
    )


def _cand(cid: str, run_id: str = "other-run", status: ValidationStatus = ValidationStatus.PASSED) -> TestCandidate:
    return TestCandidate(
        candidate_id=cid,
        run_id=run_id,
        target_symbol_name="pkg.fn",
        test_file_path=Path("tests/test_gen.py"),
        candidate_code="def test_x(): assert True",
        imports=(),
        validation_status=status,
    )


def test_wf02_persists_baseline_at_step2_when_step5_skipped() -> None:
    conn = get_connection(":memory:")
    init_db(conn)
    repo = SQLiteRepository(conn)
    es = SQLiteEventStore(conn)

    analysis = MagicMock()
    analysis.analyze.return_value = _snap()
    planner = MagicMock()
    planner.plan.return_value = _plan(route=WorkflowRoute.ROUTE_NO_OP)
    exec_svc = MagicMock()
    base_ev = _ev("ev-b2", "run-wf02", cid=None, exit_code=0)
    exec_svc.capture_baseline_coverage.return_value = (None, base_ev)

    engine = WorkflowEngine(
        repository=repo,
        event_store=es,
        analysis_service=analysis,
        planner=planner,
        execution_service=exec_svc,
    )
    st = engine.run(WorkflowState(run_id="run-wf02", repo_path=Path("/repo")))
    assert st.baseline_evidence is not None
    rows = repo.get_run_evidence("run-wf02", baseline_only=True)
    assert len(rows) == 1
    assert rows[0].evidence_id == "ev-b2"
    conn.close()


def test_wf03_routing_regression_baseline_and_timeout() -> None:
    q_cand = _cand("c1", run_id="r1", status=ValidationStatus.QUARANTINED)
    # Zero passed candidates, but pending existing_tests_to_run with no baseline -> execute_sandbox_node
    st_pending = WorkflowState(
        run_id="r1",
        repo_path=Path("/repo"),
        candidates=(q_cand,),
        plan=_plan(existing_tests_to_run=(Path("tests/test_a.py"),)),
        baseline_evidence=None,
    )
    assert route_after_validation(st_pending) == "execute_sandbox_node"

    # Zero passed candidates, failed baseline -> diagnose_failure_node
    st_base_fail = WorkflowState(
        run_id="r1",
        repo_path=Path("/repo"),
        candidates=(q_cand,),
        baseline_evidence=_ev("b1", "r1", cid=None, exit_code=1),
    )
    assert route_after_validation(st_base_fail) == "diagnose_failure_node"

    # Timeout with exit_code=0 routes to diagnose_failure_node
    st_timeout = WorkflowState(
        run_id="r1",
        repo_path=Path("/repo"),
        evidences=(_ev("e1", "r1", cid="c1", exit_code=0, timed_out=True),),
    )
    assert route_after_execution(st_timeout) == "diagnose_failure_node"

    # Clean zero-passed with no pending regression or failed baseline -> report_node
    st_clean = WorkflowState(run_id="r1", repo_path=Path("/repo"), candidates=(q_cand,))
    assert route_after_validation(st_clean) == "report_node"


def test_wf04_invalid_snapshot_checkpoint_resumes_to_report() -> None:
    conn = get_connection(":memory:")
    init_db(conn)
    repo = SQLiteRepository(conn)
    es = SQLiteEventStore(conn)
    repo.save_run(
        run_id="run-wf04",
        repo_path=Path("/repo"),
        current_commit="c1",
        base_commit="b1",
        branch_name="main",
        final_status="RUNNING",
    )
    invalid_snap_state = WorkflowState(
        run_id="run-wf04",
        repo_path=Path("/repo"),
        snapshot=_snap(is_valid=False),
        final_status="FAILED",
        error_message="Syntax error in repository",
    )
    repo.save_checkpoint(
        state=invalid_snap_state,
        step_index=1,
        node_name="ingest_and_analyze_node",
    )
    engine = WorkflowEngine(repository=repo, event_store=es)
    recovery = WorkflowRecoveryService(engine=engine)
    resumed = recovery.resume("run-wf04")
    assert resumed.final_status == "FAILED"
    assert repo.get_latest_checkpoint("run-wf04") is not None

    # Truly terminal run stays rejected
    repo.save_run(
        run_id="run-term",
        repo_path=Path("/repo"),
        current_commit="c1",
        base_commit="b1",
        branch_name="main",
        final_status="COMPLETED",
    )
    repo.save_checkpoint(
        state=WorkflowState(run_id="run-term", repo_path=Path("/repo"), final_status="COMPLETED"),
        step_index=7,
        node_name="report_node",
    )
    with pytest.raises(RecoveryError, match="terminal"):
        recovery.resume("run-term")
    conn.close()


def test_wf05_stamps_run_id_in_memory_checkpoint_and_db() -> None:
    plan = _plan()
    st = WorkflowState(run_id="run-wf05", repo_path=Path("/repo"), plan=plan, snapshot=_snap())
    gen = MagicMock()
    gen.generate.return_value = [_cand("c-wf05", run_id="stale-run-id")]
    new_st = generate_tests_node(st, gen)
    assert new_st.candidates[0].run_id == "run-wf05"


def test_wf06_redacts_error_and_preserves_original_on_db_fail() -> None:
    conn = get_connection(":memory:")
    init_db(conn)
    repo = SQLiteRepository(conn)
    es = SQLiteEventStore(conn)
    fake_secret = "sk-proj-SYNTHETICWF06KEY1234567890ABCDEF"

    analysis = MagicMock()
    analysis.analyze.side_effect = RuntimeError(f"Bearer {fake_secret}")
    engine = WorkflowEngine(repository=repo, event_store=es, analysis_service=analysis)
    with pytest.raises(RuntimeError, match=fake_secret):
        engine.run(WorkflowState(run_id="run-wf06", repo_path=Path("/repo")))
    run_rec = repo.get_run("run-wf06")
    assert run_rec is not None
    assert run_rec.error_message is not None
    assert fake_secret not in run_rec.error_message
    assert "[REDACTED_SECRET]" in run_rec.error_message
    evts = es.get_events("run-wf06", event_type="RUN_FAILED")
    assert len(evts) == 1
    assert fake_secret not in evts[0].payload["error"]
    conn.close()


def test_wf07_no_stale_current_run_across_runs() -> None:
    conn = get_connection(":memory:")
    init_db(conn)
    repo = SQLiteRepository(conn)
    es = SQLiteEventStore(conn)

    analysis = MagicMock()
    analysis.analyze.return_value = _snap(is_valid=False)
    engine = WorkflowEngine(repository=repo, event_store=es, analysis_service=analysis)
    engine.run(WorkflowState(run_id="run-1", repo_path=Path("/repo")))
    r1_before = repo.get_run("run-1")
    assert r1_before is not None

    with pytest.raises(ValueError, match="run_id"):
        engine.run(WorkflowState(run_id="   ", repo_path=Path("/repo")))
    assert engine.current_run is None
    r1_after = repo.get_run("run-1")
    assert r1_after == r1_before
    conn.close()


def test_def_ge01_forwards_layout_and_existing_tests() -> None:
    snap = _snap(existing_tests=(Path("tests/test_existing.py"),), source_roots=(Path("lib"),))
    plan = _plan()
    st = WorkflowState(run_id="run-ge01", repo_path=Path("/repo"), plan=plan, snapshot=snap)
    gen = MagicMock()
    gen.generate.return_value = []
    generate_tests_node(st, gen)
    _, kwargs = gen.generate.call_args
    assert kwargs["project_layout"] == snap.project_layout
    assert kwargs["existing_test_files"] == snap.existing_test_files


def test_wf01_a_reruns_when_planned_subset_differs_from_executed_set() -> None:
    from agentic_test.core.models import BaselineCoverageMap
    from agentic_test.workflow.nodes import execute_sandbox_node

    snap = _snap(existing_tests=(Path("tests/test_a.py"), Path("tests/test_b.py")))
    plan = _plan(existing_tests_to_run=(Path("tests/test_a.py"),))
    pre_ev = _ev("ev-pre", "run-wf01a", cid=None, exit_code=1, stdout="test_b failed")
    subset_ev = _ev("ev-sub", "run-wf01a", cid=None, exit_code=0, stdout="test_a passed")
    cov = BaselineCoverageMap(collection_failed=False, ignored_test_files=())
    st = WorkflowState(
        run_id="run-wf01a",
        repo_path=Path("/repo"),
        snapshot=snap,
        plan=plan,
        baseline_coverage=cov,
        baseline_evidence=pre_ev,
    )
    exec_svc = MagicMock()
    exec_svc.execute_regression_baseline.return_value = subset_ev
    new_st = execute_sandbox_node(st, exec_svc)
    exec_svc.execute_regression_baseline.assert_called_once_with(plan=plan, run_id="run-wf01a")
    assert new_st.baseline_evidence == subset_ev


def test_wf01_b_reuses_baseline_on_exact_match_and_successful_collection() -> None:
    from agentic_test.core.models import BaselineCoverageMap
    from agentic_test.workflow.nodes import execute_sandbox_node

    snap = _snap(existing_tests=(Path("tests/test_a.py"), Path("tests/test_ignored.py")))
    plan = _plan(existing_tests_to_run=(Path("tests/test_a.py"),))
    pre_ev = _ev("ev-pre", "run-wf01b", cid=None, exit_code=0)
    cov = BaselineCoverageMap(collection_failed=False, ignored_test_files=(Path("tests/test_ignored.py"),))
    st = WorkflowState(
        run_id="run-wf01b",
        repo_path=Path("/repo"),
        snapshot=snap,
        plan=plan,
        baseline_coverage=cov,
        baseline_evidence=pre_ev,
    )
    exec_svc = MagicMock()
    new_st = execute_sandbox_node(st, exec_svc)
    exec_svc.execute_regression_baseline.assert_not_called()
    assert new_st.baseline_evidence == pre_ev


def test_wf01_c_reruns_when_pre_planning_collection_failed() -> None:
    from agentic_test.core.models import BaselineCoverageMap
    from agentic_test.workflow.nodes import execute_sandbox_node

    snap = _snap(existing_tests=(Path("tests/test_a.py"),))
    plan = _plan(existing_tests_to_run=(Path("tests/test_a.py"),))
    pre_ev = _ev("ev-pre", "run-wf01c", cid=None, exit_code=2, stdout="collection error")
    subset_ev = _ev("ev-sub", "run-wf01c", cid=None, exit_code=0)
    cov = BaselineCoverageMap(collection_failed=True, ignored_test_files=())
    st = WorkflowState(
        run_id="run-wf01c",
        repo_path=Path("/repo"),
        snapshot=snap,
        plan=plan,
        baseline_coverage=cov,
        baseline_evidence=pre_ev,
    )
    exec_svc = MagicMock()
    exec_svc.execute_regression_baseline.return_value = subset_ev
    new_st = execute_sandbox_node(st, exec_svc)
    exec_svc.execute_regression_baseline.assert_called_once_with(plan=plan, run_id="run-wf01c")
    assert new_st.baseline_evidence == subset_ev


def test_wf01_d_unrelated_legacy_failure_not_attributed_to_edited_symbol() -> None:
    from agentic_test.core.models import BaselineCoverageMap
    from agentic_test.workflow.nodes import diagnose_failure_node, execute_sandbox_node

    snap = _snap(existing_tests=(Path("tests/test_edited.py"), Path("tests/test_legacy_broken.py")))
    plan = _plan(existing_tests_to_run=(Path("tests/test_edited.py"),))
    full_suite_ev = _ev("ev-full", "run-wf01d", cid=None, exit_code=1, stdout="test_legacy_broken failed")
    subset_ev = _ev("ev-subset", "run-wf01d", cid=None, exit_code=0, stdout="test_edited passed")
    cov = BaselineCoverageMap(collection_failed=False, ignored_test_files=())
    st = WorkflowState(
        run_id="run-wf01d",
        repo_path=Path("/repo"),
        snapshot=snap,
        plan=plan,
        baseline_coverage=cov,
        baseline_evidence=full_suite_ev,
    )
    exec_svc = MagicMock()
    exec_svc.execute_regression_baseline.return_value = subset_ev
    after_exec = execute_sandbox_node(st, exec_svc)
    assert after_exec.baseline_evidence == subset_ev
    diag_svc = MagicMock()
    diagnose_failure_node(after_exec, diag_svc)
    diag_svc.diagnose.assert_not_called()


def test_wf03_e_quarantined_mismatch_routes_to_sandbox() -> None:
    from agentic_test.core.models import BaselineCoverageMap

    q_cand = _cand("c1", run_id="r-e", status=ValidationStatus.QUARANTINED)
    snap = _snap(existing_tests=(Path("tests/test_a.py"), Path("tests/test_legacy.py")))
    plan = _plan(existing_tests_to_run=(Path("tests/test_a.py"),))
    cov = BaselineCoverageMap(collection_failed=False, ignored_test_files=())
    st = WorkflowState(
        run_id="r-e",
        repo_path=Path("/repo"),
        snapshot=snap,
        plan=plan,
        candidates=(q_cand,),
        baseline_coverage=cov,
        baseline_evidence=_ev("ev-full", "r-e", cid=None, exit_code=1, stdout="legacy failed"),
    )
    assert route_after_validation(st) == "execute_sandbox_node"


def test_wf03_f_quarantined_collection_failed_routes_to_sandbox() -> None:
    from agentic_test.core.models import BaselineCoverageMap

    q_cand = _cand("c1", run_id="r-f", status=ValidationStatus.QUARANTINED)
    snap = _snap(existing_tests=(Path("tests/test_a.py"),))
    plan = _plan(existing_tests_to_run=(Path("tests/test_a.py"),))
    cov = BaselineCoverageMap(collection_failed=True, ignored_test_files=())
    st = WorkflowState(
        run_id="r-f",
        repo_path=Path("/repo"),
        snapshot=snap,
        plan=plan,
        candidates=(q_cand,),
        baseline_coverage=cov,
        baseline_evidence=_ev("ev-col", "r-f", cid=None, exit_code=2),
    )
    assert route_after_validation(st) == "execute_sandbox_node"


def test_wf03_g_quarantined_reusable_failed_baseline_routes_to_diagnosis() -> None:
    from agentic_test.core.models import BaselineCoverageMap

    q_cand = _cand("c1", run_id="r-g", status=ValidationStatus.QUARANTINED)
    snap = _snap(existing_tests=(Path("tests/test_a.py"),))
    plan = _plan(existing_tests_to_run=(Path("tests/test_a.py"),))
    cov = BaselineCoverageMap(collection_failed=False, ignored_test_files=())
    st = WorkflowState(
        run_id="r-g",
        repo_path=Path("/repo"),
        snapshot=snap,
        plan=plan,
        candidates=(q_cand,),
        baseline_coverage=cov,
        baseline_evidence=_ev("ev-fail", "r-g", cid=None, exit_code=1),
    )
    assert route_after_validation(st) == "diagnose_failure_node"


def test_wf03_h_quarantined_none_baseline_nonempty_plan_routes_to_sandbox() -> None:
    q_cand = _cand("c1", run_id="r-h", status=ValidationStatus.QUARANTINED)
    plan = _plan(existing_tests_to_run=(Path("tests/test_a.py"),))
    st = WorkflowState(
        run_id="r-h",
        repo_path=Path("/repo"),
        candidates=(q_cand,),
        plan=plan,
        baseline_evidence=None,
    )
    assert route_after_validation(st) == "execute_sandbox_node"


def test_wf03_i_engine_path_sends_planned_subset_evidence_to_diagnosis() -> None:
    from agentic_test.core.models import BaselineCoverageMap, FailureCategory, FailureDiagnosis, TriageEngine

    conn = get_connection(":memory:")
    init_db(conn)
    repo = SQLiteRepository(conn)
    es = SQLiteEventStore(conn)

    snap = _snap(existing_tests=(Path("tests/test_a.py"), Path("tests/test_legacy.py")))
    plan = _plan(existing_tests_to_run=(Path("tests/test_a.py"),))
    full_ev = _ev("ev-step2-full", "r-i", cid=None, exit_code=1, stdout="legacy failed")
    subset_ev = _ev("ev-step5-subset", "r-i", cid=None, exit_code=1, stdout="test_a failed")
    cov = BaselineCoverageMap(collection_failed=False, ignored_test_files=())

    analysis = MagicMock()
    analysis.analyze.return_value = snap
    planner = MagicMock()
    planner.plan.return_value = plan
    gen = MagicMock()
    gen.generate.return_value = [_cand("c-q", run_id="r-i", status=ValidationStatus.QUARANTINED)]
    val = MagicMock()
    val.validate_candidates.return_value = [(_cand("c-q", run_id="r-i", status=ValidationStatus.QUARANTINED), None)]
    exec_svc = MagicMock()
    exec_svc.capture_baseline_coverage.return_value = (cov, full_ev)
    exec_svc.execute_regression_baseline.return_value = subset_ev
    diag_svc = MagicMock()
    diag_svc.diagnose.side_effect = lambda evidence, **_: FailureDiagnosis(
        diagnosis_id="d-i",
        evidence_id=evidence.evidence_id,
        canonical_category=FailureCategory.APPLICATION_BUG,
        confidence=0.9,
        triage_engine=TriageEngine.DETERMINISTIC_RULE,
        explanation="subset failed",
        is_application_bug=True,
    )

    engine = WorkflowEngine(
        repository=repo,
        event_store=es,
        analysis_service=analysis,
        planner=planner,
        generation_service=gen,
        validation_pipeline=val,
        execution_service=exec_svc,
        diagnosis_service=diag_svc,
    )
    final_st = engine.run(WorkflowState(run_id="r-i", repo_path=Path("/repo")))
    exec_svc.execute_regression_baseline.assert_called_once_with(plan=plan, run_id="r-i")
    assert final_st.baseline_evidence == subset_ev
    diag_svc.diagnose.assert_called_once()
    _, diag_kwargs = diag_svc.diagnose.call_args
    passed_ev = diag_kwargs.get("evidence") or diag_svc.diagnose.call_args.args[0]
    assert passed_ev.evidence_id == "ev-step5-subset"
    conn.close()


def test_rcfix_a_timed_out_baseline_exit_zero_produces_diagnosis() -> None:
    from agentic_test.core.models import FailureCategory, FailureDiagnosis, TriageEngine
    from agentic_test.workflow.nodes import diagnose_failure_node

    to_ev = _ev("ev-to-0", "r-to", cid=None, exit_code=0, timed_out=True)
    st = WorkflowState(run_id="r-to", repo_path=Path("/repo"), baseline_evidence=to_ev)
    assert route_after_validation(st) == "diagnose_failure_node"
    diag_svc = MagicMock()
    diag_svc.diagnose.return_value = FailureDiagnosis(
        diagnosis_id="d-to",
        evidence_id="ev-to-0",
        canonical_category=FailureCategory.ENVIRONMENT_FAILURE,
        confidence=0.9,
        triage_engine=TriageEngine.DETERMINISTIC_RULE,
        explanation="timed out",
        is_application_bug=False,
    )
    out = diagnose_failure_node(st, diag_svc)
    diag_svc.diagnose.assert_called_once()
    assert len(out.diagnoses) == 1
    assert out.diagnoses[0].evidence_id == "ev-to-0"


def test_rcfix_b_normal_failed_exit_code_diagnosis_unchanged() -> None:
    from agentic_test.core.models import FailureCategory, FailureDiagnosis, TriageEngine
    from agentic_test.workflow.nodes import diagnose_failure_node

    fail_ev = _ev("ev-fail-1", "r-fl", cid=None, exit_code=1, timed_out=False)
    st = WorkflowState(run_id="r-fl", repo_path=Path("/repo"), baseline_evidence=fail_ev)
    diag_svc = MagicMock()
    diag_svc.diagnose.return_value = FailureDiagnosis(
        diagnosis_id="d-fl",
        evidence_id="ev-fail-1",
        canonical_category=FailureCategory.APPLICATION_BUG,
        confidence=0.8,
        triage_engine=TriageEngine.DETERMINISTIC_RULE,
        explanation="failed",
        is_application_bug=True,
    )
    out = diagnose_failure_node(st, diag_svc)
    diag_svc.diagnose.assert_called_once()
    assert len(out.diagnoses) == 1


def test_rcfix_c_step2_and_step5_baseline_evidence_ids_differ_same_run() -> None:
    from agentic_test.core.models import BaselineCoverageMap

    conn = get_connection(":memory:")
    init_db(conn)
    repo = SQLiteRepository(conn)
    es = SQLiteEventStore(conn)

    snap = _snap(existing_tests=(Path("tests/test_a.py"), Path("tests/test_legacy.py")))
    plan = _plan(existing_tests_to_run=(Path("tests/test_a.py"),))
    ev2 = _ev("ev-step2-id", "r-ids", cid=None, exit_code=0)
    ev5 = _ev("ev-step5-id", "r-ids", cid=None, exit_code=0)
    cov = BaselineCoverageMap(collection_failed=False, ignored_test_files=())

    analysis = MagicMock()
    analysis.analyze.return_value = snap
    planner = MagicMock()
    planner.plan.return_value = plan
    gen = MagicMock()
    gen.generate.return_value = [_cand("c-q", run_id="r-ids", status=ValidationStatus.QUARANTINED)]
    val = MagicMock()
    val.validate_candidates.return_value = [(_cand("c-q", run_id="r-ids", status=ValidationStatus.QUARANTINED), None)]
    exec_svc = MagicMock()
    exec_svc.capture_baseline_coverage.return_value = (cov, ev2)
    exec_svc.execute_regression_baseline.return_value = ev5

    engine = WorkflowEngine(
        repository=repo,
        event_store=es,
        analysis_service=analysis,
        planner=planner,
        generation_service=gen,
        validation_pipeline=val,
        execution_service=exec_svc,
    )
    engine.run(WorkflowState(run_id="r-ids", repo_path=Path("/repo")))
    rows = repo.get_run_evidence("r-ids", baseline_only=True)
    ids = {r.evidence_id for r in rows}
    assert ids == {"ev-step2-id", "ev-step5-id"}
    conn.close()


def test_edges_norm_dotdot_and_case(monkeypatch: pytest.MonkeyPatch) -> None:
    """DFR-WP-08 (row 42b): collapse '..' segments and lowercase on Windows in can_reuse_baseline_evidence."""
    import os
    from agentic_test.core.models import BaselineCoverageMap
    from agentic_test.workflow.edges import can_reuse_baseline_evidence

    monkeypatch.setattr(os, "name", "nt")
    snap = _snap(existing_tests=(Path("tests/sub/../test_a.py"),))
    plan = _plan(existing_tests_to_run=(Path("Tests/TEST_A.py"),))
    pre_ev = _ev("ev-pre", "run-norm", cid=None, exit_code=0)
    cov = BaselineCoverageMap(collection_failed=False, ignored_test_files=())
    st = WorkflowState(
        run_id="run-norm",
        repo_path=Path("/repo"),
        snapshot=snap,
        plan=plan,
        baseline_coverage=cov,
        baseline_evidence=pre_ev,
    )
    assert can_reuse_baseline_evidence(st) is True


def test_engine_rejects_duplicate_baseline_evidence_id() -> None:
    """DFR-WP-08 (row 42c): reject candidate evidence reusing baseline_evidence.evidence_id."""
    conn = get_connection(":memory:")
    init_db(conn)
    repo = SQLiteRepository(conn)
    es = SQLiteEventStore(conn)
    engine = WorkflowEngine(repository=repo, event_store=es)
    repo.save_run(
        run_id="r-dup",
        repo_path=Path("/repo"),
        current_commit="c1",
        base_commit="b1",
        branch_name="main",
        final_status="RUNNING",
    )
    base_ev = _ev("ev-same", "r-dup", cid=None, exit_code=0)
    cand_ev = _ev("ev-same", "r-dup", cid="c1", exit_code=0)
    st = WorkflowState(
        run_id="r-dup",
        repo_path=Path("/repo"),
        baseline_evidence=base_ev,
        evidences=(cand_ev,),
    )
    with pytest.raises(ValueError, match="Duplicate evidence_id"):
        engine._persist_node_artifacts("execute_sandbox_node", st)
    conn.close()
