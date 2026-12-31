"""DFR-WP-09 tests: pure report_node, post-commit export in WorkflowEngine, injected GitService."""

from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from agentic_test.core.models import (
    ExecutionPlan,
    RepositorySnapshot,
    WorkflowRoute,
)
from agentic_test.core.state import WorkflowState
from agentic_test.storage.database import get_connection, init_db
from agentic_test.storage.events import SQLiteEventStore
from agentic_test.storage.repository import SQLiteRepository
from agentic_test.workflow.engine import WorkflowEngine
from agentic_test.workflow.nodes import report_node


def _make_snap(repo: Path) -> RepositorySnapshot:
    return RepositorySnapshot(
        repo_path=repo,
        current_commit="c1",
        base_commit="b1",
        branch_name="main",
        source_tree_hash="h1",
        is_valid=True,
    )


def _make_plan() -> ExecutionPlan:
    return ExecutionPlan(
        plan_id="p-wp09",
        route=WorkflowRoute.ROUTE_NO_OP,
        rationale="noop",
        decision_hash="dh-wp09",
    )


def test_dfr_wp09_report_node_pure_no_disk_io(tmp_path: Path) -> None:
    state = WorkflowState(run_id="r-pure", repo_path=tmp_path, snapshot=_make_snap(tmp_path))
    called = False

    def _boom(_state: WorkflowState) -> None:
        nonlocal called
        called = True

    with patch("agentic_test.reporting.exporter.export_run_artifacts", side_effect=_boom):
        out = report_node(state)

    assert out.final_status == "COMPLETED"
    assert called is False


def test_dfr_wp09_engine_exports_after_terminal_commit(tmp_path: Path) -> None:
    conn = get_connection(":memory:")
    init_db(conn)
    repo = SQLiteRepository(conn)
    es = SQLiteEventStore(conn)
    analysis = MagicMock()
    analysis.analyze.return_value = _make_snap(tmp_path)
    planner = MagicMock()
    planner.plan.return_value = _make_plan()
    engine = WorkflowEngine(repository=repo, event_store=es, analysis_service=analysis, planner=planner)

    status_at_export: list[str] = []

    def _record_export(st: WorkflowState) -> None:
        run_rec = repo.get_run(st.run_id)
        assert run_rec is not None
        status_at_export.append(run_rec.final_status)

    with patch("agentic_test.reporting.exporter.export_run_artifacts", side_effect=_record_export):
        final = engine.run(WorkflowState(run_id="r-exp", repo_path=tmp_path))

    assert final.final_status == "COMPLETED"
    assert status_at_export == ["COMPLETED"]
    conn.close()


def test_dfr_wp09_engine_uses_injected_git_service(tmp_path: Path) -> None:
    conn = get_connection(":memory:")
    init_db(conn)
    repo = SQLiteRepository(conn)
    es = SQLiteEventStore(conn)
    fake_git = MagicMock()
    fake_git.get_head_commit.return_value = "deadbeef"
    fake_git.get_branch_name.return_value = "feat/test"

    engine = WorkflowEngine(
        repository=repo,
        event_store=es,
        git_service=fake_git,
    )
    meta = engine._resolve_initial_git_meta(WorkflowState(run_id="r-git", repo_path=tmp_path))
    assert meta == ("deadbeef", "deadbeef", "feat/test")
    fake_git.get_head_commit.assert_called_once()
    fake_git.get_branch_name.assert_called_once()
    conn.close()
