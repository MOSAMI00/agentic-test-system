"""DFR-WP-14 W4-1 tests: filtered read-only source snapshot excluding .agentic_test.db* (row 37)."""

import os
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from agentic_test.core.models import (
    ExecutionPlan,
    ProjectLayout,
    RepositorySnapshot,
    TestCandidate,
    ValidationStatus,
    WorkflowRoute,
)
from agentic_test.core.protocols.sandbox import ExecutionRawResult, SandboxConfig, SandboxManager
from agentic_test.execution.service import ExecutionService

_DB_NAMES = (
    ".agentic_test.db",
    ".agentic_test.db-wal",
    ".agentic_test.db-shm",
    ".agentic_test.db-journal",
)


class _InspectingSandbox(SandboxManager):
    def __init__(self, *, fail_exec: bool = False) -> None:
        self.fail_exec = fail_exec
        self.mounted_sources: List[Path] = []
        self.observed_files: List[List[str]] = []
        self.observed_symlink_is_link: Optional[bool] = None

    def create_environment(self, config: SandboxConfig) -> str:
        src = next(k for k, v in config.read_only_mounts.items() if v == "/workspace/src")
        self.mounted_sources.append(src)
        files: List[str] = []
        for p in sorted(src.rglob("*")):
            if p.is_symlink():
                self.observed_symlink_is_link = True
                files.append(p.relative_to(src).as_posix())
            elif p.is_file():
                files.append(p.relative_to(src).as_posix())
        self.observed_files.append(files)
        return "cid-1"

    def execute_command(
        self, container_id: str, command: List[str], workdir: str = "/workspace"
    ) -> ExecutionRawResult:
        if self.fail_exec:
            raise RuntimeError("boom")
        return ExecutionRawResult(
            exit_code=0,
            stdout="1 passed in 0.01s\n",
            stderr="",
            duration_sec=0.01,
            timed_out=False,
            oom_killed=False,
        )

    def cleanup(self, container_id: str) -> None:
        pass

    def copy_to_environment(self, container_id: str, host_path: Path, container_path: str) -> None:
        pass

    def copy_from_environment(self, container_id: str, container_path: str, host_path: Path) -> None:
        pass

    def get_environment_status(self, container_id: str) -> Dict[str, str]:
        return {"status": "running"}


def _populate_repo(repo: Path) -> bool:
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "tests").mkdir(exist_ok=True)
    (repo / "tests" / "test_app.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    for db_name in _DB_NAMES:
        (repo / db_name).write_text("secret", encoding="utf-8")
    try:
        os.symlink(repo / "app.py", repo / "app_link.py")
        return True
    except OSError:
        return False


def _make_plan() -> ExecutionPlan:
    return ExecutionPlan(
        plan_id="p-37",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        existing_tests_to_run=(Path("tests/test_app.py"),),
        rationale="test",
        decision_hash="dh-37",
    )


def _make_candidate() -> TestCandidate:
    return TestCandidate(
        candidate_id="c-37",
        run_id="r-37",
        target_symbol_name="x",
        test_file_path=Path("tests/test_cand.py"),
        candidate_code="def test_cand():\n    assert True\n",
        validation_status=ValidationStatus.PASSED,
    )


def test_dfr_wp14_execute_mounts_filtered_snapshot_and_cleans_up(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    has_symlink = _populate_repo(repo)
    sandbox = _InspectingSandbox()
    svc = ExecutionService(sandbox_manager=sandbox, source_root=repo)
    svc.execute(_make_plan(), [_make_candidate()])

    assert len(sandbox.mounted_sources) == 1
    mounted = sandbox.mounted_sources[0]
    assert mounted != repo.resolve()
    assert not mounted.exists()
    files = sandbox.observed_files[0]
    assert "app.py" in files
    for db_name in _DB_NAMES:
        assert db_name not in files
    if has_symlink:
        assert sandbox.observed_symlink_is_link is True


def test_dfr_wp14_execute_cleans_up_snapshot_on_exception(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _populate_repo(repo)
    sandbox = _InspectingSandbox(fail_exec=True)
    svc = ExecutionService(sandbox_manager=sandbox, source_root=repo)
    with pytest.raises(RuntimeError, match="boom"):
        svc.execute(_make_plan(), [_make_candidate()])
    assert len(sandbox.mounted_sources) == 1
    assert not sandbox.mounted_sources[0].exists()


def test_dfr_wp14_baseline_mounts_filtered_snapshot_and_cleans_up(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _populate_repo(repo)
    sandbox = _InspectingSandbox()
    svc = ExecutionService(sandbox_manager=sandbox, source_root=repo)
    snap = RepositorySnapshot(
        repo_path=repo,
        current_commit="c1",
        base_commit="b1",
        branch_name="main",
        existing_test_files=(Path("tests/test_app.py"),),
        project_layout=ProjectLayout(),
        source_tree_hash="h1",
        is_valid=True,
    )
    svc.capture_baseline_coverage(snapshot=snap)
    assert len(sandbox.mounted_sources) == 1
    mounted = sandbox.mounted_sources[0]
    assert mounted != repo.resolve()
    assert not mounted.exists()
    files = sandbox.observed_files[0]
    assert "app.py" in files
    for db_name in _DB_NAMES:
        assert db_name not in files
