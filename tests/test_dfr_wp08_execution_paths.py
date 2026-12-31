"""DFR-WP-08 Package A: characterization tests for row 35 (CC-EX-02b) path passthrough in ExecutionService."""

from pathlib import Path
from typing import List, Sequence
import pytest

from agentic_test.core.models import (
    ExecutionPlan,
    RepositorySnapshot,
    WorkflowRoute,
)
from agentic_test.core.protocols.sandbox import (
    ExecutionRawResult,
    SandboxConfig,
    SandboxManager,
)
from agentic_test.execution.service import ExecutionService


class _RecordingSandbox(SandboxManager):
    """Fake sandbox that records execute_command strings without Docker."""

    def __init__(self) -> None:
        self.commands: List[List[str]] = []

    def create_environment(self, config: SandboxConfig) -> str:
        return "fake-env-1"

    def execute_command(
        self,
        container_id: str,
        command: List[str],
        workdir: str = "/workspace",
    ) -> ExecutionRawResult:
        self.commands.append(list(command))
        return ExecutionRawResult(exit_code=0, stdout="", stderr="", duration_sec=0.01, timed_out=False, oom_killed=False)

    def cleanup(self, container_id: str, *, strict: bool = False) -> None:
        return None


def _make_repo(tmp_path: Path) -> Path:
    src_dir = tmp_path / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "mod.py").write_text("x = 1\n", encoding="utf-8")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir(parents=True, exist_ok=True)
    (tests_dir / "test_rel.py").write_text("def test_ok() -> None:\n    assert True\n", encoding="utf-8")
    return tmp_path


def _make_service(repo: Path, sandbox: _RecordingSandbox) -> ExecutionService:
    return ExecutionService(
        sandbox_manager=sandbox,
        source_root=repo,
    )


def _run_regression_paths(tmp_path: Path, paths: Sequence[Path]) -> List[List[str]]:
    repo = _make_repo(tmp_path)
    sandbox = _RecordingSandbox()
    svc = _make_service(repo, sandbox)
    plan = ExecutionPlan(
        plan_id="p-35",
        route=WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION,
        existing_tests_to_run=tuple(paths),
        rationale="cc-ex-02b",
        decision_hash="h-35",
    )
    svc.execute_regression_baseline(plan=plan, run_id="run-35")
    return sandbox.commands


def _run_baseline_capture_paths(tmp_path: Path, paths: Sequence[Path]) -> List[List[str]]:
    repo = _make_repo(tmp_path)
    sandbox = _RecordingSandbox()
    svc = _make_service(repo, sandbox)
    snap = RepositorySnapshot(
        repo_path=repo,
        current_commit="c1",
        base_commit="b1",
        branch_name="main",
        existing_test_files=tuple(paths),
        source_tree_hash="h-tree",
        is_valid=True,
    )
    svc.capture_baseline_coverage(snap)
    return sandbox.commands


def test_dfr_wp08_row35_relative_path_prefixed_once(tmp_path: Path) -> None:
    cmds = _run_regression_paths(tmp_path, [Path("tests/test_rel.py")])
    assert len(cmds) == 1
    assert "/workspace/src/tests/test_rel.py" in cmds[0]
    assert "/workspace/src/workspace/src/" not in cmds[0]

    cap_cmds = _run_baseline_capture_paths(tmp_path / "cap", [Path("tests/test_rel.py")])
    assert len(cap_cmds) == 1
    assert "/workspace/src/tests/test_rel.py" in cap_cmds[0]


@pytest.mark.parametrize(
    "abs_path",
    [
        Path("/workspace/src/tests/test_abs.py"),
        Path("/workspace/tests/test_cand.py"),
    ],
)
def test_dfr_wp08_row35_allowed_absolute_path_passed_verbatim(tmp_path: Path, abs_path: Path) -> None:
    expected = abs_path.as_posix()
    cmds = _run_regression_paths(tmp_path, [abs_path])
    assert len(cmds) == 1
    assert expected in cmds[0]
    assert f"/workspace/src{expected}" not in cmds[0]

    cap_cmds = _run_baseline_capture_paths(tmp_path / "cap", [abs_path])
    assert len(cap_cmds) == 1
    assert expected in cap_cmds[0]
    assert f"/workspace/src{expected}" not in cap_cmds[0]


def test_dfr_wp08_row35_disallowed_absolute_path_raises_value_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        _run_regression_paths(tmp_path, [Path("/etc/passwd")])
    with pytest.raises(ValueError):
        _run_baseline_capture_paths(tmp_path / "cap", [Path("/etc/passwd")])
