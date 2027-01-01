"""
Tests for VE-WP-06 (Execution staging, permissions, env, Docker, EX-15/16/17/14/01/06).
"""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from agentic_test.cli.service_factory import ConfigurationError, default_create_workflow_engine
from agentic_test.core.models import (
    ExecutionPlan,
    ProjectLayout,
    TestCandidate,
    ValidationStatus,
    WorkflowRoute,
)
from agentic_test.core.protocols.sandbox import (
    ExecutionRawResult,
    SandboxConfig,
    SandboxExecutionError,
    SandboxInitializationError,
)
from agentic_test.core.staging import CandidateStagingArea, StagingError
from agentic_test.execution.docker_sandbox import DockerSandboxManager
from agentic_test.execution.mock_sandbox import MockSandboxManager
from agentic_test.execution.service import ExecutionError, ExecutionService, compute_tree_hash


def _make_plan() -> ExecutionPlan:
    return ExecutionPlan(
        plan_id="plan-wp06",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="VE-WP-06 test plan",
        decision_hash="hash-wp06",
        target_symbols=(),
        existing_tests_to_run=(),
    )


def _make_candidate(
    test_file_path: Path = Path("tests/test_mod.py"),
    candidate_id: str = "cand-wp06-001",
) -> TestCandidate:
    return TestCandidate(
        candidate_id=candidate_id,
        run_id="run-wp06",
        target_symbol_name="pkg.mod.fn",
        test_file_path=test_file_path,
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


# ---------------------------------------------------------------------------
# EX-06 (OD-EX-01 = A): read_only=True, HOME=/tmp, COVERAGE_FILE
# ---------------------------------------------------------------------------


def test_ex06_docker_create_sets_read_only_true() -> None:
    """DockerSandboxManager.create_environment sets read_only=True."""
    client = MagicMock()
    container = MagicMock()
    container.id = "cid-ro-1"
    client.containers.create.return_value = container

    mgr = DockerSandboxManager(client=client)
    cfg = SandboxConfig(image_tag="agentic-runner:0.1.0", timeout_sec=10.0)
    mgr.create_environment(cfg)

    kwargs = client.containers.create.call_args.kwargs
    assert kwargs["read_only"] is True


def test_ex06_execution_env_sets_home_and_coverage_file(tmp_path: Path) -> None:
    """ExecutionService._build_container_env sets HOME=/tmp and COVERAGE_FILE."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    svc = ExecutionService(sandbox_manager=MockSandboxManager(), source_root=src_dir)
    env = svc._build_container_env()

    assert env["HOME"] == "/tmp"
    assert env["COVERAGE_FILE"] == "/workspace/output/.coverage"


# ---------------------------------------------------------------------------
# EX-16: SandboxExecutionError, cleanup finally, ExecutionService bounds
# ---------------------------------------------------------------------------


def test_ex16_docker_execute_raises_sandbox_execution_error_when_missing() -> None:
    """Missing/unreachable container raises SandboxExecutionError (not bare RuntimeError)."""
    client = MagicMock()
    client.containers.get.side_effect = RuntimeError("not found")
    mgr = DockerSandboxManager(client=client)

    with pytest.raises(SandboxExecutionError, match="not found"):
        mgr.execute_command("missing-id", ["pytest"])


def test_ex16_docker_cleanup_clears_state_even_when_get_client_fails() -> None:
    """cleanup() discards container state even if _get_client() raises."""
    mgr = DockerSandboxManager(client=MagicMock())
    mgr._active_containers.add("cid-1")
    mgr._container_timeouts["cid-1"] = 10.0

    with patch.object(mgr, "_get_client", side_effect=RuntimeError("daemon down")):
        mgr.cleanup("cid-1")

    assert "cid-1" not in mgr._active_containers
    assert "cid-1" not in mgr._container_timeouts


@pytest.mark.parametrize("bad_timeout", [True, False, float("nan"), float("inf"), 0.0, -5.0])
def test_ex16_execution_service_rejects_invalid_timeout(tmp_path: Path, bad_timeout: Any) -> None:
    """ExecutionService rejects bool, NaN, inf, and non-positive timeout_sec."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    with pytest.raises(ValueError, match="timeout_sec"):
        ExecutionService(sandbox_manager=MockSandboxManager(), source_root=src_dir, timeout_sec=bad_timeout)


@pytest.mark.parametrize("bad_cpu", [True, False, float("nan"), float("inf"), 0.0, -1.0])
def test_ex16_execution_service_rejects_invalid_cpu_quota(tmp_path: Path, bad_cpu: Any) -> None:
    """ExecutionService rejects bool, NaN, inf, and non-positive cpu_quota."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    with pytest.raises(ValueError, match="cpu_quota"):
        ExecutionService(sandbox_manager=MockSandboxManager(), source_root=src_dir, cpu_quota=bad_cpu)


@pytest.mark.parametrize("bad_pids", [True, False, 0, -1, 1.5])
def test_ex16_execution_service_rejects_invalid_pids_limit(tmp_path: Path, bad_pids: Any) -> None:
    """ExecutionService rejects bool, float, and non-positive pids_limit."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    with pytest.raises(ValueError, match="pids_limit"):
        ExecutionService(sandbox_manager=MockSandboxManager(), source_root=src_dir, pids_limit=bad_pids)


# ---------------------------------------------------------------------------
# EX-15: compute_tree_hash adopts hash_tree_safe
# ---------------------------------------------------------------------------


def test_ex15_compute_tree_hash_missing_root_raises(tmp_path: Path) -> None:
    """compute_tree_hash fails closed on missing root instead of returning empty hash."""
    with pytest.raises(FileNotFoundError):
        compute_tree_hash(tmp_path / "missing_repo")


def test_ex15_compute_tree_hash_delegates_to_hash_tree_safe(tmp_path: Path) -> None:
    """compute_tree_hash delegates directory hashing to hash_tree_safe."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    (src_dir / "a.py").write_text("x = 1\n", encoding="utf-8")

    with patch("agentic_test.execution.service.hash_tree_safe", return_value="deadbeef" * 8) as mock_hash:
        digest = compute_tree_hash(src_dir)

    mock_hash.assert_called_once_with(src_dir)
    assert digest == "deadbeef" * 8


# ---------------------------------------------------------------------------
# EX-17, EX-14, EX-01: overlap guard, conftest/test_paths, scratch chmod
# ---------------------------------------------------------------------------


def test_ex17_execution_service_rejects_overlapping_staging_and_scratch_roots(tmp_path: Path) -> None:
    """staging_root / scratch_root inside source_root (outside .agentic_test) are rejected."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    bad_stage = src_dir / "stage"
    bad_stage.mkdir()
    bad_scratch = src_dir / "scratch"
    bad_scratch.mkdir()

    with pytest.raises(ValueError, match="overlap"):
        ExecutionService(sandbox_manager=MockSandboxManager(), source_root=src_dir, staging_root=bad_stage)
    with pytest.raises(ValueError, match="overlap"):
        ExecutionService(sandbox_manager=MockSandboxManager(), source_root=src_dir, scratch_root=bad_scratch)

    allowed = src_dir / ".agentic_test" / "exec_tmp"
    allowed.mkdir(parents=True)
    svc = ExecutionService(
        sandbox_manager=MockSandboxManager(),
        source_root=src_dir,
        staging_root=allowed,
        scratch_root=allowed,
    )
    assert svc is not None


def test_ex14_ex01_execution_mirrors_conftest_strips_test_paths_and_chmods_scratch(tmp_path: Path) -> None:
    """ExecutionService mirrors ancestor conftest.py, strips test_paths, and chmods scratch 0o1777."""
    src_dir = tmp_path / "repo"
    (src_dir / "spec" / "unit").mkdir(parents=True)
    (src_dir / "spec" / "conftest.py").write_text("VAL = 1\n", encoding="utf-8")
    staging_parent = tmp_path / "staging"
    scratch_parent = tmp_path / "scratch"

    observed: dict[str, bool] = {}

    class InspectingSandbox(MockSandboxManager):
        def execute_command(self, container_id: str, command: Any, workdir: str = "/workspace") -> ExecutionRawResult:
            cfg: SandboxConfig = self.created_configs[container_id]
            tests_dir = next(k for k, v in cfg.read_only_mounts.items() if v == "/workspace/tests")
            observed["conftest"] = (tests_dir / "conftest.py").is_file()
            observed["stripped"] = (tests_dir / "unit" / "test_mod.py").is_file()
            return _ok_result()

    svc = ExecutionService(
        sandbox_manager=InspectingSandbox(),
        source_root=src_dir,
        staging_root=staging_parent,
        scratch_root=scratch_parent,
        project_layout=ProjectLayout(test_paths=(Path("spec"),)),
    )
    chmod_calls: list[tuple[Any, int]] = []
    real_chmod = __import__("os").chmod

    def _spy_chmod(path: Any, mode: int) -> None:
        chmod_calls.append((Path(path), mode))
        real_chmod(path, mode)

    with patch("agentic_test.execution.service.os.chmod", side_effect=_spy_chmod):
        svc.execute(
            plan=_make_plan(),
            candidates=[_make_candidate(test_file_path=Path("spec/unit/test_mod.py"))],
            run_id="run-wp06",
        )

    assert observed == {"conftest": True, "stripped": True}
    assert any(mode == 0o1777 for _, mode in chmod_calls)


# ---------------------------------------------------------------------------
# VE-WP-06 amend: strict cleanup error surfacing & repo_path=None fail-closed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw_result,expected_passed,expected_failed,expected_timed_out",
    [
        (
            ExecutionRawResult(exit_code=0, stdout="1 passed in 0.01s\n", stderr="", duration_sec=0.1, timed_out=False, oom_killed=False),
            1, 0, False,
        ),
        (
            ExecutionRawResult(exit_code=1, stdout="1 failed in 0.01s\n", stderr="AssertionError\n", duration_sec=0.1, timed_out=False, oom_killed=False),
            0, 1, False,
        ),
        (
            ExecutionRawResult(exit_code=124, stdout="", stderr="timed out\n", duration_sec=30.0, timed_out=True, oom_killed=False),
            0, 0, True,
        ),
    ],
)
def test_wp06_amend_cleanup_failure_raises_without_altering_results(
    tmp_path: Path,
    raw_result: ExecutionRawResult,
    expected_passed: int,
    expected_failed: int,
    expected_timed_out: bool,
) -> None:
    """Cleanup failure raises ExecutionError after building evidence, never altering counts."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    sandbox = MockSandboxManager()
    sandbox.enqueue_result(raw_result)
    svc = ExecutionService(
        sandbox_manager=sandbox,
        source_root=src_dir,
        staging_root=tmp_path / "staging",
        scratch_root=tmp_path / "scratch",
    )

    with patch.object(CandidateStagingArea, "cleanup", side_effect=StagingError("dir locked")):
        with pytest.raises(ExecutionError, match="Staging cleanup failed:.*dir locked"):
            svc.execute(plan=_make_plan(), candidates=[_make_candidate()], run_id="run-wp06-cln")

    assert svc._last_summary is not None
    assert svc._last_summary.passed == expected_passed
    assert svc._last_summary.failed == expected_failed
    assert svc._last_evidence is not None
    assert svc._last_evidence.timed_out is expected_timed_out


def test_wp06_amend_cleanup_failure_does_not_mask_in_flight_exception(tmp_path: Path) -> None:
    """An in-flight exception is never masked by cleanup failure; cleanup note is attached."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    sandbox = MockSandboxManager()
    sandbox.enqueue_error(RuntimeError("sandbox boom"))
    svc = ExecutionService(
        sandbox_manager=sandbox,
        source_root=src_dir,
        staging_root=tmp_path / "staging",
        scratch_root=tmp_path / "scratch",
    )

    with patch.object(CandidateStagingArea, "cleanup", side_effect=StagingError("dir locked")):
        with pytest.raises(SandboxInitializationError, match="sandbox boom") as exc_info:
            svc.execute(plan=_make_plan(), candidates=[_make_candidate()], run_id="run-wp06-fly")

    notes = getattr(exc_info.value, "__notes__", [])
    assert any("Staging cleanup failed:" in n and "dir locked" in n for n in notes)


def test_wp06_amend_live_mode_with_injected_pipeline_requires_repo_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live mode fails closed with ConfigurationError when repo_path is None even if pipeline is injected."""
    monkeypatch.setenv("AGENTIC_TEST_API_KEY", "test-key-not-real")
    mock_mgr = MockSandboxManager()
    setattr(mock_mgr, "_get_client", lambda: type("_C", (), {"ping": lambda self: None})())
    injected_pipeline = MagicMock()
    with patch("agentic_test.execution.docker_sandbox.is_docker_sdk_available", return_value=True), patch(
        "agentic_test.execution.docker_sandbox.DockerSandboxManager", return_value=mock_mgr
    ), patch("agentic_test.cli.service_factory.GenerationService"), patch(
        "agentic_test.cli.service_factory.DiagnosisService"
    ):
        with pytest.raises(ConfigurationError, match="repo_path"):
            default_create_workflow_engine(
                db_path=tmp_path / "live.db",
                repo_path=None,
                offline=False,
                validation_pipeline=injected_pipeline,
            )


def test_wp06_amend_offline_mode_repo_path_none_fails_closed_no_cwd_hash(tmp_path: Path) -> None:
    """Offline mode with repo_path=None fails closed instead of hashing cwd via Path('.')."""
    with pytest.raises(ConfigurationError, match="repo_path"):
        default_create_workflow_engine(
            db_path=tmp_path / "offline.db",
            repo_path=None,
            offline=True,
        )


@pytest.mark.parametrize("interrupt_exc", [KeyboardInterrupt("ctrl-c"), SystemExit(2)])
def test_wp06_amend_base_exception_not_masked_by_cleanup_failure(
    tmp_path: Path, interrupt_exc: BaseException
) -> None:
    """BaseException (KeyboardInterrupt/SystemExit) is never masked or turned into ExecutionError."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    sandbox = MockSandboxManager()
    sandbox.enqueue_result(_ok_result())
    svc = ExecutionService(
        sandbox_manager=sandbox,
        source_root=src_dir,
        staging_root=tmp_path / "staging",
        scratch_root=tmp_path / "scratch",
    )

    with patch.object(svc, "_build_container_env", side_effect=interrupt_exc), patch.object(
        CandidateStagingArea, "cleanup", side_effect=StagingError("dir locked")
    ):
        with pytest.raises(type(interrupt_exc)) as exc_info:
            svc.execute(plan=_make_plan(), candidates=[_make_candidate()], run_id="run-wp06-base")

    assert exc_info.value is interrupt_exc
    notes = getattr(exc_info.value, "__notes__", [])
    assert any("Staging cleanup failed:" in n and "dir locked" in n for n in notes)
