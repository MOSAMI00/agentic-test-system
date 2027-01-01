"""
Tests for VE-WP-05 (Gate-3 CollectionValidator adoption):
VA-01, VA-06, VA-07, VA-08 (fail-closed default + CollectionStagingArea),
VA-11 / DEF-EX-01 (EX-14 conftest/test_paths, EX-17 overlap & cleanup strict, INV-02),
VA-12 (E   <Error> diagnostic extraction), VA-13 (non-bool finite bounds & overlap).
"""

import ast
from pathlib import Path
import stat
import sys
from typing import Any
from unittest.mock import patch

import pytest

from agentic_test.cli.service_factory import ConfigurationError, default_create_workflow_engine
from agentic_test.core.models import ProjectLayout, TestCandidate, ValidationStatus
from agentic_test.core.protocols.sandbox import ExecutionRawResult, SandboxConfig
from agentic_test.core.staging import CollectionStagingArea, StagingError
from agentic_test.execution.mock_sandbox import MockSandboxManager
from agentic_test.validation.collection import CollectionValidator


def _make_candidate(
    code: str = "def test_ok():\n    assert True\n",
    test_file_path: Path = Path("tests/test_mod.py"),
    status: ValidationStatus = ValidationStatus.PENDING,
    candidate_id: str = "cand-wp05-001",
) -> TestCandidate:
    return TestCandidate(
        candidate_id=candidate_id,
        run_id="run-wp05",
        target_symbol_name="pkg.mod.fn",
        test_file_path=test_file_path,
        candidate_code=code,
        imports=("import pytest",),
        validation_status=status,
    )


def _ok_result(stdout: str = "tests/test_mod.py::test_ok\n1 test collected in 0.01s\n") -> ExecutionRawResult:
    return ExecutionRawResult(
        exit_code=0,
        stdout=stdout,
        stderr="",
        duration_sec=0.1,
        timed_out=False,
        oom_killed=False,
    )


# ---------------------------------------------------------------------------
# VA-01: Zero agentic_test.execution imports in src/agentic_test/validation/
# ---------------------------------------------------------------------------


def test_va01_validation_package_has_no_execution_imports() -> None:
    """AST isolation test: validation package must not import agentic_test.execution."""
    val_dir = Path(__file__).resolve().parents[1] / "src" / "agentic_test" / "validation"
    offenders: list[str] = []
    for py_file in sorted(val_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "agentic_test.execution" or alias.name.startswith("agentic_test.execution."):
                        offenders.append(f"{py_file.name}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "agentic_test.execution" or node.module.startswith("agentic_test.execution."):
                    offenders.append(f"{py_file.name}:{node.lineno}: from {node.module}")
    assert offenders == [], f"Forbidden Layer-3 imports found: {offenders}"


# ---------------------------------------------------------------------------
# VA-06: HOME=/tmp in container env
# ---------------------------------------------------------------------------


def test_va06_container_env_sets_home_tmp(tmp_path: Path) -> None:
    """CollectionValidator sets HOME=/tmp in container environment."""
    sandbox = MockSandboxManager()
    sandbox.enqueue_result(_ok_result())
    validator = CollectionValidator(sandbox_manager=sandbox, staging_root=tmp_path)
    result = validator.validate(_make_candidate(), static_gates_passed=True)

    assert result.passed is True
    cfg = list(sandbox.created_configs.values())[0]
    assert cfg.environment_vars["HOME"] == "/tmp"


# ---------------------------------------------------------------------------
# VA-08: Fail-closed default static_gates_passed=False & REJECTED_COLLECTION
# ---------------------------------------------------------------------------


def test_va08_default_static_gates_passed_is_false(tmp_path: Path) -> None:
    """Calling validate(candidate) without static_gates_passed=True fails closed."""
    sandbox = MockSandboxManager()
    validator = CollectionValidator(sandbox_manager=sandbox, staging_root=tmp_path)
    result = validator.validate(_make_candidate())

    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_COLLECTION
    assert sandbox.call_count == 0


def test_va08_short_circuits_rejected_collection_candidate(tmp_path: Path) -> None:
    """Pre-rejected REJECTED_COLLECTION candidate short-circuits without sandbox calls."""
    sandbox = MockSandboxManager()
    validator = CollectionValidator(sandbox_manager=sandbox, staging_root=tmp_path)
    cand = _make_candidate(status=ValidationStatus.REJECTED_COLLECTION)
    result = validator.validate(cand, static_gates_passed=True)

    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_COLLECTION
    assert sandbox.call_count == 0


# ---------------------------------------------------------------------------
# VA-11 / EX-14 / EX-17: source_root, INV-02, conftest mirroring, test_paths, overlap
# ---------------------------------------------------------------------------


def test_va11_missing_or_file_source_root_raises(tmp_path: Path) -> None:
    """Non-existent or non-directory source_root fails closed in __init__."""
    sandbox = MockSandboxManager()
    missing = tmp_path / "does_not_exist"
    with pytest.raises(ValueError, match="source_root"):
        CollectionValidator(sandbox_manager=sandbox, source_root=missing)

    regular_file = tmp_path / "not_a_dir.py"
    regular_file.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source_root"):
        CollectionValidator(sandbox_manager=sandbox, source_root=regular_file)


def test_va11_inv02_detects_source_tree_mutation(tmp_path: Path) -> None:
    """INV-02: if source_root hash changes during Gate-3 run, return REJECTED_COLLECTION."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    (src_dir / "mod.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    staging_parent = tmp_path / "staging"

    class MutatingSandbox(MockSandboxManager):
        def execute_command(self, container_id: str, command: Any, workdir: str = "/workspace") -> ExecutionRawResult:
            (src_dir / "mod.py").write_text("def add(a, b):\n    return 0\n", encoding="utf-8")
            return _ok_result()

    sandbox = MutatingSandbox()
    validator = CollectionValidator(
        sandbox_manager=sandbox,
        source_root=src_dir,
        staging_root=staging_parent,
    )
    result = validator.validate(_make_candidate(), static_gates_passed=True)

    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_COLLECTION
    assert "INV-02" in (result.error_message or "")


def test_va11_inv02_hash_error_fails_closed(tmp_path: Path) -> None:
    """INV-02: OSError from hash_tree_safe fails closed without dispatching container."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    staging_parent = tmp_path / "staging"
    sandbox = MockSandboxManager()

    validator = CollectionValidator(
        sandbox_manager=sandbox,
        source_root=src_dir,
        staging_root=staging_parent,
    )
    with patch("agentic_test.validation.collection.hash_tree_safe", side_effect=OSError("unreadable")):
        result = validator.validate(_make_candidate(), static_gates_passed=True)

    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_COLLECTION
    assert "INV-02" in (result.error_message or "")
    assert sandbox.call_count == 0


def test_va11_mirrors_conftest_and_strips_custom_test_paths(tmp_path: Path) -> None:
    """EX-14: ancestor conftest.py is mirrored and custom test_paths prefix is stripped."""
    src_dir = tmp_path / "repo"
    (src_dir / "spec" / "unit").mkdir(parents=True)
    (src_dir / "spec" / "conftest.py").write_text("FIXTURE = 1\n", encoding="utf-8")
    staging_parent = tmp_path / "staging"

    observed: dict[str, bool] = {}

    class InspectingSandbox(MockSandboxManager):
        def execute_command(self, container_id: str, command: Any, workdir: str = "/workspace") -> ExecutionRawResult:
            cfg: SandboxConfig = self.created_configs[container_id]
            tests_dir = next(k for k, v in cfg.read_only_mounts.items() if v == "/workspace/tests")
            observed["conftest"] = (tests_dir / "conftest.py").is_file()
            observed["stripped"] = (tests_dir / "unit" / "test_mod.py").is_file()
            return _ok_result("spec/unit/test_mod.py::test_ok\n1 test collected\n")

    validator = CollectionValidator(
        sandbox_manager=InspectingSandbox(),
        source_root=src_dir,
        staging_root=staging_parent,
        project_layout=ProjectLayout(test_paths=(Path("spec"),)),
    )
    cand = _make_candidate(test_file_path=Path("spec/unit/test_mod.py"))
    result = validator.validate(cand, static_gates_passed=True)

    assert result.passed is True
    assert observed == {"conftest": True, "stripped": True}


# ---------------------------------------------------------------------------
# VA-12: Root-cause E   <Error> diagnostic extraction
# ---------------------------------------------------------------------------


def test_va12_preserves_e_error_line_and_strips_control_chars(tmp_path: Path) -> None:
    """VA-12 extracts E   <Error> lines instead of collapsing to bare ERROR collecting."""
    sandbox = MockSandboxManager()
    raw_stdout = (
        "ERROR collecting tests/test_mod.py\n"
        "tests/test_mod.py:3: in <module>\n"
        "    x = missing_symbol\n"
        "E   NameError: name 'missing_symbol' is not defined\x07\n"
    )
    sandbox.enqueue_result(
        ExecutionRawResult(
            exit_code=2,
            stdout=raw_stdout,
            stderr="",
            duration_sec=0.1,
            timed_out=False,
            oom_killed=False,
        )
    )
    validator = CollectionValidator(sandbox_manager=sandbox, staging_root=tmp_path)
    result = validator.validate(_make_candidate(), static_gates_passed=True)

    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_COLLECTION
    msg = result.error_message or ""
    assert "NameError: name 'missing_symbol' is not defined" in msg
    assert "\x07" not in msg
    assert len(msg) <= 300


# ---------------------------------------------------------------------------
# VA-13: Non-bool finite numeric bounds & staging_root/source_root overlap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_timeout", [True, False, float("nan"), float("inf"), float("-inf"), 0.0, -1.0])
def test_va13_rejects_invalid_timeout_sec(tmp_path: Path, bad_timeout: Any) -> None:
    """Rejects bool, NaN, inf, and non-positive timeout_sec."""
    with pytest.raises(ValueError, match="timeout_sec"):
        CollectionValidator(sandbox_manager=MockSandboxManager(), staging_root=tmp_path, timeout_sec=bad_timeout)


@pytest.mark.parametrize("bad_cpu", [True, False, float("nan"), float("inf"), 0.0, -0.5])
def test_va13_rejects_invalid_cpu_quota(tmp_path: Path, bad_cpu: Any) -> None:
    """Rejects bool, NaN, inf, and non-positive cpu_quota."""
    with pytest.raises(ValueError, match="cpu_quota"):
        CollectionValidator(sandbox_manager=MockSandboxManager(), staging_root=tmp_path, cpu_quota=bad_cpu)


@pytest.mark.parametrize("bad_pids", [True, False, 0, -1, 1.5])
def test_va13_rejects_invalid_pids_limit(tmp_path: Path, bad_pids: Any) -> None:
    """Rejects bool, float, and non-positive pids_limit."""
    with pytest.raises(ValueError, match="pids_limit"):
        CollectionValidator(sandbox_manager=MockSandboxManager(), staging_root=tmp_path, pids_limit=bad_pids)


def test_va13_rejects_overlapping_staging_and_source_root(tmp_path: Path) -> None:
    """Rejects staging_root inside source_root outside .agentic_test."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    overlap = src_dir / "nested_staging"
    overlap.mkdir()
    with pytest.raises(ValueError, match="overlap"):
        CollectionValidator(sandbox_manager=MockSandboxManager(), source_root=src_dir, staging_root=overlap)


# ---------------------------------------------------------------------------
# VA-07: Canonical pytest node-id matching & 0-item rejection
# ---------------------------------------------------------------------------


def test_va07_rejects_incidental_double_colon_and_zero_items(tmp_path: Path) -> None:
    """Incidental 'info::ready' stdout with 'collected 0 items' must not pass Gate 3."""
    sandbox = MockSandboxManager()
    sandbox.enqueue_result(
        _ok_result(stdout="info::ready\ncollected 0 items\n=== no tests collected ===\n")
    )
    validator = CollectionValidator(sandbox_manager=sandbox, staging_root=tmp_path)
    result = validator.validate(_make_candidate(), static_gates_passed=True)

    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_COLLECTION


def test_va07_ignores_non_nodeid_double_colon_even_without_zero_marker(tmp_path: Path) -> None:
    """Non-nodeid lines like 'info::ready' do not count as collected test items."""
    sandbox = MockSandboxManager()
    sandbox.enqueue_result(_ok_result(stdout="info::ready\n"))
    validator = CollectionValidator(sandbox_manager=sandbox, staging_root=tmp_path)
    result = validator.validate(_make_candidate(), static_gates_passed=True)

    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_COLLECTION


# ---------------------------------------------------------------------------
# VE-WP-05 amend: strict cleanup, layout failure, live repo_path, edge cases
# ---------------------------------------------------------------------------


def test_wp05_amend_strict_cleanup_failure_on_passing_candidate(tmp_path: Path) -> None:
    """Strict cleanup failure on an otherwise passing candidate returns REJECTED_COLLECTION."""
    sandbox = MockSandboxManager()
    sandbox.enqueue_result(_ok_result())
    validator = CollectionValidator(sandbox_manager=sandbox, staging_root=tmp_path)

    with patch.object(CollectionStagingArea, "cleanup", side_effect=StagingError("dir locked")):
        result = validator.validate(_make_candidate(), static_gates_passed=True)

    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_COLLECTION
    assert "Staging cleanup failed:" in (result.error_message or "")
    assert any("dir locked" in d for d in result.diagnostics)


def test_wp05_amend_strict_cleanup_failure_on_rejected_candidate_appends_diag(tmp_path: Path) -> None:
    """Strict cleanup failure on a rejected candidate keeps rejection and appends diagnostic."""
    sandbox = MockSandboxManager()
    sandbox.enqueue_result(
        ExecutionRawResult(
            exit_code=2,
            stdout="ERROR collecting tests/test_mod.py\nE   NameError: name 'x' is not defined\n",
            stderr="",
            duration_sec=0.1,
            timed_out=False,
            oom_killed=False,
        )
    )
    validator = CollectionValidator(sandbox_manager=sandbox, staging_root=tmp_path)

    with patch.object(CollectionStagingArea, "cleanup", side_effect=StagingError("cannot unlink")):
        result = validator.validate(_make_candidate(), static_gates_passed=True)

    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_COLLECTION
    assert "NameError" in (result.error_message or "")
    assert any("Staging cleanup failed:" in d and "cannot unlink" in d for d in result.diagnostics)


def test_wp05_amend_staging_root_inside_dot_agentic_test_allowed(tmp_path: Path) -> None:
    """staging_root inside source_root/.agentic_test is allowed; elsewhere inside is rejected."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    allowed = src_dir / ".agentic_test" / "staging"
    allowed.mkdir(parents=True)
    sandbox = MockSandboxManager()
    sandbox.enqueue_result(_ok_result())

    validator = CollectionValidator(sandbox_manager=sandbox, source_root=src_dir, staging_root=allowed)
    result = validator.validate(_make_candidate(), static_gates_passed=True)
    assert result.passed is True

    disallowed = src_dir / "other_staging"
    disallowed.mkdir()
    with pytest.raises(ValueError, match="overlap"):
        CollectionValidator(sandbox_manager=sandbox, source_root=src_dir, staging_root=disallowed)


def test_wp05_amend_post_run_hash_oserror_fails_closed(tmp_path: Path) -> None:
    """OSError from post-run hash_tree_safe fails closed with REJECTED_COLLECTION."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    staging_parent = tmp_path / "staging"
    sandbox = MockSandboxManager()
    sandbox.enqueue_result(_ok_result())

    validator = CollectionValidator(sandbox_manager=sandbox, source_root=src_dir, staging_root=staging_parent)
    with patch(
        "agentic_test.validation.collection.hash_tree_safe",
        side_effect=["abc123def456", OSError("post-read failed")],
    ):
        result = validator.validate(_make_candidate(), static_gates_passed=True)

    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_COLLECTION
    assert "INV-02" in (result.error_message or "")
    assert "post-read failed" in (result.error_message or "")


def test_wp05_amend_truncates_long_error_message_over_300_chars(tmp_path: Path) -> None:
    """Error messages longer than 300 characters are truncated with '...' and control chars replaced."""
    sandbox = MockSandboxManager()
    long_msg = "E   ValueError: " + ("A" * 400) + "\x07end\n"
    sandbox.enqueue_result(
        ExecutionRawResult(
            exit_code=2,
            stdout=long_msg,
            stderr="",
            duration_sec=0.1,
            timed_out=False,
            oom_killed=False,
        )
    )
    validator = CollectionValidator(sandbox_manager=sandbox, staging_root=tmp_path)
    result = validator.validate(_make_candidate(), static_gates_passed=True)

    msg = result.error_message or ""
    assert len(msg) == 300
    assert msg.endswith("...")
    assert "\x07" not in msg


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits are not enforced on Windows")
def test_wp05_amend_posix_permissions_0755_and_0644(tmp_path: Path) -> None:
    """Gate-3 staged directory uses 0o755 and staged test files use 0o644 on POSIX."""
    observed: dict[str, int] = {}

    class ModeInspectingSandbox(MockSandboxManager):
        def execute_command(self, container_id: str, command: Any, workdir: str = "/workspace") -> ExecutionRawResult:
            cfg: SandboxConfig = self.created_configs[container_id]
            tests_dir = next(k for k, v in cfg.read_only_mounts.items() if v == "/workspace/tests")
            observed["dir_mode"] = stat.S_IMODE(tests_dir.stat().st_mode)
            observed["file_mode"] = stat.S_IMODE((tests_dir / "test_mod.py").stat().st_mode)
            return _ok_result()

    validator = CollectionValidator(sandbox_manager=ModeInspectingSandbox(), staging_root=tmp_path)
    result = validator.validate(_make_candidate(), static_gates_passed=True)
    assert result.passed is True
    assert observed == {"dir_mode": 0o755, "file_mode": 0o644}


def test_wp05_amend_layout_discovery_exception_returns_rejected_and_cleans_up(tmp_path: Path) -> None:
    """An exception from _resolve_layout() returns REJECTED_COLLECTION and leaves no temp dir."""
    staging_parent = tmp_path / "staging"
    staging_parent.mkdir()
    sandbox = MockSandboxManager()
    validator = CollectionValidator(sandbox_manager=sandbox, staging_root=staging_parent)

    with patch.object(validator, "_resolve_layout", side_effect=RuntimeError("bad layout")):
        result = validator.validate(_make_candidate(), static_gates_passed=True)

    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_COLLECTION
    assert "bad layout" in (result.error_message or "")
    assert list(staging_parent.iterdir()) == []
    assert sandbox.call_count == 0


def test_wp05_amend_uses_collection_staging_area_instance(tmp_path: Path) -> None:
    """CollectionValidator instantiates CollectionStagingArea directly."""
    created: list[Any] = []
    real_init = CollectionStagingArea.__init__

    def _spy_init(self: CollectionStagingArea, *args: Any, **kwargs: Any) -> None:
        created.append(self)
        real_init(self, *args, **kwargs)

    sandbox = MockSandboxManager()
    sandbox.enqueue_result(_ok_result())
    validator = CollectionValidator(sandbox_manager=sandbox, staging_root=tmp_path)
    with patch.object(CollectionStagingArea, "__init__", _spy_init):
        result = validator.validate(_make_candidate(), static_gates_passed=True)

    assert result.passed is True
    assert len(created) == 1
    assert isinstance(created[0], CollectionStagingArea)


def test_wp05_amend_live_mode_requires_repo_path_for_validation_pipeline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live mode default_create_workflow_engine fails closed when repo_path is None."""
    monkeypatch.setenv("AGENTIC_TEST_API_KEY", "test-key-not-real")
    mock_mgr = MockSandboxManager()
    setattr(mock_mgr, "_get_client", lambda: type("_C", (), {"ping": lambda self: None})())
    with patch("agentic_test.execution.docker_sandbox.is_docker_sdk_available", return_value=True), patch(
        "agentic_test.execution.docker_sandbox.DockerSandboxManager"
    ) as mock_cls, patch("agentic_test.cli.service_factory.GenerationService"), patch(
        "agentic_test.cli.service_factory.DiagnosisService"
    ):
        mock_cls.return_value = mock_mgr
        with pytest.raises(ConfigurationError, match="repo_path"):
            default_create_workflow_engine(
                db_path=tmp_path / "test.db",
                repo_path=None,
                offline=False,
            )
