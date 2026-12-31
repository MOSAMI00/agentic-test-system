"""
CC-WP-01a regression tests (CC-EX-01, CC-EX-03, CC-EX-04, CC-EX-05 with REV-VE-04 preserved).

Note: CC-EX-01 on Windows asserts os.chmod calls only; POSIX enforcement is unproven
and non-root Linux/Docker execution remains UNVERIFIED.
"""

import os
from pathlib import Path
from typing import List, Optional, Tuple
from unittest.mock import MagicMock, patch

import pytest

from agentic_test.core.models import (
    ProjectLayout,
    RepositorySnapshot,
)
from agentic_test.core.protocols.sandbox import ExecutionRawResult
from agentic_test.execution.service import ExecutionService, SourceIntegrityError


def _make_snapshot(source_dir: Path, source_roots: Tuple[Path, ...] = (Path("src"),)) -> RepositorySnapshot:
    return RepositorySnapshot(
        repo_path=source_dir,
        base_commit="a" * 40,
        current_commit="b" * 40,
        branch_name="main",
        source_tree_hash="0" * 64,
        is_valid=True,
        existing_test_files=(Path("tests/test_ok.py"),),
        project_layout=ProjectLayout(source_roots=source_roots),
    )


def _make_repo(tmp_path: Path) -> Path:
    src = tmp_path / "repo"
    (src / "src").mkdir(parents=True)
    (src / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (src / "tests").mkdir()
    (src / "tests" / "test_ok.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    return src


def _make_sandbox(
    stdout: str = "",
    stderr: str = "",
    exit_code: int = 0,
    execute_exc: Optional[BaseException] = None,
    write_coverage_json: bool = False,
) -> MagicMock:
    sandbox = MagicMock()
    created_configs: dict[str, object] = {}

    def _create(config: object) -> str:
        created_configs["cid-wp01a"] = config
        return "cid-wp01a"

    sandbox.create_environment.side_effect = _create
    if execute_exc is not None:
        sandbox.execute_command.side_effect = execute_exc
    elif write_coverage_json:
        def _exec(*args: object, **kwargs: object) -> ExecutionRawResult:
            cfg = created_configs["cid-wp01a"]
            rw_mounts = getattr(cfg, "read_write_mounts")
            out_dir = next(k for k, v in rw_mounts.items() if v == "/workspace/output")
            (Path(out_dir) / "coverage.json").write_text(
                '{"totals":{"covered_lines":1,"num_statements":1}}',
                encoding="utf-8",
            )
            return ExecutionRawResult(
                stdout=stdout,
                stderr=stderr,
                exit_code=exit_code,
                duration_sec=0.1,
                timed_out=False,
                oom_killed=False,
            )

        sandbox.execute_command.side_effect = _exec
    else:
        sandbox.execute_command.return_value = ExecutionRawResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            duration_sec=0.1,
            timed_out=False,
            oom_killed=False,
        )
    return sandbox


def test_cc_ex01_baseline_chmod_calls_on_scratch_and_coveragerc(tmp_path: Path) -> None:
    src = _make_repo(tmp_path)
    chmod_calls: List[Tuple[str, int]] = []
    real_chmod = os.chmod

    def _spy_chmod(path: Path | str, mode: int) -> None:
        chmod_calls.append((Path(path).name, mode))
        real_chmod(path, mode)

    service = ExecutionService(
        sandbox_manager=_make_sandbox(),
        source_root=src,
        scratch_root=tmp_path / "scratch",
    )
    with patch("agentic_test.execution.service.os.chmod", side_effect=_spy_chmod):
        service.capture_baseline_coverage(_make_snapshot(src))

    assert any(name.startswith("agentic_baseline_cov_") and mode == 0o1777 for name, mode in chmod_calls), (
        f"Expected chmod(scratch_dir, 0o1777), got {chmod_calls}"
    )
    assert any(name == ".coveragerc" and mode == 0o644 for name, mode in chmod_calls), (
        f"Expected chmod(.coveragerc, 0o644), got {chmod_calls}"
    )


def test_cc_ex03_explicit_cov_source_not_overridden_by_layout_source_roots(tmp_path: Path) -> None:
    src = _make_repo(tmp_path)
    sandbox = _make_sandbox()
    service = ExecutionService(
        sandbox_manager=sandbox,
        source_root=src,
        cov_source="/workspace/src/custom_pkg",
        scratch_root=tmp_path / "scratch",
    )
    service.capture_baseline_coverage(_make_snapshot(src, source_roots=(Path("src"),)))

    call = sandbox.execute_command.call_args
    cmd = call.kwargs.get("command") if "command" in call.kwargs else call.args[1]
    assert "--cov=/workspace/src/custom_pkg" in cmd


def test_cc_ex04_baseline_preserves_stdout_traceback_when_stderr_empty(tmp_path: Path) -> None:
    src = _make_repo(tmp_path)
    stdout = (
        "=== FAILURES ===\n"
        "___ test_boom ___\n"
        "    def test_boom():\n"
        ">       assert 1 == 2\n"
        "E       assert 1 == 2\n"
        "=== short test summary info ===\n"
        "FAILED tests/test_ok.py::test_boom - assert 1 == 2\n"
        "1 failed in 0.01s\n"
    )
    service = ExecutionService(
        sandbox_manager=_make_sandbox(stdout=stdout, stderr="", exit_code=1),
        source_root=src,
        scratch_root=tmp_path / "scratch",
    )
    _, evidence = service.capture_baseline_coverage(_make_snapshot(src))
    assert evidence.traceback is not None
    assert "assert 1 == 2" in evidence.traceback


def test_cc_ex05_success_removes_scratch_dir(tmp_path: Path) -> None:
    src = _make_repo(tmp_path)
    scratch_root = tmp_path / "scratch"
    service = ExecutionService(
        sandbox_manager=_make_sandbox(),
        source_root=src,
        scratch_root=scratch_root,
    )
    service.capture_baseline_coverage(_make_snapshot(src))
    assert list(scratch_root.glob("agentic_baseline_cov_*")) == []


def test_cc_ex05_in_flight_exception_only_removes_scratch_and_propagates(tmp_path: Path) -> None:
    src = _make_repo(tmp_path)
    scratch_root = tmp_path / "scratch"
    orig_err = RuntimeError("parse boom")
    service = ExecutionService(
        sandbox_manager=_make_sandbox(write_coverage_json=True),
        source_root=src,
        scratch_root=scratch_root,
    )
    with patch.object(service._coverage_extractor, "parse_baseline_coverage_map", side_effect=orig_err):
        with pytest.raises(RuntimeError, match="parse boom") as exc_info:
            service.capture_baseline_coverage(_make_snapshot(src))

    assert exc_info.value is orig_err
    assert list(scratch_root.glob("agentic_baseline_cov_*")) == []


def test_cc_ex05_integrity_only_failure_removes_scratch_and_propagates(tmp_path: Path) -> None:
    src = _make_repo(tmp_path)
    scratch_root = tmp_path / "scratch"
    service = ExecutionService(
        sandbox_manager=_make_sandbox(),
        source_root=src,
        scratch_root=scratch_root,
    )
    with patch.object(service, "_verify_source_integrity", side_effect=SourceIntegrityError("tampered")):
        with pytest.raises(SourceIntegrityError, match="tampered"):
            service.capture_baseline_coverage(_make_snapshot(src))

    assert list(scratch_root.glob("agentic_baseline_cov_*")) == []


@pytest.mark.parametrize("in_flight", [RuntimeError("boom"), KeyboardInterrupt("ctrl-c")])
def test_cc_ex05_double_failure_preserves_rev_ve_04_chain_and_removes_scratch(
    tmp_path: Path,
    in_flight: BaseException,
) -> None:
    src = _make_repo(tmp_path)
    scratch_root = tmp_path / "scratch"
    service = ExecutionService(
        sandbox_manager=_make_sandbox(write_coverage_json=True),
        source_root=src,
        scratch_root=scratch_root,
    )

    def _fail_integrity(pre_hash: str, chained_cause: Optional[BaseException] = None) -> None:
        raise SourceIntegrityError("tampered") from chained_cause

    with (
        patch.object(service._coverage_extractor, "parse_baseline_coverage_map", side_effect=in_flight),
        patch.object(service, "_verify_source_integrity", side_effect=_fail_integrity),
    ):
        with pytest.raises(SourceIntegrityError, match="tampered") as exc_info:
            service.capture_baseline_coverage(_make_snapshot(src))

    assert exc_info.value.__cause__ is in_flight
    assert list(scratch_root.glob("agentic_baseline_cov_*")) == []
