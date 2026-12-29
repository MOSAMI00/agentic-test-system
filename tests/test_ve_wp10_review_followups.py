"""
Tests for VE-WP-10 independent review follow-ups:
- REV-VE-01: offline mode rejects repo_path=None when constructing default ValidationPipeline
- REV-VE-02: Gate 2 tracks list/tuple/set/sorted/reversed/iter/enumerate wrappers of path iterables & subscripts
- REV-VE-04: capture_baseline_coverage finally passes in-flight Exception/BaseException as chained_cause
- REV-VE-07: hash_tree_safe always calls os.walk with followlinks=False and does not descend symlinked dirs
"""

import os
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from agentic_test.cli.service_factory import ConfigurationError, default_create_workflow_engine
from agentic_test.core.models import (
    RepositorySnapshot,
    TestCandidate,
    ValidationStatus,
)
from agentic_test.core.paths import hash_tree_safe
from agentic_test.core.protocols.sandbox import ExecutionRawResult
from agentic_test.execution.mock_sandbox import MockSandboxManager
from agentic_test.execution.service import ExecutionService, SourceIntegrityError
from agentic_test.validation.security import SecurityValidator


def _make_cand(code: str, imports: tuple[str, ...] = ("from pathlib import Path",)) -> TestCandidate:
    return TestCandidate(
        candidate_id="c-wp10",
        run_id="r-wp10",
        target_symbol_name="pkg.mod.fn",
        test_file_path=Path("tests/test_mod.py"),
        candidate_code=code,
        imports=imports,
        validation_status=ValidationStatus.PENDING,
    )


# ---------------------------------------------------------------------------
# REV-VE-01: offline mode requires repo_path when constructing ValidationPipeline
# ---------------------------------------------------------------------------


def test_rev_ve_01_offline_default_validation_pipeline_rejects_repo_path_none(tmp_path: Path) -> None:
    """Offline mode fails closed with ConfigurationError even when execution_service is injected."""
    mock_exec = MagicMock()
    with pytest.raises(ConfigurationError, match="ValidationPipeline"):
        default_create_workflow_engine(
            db_path=tmp_path / "offline.db",
            repo_path=None,
            offline=True,
            execution_service=mock_exec,
        )


# ---------------------------------------------------------------------------
# REV-VE-02: Gate 2 path-iterable wrappers & subscripts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "wrapper,iter_call,method",
    [
        ("list", "Path('.').glob('*')", "remove"),
        ("tuple", "Path('.').iterdir()", "rename"),
        ("set", "Path('.').rglob('*.py')", "replace"),
        ("sorted", "Path('.').iterdir()", "move"),
        ("reversed", "list(Path('.').glob('*'))", "remove"),
        ("iter", "Path('.').glob('*')", "rename"),
    ],
)
def test_rev_ve_02_rejects_wrapped_path_iterable_for_loop(wrapper: str, iter_call: str, method: str) -> None:
    code = f"def test_bad():\n    for p in {wrapper}({iter_call}):\n        p.{method}('x')\n"
    res = SecurityValidator().validate(_make_cand(code))
    assert not res.passed
    assert res.status == ValidationStatus.REJECTED_SECURITY
    assert method in (res.error_message or "")


def test_rev_ve_02_rejects_enumerate_wrapped_path_iterable() -> None:
    code = "def test_bad():\n    for i, p in enumerate(list(Path('.').glob('*'))):\n        p.remove()\n"
    res = SecurityValidator().validate(_make_cand(code))
    assert not res.passed
    assert res.status == ValidationStatus.REJECTED_SECURITY


@pytest.mark.parametrize(
    "expr",
    [
        "list(Path('.').glob('*'))[0].rename('x')",
        "tuple(Path('.').iterdir())[0].replace('y')",
        "sorted(Path('.').rglob('*'))[0].remove()",
    ],
)
def test_rev_ve_02_rejects_subscript_of_wrapped_path_iterable(expr: str) -> None:
    code = f"def test_bad():\n    {expr}\n"
    res = SecurityValidator().validate(_make_cand(code))
    assert not res.passed
    assert res.status == ValidationStatus.REJECTED_SECURITY


@pytest.mark.parametrize(
    "code",
    [
        "def test_ok():\n    xs = ['a', 'b']\n    assert xs[0].replace('a', 'c') == 'c'\n",
        "def test_ok():\n    vals = list(range(3))\n    vals.remove(1)\n    assert vals == [0, 2]\n",
        "def test_ok():\n    names = sorted(['b', 'a'])\n    names.remove('a')\n    assert names == ['b']\n",
    ],
)
def test_rev_ve_02_allows_benign_non_path_wrappers(code: str) -> None:
    res = SecurityValidator().validate(_make_cand(code, imports=()))
    assert res.passed, res.error_message


# ---------------------------------------------------------------------------
# REV-VE-04: capture_baseline_coverage finally preserves in-flight exception
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("in_flight", [RuntimeError("boom"), KeyboardInterrupt("ctrl-c")])
def test_rev_ve_04_capture_baseline_coverage_chains_in_flight_exception(
    tmp_path: Path,
    in_flight: BaseException,
) -> None:
    """When an exception is in flight and post-hash fails, SourceIntegrityError chains it as __cause__."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_mod.py").write_text("def test_ok(): assert True\n", encoding="utf-8")

    snap = RepositorySnapshot(
        repo_path=repo,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        existing_test_files=(Path("tests/test_mod.py"),),
        source_tree_hash="a" * 64,
        is_valid=True,
    )
    svc = ExecutionService(
        sandbox_manager=MockSandboxManager(),
        source_root=repo,
        staging_root=tmp_path / "staging",
        scratch_root=tmp_path / "scratch",
    )

    real_verify = svc._verify_source_integrity
    calls = {"n": 0}

    def _fail_post_hash(pre_hash: str, chained_cause: Any = None) -> None:
        calls["n"] += 1
        # Simulate source root disappearing after pre-hash
        raise SourceIntegrityError("post hash failed") from chained_cause

    with patch.object(svc, "_verify_source_integrity", side_effect=_fail_post_hash), patch.object(
        svc._coverage_extractor, "parse_coverage_json", side_effect=in_flight
    ):
        class _CovSandbox(MockSandboxManager):
            def execute_command(self, container_id: str, command: Any, workdir: str = "/workspace") -> ExecutionRawResult:
                cfg = self.created_configs[container_id]
                out_dir = next(k for k, v in cfg.read_write_mounts.items() if v == "/workspace/output")
                (out_dir / "coverage.json").write_text('{"totals":{"covered_lines":1,"num_statements":1}}', encoding="utf-8")
                return ExecutionRawResult(exit_code=0, stdout="1 passed in 0.01s\n", stderr="", duration_sec=0.1, timed_out=False, oom_killed=False)

        svc._sandbox_manager = _CovSandbox()
        with pytest.raises(SourceIntegrityError) as exc_info:
            svc.capture_baseline_coverage(snapshot=snap, run_id="run-rev04")

    assert calls["n"] == 1
    assert exc_info.value.__cause__ is in_flight
    _ = real_verify


def test_rev_ve_04_capture_baseline_coverage_clean_path_verifies_integrity(tmp_path: Path) -> None:
    """Clean capture_baseline_coverage path still runs post-hash integrity verification."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_mod.py").write_text("def test_ok(): assert True\n", encoding="utf-8")

    snap = RepositorySnapshot(
        repo_path=repo,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        existing_test_files=(Path("tests/test_mod.py"),),
        source_tree_hash="a" * 64,
        is_valid=True,
    )
    sandbox = MockSandboxManager()
    sandbox.enqueue_result(
        ExecutionRawResult(exit_code=0, stdout="1 passed in 0.01s\n", stderr="", duration_sec=0.1, timed_out=False, oom_killed=False)
    )
    svc = ExecutionService(
        sandbox_manager=sandbox,
        source_root=repo,
        staging_root=tmp_path / "staging",
        scratch_root=tmp_path / "scratch",
    )
    with patch.object(svc, "_verify_source_integrity", wraps=svc._verify_source_integrity) as spy:
        svc.capture_baseline_coverage(snapshot=snap, run_id="run-rev04-clean")
    assert spy.call_count == 1


# ---------------------------------------------------------------------------
# REV-VE-07: hash_tree_safe always invokes os.walk with followlinks=False
# ---------------------------------------------------------------------------


def test_rev_ve_07_hash_tree_safe_passes_followlinks_false(tmp_path: Path) -> None:
    """Cross-platform spy asserting hash_tree_safe calls os.walk with followlinks=False."""
    root = tmp_path / "repo"
    root.mkdir()
    (root / "a.py").write_text("x = 1\n", encoding="utf-8")
    real_walk = os.walk
    seen_followlinks: list[bool] = []

    def _spy_walk(top: Any, *args: Any, **kwargs: Any) -> Any:
        seen_followlinks.append(bool(kwargs.get("followlinks", False)))
        return real_walk(top, *args, **kwargs)

    with patch("agentic_test.core.paths.os.walk", side_effect=_spy_walk):
        hash_tree_safe(root)

    assert seen_followlinks == [False]

    # When platform allows creating directory symlinks, verify symlinked dirs are not descended.
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.py").write_text("s = 1\n", encoding="utf-8")
    link_dir = root / "link_dir"
    try:
        link_dir.symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("OS does not permit creating directory symlinks in this environment")

    visited: list[Path] = []

    def _spy_walk_sym(top: Any, *args: Any, **kwargs: Any) -> Any:
        for dp, dns, fns in real_walk(top, *args, **kwargs):
            visited.append(Path(dp))
            yield dp, dns, fns

    with patch("agentic_test.core.paths.os.walk", side_effect=_spy_walk_sym):
        hash_tree_safe(root)

    assert all("link_dir" not in p.parts for p in visited)
