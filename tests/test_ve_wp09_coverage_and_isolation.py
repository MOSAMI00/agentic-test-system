"""
Tests for VE-WP-09 (OD-EX-02 = A, OD-EX-04 = A):
- EX-03: pure line_coverage = covered_lines / num_statements (ignores percent_covered)
- EX-07: disambiguated src/ prefix stripping with known_repo_files & dropping empty '' contexts
- EX-08: isolated candidate-only run with seeded baseline .coverage and --cov-append
- Lock safety: ExecutionService._evidence_settings_lock non-deadlocking verification
"""

import json
import os
from pathlib import Path
import sys
import threading
from typing import Any

import pytest

from agentic_test.core.models import (
    ExecutionEvidence,
    ExecutionPlan,
    RepositorySnapshot,
    TestCandidate,
    ValidationStatus,
    WorkflowRoute,
)
from agentic_test.core.protocols.sandbox import ExecutionRawResult, SandboxConfig
from agentic_test.execution.coverage import CoverageExtractor
from agentic_test.execution.mock_sandbox import MockSandboxManager
import agentic_test.execution.service as service_module
from agentic_test.execution.service import ExecutionService


def _make_plan(existing_tests: tuple[Path, ...] = ()) -> ExecutionPlan:
    return ExecutionPlan(
        plan_id="plan-wp09",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="VE-WP-09 test",
        decision_hash="hash-wp09",
        target_symbols=(),
        existing_tests_to_run=existing_tests,
    )


def _make_candidate(cid: str = "cand-wp09") -> TestCandidate:
    return TestCandidate(
        candidate_id=cid,
        run_id="run-wp09",
        target_symbol_name="pkg.mod.fn",
        test_file_path=Path("tests/test_mod.py"),
        candidate_code="def test_ok():\n    assert True\n",
        imports=("import pytest",),
        validation_status=ValidationStatus.PASSED,
    )


def _ok_result(stdout: str = "1 passed in 0.01s\n") -> ExecutionRawResult:
    return ExecutionRawResult(
        exit_code=0,
        stdout=stdout,
        stderr="",
        duration_sec=0.1,
        timed_out=False,
        oom_killed=False,
    )


# ---------------------------------------------------------------------------
# EX-03: pure line_coverage = covered_lines / num_statements
# ---------------------------------------------------------------------------


def test_ex03_totals_ignores_percent_covered_and_computes_pure_line_ratio(tmp_path: Path) -> None:
    """EX-03 computes covered_lines/num_statements (75.0), ignoring percent_covered (75.5)."""
    cov_file = tmp_path / "coverage.json"
    cov_file.write_text(
        json.dumps(
            {
                "totals": {
                    "covered_lines": 75,
                    "num_statements": 100,
                    "percent_covered": 75.5,
                    "num_branches": 20,
                    "covered_branches": 13,
                },
                "files": {
                    "pkg/mod.py": {
                        "summary": {
                            "covered_lines": 3,
                            "num_statements": 4,
                            "percent_covered": 80.0,
                            "num_branches": 2,
                            "covered_branches": 1,
                        },
                        "executed_lines": [1, 2, 3],
                        "missing_lines": [4],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    metrics = CoverageExtractor().parse_coverage_json(cov_file)
    assert metrics.line_coverage == 75.0
    assert metrics.branch_coverage == 65.0
    assert metrics.files["pkg/mod.py"].line_coverage == 75.0
    assert metrics.files["pkg/mod.py"].branch_coverage == 50.0


def test_ex03_zero_statements_branch_off_and_missing_percent_covered(tmp_path: Path) -> None:
    """Handles zero statements (0.0), branch coverage off (0.0), and absent percent_covered."""
    cov_zero = tmp_path / "zero.json"
    cov_zero.write_text(
        json.dumps({"totals": {"covered_lines": 0, "num_statements": 0, "num_branches": 0, "covered_branches": 0}}),
        encoding="utf-8",
    )
    m_zero = CoverageExtractor().parse_coverage_json(cov_zero)
    assert m_zero.line_coverage == 0.0
    assert m_zero.branch_coverage == 0.0

    cov_nob = tmp_path / "nobranch.json"
    cov_nob.write_text(
        json.dumps({"totals": {"covered_lines": 1, "num_statements": 4, "num_branches": 0, "covered_branches": 0}}),
        encoding="utf-8",
    )
    m_nob = CoverageExtractor().parse_coverage_json(cov_nob)
    assert m_nob.line_coverage == 25.0
    assert m_nob.branch_coverage == 0.0


@pytest.mark.parametrize("bad_val", [True, False, float("nan")])
def test_ex03_calculate_deltas_rejects_bool_and_nan(bad_val: Any) -> None:
    """calculate_deltas rejects bool and NaN inputs."""
    ext = CoverageExtractor()
    with pytest.raises(ValueError):
        ext.calculate_deltas(bad_val, 50.0)


# ---------------------------------------------------------------------------
# EX-07: disambiguated src/ stripping & dropping empty '' contexts
# ---------------------------------------------------------------------------


def test_ex07_disambiguates_src_prefix_with_known_repo_files_and_drops_empty_contexts(tmp_path: Path) -> None:
    """Uses known_repo_files to keep genuine src/, strip mount src/, handle src/src & Windows sep."""
    cov_file = tmp_path / "cov_base.json"
    cov_file.write_text(
        json.dumps(
            {
                "files": {
                    "src/real_src/mod.py": {
                        "missing_lines": [],
                        "contexts": {
                            "1": ["", "   "],
                            "2": ["src/real_src/mod.py::test_a|run"],
                        },
                    },
                    "src/flat_pkg/mod.py": {
                        "missing_lines": [],
                        "contexts": {
                            "3": ["tests/test_flat.py::test_b|run"],
                        },
                    },
                    "src\\src\\nested.py": {
                        "missing_lines": [],
                        "contexts": {
                            "4": ["tests/test_nested.py::test_c|run"],
                        },
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    known = [
        Path("src/real_src/mod.py"),
        Path("flat_pkg/mod.py"),
        Path("src/nested.py"),
    ]
    bmap = CoverageExtractor.parse_baseline_coverage_map(cov_file, exit_code=0, known_repo_files=known)
    by_path = {f.file_path.as_posix(): dict(f.line_contexts) for f in bmap.files}

    assert "src/real_src/mod.py" in by_path
    assert 1 not in by_path["src/real_src/mod.py"]
    assert by_path["src/real_src/mod.py"][2] == ("src/real_src/mod.py::test_a|run",)
    assert "flat_pkg/mod.py" in by_path
    assert by_path["flat_pkg/mod.py"][3] == ("tests/test_flat.py::test_b|run",)
    assert "src/nested.py" in by_path
    assert by_path["src/nested.py"][4] == ("tests/test_nested.py::test_c|run",)


# ---------------------------------------------------------------------------
# EX-08: candidate-only execution with seeded baseline .coverage & --cov-append
# ---------------------------------------------------------------------------


def test_ex08_candidate_runs_isolated_with_seeded_baseline_coverage_and_cov_append(tmp_path: Path) -> None:
    """With baseline .coverage saved, candidate seeds it, uses --cov-append, and runs only /workspace/tests."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    (src_dir / "mod.py").write_text("x = 1\n", encoding="utf-8")
    baseline_bytes = b"SQLITE-BASELINE-COV-DATA"
    observed: dict[str, Any] = {}

    class SeedingInspectSandbox(MockSandboxManager):
        def __init__(self) -> None:
            super().__init__()
            self.step = 0

        def execute_command(self, container_id: str, command: Any, workdir: str = "/workspace") -> ExecutionRawResult:
            self.step += 1
            cfg: SandboxConfig = self.created_configs[container_id]
            out_dir = next(k for k, v in cfg.read_write_mounts.items() if v == "/workspace/output")
            if self.step == 1:
                (out_dir / ".coverage").write_bytes(baseline_bytes)
                (out_dir / "coverage.json").write_text(
                    json.dumps({"totals": {"covered_lines": 50, "num_statements": 100}, "files": {}}),
                    encoding="utf-8",
                )
                observed["baseline_cmd"] = list(command)
            else:
                cov_path = out_dir / ".coverage"
                observed["seeded_exists"] = cov_path.is_file()
                observed["seeded_bytes"] = cov_path.read_bytes() if cov_path.is_file() else b""
                observed["cand_cmd"] = list(command)
            return _ok_result()

    svc = ExecutionService(
        sandbox_manager=SeedingInspectSandbox(),
        source_root=src_dir,
        staging_root=tmp_path / "staging",
        scratch_root=tmp_path / "scratch",
    )
    plan = _make_plan(existing_tests=(Path("tests/test_a.py"), Path("tests/test_b.py")))
    base_ev = svc.execute_regression_baseline(plan=plan, run_id="run-wp09")
    svc.execute_candidate(plan=plan, candidate=_make_candidate(), baseline_evidence=base_ev, run_id="run-wp09")

    assert "/workspace/src/tests/test_a.py" in observed["baseline_cmd"]
    assert "/workspace/src/tests/test_b.py" in observed["baseline_cmd"]
    assert observed["baseline_cmd"].index("/workspace/src/tests/test_a.py") < observed["baseline_cmd"].index("/workspace/src/tests/test_b.py")
    assert observed["seeded_exists"] is True
    assert observed["seeded_bytes"] == baseline_bytes
    assert "--cov-append" in observed["cand_cmd"]
    assert "/workspace/tests" in observed["cand_cmd"]
    assert "/workspace/src/tests/test_a.py" not in observed["cand_cmd"]
    assert "/workspace/src/tests/test_b.py" not in observed["cand_cmd"]


def test_ex08_candidate_without_baseline_or_missing_baseline_file_and_timeout(tmp_path: Path) -> None:
    """Candidate-only run without baseline, with missing baseline .coverage, empty existing tests, and timeout."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    (src_dir / "mod.py").write_text("x = 1\n", encoding="utf-8")
    sandbox = MockSandboxManager()
    sandbox.enqueue_result(_ok_result())
    sandbox.enqueue_result(_ok_result())
    sandbox.enqueue_result(
        ExecutionRawResult(exit_code=1, stdout="", stderr="", duration_sec=30.0, timed_out=True, oom_killed=False)
    )

    svc = ExecutionService(
        sandbox_manager=sandbox,
        source_root=src_dir,
        staging_root=tmp_path / "staging",
        scratch_root=tmp_path / "scratch",
    )
    plan_with_existing = _make_plan(existing_tests=(Path("tests/test_a.py"),))

    # 1. No baseline
    svc.execute_candidate(plan=plan_with_existing, candidate=_make_candidate("c1"), run_id="r1")
    cmd1 = sandbox.calls[0]["command"]
    assert "--cov-append" not in cmd1
    assert "/workspace/tests" in cmd1
    assert "/workspace/src/tests/test_a.py" not in cmd1

    # 2. Baseline evidence with no .coverage file saved
    fake_base = ExecutionEvidence(
        evidence_id="ev-no-cov", run_id="r2", exit_code=0, stdout="", stderr="", duration_sec=0.1
    )
    svc.execute_candidate(plan=_make_plan(), candidate=_make_candidate("c2"), baseline_evidence=fake_base, run_id="r2")
    cmd2 = sandbox.calls[1]["command"]
    assert "--cov-append" not in cmd2
    assert "/workspace/tests" in cmd2

    # 3. Timeout preserved
    ev3 = svc.execute_candidate(plan=plan_with_existing, candidate=_make_candidate("c3"), run_id="r3")
    assert ev3.timed_out is True


# ---------------------------------------------------------------------------
# Lock safety verification
# ---------------------------------------------------------------------------


def test_evidence_settings_lock_concurrent_no_deadlock(tmp_path: Path) -> None:
    """Concurrent register/get/verify/release/clear complete without deadlocking."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    svc = ExecutionService(sandbox_manager=MockSandboxManager(), source_root=src_dir)
    errors: list[BaseException] = []

    def _worker(idx: int) -> None:
        try:
            for j in range(50):
                eid = f"ev-{idx}-{j}"
                svc.register_evidence_settings(eid, src_dir, "/workspace/src", True)
                svc.get_evidence_settings(eid)
                ev = ExecutionEvidence(
                    evidence_id=eid, run_id="r", exit_code=0, stdout="", stderr="", duration_sec=0.0
                )
                svc._verify_settings_comparable(ev)
                svc.release_evidence_settings(eid)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive(), "Deadlock detected in ExecutionService._evidence_settings_lock"
    assert errors == []


# ---------------------------------------------------------------------------
# EX-03 missing / invalid coverage count validation
# ---------------------------------------------------------------------------

_INVALID_COUNT_SECTIONS = [
    ("missing_covered_lines", {"num_statements": 10}),
    ("missing_num_statements", {"covered_lines": 5}),
    ("both_missing_percent_only", {"percent_covered": 85.0}),
    ("covered_bool_true", {"covered_lines": True, "num_statements": 10}),
    ("statements_bool_false", {"covered_lines": 0, "num_statements": False}),
    ("covered_str", {"covered_lines": "5", "num_statements": 10}),
    ("statements_none", {"covered_lines": 0, "num_statements": None}),
    ("covered_nan", {"covered_lines": float("nan"), "num_statements": 10}),
    ("statements_inf", {"covered_lines": 1, "num_statements": float("inf")}),
    ("covered_neg_inf", {"covered_lines": float("-inf"), "num_statements": 10}),
    ("covered_negative", {"covered_lines": -1, "num_statements": 10}),
    ("statements_negative", {"covered_lines": 0, "num_statements": -5}),
    ("covered_gt_statements", {"covered_lines": 11, "num_statements": 10}),
    ("covered_gt_zero_statements", {"covered_lines": 1, "num_statements": 0}),
    ("covered_fractional_float", {"covered_lines": 1.5, "num_statements": 10}),
]


@pytest.mark.parametrize("case_name,section", _INVALID_COUNT_SECTIONS, ids=[c[0] for c in _INVALID_COUNT_SECTIONS])
def test_ex03_invalid_totals_marked_invalid(case_name: str, section: dict[str, Any]) -> None:
    """Missing, bool, non-numeric, NaN, infinite, negative, or inconsistent totals mark metrics invalid."""
    metrics = CoverageExtractor().parse_coverage_dict({"totals": section})
    assert metrics.is_valid is False, f"{case_name} should be invalid"
    assert metrics.error_message is not None and len(metrics.error_message.strip()) > 0
    assert metrics.line_coverage is None


@pytest.mark.parametrize("case_name,section", _INVALID_COUNT_SECTIONS, ids=[c[0] for c in _INVALID_COUNT_SECTIONS])
def test_ex03_invalid_file_entry_marked_invalid(case_name: str, section: dict[str, Any]) -> None:
    """Missing, bool, non-numeric, NaN, infinite, negative, or inconsistent file summaries mark metrics invalid."""
    payload = {
        "totals": {"covered_lines": 5, "num_statements": 10},
        "files": {"pkg/bad.py": {"summary": section}},
    }
    metrics = CoverageExtractor().parse_coverage_dict(payload)
    assert metrics.is_valid is False, f"{case_name} should be invalid"
    assert metrics.error_message is not None and "pkg/bad.py" in metrics.error_message
    assert metrics.line_coverage is None


def test_ex03_file_entry_with_non_dict_summary_marked_invalid() -> None:
    """A file entry whose summary is missing or not a dict marks metrics invalid."""
    payload = {
        "totals": {"covered_lines": 5, "num_statements": 10},
        "files": {"pkg/bad.py": {"summary": None}},
    }
    metrics = CoverageExtractor().parse_coverage_dict(payload)
    assert metrics.is_valid is False
    assert metrics.error_message is not None and "pkg/bad.py" in metrics.error_message
    assert metrics.line_coverage is None


@pytest.mark.parametrize("has_baseline_cov_bytes", [False, True], ids=["without_cov_bytes", "with_cov_bytes"])
def test_ex08_deltas_gated_on_seeded_baseline_coverage_bytes(
    tmp_path: Path,
    has_baseline_cov_bytes: bool,
) -> None:
    """Deltas require seeded baseline .coverage bytes even when registered settings match."""
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    (src_dir / "mod.py").write_text("x = 1\n", encoding="utf-8")
    baseline_cov_json = json.dumps(
        {
            "totals": {
                "covered_lines": 60,
                "num_statements": 100,
                "num_branches": 20,
                "covered_branches": 10,
            }
        }
    )
    candidate_cov_json = json.dumps(
        {
            "totals": {
                "covered_lines": 75,
                "num_statements": 100,
                "num_branches": 20,
                "covered_branches": 13,
            }
        }
    )
    observed: dict[str, Any] = {}

    class DeltaGateSandbox(MockSandboxManager):
        def __init__(self) -> None:
            super().__init__()
            self.step = 0

        def execute_command(self, container_id: str, command: Any, workdir: str = "/workspace") -> ExecutionRawResult:
            self.step += 1
            cfg: SandboxConfig = self.created_configs[container_id]
            out_dir = next(k for k, v in cfg.read_write_mounts.items() if v == "/workspace/output")
            if self.step == 1:
                (out_dir / "coverage.json").write_text(baseline_cov_json, encoding="utf-8")
                if has_baseline_cov_bytes:
                    (out_dir / ".coverage").write_bytes(b"SQLITE-BASELINE-COV")
            else:
                observed["cand_cmd"] = list(command)
                (out_dir / "coverage.json").write_text(candidate_cov_json, encoding="utf-8")
            return _ok_result()

    svc = ExecutionService(
        sandbox_manager=DeltaGateSandbox(),
        source_root=src_dir,
        staging_root=tmp_path / "staging",
        scratch_root=tmp_path / "scratch",
    )
    plan = _make_plan(existing_tests=(Path("tests/test_a.py"),))
    base_ev = svc.execute_regression_baseline(plan=plan, run_id="run-delta-gate")
    assert svc.get_evidence_settings(base_ev.evidence_id) is not None
    assert base_ev.line_coverage == 60.0
    assert base_ev.branch_coverage == 50.0

    cand_ev = svc.execute_candidate(
        plan=plan,
        candidate=_make_candidate(),
        baseline_evidence=base_ev,
        run_id="run-delta-gate",
    )
    assert "/workspace/tests" in observed["cand_cmd"]
    assert "/workspace/src/tests/test_a.py" not in observed["cand_cmd"]
    assert cand_ev.line_coverage == 75.0
    assert cand_ev.branch_coverage == 65.0

    if has_baseline_cov_bytes:
        assert "--cov-append" in observed["cand_cmd"]
        assert cand_ev.line_coverage_delta == 15.0
        assert cand_ev.branch_coverage_delta == 15.0
    else:
        assert "--cov-append" not in observed["cand_cmd"]
        assert cand_ev.line_coverage_delta is None
        assert cand_ev.branch_coverage_delta is None


# ---------------------------------------------------------------------------
# EX-07 final hardening: dot-prefixed normalization, bounded walk, OSError fallback
# ---------------------------------------------------------------------------


def test_ex07_known_repo_files_preserves_dot_prefixed_paths_and_windows_separators(tmp_path: Path) -> None:
    """known_set strips only leading './' prefix, preserving .github/.hidden dots and normalizing '\\'."""
    cov_file = tmp_path / "cov_dots.json"
    cov_file.write_text(
        json.dumps(
            {
                "files": {
                    "src/.hidden/mod.py": {
                        "missing_lines": [],
                        "contexts": {"1": ["tests/test_h.py::test_x|run"]},
                    },
                    "src\\.github\\helper.py": {
                        "missing_lines": [],
                        "contexts": {"2": ["tests/test_g.py::test_y|run"]},
                    },
                    "src/real_dot/.hidden/kept.py": {
                        "missing_lines": [],
                        "contexts": {"3": ["tests/test_k.py::test_z|run"]},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    known: list[Path | str] = [
        Path("././.hidden/mod.py"),
        ".github\\helper.py",
        Path("src/real_dot/.hidden/kept.py"),
    ]
    bmap = CoverageExtractor.parse_baseline_coverage_map(cov_file, exit_code=0, known_repo_files=known)
    by_path = {f.file_path.as_posix(): dict(f.line_contexts) for f in bmap.files}

    assert ".hidden/mod.py" in by_path
    assert ".github/helper.py" in by_path
    assert "src/real_dot/.hidden/kept.py" in by_path


def test_ex07_baseline_run_excludes_git_and_venv_directories(tmp_path: Path) -> None:
    """capture_baseline_coverage excludes .git, venv, and other excluded dirs when building known_repo_files."""
    repo = tmp_path / "repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "src" / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_mod.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    # Populated .git and venv directories that must be ignored
    (repo / ".git" / "objects" / "aa").mkdir(parents=True)
    (repo / ".git" / "objects" / "aa" / "deadbeef").write_text("blob", encoding="utf-8")
    (repo / "venv" / "lib" / "site-packages").mkdir(parents=True)
    (repo / "venv" / "lib" / "site-packages" / "dep.py").write_text("y = 2\n", encoding="utf-8")

    captured: dict[str, Any] = {}

    class RecordingExtractor(CoverageExtractor):
        @classmethod
        def parse_baseline_coverage_map(
            cls,
            json_path: Any,
            exit_code: int = 0,
            ignored_test_files: Any = (),
            strip_prefix: str = "/workspace/src/",
            known_repo_files: Any = None,
        ) -> Any:
            captured["known_repo_files"] = (
                [Path(p).as_posix() for p in known_repo_files]
                if known_repo_files is not None
                else None
            )
            return super().parse_baseline_coverage_map(
                json_path,
                exit_code=exit_code,
                ignored_test_files=ignored_test_files,
                strip_prefix=strip_prefix,
                known_repo_files=known_repo_files,
            )

    class BaselineCovSandbox(MockSandboxManager):
        def execute_command(self, container_id: str, command: Any, workdir: str = "/workspace") -> ExecutionRawResult:
            cfg: SandboxConfig = self.created_configs[container_id]
            out_dir = next(k for k, v in cfg.read_write_mounts.items() if v == "/workspace/output")
            (out_dir / "coverage.json").write_text(
                json.dumps({"totals": {"covered_lines": 1, "num_statements": 1}, "files": {}}),
                encoding="utf-8",
            )
            return _ok_result()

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
        sandbox_manager=BaselineCovSandbox(),
        source_root=repo,
        coverage_extractor=RecordingExtractor(),
        staging_root=tmp_path / "staging",
        scratch_root=tmp_path / "scratch",
    )
    svc.capture_baseline_coverage(snapshot=snap, run_id="run-excl")

    known = captured["known_repo_files"]
    assert known is not None
    assert "src/pkg/mod.py" in known
    assert all(not p.startswith(".git/") and p != ".git" for p in known)
    assert all(not p.startswith("venv/") and p != "venv" for p in known)


def test_ex07_baseline_run_oserror_falls_back_to_none_known_repo_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An OSError while walking for known_repo_files does not fail baseline and passes None."""
    repo = tmp_path / "repo"
    (repo / "src" / "pkg").mkdir(parents=True)
    (repo / "src" / "pkg" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_mod.py").write_text("def test_ok(): assert True\n", encoding="utf-8")

    captured: dict[str, Any] = {}

    class RecordingExtractor(CoverageExtractor):
        @classmethod
        def parse_baseline_coverage_map(
            cls,
            json_path: Any,
            exit_code: int = 0,
            ignored_test_files: Any = (),
            strip_prefix: str = "/workspace/src/",
            known_repo_files: Any = None,
        ) -> Any:
            captured["called"] = True
            captured["known_repo_files"] = known_repo_files
            return super().parse_baseline_coverage_map(
                json_path,
                exit_code=exit_code,
                ignored_test_files=ignored_test_files,
                strip_prefix=strip_prefix,
                known_repo_files=known_repo_files,
            )

    class BaselineCovSandbox(MockSandboxManager):
        def execute_command(self, container_id: str, command: Any, workdir: str = "/workspace") -> ExecutionRawResult:
            cfg: SandboxConfig = self.created_configs[container_id]
            out_dir = next(k for k, v in cfg.read_write_mounts.items() if v == "/workspace/output")
            (out_dir / "coverage.json").write_text(
                json.dumps({"totals": {"covered_lines": 1, "num_statements": 1}, "files": {}}),
                encoding="utf-8",
            )
            return _ok_result()

    class _OsProxy:
        def __getattr__(self, name: str) -> Any:
            return getattr(os, name)

        def walk(self, *args: Any, **kwargs: Any) -> Any:
            raise PermissionError("simulated unreadable directory")

    monkeypatch.setattr(service_module, "os", _OsProxy())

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
        sandbox_manager=BaselineCovSandbox(),
        source_root=repo,
        coverage_extractor=RecordingExtractor(),
        staging_root=tmp_path / "staging",
        scratch_root=tmp_path / "scratch",
    )
    svc.capture_baseline_coverage(snapshot=snap, run_id="run-oserr")

    assert captured.get("called") is True
    assert captured["known_repo_files"] is None


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX chmod 0o000 unreadable directory semantics are not enforced on Windows",
)
@pytest.mark.skipif(
    getattr(os, "geteuid", lambda: -1)() == 0,
    reason="Running as root bypasses chmod(0o000) directory permission denial",
)
def test_ex07_unreadable_directory_returns_none_posix(tmp_path: Path) -> None:
    """On POSIX, an unreadable directory during known_repo_files walk returns None without raising."""
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    unreadable = repo / "secret_dir"
    unreadable.mkdir()
    os.chmod(unreadable, 0o000)
    try:
        svc = ExecutionService(sandbox_manager=MockSandboxManager(), source_root=repo)
        assert svc._collect_known_repo_files() is None
    finally:
        os.chmod(unreadable, 0o755)
