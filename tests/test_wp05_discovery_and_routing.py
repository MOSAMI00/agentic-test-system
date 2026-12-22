"""
Focused regression tests for WP-05:
- A-19b: Git-based eligible test discovery (.gitignore respected, tracked retained, no disk fallback on error).
- A-11a: Canonical repo-relative paths in Git and non-Git directories; identical basenames preserved.
- A-16a: Non-target filtering in Change & Bootstrap modes, explicit source_root exception,
         and A-18a syntax-check invalidation vs. unchanged warning.
- A-16b: RepositorySnapshot.modified_test_files, test-only/conftest/helper routing,
         deleted/renamed tests, mixed source+test edits, and legacy checkpoint loading.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch

from git import Repo
from git.exc import GitCommandError
import pytest

from agentic_test.analysis.discovery import TestDiscovery
from agentic_test.analysis.git_service import GitService
from agentic_test.analysis.service import AnalysisService
from agentic_test.core.models import (
    BaselineCoverageMap,
    RepositoryValidationError,
    SymbolCoverageContexts,
    WorkflowRoute,
)
from agentic_test.planning.planner import ExecutionPlanner
from agentic_test.storage.database import init_database
from agentic_test.storage.repository import SQLiteRepository


# ---------------------------------------------------------------------------
# A-19b & A-11a: Git eligible test discovery & canonical repo-relative paths
# ---------------------------------------------------------------------------

def test_a19b_and_a11a_git_and_non_git_relative_discovery(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo_disc"
    (repo_dir / "tests" / "a").mkdir(parents=True)
    (repo_dir / "tests" / "b").mkdir(parents=True)
    (repo_dir / ".venv312" / "Lib" / "site-packages" / "pkg").mkdir(parents=True)

    (repo_dir / ".gitignore").write_text(".venv312/\nignored_tracked_test.py\n", encoding="utf-8")
    (repo_dir / "tests" / "a" / "test_util.py").write_text("def test_a(): assert True\n", encoding="utf-8")
    (repo_dir / "tests" / "b" / "test_util.py").write_text("def test_b(): assert True\n", encoding="utf-8")
    (repo_dir / "ignored_tracked_test.py").write_text("def test_t(): assert True\n", encoding="utf-8")

    repo = Repo.init(repo_dir)
    repo.index.add([".gitignore", "tests/a/test_util.py", "tests/b/test_util.py"])
    repo.git.add("-f", "ignored_tracked_test.py")
    repo.index.commit("Initial")

    # Ignored untracked test must be excluded; eligible untracked test must be included
    (repo_dir / ".venv312" / "Lib" / "site-packages" / "pkg" / "test_leak.py").write_text(
        "def test_leak(): assert True\n", encoding="utf-8"
    )
    (repo_dir / "tests" / "test_new.py").write_text("def test_new(): assert True\n", encoding="utf-8")

    expected = [
        Path("ignored_tracked_test.py"),
        Path("tests/a/test_util.py"),
        Path("tests/b/test_util.py"),
        Path("tests/test_new.py"),
    ]
    assert GitService(repo_dir).list_existing_test_files() == expected
    assert TestDiscovery().discover_test_suites(repo_dir) == expected

    # Git failure must raise RepositoryValidationError (never silently fall back to disk scan)
    with patch.object(GitService, "list_tracked_files", side_effect=RepositoryValidationError("ls-files boom")):
        with pytest.raises(RepositoryValidationError, match="ls-files boom"):
            TestDiscovery().discover_test_suites(repo_dir)

    # Plain non-Git directory uses disk fallback returning canonical repo-relative paths
    plain_dir = tmp_path / "plain_dir"
    (plain_dir / "tests" / "a").mkdir(parents=True)
    (plain_dir / "tests" / "b").mkdir(parents=True)
    (plain_dir / "tests" / "a" / "test_util.py").write_text("def test_a(): assert True\n", encoding="utf-8")
    (plain_dir / "tests" / "b" / "test_util.py").write_text("def test_b(): assert True\n", encoding="utf-8")
    assert TestDiscovery().discover_test_suites(plain_dir) == [
        Path("tests/a/test_util.py"),
        Path("tests/b/test_util.py"),
    ]


# ---------------------------------------------------------------------------
# A-16a: Non-target filtering, explicit source_root exception, A-18a checks
# ---------------------------------------------------------------------------

def test_a16a_filters_non_targets_and_honors_explicit_source_root(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo_filter"
    (repo_dir / "src" / "pkg").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    (repo_dir / "spec").mkdir(parents=True)
    (repo_dir / "docs").mkdir(parents=True)
    (repo_dir / "scripts").mkdir(parents=True)

    (repo_dir / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\n'
        'pythonpath = ["src", "scripts"]\n'
        'testpaths = ["tests", "spec"]\n',
        encoding="utf-8",
    )
    (repo_dir / "src" / "pkg" / "app.py").write_text("def real_fn() -> int:\n    return 1\n", encoding="utf-8")
    (repo_dir / "tests" / "conftest.py").write_text("def fixture_fn():\n    return 1\n", encoding="utf-8")
    (repo_dir / "tests" / "helpers.py").write_text("def helper_fn():\n    return 1\n", encoding="utf-8")
    (repo_dir / "tests" / "test_app.py").write_text("def test_ok(): assert True\n", encoding="utf-8")
    (repo_dir / "spec" / "spec_helper.py").write_text("def spec_fn():\n    return 1\n", encoding="utf-8")
    (repo_dir / "docs" / "conf.py").write_text("def doc_fn():\n    return 1\n", encoding="utf-8")
    (repo_dir / "setup.py").write_text("def setup_fn():\n    return 1\n", encoding="utf-8")
    (repo_dir / "scripts" / "tool.py").write_text("def tool_fn() -> int:\n    return 1\n", encoding="utf-8")

    repo = Repo.init(repo_dir)
    repo.index.add([
        "pyproject.toml",
        "src/pkg/app.py",
        "tests/conftest.py",
        "tests/helpers.py",
        "tests/test_app.py",
        "spec/spec_helper.py",
        "docs/conf.py",
        "setup.py",
        "scripts/tool.py",
    ])
    base_sha = repo.index.commit("Initial").hexsha

    # Modify everything to test Change mode filtering
    (repo_dir / "tests" / "conftest.py").write_text("def fixture_fn():\n    return 2\n", encoding="utf-8")
    (repo_dir / "tests" / "helpers.py").write_text("def helper_fn():\n    return 2\n", encoding="utf-8")
    (repo_dir / "spec" / "spec_helper.py").write_text("def spec_fn():\n    return 2\n", encoding="utf-8")
    (repo_dir / "docs" / "conf.py").write_text("def doc_fn():\n    return 2\n", encoding="utf-8")
    (repo_dir / "setup.py").write_text("def setup_fn():\n    return 2\n", encoding="utf-8")

    snap = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert snap.is_valid is True
    all_names = {s.qualified_name for s in snap.all_symbols}
    assert "pkg.app.real_fn" in all_names
    # Explicit source_root 'scripts' opts scripts/tool.py back in
    assert "tool.tool_fn" in all_names
    for excluded in ("fixture_fn", "helper_fn", "spec_fn", "doc_fn", "setup_fn"):
        assert not any(excluded in name for name in all_names), all_names
    assert snap.affected_symbols == ()
    assert snap.deleted_symbols == ()

    # Bootstrap mode must also exclude non-target symbols
    plan_boot = ExecutionPlanner().plan(
        snap, bootstrap=True, max_targets=10
    )
    boot_targets = {s.qualified_name for s in plan_boot.target_symbols}
    assert "pkg.app.real_fn" in boot_targets
    for excluded in ("fixture_fn", "helper_fn", "spec_fn", "doc_fn", "setup_fn"):
        assert not any(excluded in name for name in boot_targets), boot_targets


def test_a16a_changed_malformed_helper_stops_while_unchanged_warns(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo_syntax"
    (repo_dir / "tests").mkdir(parents=True)
    helper = repo_dir / "tests" / "helpers.py"
    broken_unchanged = repo_dir / "tests" / "test_unchanged_broken.py"
    helper.write_text("def ok(): return 1\n", encoding="utf-8")
    broken_unchanged.write_text("def bad(:\n", encoding="utf-8")
    repo = Repo.init(repo_dir)
    repo.index.add(["tests/helpers.py", "tests/test_unchanged_broken.py"])
    base_sha = repo.index.commit("Initial").hexsha

    # 1. Unchanged malformed test warns without invalidating snapshot
    snap_ok = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert snap_ok.is_valid is True
    assert any("test_unchanged_broken.py" in e for e in snap_ok.syntax_errors)

    # 2. Changed malformed test helper invalidates snapshot and stops Planning
    helper.write_text("def broken_helper(:\n", encoding="utf-8")
    snap_bad = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert snap_bad.is_valid is False
    assert any("helpers.py" in e for e in snap_bad.syntax_errors)
    with pytest.raises(ValueError, match="invalid RepositorySnapshot"):
        ExecutionPlanner().plan(snap_bad)


# ---------------------------------------------------------------------------
# A-16b: Test-only / conftest / helper / delete / rename / mixed routing
# ---------------------------------------------------------------------------

def test_a16b_test_only_conftest_delete_rename_and_mixed_routing(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo_routing"
    (repo_dir / "src").mkdir(parents=True)
    (repo_dir / "tests" / "sub").mkdir(parents=True)
    (repo_dir / "tests" / "other").mkdir(parents=True)

    app_py = repo_dir / "src" / "app.py"
    sub_conf = repo_dir / "tests" / "sub" / "conftest.py"
    sub_test = repo_dir / "tests" / "sub" / "test_sub.py"
    other_test = repo_dir / "tests" / "other" / "test_other.py"
    old_test = repo_dir / "tests" / "test_old.py"

    app_py.write_text("def compute(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    sub_conf.write_text("VAL = 1\n", encoding="utf-8")
    sub_test.write_text("from app import compute\ndef test_sub(): assert compute(1) == 2\n", encoding="utf-8")
    other_test.write_text("def test_other(): assert True\n", encoding="utf-8")
    old_test.write_text("def test_old(): assert True\n", encoding="utf-8")

    repo = Repo.init(repo_dir)
    repo.index.add([
        "src/app.py",
        "tests/sub/conftest.py",
        "tests/sub/test_sub.py",
        "tests/other/test_other.py",
        "tests/test_old.py",
    ])
    base_sha = repo.index.commit("Initial").hexsha
    planner = ExecutionPlanner()

    # 1. Test-only edit -> ROUTE_TO_DOCKER_EXECUTION with target_symbols == ()
    other_test.write_text("def test_other(): assert 1 == 1\n", encoding="utf-8")
    snap_t = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    plan_t = planner.plan(snap_t)
    assert snap_t.modified_test_files == (Path("tests/other/test_other.py"),)
    assert plan_t.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan_t.target_symbols == ()
    assert plan_t.existing_tests_to_run == (Path("tests/other/test_other.py"),)

    # Restore other_test; test subtree conftest.py edit
    repo.git.checkout("--", "tests/other/test_other.py")
    sub_conf.write_text("VAL = 2\n", encoding="utf-8")
    snap_c = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    plan_c = planner.plan(snap_c)
    assert snap_c.modified_test_files == (Path("tests/sub/test_sub.py"),)
    assert plan_c.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan_c.target_symbols == ()
    assert plan_c.existing_tests_to_run == (Path("tests/sub/test_sub.py"),)

    # Restore sub_conf; test deleted test is NOT scheduled
    repo.git.checkout("--", "tests/sub/conftest.py")
    repo.git.rm("tests/test_old.py")
    snap_d = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert snap_d.modified_test_files == ()
    assert planner.plan(snap_d).route == WorkflowRoute.ROUTE_NO_OP

    # Reset; test renamed test schedules ONLY current path, never old path
    repo.git.reset("--hard", base_sha)
    repo.git.mv("tests/test_old.py", "tests/test_renamed.py")
    snap_r = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    plan_r = planner.plan(snap_r)
    assert snap_r.modified_test_files == (Path("tests/test_renamed.py"),)
    assert plan_r.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan_r.existing_tests_to_run == (Path("tests/test_renamed.py"),)

    # Reset; mixed source + unrelated test edit includes both
    repo.git.reset("--hard", base_sha)
    app_py.write_text("def compute(x: int) -> int:\n    return x + 99\n", encoding="utf-8")
    other_test.write_text("def test_other(): assert 2 == 2\n", encoding="utf-8")
    snap_m = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    comp_sym = next(s for s in snap_m.affected_symbols if s.qualified_name == "app.compute")
    assert comp_sym.body_start_line is not None
    cov_m = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/app.py"),
                line_contexts=((comp_sym.body_start_line, ("tests/sub/test_sub.py::test_sub|run",)),),
            ),
        ),
        exit_code=0,
    )
    plan_m = planner.plan(snap_m, baseline_coverage=cov_m)
    assert plan_m.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert set(plan_m.existing_tests_to_run) == {
        Path("tests/other/test_other.py"),
        Path("tests/sub/test_sub.py"),
    }


def test_a16b_legacy_checkpoint_without_modified_test_files_loads(tmp_path: Path) -> None:
    conn = init_database(tmp_path / "legacy_wp05.db")
    repo = SQLiteRepository(conn)
    repo.save_run(
        run_id="run-legacy-wp05",
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        final_status="INITIALIZED",
    )
    payload = {
        "run_id": "run-legacy-wp05",
        "repo_path": str(tmp_path),
        "snapshot": {
            "repo_path": str(tmp_path),
            "current_commit": "1" * 40,
            "base_commit": "0" * 40,
            "branch_name": "main",
            "source_tree_hash": "a" * 64,
            "is_valid": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        "final_status": "INITIALIZED",
    }
    conn.execute(
        "INSERT INTO checkpoints (checkpoint_id, run_id, step_index, node_name, state_payload, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("cp-1", "run-legacy-wp05", 1, "ingest_and_analyze", json.dumps(payload), datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    loaded = repo.get_latest_checkpoint("run-legacy-wp05")
    assert loaded is not None
    assert loaded.state.snapshot is not None
    assert loaded.state.snapshot.modified_test_files == ()
