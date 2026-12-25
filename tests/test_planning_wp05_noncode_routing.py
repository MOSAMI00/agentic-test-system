"""
Planning WP-05 regression tests: PL-07 and PL-15 (OD-05 = A).

Definition used in test names:
- "eligible" test file = a canonical repository-relative path in
  snapshot.existing_test_files that is NOT in baseline_coverage.ignored_test_files.
"""

import ast
from pathlib import Path
from typing import Tuple

import pytest

from agentic_test.core.models import (
    BaselineCoverageMap,
    ChangeType,
    DiffHunk,
    ProjectLayout,
    RepositorySnapshot,
    SymbolContract,
    SymbolType,
    WorkflowRoute,
)
from agentic_test.planning.planner import ExecutionPlanner
from agentic_test.planning.rules import are_all_hunks_non_code, is_non_code_hunk


def _hunk(
    file_path: str,
    change_type: ChangeType = ChangeType.MODIFIED,
    old_file_path: str | None = None,
) -> DiffHunk:
    return DiffHunk(
        file_path=Path(file_path),
        old_start=1,
        old_lines=1,
        new_start=1,
        new_lines=1,
        change_type=change_type,
        content="@@ -1,1 +1,1 @@\n+change\n",
        old_file_path=Path(old_file_path) if old_file_path else None,
    )


def _snapshot(
    tmp_path: Path,
    diff_hunks: Tuple[DiffHunk, ...] = (),
    affected_symbols: Tuple[SymbolContract, ...] = (),
    all_symbols: Tuple[SymbolContract, ...] = (),
    existing_test_files: Tuple[Path, ...] = (),
) -> RepositorySnapshot:
    return RepositorySnapshot(
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        existing_test_files=existing_test_files,
        source_tree_hash="a" * 64,
        is_valid=True,
        diff_hunks=diff_hunks,
        affected_symbols=affected_symbols,
        all_symbols=all_symbols,
        project_layout=ProjectLayout(layout_kind="src", source_roots=(Path("src"),)),
    )


# ---------------------------------------------------------------------------
# Four defect reproductions (run first against HEAD 8928c4c)
# ---------------------------------------------------------------------------


def test_pl07_py_to_txt_rename_is_code_not_non_code() -> None:
    hunk = _hunk("docs/old.txt", change_type=ChangeType.RENAMED, old_file_path="src/old.py")
    assert is_non_code_hunk(hunk) is False
    assert are_all_hunks_non_code([hunk]) is False


def test_pl07_hidden_py_file_is_code_not_non_code() -> None:
    hunk = _hunk(".hidden.py")
    assert is_non_code_hunk(hunk) is False
    assert are_all_hunks_non_code([hunk]) is False


def test_pl07_root_pytest_ini_is_not_non_code_and_schedules_eligible_tests(tmp_path: Path) -> None:
    hunk = _hunk("pytest.ini")
    assert is_non_code_hunk(hunk) is False
    assert are_all_hunks_non_code([hunk]) is False
    snap = _snapshot(
        tmp_path,
        diff_hunks=(hunk,),
        existing_test_files=(Path("tests/test_a.py"),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (Path("tests/test_a.py"),)


@pytest.mark.parametrize(
    "non_code_path",
    [
        "Dockerfile",
        "Makefile",
        "LICENSE",
        "scripts/build.sh",
        "db/schema.sql",
        "static/app.css",
        ".gitignore",
        "README.md",
    ],
)
def test_pl07_unlisted_and_extensionless_files_are_non_code(
    tmp_path: Path,
    non_code_path: str,
) -> None:
    hunk = _hunk(non_code_path)
    assert is_non_code_hunk(hunk) is True
    assert are_all_hunks_non_code([hunk]) is True
    snap = _snapshot(
        tmp_path,
        diff_hunks=(hunk,),
        existing_test_files=(Path("tests/test_a.py"),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.existing_tests_to_run == ()


# ---------------------------------------------------------------------------
# Root test-runner configs (OD-05 = A) and nested non-root configs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config_name",
    ["pyproject.toml", "pytest.ini", "setup.cfg", "tox.ini", ".coveragerc"],
)
def test_od05_a_root_config_with_eligible_and_ignored_tests(
    tmp_path: Path,
    config_name: str,
) -> None:
    hunk = _hunk(config_name)
    assert are_all_hunks_non_code([hunk]) is False

    test_a = Path("tests/test_a.py")
    test_b = Path("tests/test_b.py")
    test_ignored = Path("tests/test_ignored.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(hunk,),
        existing_test_files=(test_b, test_a, test_ignored),
    )
    cov = BaselineCoverageMap(files=(), exit_code=0, ignored_test_files=(test_ignored,))
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (test_a, test_b)
    assert plan.target_symbols == ()


@pytest.mark.parametrize(
    "config_name",
    ["pyproject.toml", "pytest.ini", "setup.cfg", "tox.ini", ".coveragerc"],
)
def test_od05_a_root_config_with_no_eligible_tests_returns_noop(
    tmp_path: Path,
    config_name: str,
) -> None:
    hunk = _hunk(config_name)
    # Case 1: no existing test files
    snap_empty = _snapshot(tmp_path, diff_hunks=(hunk,), existing_test_files=())
    plan_empty = ExecutionPlanner().plan(
        snap_empty,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=0),
    )
    assert plan_empty.route == WorkflowRoute.ROUTE_NO_OP
    assert plan_empty.existing_tests_to_run == ()

    # Case 2: all existing tests are ignored
    test_ignored = Path("tests/test_ignored.py")
    snap_ignored = _snapshot(tmp_path, diff_hunks=(hunk,), existing_test_files=(test_ignored,))
    cov_ignored = BaselineCoverageMap(files=(), exit_code=0, ignored_test_files=(test_ignored,))
    plan_ignored = ExecutionPlanner().plan(snap_ignored, baseline_coverage=cov_ignored)
    assert plan_ignored.route == WorkflowRoute.ROUTE_NO_OP
    assert plan_ignored.existing_tests_to_run == ()


def test_pl07_nested_pyproject_toml_is_non_code() -> None:
    hunk = _hunk("subpkg/pyproject.toml")
    assert is_non_code_hunk(hunk) is True
    assert are_all_hunks_non_code([hunk]) is True


def test_pl07_pyi_stub_is_code_not_non_code() -> None:
    hunk = _hunk("src/types.pyi")
    assert is_non_code_hunk(hunk) is False
    assert are_all_hunks_non_code([hunk]) is False


def test_pl07_empty_diff_and_mixed_code_docs() -> None:
    assert are_all_hunks_non_code([]) is False
    assert are_all_hunks_non_code([_hunk("README.md"), _hunk("src/app.py")]) is False
    assert are_all_hunks_non_code([_hunk("README.md"), _hunk("Makefile")]) is True


def test_od05_a_root_config_usable_vs_unusable_baseline_and_bootstrap(tmp_path: Path) -> None:
    hunk = _hunk("pyproject.toml")
    test_a = Path("tests/test_a.py")
    sym = SymbolContract(
        qualified_name="app.fn",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/app.py"),
        line_range=(1, 5),
        signature="def fn()",
        body_start_line=2,
    )
    snap = _snapshot(
        tmp_path,
        diff_hunks=(hunk,),
        all_symbols=(sym,),
        existing_test_files=(test_a,),
    )
    plan_unusable = ExecutionPlanner().plan(
        snap,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=2, collection_failed=True),
    )
    assert plan_unusable.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan_unusable.existing_tests_to_run == (test_a,)

    # Bootstrap mode evaluates all_symbols independently of diff hunks.
    plan_boot = ExecutionPlanner().plan(
        snap,
        bootstrap=True,
        max_targets=5,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=0),
    )
    assert plan_boot.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan_boot.target_symbols == (sym,)


def test_pl07_determinism_and_purity_check(tmp_path: Path) -> None:
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("pytest.ini"),),
        existing_test_files=(Path("tests/test_a.py"), Path("tests/test_b.py")),
    )
    p1 = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    p2 = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert p1.route == p2.route
    assert p1.existing_tests_to_run == p2.existing_tests_to_run
    assert p1.decision_hash == p2.decision_hash

    planning_dir = Path(__file__).parent.parent / "src" / "agentic_test" / "planning"
    for py_file in sorted(planning_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(
                    ("agentic_test.analysis", "agentic_test.execution", "agentic_test.workflow")
                )
