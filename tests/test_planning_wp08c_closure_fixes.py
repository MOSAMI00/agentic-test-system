"""
Planning WP-08c closure-fix regression tests (Findings A, B2, and C).

- A (PL-06): Diff-mode child_spans must include unchanged child methods from
  snapshot.all_symbols (deduplicated union with all_actionable_symbols) so a
  parent CLASS never inherits an unchanged child method's '|run' coverage.
- B2 (PL-03): In baseline_unusable fallback, prefer eligible (canonical,
  non-ignored) modified_test_files; only if none remain after filtering,
  fall back to eligible existing_test_files. Keep B1 unchanged.
- C: Constant-only module rename (ChangeType.RENAMED with old_file_path)
  must include the old module identity alongside the new identity in
  module_edit_targets, deduplicated and respecting ignored_test_files.
"""

from pathlib import Path
import subprocess
from typing import Tuple

from agentic_test.analysis.service import AnalysisService
from agentic_test.core.models import (
    BaselineCoverageMap,
    ChangeType,
    DiffHunk,
    ProjectLayout,
    RepositorySnapshot,
    SymbolContract,
    SymbolCoverageContexts,
    SymbolType,
    TestFileImports,
    WorkflowRoute,
)
from agentic_test.planning.planner import ExecutionPlanner


def _make_snapshot(
    *,
    repo_path: Path = Path("/repo"),
    source_tree_hash: str = "a" * 64,
    diff_hunks: Tuple[DiffHunk, ...] = (),
    affected_symbols: Tuple[SymbolContract, ...] = (),
    indirect_affected_symbols: Tuple[SymbolContract, ...] = (),
    deleted_symbols: Tuple[SymbolContract, ...] = (),
    all_symbols: Tuple[SymbolContract, ...] = (),
    existing_test_files: Tuple[Path, ...] = (),
    modified_test_files: Tuple[Path, ...] = (),
    test_imports: Tuple[TestFileImports, ...] = (),
    project_layout: ProjectLayout | None = None,
) -> RepositorySnapshot:
    return RepositorySnapshot(
        repo_path=repo_path,
        source_tree_hash=source_tree_hash,
        current_commit="b" * 40,
        base_commit="a" * 40,
        branch_name="main",
        is_valid=True,
        diff_hunks=diff_hunks,
        affected_symbols=affected_symbols,
        indirect_affected_symbols=indirect_affected_symbols,
        deleted_symbols=deleted_symbols,
        all_symbols=all_symbols,
        existing_test_files=existing_test_files,
        modified_test_files=modified_test_files,
        test_imports=test_imports,
        project_layout=project_layout or ProjectLayout(),
    )


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def test_a1_pl06_diff_excludes_unchanged_child_with_missing_line() -> None:
    """Finding A: class with missing added line must not retain unchanged child's test."""
    planner = ExecutionPlanner()
    cls_outer = SymbolContract(
        qualified_name="pkg.Outer",
        symbol_type=SymbolType.CLASS,
        file_path=Path("src/pkg.py"),
        line_range=(1, 8),
        body_start_line=2,
        signature="class Outer",
        is_affected=True,
    )
    unchanged_child = SymbolContract(
        qualified_name="pkg.Outer.run",
        symbol_type=SymbolType.METHOD,
        file_path=Path("src/pkg.py"),
        line_range=(4, 6),
        body_start_line=5,
        signature="def run(self) -> int",
        is_affected=False,
    )
    snapshot = _make_snapshot(
        diff_hunks=(
            DiffHunk(
                file_path=Path("src/pkg.py"),
                change_type=ChangeType.MODIFIED,
                old_start=1,
                old_lines=8,
                new_start=1,
                new_lines=8,
                content="@@ -1,8 +1,8 @@\n class Outer:\n+    TAG = 1\n",
            ),
        ),
        affected_symbols=(cls_outer,),
        all_symbols=(cls_outer, unchanged_child),
        existing_test_files=(Path("tests/test_pkg.py"),),
    )
    baseline = BaselineCoverageMap(
        exit_code=0,
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/pkg.py"),
                line_contexts=((5, ("tests/test_pkg.py::test_outer_run|run",)),),
                missing_lines=(2,),
            ),
        ),
    )

    plan = planner.plan(snapshot, baseline_coverage=baseline)

    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert [s.qualified_name for s in plan.target_symbols] == ["pkg.Outer"]
    assert plan.existing_tests_to_run == ()
    assert "PL-01:" not in plan.rationale


def test_a2_pl06_diff_excludes_unchanged_child_without_missing_line() -> None:
    """Finding A: without missing_lines, class must NOT become covered via unchanged child."""
    planner = ExecutionPlanner()
    cls_outer = SymbolContract(
        qualified_name="pkg.Outer",
        symbol_type=SymbolType.CLASS,
        file_path=Path("src/pkg.py"),
        line_range=(1, 8),
        body_start_line=2,
        signature="class Outer",
        is_affected=True,
    )
    unchanged_child = SymbolContract(
        qualified_name="pkg.Outer.run",
        symbol_type=SymbolType.METHOD,
        file_path=Path("src/pkg.py"),
        line_range=(4, 6),
        body_start_line=5,
        signature="def run(self) -> int",
        is_affected=False,
    )
    snapshot = _make_snapshot(
        diff_hunks=(
            DiffHunk(
                file_path=Path("src/pkg.py"),
                change_type=ChangeType.MODIFIED,
                old_start=1,
                old_lines=8,
                new_start=1,
                new_lines=8,
                content="@@ -1,8 +1,8 @@\n class Outer:\n+    TAG = 1\n",
            ),
        ),
        affected_symbols=(cls_outer,),
        all_symbols=(cls_outer, unchanged_child),
        existing_test_files=(Path("tests/test_pkg.py"),),
    )
    baseline = BaselineCoverageMap(
        exit_code=0,
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/pkg.py"),
                line_contexts=((5, ("tests/test_pkg.py::test_outer_run|run",)),),
                missing_lines=(),
            ),
        ),
    )

    plan = planner.plan(snapshot, baseline_coverage=baseline)

    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert [s.qualified_name for s in plan.target_symbols] == ["pkg.Outer"]
    assert plan.existing_tests_to_run == ()


def test_a3_pl06_empty_all_symbols_still_uses_actionable_child_spans() -> None:
    """Finding A: preserves child-span exclusion for synthetic snapshots without all_symbols."""
    planner = ExecutionPlanner()
    cls_outer = SymbolContract(
        qualified_name="pkg.Outer",
        symbol_type=SymbolType.CLASS,
        file_path=Path("src/pkg.py"),
        line_range=(1, 8),
        body_start_line=2,
        signature="class Outer",
        is_affected=True,
    )
    child_actionable = SymbolContract(
        qualified_name="pkg.Outer.run",
        symbol_type=SymbolType.METHOD,
        file_path=Path("src/pkg.py"),
        line_range=(4, 6),
        body_start_line=5,
        signature="def run(self) -> int",
        is_affected=True,
    )
    snapshot = _make_snapshot(
        diff_hunks=(
            DiffHunk(
                file_path=Path("src/pkg.py"),
                change_type=ChangeType.MODIFIED,
                old_start=1,
                old_lines=8,
                new_start=1,
                new_lines=8,
                content="@@ -1,8 +1,8 @@\n class Outer:\n+    TAG = 1\n",
            ),
        ),
        affected_symbols=(cls_outer, child_actionable),
        all_symbols=(),
        existing_test_files=(Path("tests/test_pkg.py"),),
    )
    baseline = BaselineCoverageMap(
        exit_code=0,
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/pkg.py"),
                line_contexts=((5, ("tests/test_pkg.py::test_outer_run|run",)),),
                missing_lines=(),
            ),
        ),
    )

    plan = planner.plan(snapshot, baseline_coverage=baseline)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (Path("tests/test_pkg.py"),)


def test_b2_pl03_ignored_only_modified_falls_back_to_eligible_existing() -> None:
    """Finding B2: when all modified tests are ignored, fall back to eligible existing tests."""
    planner = ExecutionPlanner()
    snapshot = _make_snapshot(
        diff_hunks=(
            DiffHunk(
                file_path=Path("src/pkg.py"),
                change_type=ChangeType.MODIFIED,
                old_start=1,
                old_lines=1,
                new_start=1,
                new_lines=1,
                content="@@ -1 +1 @@\n+X = 1",
            ),
            DiffHunk(
                file_path=Path("tests/test_ign.py"),
                change_type=ChangeType.MODIFIED,
                old_start=1,
                old_lines=1,
                new_start=1,
                new_lines=1,
                content="@@ -1 +1 @@\n+def test_ign(): pass",
            ),
        ),
        existing_test_files=(Path("/repo/tests/test_ign.py"), Path("/repo/tests/test_ok.py")),
        modified_test_files=(Path("/repo/tests/test_ign.py"),),
    )
    baseline = BaselineCoverageMap(
        exit_code=2,
        collection_failed=True,
        ignored_test_files=(Path("tests/test_ign.py"),),
    )

    plan = planner.plan(snapshot, baseline_coverage=baseline)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (Path("/repo/tests/test_ok.py"),)
    assert "falling back to 1 existing test file(s)" in plan.rationale


def test_b2_pl03_neither_list_has_eligible_tests_preserves_noop() -> None:
    """Finding B2: if both modified and existing contain only ignored tests, stay NO_OP."""
    planner = ExecutionPlanner()
    snapshot = _make_snapshot(
        diff_hunks=(
            DiffHunk(
                file_path=Path("src/pkg.py"),
                change_type=ChangeType.MODIFIED,
                old_start=1,
                old_lines=1,
                new_start=1,
                new_lines=1,
                content="@@ -1 +1 @@\n+X = 1",
            ),
        ),
        existing_test_files=(Path("/repo/tests/test_ign.py"),),
        modified_test_files=(Path("tests/test_ign.py"),),
    )
    baseline = BaselineCoverageMap(
        exit_code=2,
        collection_failed=True,
        ignored_test_files=(Path("tests/test_ign.py"),),
    )

    plan = planner.plan(snapshot, baseline_coverage=baseline)

    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.existing_tests_to_run == ()
    assert "no eligible non-ignored tests remain to schedule" in plan.rationale


def test_b1_guard_pl03_eligible_modified_does_not_broaden_to_full_suite() -> None:
    """B1 stays unchanged: eligible modified test keeps fallback narrowed to modified tests."""
    planner = ExecutionPlanner()
    snapshot = _make_snapshot(
        diff_hunks=(
            DiffHunk(
                file_path=Path("src/pkg.py"),
                change_type=ChangeType.MODIFIED,
                old_start=1,
                old_lines=1,
                new_start=1,
                new_lines=1,
                content="@@ -1 +1 @@\n+X = 1",
            ),
            DiffHunk(
                file_path=Path("tests/test_a.py"),
                change_type=ChangeType.MODIFIED,
                old_start=1,
                old_lines=1,
                new_start=1,
                new_lines=1,
                content="@@ -1 +1 @@\n+def test_a(): pass",
            ),
        ),
        existing_test_files=(Path("tests/test_a.py"), Path("tests/test_b.py")),
        modified_test_files=(Path("tests/test_a.py"),),
    )
    baseline = BaselineCoverageMap(exit_code=2, collection_failed=True)

    plan = planner.plan(snapshot, baseline_coverage=baseline)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (Path("tests/test_a.py"),)


def test_c1_constant_only_module_rename_schedules_old_import_test(tmp_path: Path) -> None:
    """Finding C: real AnalysisService -> ExecutionPlanner schedules test importing old module."""
    repo = tmp_path / "repo_c1"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    (repo / "src" / "pkg").mkdir(parents=True, exist_ok=True)
    (repo / "tests").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "pkg" / "old_const.py").write_text("ANSWER = 42\n", encoding="utf-8")
    (repo / "tests" / "test_const.py").write_text(
        "from pkg.old_const import ANSWER\n\ndef test_answer() -> None:\n    assert ANSWER == 42\n",
        encoding="utf-8",
    )
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "base")
    base_commit = _git(repo, "rev-parse", "HEAD")

    _git(repo, "mv", "src/pkg/old_const.py", "src/pkg/new_const.py")

    snapshot = AnalysisService().analyze(repo, base_commit=base_commit)
    renamed_hunks = [h for h in snapshot.diff_hunks if h.change_type == ChangeType.RENAMED]
    assert len(renamed_hunks) == 1
    assert renamed_hunks[0].old_file_path == Path("src/pkg/old_const.py")
    assert renamed_hunks[0].file_path == Path("src/pkg/new_const.py")

    plan = ExecutionPlanner().plan(snapshot)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (Path("tests/test_const.py"),)


def test_c2_rename_matches_new_deduplicates_both_and_excludes_ignored() -> None:
    """Finding C: new-name matching still works, both-name match is deduped, ignored excluded."""
    planner = ExecutionPlanner()
    snapshot = _make_snapshot(
        diff_hunks=(
            DiffHunk(
                file_path=Path("src/pkg/new_const.py"),
                old_file_path=Path("src/pkg/old_const.py"),
                change_type=ChangeType.RENAMED,
                old_start=1,
                old_lines=1,
                new_start=1,
                new_lines=1,
                content="",
            ),
        ),
        existing_test_files=(
            Path("tests/test_new.py"),
            Path("tests/test_both.py"),
            Path("tests/test_ign.py"),
        ),
        test_imports=(
            TestFileImports(test_file=Path("tests/test_new.py"), imported_targets=("pkg.new_const",)),
            TestFileImports(
                test_file=Path("tests/test_both.py"),
                imported_targets=("pkg.old_const", "pkg.new_const"),
            ),
            TestFileImports(test_file=Path("tests/test_ign.py"), imported_targets=("pkg.old_const",)),
        ),
        project_layout=ProjectLayout(source_roots=(Path("src"),)),
    )
    baseline = BaselineCoverageMap(exit_code=0, ignored_test_files=(Path("tests/test_ign.py"),))

    plan = planner.plan(snapshot, baseline_coverage=baseline)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (Path("tests/test_both.py"), Path("tests/test_new.py"))
