"""
Planning WP-06 regression tests: PL-01 (uncovered added executable lines in diff mode)
with owner decision OD-02 = A (SymbolCoverageContexts.missing_lines: Optional[Tuple[int, ...]]).

Note: These tests prove detection on synthetic coverage data; they do NOT prove
coverage.py output on a real repository.
"""

import ast
import json
from pathlib import Path
from typing import Optional, Tuple

from agentic_test.core.models import (
    BaselineCoverageMap,
    ChangeType,
    DiffHunk,
    ProjectLayout,
    RepositorySnapshot,
    SymbolContract,
    SymbolCoverageContexts,
    SymbolType,
    WorkflowRoute,
)
from agentic_test.core.state import WorkflowState
from agentic_test.execution.coverage import CoverageExtractor
from agentic_test.planning.planner import ExecutionPlanner
from agentic_test.storage.database import init_database
from agentic_test.storage.repository import SQLiteRepository


def _hunk(
    file_path: str = "src/calc.py",
    new_start: int = 1,
    new_lines: int = 6,
    content: str = "@@ -1,4 +1,6 @@\n def price(x, coupon=None):\n     total = x\n     if x > 10:\n         total -= 1\n+    if coupon:\n+        total -= 5\n",
    change_type: ChangeType = ChangeType.MODIFIED,
    old_file_path: Optional[str] = None,
) -> DiffHunk:
    return DiffHunk(
        file_path=Path(file_path),
        old_start=1,
        old_lines=4,
        new_start=new_start,
        new_lines=new_lines,
        change_type=change_type,
        content=content,
        old_file_path=Path(old_file_path) if old_file_path else None,
    )


def _sym(
    qualified_name: str = "calc.price",
    file_path: str = "src/calc.py",
    symbol_type: SymbolType = SymbolType.FUNCTION,
    line_range: Tuple[int, int] = (1, 8),
    body_start_line: Optional[int] = 2,
) -> SymbolContract:
    return SymbolContract(
        qualified_name=qualified_name,
        symbol_type=symbol_type,
        file_path=Path(file_path),
        line_range=line_range,
        signature=f"def {qualified_name.split('.')[-1]}()",
        is_affected=True,
        body_start_line=body_start_line,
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
# Approved-plan reproduction (run first against HEAD 610d42b)
# ---------------------------------------------------------------------------


def test_pl01_uncovered_added_lines_target_symbol_and_keep_regression_test(
    tmp_path: Path,
) -> None:
    """
    Synthetic reproduction: legacy |run on line 2, missing_lines=(5, 6),
    diff adding lines 5-6 inside calc.price.
    """
    sym = _sym("calc.price", "src/calc.py", line_range=(1, 8), body_start_line=2)
    test_calc = Path("tests/test_calc.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/calc.py"),),
        affected_symbols=(sym,),
        existing_test_files=(test_calc,),
    )
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/calc.py"),
                line_contexts=((2, ("tests/test_calc.py::test_price|run",)),),
                missing_lines=(5, 6),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (sym,)
    assert plan.existing_tests_to_run == (test_calc,)


# ---------------------------------------------------------------------------
# Full WP-06 matrix
# ---------------------------------------------------------------------------


def test_pl01_all_added_lines_covered_stays_docker_execution(tmp_path: Path) -> None:
    sym = _sym("calc.price", "src/calc.py", line_range=(1, 8), body_start_line=2)
    test_calc = Path("tests/test_calc.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/calc.py"),),
        affected_symbols=(sym,),
        existing_test_files=(test_calc,),
    )
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/calc.py"),
                line_contexts=((2, ("tests/test_calc.py::test_price|run",)),),
                missing_lines=(),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (test_calc,)


def test_pl01_comment_blank_docstring_added_lines_only_stay_covered(tmp_path: Path) -> None:
    sym = _sym("calc.price", "src/calc.py", line_range=(1, 8), body_start_line=2)
    test_calc = Path("tests/test_calc.py")
    hunk = _hunk(
        "src/calc.py",
        content="@@ -1,2 +1,5 @@\n def price(x):\n+    # comment\n+\n+    \"\"\"doc\"\"\"\n     return x\n",
    )
    snap = _snapshot(tmp_path, diff_hunks=(hunk,), affected_symbols=(sym,), existing_test_files=(test_calc,))
    # Producer marks comments/blanks/docstrings as non-executable (absent from missing_lines)
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/calc.py"),
                line_contexts=((5, ("tests/test_calc.py::test_price|run",)),),
                missing_lines=(99,),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (test_calc,)


def test_pl01_legacy_missing_lines_none_uses_run_only_fallback(tmp_path: Path) -> None:
    sym = _sym("calc.price", "src/calc.py", line_range=(1, 8), body_start_line=2)
    test_calc = Path("tests/test_calc.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/calc.py"),),
        affected_symbols=(sym,),
        existing_test_files=(test_calc,),
    )
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/calc.py"),
                line_contexts=((2, ("tests/test_calc.py::test_price|run",)),),
                missing_lines=None,
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (test_calc,)


def test_pl01_baseline_none_and_unusable_and_bootstrap(tmp_path: Path) -> None:
    sym = _sym("calc.price", "src/calc.py", line_range=(1, 8), body_start_line=2)
    test_calc = Path("tests/test_calc.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/calc.py"),),
        affected_symbols=(sym,),
        all_symbols=(sym,),
        existing_test_files=(test_calc,),
    )
    p_none = ExecutionPlanner().plan(snap, baseline_coverage=None)
    assert p_none.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert p_none.target_symbols == (sym,)
    assert p_none.existing_tests_to_run == ()

    p_unusable = ExecutionPlanner().plan(
        snap,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=2, collection_failed=True),
    )
    assert p_unusable.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert p_unusable.target_symbols == (sym,)
    assert p_unusable.existing_tests_to_run == (test_calc,)

    cov_boot = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/calc.py"),
                line_contexts=((2, ("tests/test_calc.py::test_price|run",)),),
                missing_lines=(5, 6),
            ),
        ),
        exit_code=0,
    )
    p_boot = ExecutionPlanner().plan(snap, bootstrap=True, max_targets=5, baseline_coverage=cov_boot)
    assert p_boot.route == WorkflowRoute.ROUTE_NO_OP


def test_pl01_partial_plus_other_uncovered_symbols(tmp_path: Path) -> None:
    sym_partial = _sym("calc.price", "src/calc.py", line_range=(1, 8), body_start_line=2)
    sym_other = _sym("calc.tax", "src/calc.py", line_range=(10, 15), body_start_line=11)
    test_calc = Path("tests/test_calc.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/calc.py"),),
        affected_symbols=(sym_partial, sym_other),
        existing_test_files=(test_calc,),
    )
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/calc.py"),
                line_contexts=((2, ("tests/test_calc.py::test_price|run",)),),
                missing_lines=(5, 6),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (sym_partial, sym_other)
    assert plan.existing_tests_to_run == (test_calc,)


def test_pl01_class_child_span_excluded_and_rename_uses_new_path(tmp_path: Path) -> None:
    outer = _sym("app.Outer", "src/new_app.py", SymbolType.CLASS, line_range=(1, 20), body_start_line=2)
    child_m = _sym("app.Outer.Inner.m", "src/new_app.py", SymbolType.METHOD, line_range=(5, 10), body_start_line=5)
    test_app = Path("tests/test_app.py")
    hunk = _hunk(
        "src/new_app.py",
        change_type=ChangeType.RENAMED,
        old_file_path="src/old_app.py",
        content="@@ -1,6 +1,7 @@\n class Outer:\n     pass\n     class Inner:\n         def m(self):\n+            return 1\n",
    )
    snap = _snapshot(
        tmp_path,
        diff_hunks=(hunk,),
        affected_symbols=(outer, child_m),
        existing_test_files=(test_app,),
    )
    # Added line 5 is inside child_m (5-10); Outer's own line 2 is covered -> Outer stays covered!
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/new_app.py"),
                line_contexts=(
                    (2, ("tests/test_app.py::test_outer|run",)),
                    (6, ("tests/test_app.py::test_m|run",)),
                ),
                missing_lines=(5,),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (child_m,)
    assert plan.existing_tests_to_run == (test_app,)


def test_pl01_deleted_only_hunk_and_plus_plus_text_and_no_newline_marker(
    tmp_path: Path,
) -> None:
    sym = _sym("calc.price", "src/calc.py", line_range=(1, 8), body_start_line=2)
    test_calc = Path("tests/test_calc.py")
    # Deleted-only hunk -> no added lines -> stays covered
    h_del = _hunk(
        "src/calc.py",
        content="@@ -1,3 +1,2 @@\n def price(x):\n-    old = 1\n     return x\n\\ No newline at end of file\n",
    )
    snap_del = _snapshot(tmp_path, diff_hunks=(h_del,), affected_symbols=(sym,), existing_test_files=(test_calc,))
    cov_del = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/calc.py"),
                line_contexts=((2, ("tests/test_calc.py::test_price|run",)),),
                missing_lines=(2, 3),
            ),
        ),
        exit_code=0,
    )
    assert ExecutionPlanner().plan(snap_del, baseline_coverage=cov_del).route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION

    # Added line whose text literally starts with "++" (must NOT be ignored as a header!)
    h_pp = _hunk(
        "src/calc.py",
        content="@@ -1,2 +1,3 @@\n def price(x):\n+++x\n     return x\n\\ No newline at end of file\n",
    )
    snap_pp = _snapshot(tmp_path, diff_hunks=(h_pp,), affected_symbols=(sym,), existing_test_files=(test_calc,))
    cov_pp = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/calc.py"),
                line_contexts=((3, ("tests/test_calc.py::test_price|run",)),),
                missing_lines=(2,),
            ),
        ),
        exit_code=0,
    )
    plan_pp = ExecutionPlanner().plan(snap_pp, baseline_coverage=cov_pp)
    assert plan_pp.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan_pp.target_symbols == (sym,)
    assert plan_pp.existing_tests_to_run == (test_calc,)


def test_pl01_multiple_hunks_and_colliding_missing_lines_merge(tmp_path: Path) -> None:
    sym = _sym("calc.price", "src/calc.py", line_range=(1, 15), body_start_line=2)
    test_calc = Path("tests/test_calc.py")
    h1 = _hunk("src/calc.py", new_start=1, content="@@ -1,2 +1,3 @@\n def price(x):\n+    a = 1\n     return x\n")
    h2 = _hunk("src/calc.py", new_start=10, content="@@ -9,2 +10,3 @@\n     y = 1\n+    b = 2\n     return y\n")
    snap = _snapshot(tmp_path, diff_hunks=(h1, h2), affected_symbols=(sym,), existing_test_files=(test_calc,))

    # Merging colliding entries: (2,) U (11,) -> detects added line 11 uncovered
    cov_merge = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("./src/calc.py"),
                line_contexts=((3, ("tests/test_calc.py::test_price|run",)),),
                missing_lines=(),
            ),
            SymbolCoverageContexts(
                file_path=Path("src//sub/../calc.py"),
                line_contexts=(),
                missing_lines=(11,),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov_merge)
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (sym,)
    assert plan.existing_tests_to_run == (test_calc,)

    # If any colliding entry has missing_lines=None, merged missing_lines is None (legacy fallback)
    cov_merge_none = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("./src/calc.py"),
                line_contexts=((3, ("tests/test_calc.py::test_price|run",)),),
                missing_lines=None,
            ),
            SymbolCoverageContexts(
                file_path=Path("src/calc.py"),
                line_contexts=(),
                missing_lines=(11,),
            ),
        ),
        exit_code=0,
    )
    assert ExecutionPlanner().plan(snap, baseline_coverage=cov_merge_none).route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION


def test_pl01_coverage_extractor_populates_missing_lines(tmp_path: Path) -> None:
    report = tmp_path / "coverage.json"
    report.write_text(
        json.dumps(
            {
                "files": {
                    "/workspace/src/present.py": {
                        "contexts": {"2": ["tests/test_p.py::test_p|run"]},
                        "missing_lines": [9, 5, 5, 7],
                    },
                    "/workspace/src/empty.py": {
                        "contexts": {},
                        "missing_lines": [],
                    },
                    "/workspace/src/absent.py": {
                        "contexts": {},
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    cov_map = CoverageExtractor.parse_baseline_coverage_map(report, exit_code=0)
    by_path = {f.file_path.as_posix(): f.missing_lines for f in cov_map.files}
    assert by_path["present.py"] == (5, 7, 9)
    assert by_path["empty.py"] == ()
    assert by_path["absent.py"] is None


def test_pl01_legacy_load_and_sqlite_checkpoint_round_trip(tmp_path: Path) -> None:
    # Legacy JSON payload lacking missing_lines loads as None
    legacy = BaselineCoverageMap.model_validate(
        {"files": [{"file_path": "src/a.py", "line_contexts": [[2, ["tests/test_a.py::t|run"]]]}]}
    )
    assert legacy.files[0].missing_lines is None

    conn = init_database(tmp_path / "cp.db")
    repo = SQLiteRepository(conn)
    repo.save_run(
        run_id="r-wp06",
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
    )
    state = WorkflowState(
        run_id="r-wp06",
        repo_path=tmp_path,
        baseline_coverage=BaselineCoverageMap(
            files=(
                SymbolCoverageContexts(file_path=Path("src/a.py"), missing_lines=None),
                SymbolCoverageContexts(file_path=Path("src/b.py"), missing_lines=()),
                SymbolCoverageContexts(file_path=Path("src/c.py"), missing_lines=(5, 6)),
            ),
            exit_code=0,
        ),
    )
    repo.save_checkpoint(state=state, step_index=1, node_name="plan_execution_node")
    loaded_record = repo.get_latest_checkpoint("r-wp06")
    assert loaded_record is not None
    loaded = loaded_record.state
    assert loaded.baseline_coverage is not None
    assert [f.missing_lines for f in loaded.baseline_coverage.files] == [None, (), (5, 6)]


def test_pl01_determinism_and_purity_check(tmp_path: Path) -> None:
    sym = _sym("calc.price", "src/calc.py", line_range=(1, 8), body_start_line=2)
    test_calc = Path("tests/test_calc.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/calc.py"),),
        affected_symbols=(sym,),
        existing_test_files=(test_calc,),
    )
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/calc.py"),
                line_contexts=((2, ("tests/test_calc.py::test_price|run",)),),
                missing_lines=(5, 6),
            ),
        ),
        exit_code=0,
    )
    p1 = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    p2 = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert p1.route == p2.route
    assert p1.target_symbols == p2.target_symbols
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
