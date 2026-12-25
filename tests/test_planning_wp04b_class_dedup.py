"""
Planning WP-04b regression tests: PL-06 (class deduplication and child-span isolation)
with owner decision OD-10 = A.
"""

import ast
from pathlib import Path
from typing import Tuple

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
from agentic_test.planning.planner import ExecutionPlanner


def _hunk(file_path: str = "src/app.py") -> DiffHunk:
    return DiffHunk(
        file_path=Path(file_path),
        old_start=1,
        old_lines=1,
        new_start=1,
        new_lines=1,
        change_type=ChangeType.MODIFIED,
        content="@@ -1,1 +1,1 @@\n+x = 1\n",
    )


def _sym(
    qualified_name: str,
    symbol_type: SymbolType,
    file_path: str = "src/app.py",
    line_range: Tuple[int, int] = (1, 10),
    signature: str = "",
    body_start_line: int | None = 2,
) -> SymbolContract:
    sig = signature or (
        f"class {qualified_name.split('.')[-1]}"
        if symbol_type == SymbolType.CLASS
        else f"def {qualified_name.split('.')[-1]}(self)"
    )
    return SymbolContract(
        qualified_name=qualified_name,
        symbol_type=symbol_type,
        file_path=Path(file_path),
        line_range=line_range,
        signature=sig,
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
# Three defect reproductions (run first against HEAD 9357bb3)
# ---------------------------------------------------------------------------


def test_pl06_bootstrap_nested_inner_method_does_not_suppress_outer_class(
    tmp_path: Path,
) -> None:
    outer = _sym("app.Outer", SymbolType.CLASS, line_range=(1, 20), body_start_line=2)
    inner = _sym("app.Outer.Inner", SymbolType.CLASS, line_range=(3, 18), body_start_line=4)
    inner_m = _sym("app.Outer.Inner.m", SymbolType.METHOD, line_range=(5, 8), body_start_line=6)
    snap = _snapshot(tmp_path, all_symbols=(outer, inner, inner_m))
    plan = ExecutionPlanner().plan(
        snap,
        bootstrap=True,
        max_targets=5,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=0),
    )
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    target_names = [s.qualified_name for s in plan.target_symbols]
    assert "app.Outer" in target_names
    assert "app.Outer.Inner.m" in target_names
    assert "app.Outer.Inner" not in target_names


def test_pl06_diff_mode_class_plus_three_methods_targets_only_methods(tmp_path: Path) -> None:
    cls = _sym("app.Svc", SymbolType.CLASS, line_range=(1, 30), body_start_line=2)
    m1 = _sym("app.Svc.m1", SymbolType.METHOD, line_range=(3, 8), body_start_line=4)
    m2 = _sym("app.Svc.m2", SymbolType.METHOD, line_range=(10, 15), body_start_line=11)
    m3 = _sym("app.Svc.m3", SymbolType.METHOD, line_range=(17, 22), body_start_line=18)
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(cls, m1, m2, m3),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert [s.qualified_name for s in plan.target_symbols] == [
        "app.Svc.m1",
        "app.Svc.m2",
        "app.Svc.m3",
    ]


def test_pl06_covered_child_method_line_does_not_cover_parent_class(tmp_path: Path) -> None:
    outer = _sym("app.Outer", SymbolType.CLASS, line_range=(1, 20), body_start_line=2)
    inner = _sym("app.Outer.Inner", SymbolType.CLASS, line_range=(5, 18), body_start_line=6)
    inner_m = _sym("app.Outer.Inner.m", SymbolType.METHOD, line_range=(7, 12), body_start_line=8)
    test_app = Path("tests/test_app.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(outer, inner, inner_m),
        existing_test_files=(test_app,),
    )
    # Only child line 8 inside Outer.Inner.m executed; Outer's own body (lines 2-4) did NOT.
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/app.py"),
                line_contexts=((8, ("tests/test_app.py::test_m|run",)),),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    target_names = [s.qualified_name for s in plan.target_symbols]
    # Outer has no direct child method (only nested Inner), so Outer remains uncovered!
    assert "app.Outer" in target_names


# ---------------------------------------------------------------------------
# Full matrix coverage
# ---------------------------------------------------------------------------


def test_pl06_class_only_remains_targeted_or_covered(tmp_path: Path) -> None:
    cls = _sym("app.Empty", SymbolType.CLASS, line_range=(1, 5), body_start_line=2)
    snap = _snapshot(tmp_path, diff_hunks=(_hunk("src/app.py"),), affected_symbols=(cls,))
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (cls,)


def test_pl06_same_named_classes_in_different_files_do_not_suppress(tmp_path: Path) -> None:
    cls_a = _sym("mod.Svc", SymbolType.CLASS, file_path="src/a.py", line_range=(1, 10), body_start_line=2)
    cls_b = _sym("mod.Svc", SymbolType.CLASS, file_path="src/b.py", line_range=(1, 20), body_start_line=2)
    m_b = _sym("mod.Svc.run", SymbolType.METHOD, file_path="src/b.py", line_range=(3, 8), body_start_line=4)
    snap = _snapshot(tmp_path, all_symbols=(cls_a, cls_b, m_b))
    plan = ExecutionPlanner().plan(
        snap,
        bootstrap=True,
        max_targets=5,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=0),
    )
    target_pairs = [(s.file_path.as_posix(), s.qualified_name) for s in plan.target_symbols]
    assert ("src/a.py", "mod.Svc") in target_pairs
    assert ("src/b.py", "mod.Svc.run") in target_pairs
    assert ("src/b.py", "mod.Svc") not in target_pairs


def test_pl06_property_accessors_count_as_direct_child_methods(tmp_path: Path) -> None:
    cls = _sym("app.Box", SymbolType.CLASS, line_range=(1, 20), body_start_line=2)
    getter = _sym("app.Box.value.getter", SymbolType.METHOD, line_range=(3, 5), body_start_line=4)
    setter = _sym("app.Box.value.setter", SymbolType.METHOD, line_range=(7, 9), body_start_line=8)
    deleter = _sym("app.Box.value.deleter", SymbolType.METHOD, line_range=(11, 13), body_start_line=12)
    snap = _snapshot(tmp_path, diff_hunks=(_hunk("src/app.py"),), affected_symbols=(cls, getter, setter, deleter))
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert [s.qualified_name for s in plan.target_symbols] == [
        "app.Box.value.getter",
        "app.Box.value.setter",
        "app.Box.value.deleter",
    ]


def test_pl06_non_accessor_two_segment_suffix_is_not_direct_child(tmp_path: Path) -> None:
    cls = _sym("app.Outer", SymbolType.CLASS, line_range=(1, 20), body_start_line=2)
    nested_m = _sym("app.Outer.Inner.helper", SymbolType.METHOD, line_range=(5, 8), body_start_line=6)
    snap = _snapshot(tmp_path, all_symbols=(cls, nested_m))
    plan = ExecutionPlanner().plan(
        snap,
        bootstrap=True,
        max_targets=5,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=0),
    )
    assert [s.qualified_name for s in plan.target_symbols] == [
        "app.Outer",
        "app.Outer.Inner.helper",
    ]


def test_pl06_bootstrap_cap_applies_after_class_suppression(tmp_path: Path) -> None:
    cls = _sym("app.Svc", SymbolType.CLASS, line_range=(1, 30), body_start_line=2)
    m1 = _sym("app.Svc.m1", SymbolType.METHOD, line_range=(3, 8), body_start_line=4)
    m2 = _sym("app.Svc.m2", SymbolType.METHOD, line_range=(10, 15), body_start_line=11)
    m3 = _sym("app.Svc.m3", SymbolType.METHOD, line_range=(17, 22), body_start_line=18)
    snap = _snapshot(tmp_path, all_symbols=(cls, m1, m2, m3))
    plan = ExecutionPlanner().plan(
        snap,
        bootstrap=True,
        max_targets=2,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=0),
    )
    assert [s.qualified_name for s in plan.target_symbols] == ["app.Svc.m1", "app.Svc.m2"]


def test_pl06_mixed_covered_and_uncovered_children_diff_mode(tmp_path: Path) -> None:
    cls = _sym("app.Svc", SymbolType.CLASS, line_range=(1, 20), body_start_line=2)
    m_cov = _sym("app.Svc.cov", SymbolType.METHOD, line_range=(3, 8), body_start_line=4)
    m_unc = _sym("app.Svc.unc", SymbolType.METHOD, line_range=(10, 15), body_start_line=11)
    test_app = Path("tests/test_app.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(cls, m_cov, m_unc),
        existing_test_files=(test_app,),
    )
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/app.py"),
                line_contexts=((4, ("tests/test_app.py::test_cov|run",)),),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (m_unc,)
    assert plan.existing_tests_to_run == (test_app,)


def test_pl06_od10_a_residual_risk_class_base_edit_with_covered_child(tmp_path: Path) -> None:
    """
    Documents OD-10 = A residual risk: a class-level base/decorator edit occurring
    in the same diff as a covered direct child method does not produce a separate CLASS target.
    """
    cls = _sym("app.Svc", SymbolType.CLASS, line_range=(1, 20), body_start_line=2, signature="class Svc(NewBase)")
    m_cov = _sym("app.Svc.run", SymbolType.METHOD, line_range=(5, 10), body_start_line=6)
    test_app = Path("tests/test_app.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(cls, m_cov),
        existing_test_files=(test_app,),
    )
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/app.py"),
                line_contexts=((6, ("tests/test_app.py::test_run|run",)),),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (test_app,)


def test_pl06_unusable_baseline_and_p1_p2_precedence(tmp_path: Path) -> None:
    cls = _sym("app.Svc", SymbolType.CLASS, line_range=(1, 20), body_start_line=2)
    m1 = _sym("app.Svc.m1", SymbolType.METHOD, line_range=(3, 8), body_start_line=4)
    test_app = Path("tests/test_app.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(cls, m1),
        existing_test_files=(test_app,),
    )
    plan_u = ExecutionPlanner().plan(
        snap,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=2, collection_failed=True),
    )
    assert plan_u.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan_u.target_symbols == (m1,)
    assert plan_u.existing_tests_to_run == (test_app,)

    snap_p1 = _snapshot(tmp_path, diff_hunks=(), affected_symbols=(cls, m1))
    assert ExecutionPlanner().plan(snap_p1).route == WorkflowRoute.ROUTE_NO_OP
    snap_p2 = _snapshot(tmp_path, diff_hunks=(_hunk("README.md"),), affected_symbols=(cls, m1))
    assert ExecutionPlanner().plan(snap_p2).route == WorkflowRoute.ROUTE_NO_OP


def test_pl06_determinism_and_input_order_independence(tmp_path: Path) -> None:
    cls = _sym("app.Svc", SymbolType.CLASS, line_range=(1, 30), body_start_line=2)
    m1 = _sym("app.Svc.m1", SymbolType.METHOD, line_range=(3, 8), body_start_line=4)
    m2 = _sym("app.Svc.m2", SymbolType.METHOD, line_range=(10, 15), body_start_line=11)
    s1 = _snapshot(tmp_path, diff_hunks=(_hunk("src/app.py"),), affected_symbols=(cls, m1, m2))
    s2 = _snapshot(tmp_path, diff_hunks=(_hunk("src/app.py"),), affected_symbols=(m2, cls, m1))
    p1 = ExecutionPlanner().plan(s1, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    p2 = ExecutionPlanner().plan(s2, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert p1.target_symbols == p2.target_symbols
    assert p1.decision_hash == p2.decision_hash


def test_wp04b_planning_purity_check() -> None:
    planning_dir = Path(__file__).parent.parent / "src" / "agentic_test" / "planning"
    for py_file in sorted(planning_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(
                    ("agentic_test.analysis", "agentic_test.execution", "agentic_test.workflow")
                )
