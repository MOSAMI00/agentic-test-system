"""
Planning WP-04 regression tests: PL-17 (duplicate SymbolContract collapsing)
with owner decision OD-09 = B (keep conflicting duplicates separately with
a deterministic sorted rationale note). PL-06 stays deferred.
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
from agentic_test.planning.rules import evaluate_bootstrap_rules, evaluate_precedence_rules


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
    qualified_name: str = "app.fn",
    file_path: str = "src/app.py",
    symbol_type: SymbolType = SymbolType.FUNCTION,
    line_range: Tuple[int, int] = (1, 5),
    signature: str = "def fn()",
    body_start_line: int | None = 2,
) -> SymbolContract:
    return SymbolContract(
        qualified_name=qualified_name,
        symbol_type=symbol_type,
        file_path=Path(file_path),
        line_range=line_range,
        signature=signature,
        is_affected=True,
        body_start_line=body_start_line,
    )


def _snapshot(
    tmp_path: Path,
    diff_hunks: Tuple[DiffHunk, ...] = (),
    affected_symbols: Tuple[SymbolContract, ...] = (),
    deleted_symbols: Tuple[SymbolContract, ...] = (),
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
        deleted_symbols=deleted_symbols,
        all_symbols=all_symbols,
        project_layout=ProjectLayout(layout_kind="src", source_roots=(Path("src"),)),
    )


# ---------------------------------------------------------------------------
# Reproducibility cases (run first against HEAD eec91ec)
# ---------------------------------------------------------------------------


def test_pl17_identical_duplicates_in_affected_symbols_uncovered(tmp_path: Path) -> None:
    sym_a1 = _sym("app.alpha", "src/app.py", line_range=(1, 5), signature="def alpha()")
    sym_a2 = _sym("app.alpha", "./src\\app.py", line_range=(1, 5), signature="def alpha()")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(sym_a1, sym_a2),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert len(plan.target_symbols) == 1
    assert plan.target_symbols[0].qualified_name == "app.alpha"
    assert "for 1 of 1 symbols" in plan.rationale


def test_pl17_identical_duplicates_in_all_symbols_dedup_before_max_targets(
    tmp_path: Path,
) -> None:
    sym_a1 = _sym("app.alpha", "src/app.py", line_range=(1, 5), signature="def alpha()")
    sym_a2 = _sym("app.alpha", "src/app.py", line_range=(1, 5), signature="def alpha()")
    sym_b = _sym("app.beta", "src/app.py", line_range=(10, 15), signature="def beta()")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(),
        all_symbols=(sym_a1, sym_a2, sym_b),
    )
    plan = ExecutionPlanner().plan(
        snap,
        bootstrap=True,
        max_targets=2,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=0),
    )
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert [s.qualified_name for s in plan.target_symbols] == ["app.alpha", "app.beta"]
    assert "out of 2 total uncovered" in plan.rationale


# ---------------------------------------------------------------------------
# Full matrix coverage
# ---------------------------------------------------------------------------


def test_pl17_identical_duplicates_in_affected_symbols_covered(tmp_path: Path) -> None:
    sym_a1 = _sym("app.alpha", "src/app.py", line_range=(1, 5), body_start_line=2)
    sym_a2 = _sym("app.alpha", "src/app.py", line_range=(1, 5), body_start_line=2)
    test_app = Path("tests/test_app.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(sym_a1, sym_a2),
        existing_test_files=(test_app,),
    )
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/app.py"),
                line_contexts=((2, ("tests/test_app.py::test_alpha|run",)),),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (test_app,)
    assert "All 1 affected symbols" in plan.rationale


def test_pl17_contract_in_both_affected_and_deleted_surviving_wins(tmp_path: Path) -> None:
    sym = _sym("app.fn", "src/app.py", line_range=(1, 5), body_start_line=2)
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(sym,),
        deleted_symbols=(sym,),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (sym,)
    assert "for 1 of 1 symbols" in plan.rationale


def test_pl17_conflicting_duplicates_kept_separately_with_sorted_note_od09_b(
    tmp_path: Path,
) -> None:
    sym_z1 = _sym("app.zeta", "src/app.py", line_range=(1, 5), signature="def zeta(x: int)")
    sym_z2 = _sym("app.zeta", "src/app.py", line_range=(20, 25), signature="def zeta(x: str)")
    sym_a1 = _sym("app.alpha", "src/app.py", line_range=(30, 35), signature="def alpha()")
    sym_a2 = _sym("app.alpha", "src/other.py", line_range=(1, 5), signature="def alpha()")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(sym_z1, sym_z2, sym_a1, sym_a2),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert len(plan.target_symbols) == 4
    assert "conflicting symbol contracts" in plan.rationale
    assert "app.alpha, app.zeta" in plan.rationale


def test_pl17_usable_and_unusable_baseline_with_duplicates(tmp_path: Path) -> None:
    sym1 = _sym("app.fn", "src/app.py", line_range=(1, 5))
    sym2 = _sym("app.fn", "src/app.py", line_range=(1, 5))
    test_app = Path("tests/test_app.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(sym1, sym2),
        existing_test_files=(test_app,),
    )
    plan_unusable = ExecutionPlanner().plan(
        snap,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=2, collection_failed=True),
    )
    assert plan_unusable.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan_unusable.target_symbols == (sym1,)
    assert plan_unusable.existing_tests_to_run == (test_app,)


def test_pl17_p1_and_p2_precedence_preserved(tmp_path: Path) -> None:
    sym = _sym("app.fn", "src/app.py", line_range=(1, 5))
    snap_p1 = _snapshot(tmp_path, diff_hunks=(), affected_symbols=(sym, sym))
    plan_p1 = ExecutionPlanner().plan(snap_p1)
    assert plan_p1.route == WorkflowRoute.ROUTE_NO_OP
    assert plan_p1.target_symbols == ()

    snap_p2 = _snapshot(tmp_path, diff_hunks=(_hunk("README.md"),), affected_symbols=(sym, sym))
    plan_p2 = ExecutionPlanner().plan(snap_p2)
    assert plan_p2.route == WorkflowRoute.ROUTE_NO_OP
    assert plan_p2.target_symbols == ()


def test_pl17_determinism_and_input_order_independence(tmp_path: Path) -> None:
    sym_a = _sym("app.alpha", "src/app.py", line_range=(1, 5), signature="def alpha()")
    sym_b = _sym("app.beta", "src/app.py", line_range=(10, 15), signature="def beta()")
    snap_1 = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(sym_a, sym_b, sym_a),
    )
    snap_2 = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(sym_b, sym_a, sym_b),
    )
    p1 = ExecutionPlanner().plan(snap_1, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    p2 = ExecutionPlanner().plan(snap_2, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert p1.target_symbols == p2.target_symbols
    assert p1.rationale == p2.rationale
    assert p1.decision_hash == p2.decision_hash


def test_pl17_direct_rules_functions_deduplicate_without_planner() -> None:
    sym = _sym("app.fn", "src/app.py", line_range=(1, 5))
    d_diff = evaluate_precedence_rules(
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(sym, sym),
        positively_associated_symbols=set(),
        symbol_to_test_files={},
    )
    assert len(d_diff.target_symbols) == 1

    d_boot = evaluate_bootstrap_rules(
        all_symbols=(sym, sym),
        positively_associated_symbols=set(),
        symbol_to_test_files={},
        max_bootstrap_targets=2,
    )
    assert len(d_boot.target_symbols) == 1


def test_wp04_planning_purity_check() -> None:
    planning_dir = Path(__file__).parent.parent / "src" / "agentic_test" / "planning"
    for py_file in sorted(planning_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(
                    ("agentic_test.analysis", "agentic_test.execution", "agentic_test.workflow")
                )
