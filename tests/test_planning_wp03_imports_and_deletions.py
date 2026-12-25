"""
Planning WP-03 regression tests: PL-02 (deleted symbols via static test_imports)
and PL-09 (ContractChange(is_body_only=False) and module-level constant edits).
"""

import ast
from pathlib import Path
from typing import Tuple

from agentic_test.core.models import (
    BaselineCoverageMap,
    ChangeType,
    ContractChange,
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


def _hunk(
    file_path: str = "src/calc.py",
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
        content="@@ -1,1 +1,1 @@\n+x = 1\n",
        old_file_path=Path(old_file_path) if old_file_path else None,
    )


def _sym(
    qualified_name: str,
    file_path: str = "src/calc.py",
    symbol_type: SymbolType = SymbolType.FUNCTION,
    line_range: Tuple[int, int] = (10, 15),
    body_start_line: int | None = 11,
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
    deleted_symbols: Tuple[SymbolContract, ...] = (),
    contract_changes: Tuple[ContractChange, ...] = (),
    test_imports: Tuple[TestFileImports, ...] = (),
    existing_test_files: Tuple[Path, ...] = (),
    modified_test_files: Tuple[Path, ...] = (),
    source_roots: Tuple[Path, ...] = (Path("src"),),
) -> RepositorySnapshot:
    return RepositorySnapshot(
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        existing_test_files=existing_test_files,
        modified_test_files=modified_test_files,
        source_tree_hash="a" * 64,
        is_valid=True,
        diff_hunks=diff_hunks,
        affected_symbols=affected_symbols,
        deleted_symbols=deleted_symbols,
        contract_changes=contract_changes,
        test_imports=test_imports,
        project_layout=ProjectLayout(layout_kind="src", source_roots=source_roots),
    )


# ---------------------------------------------------------------------------
# Three approved-plan cases (reproduced before implementation)
# ---------------------------------------------------------------------------


def test_pl02_deleted_symbol_line_collision_avoids_false_attribution(tmp_path: Path) -> None:
    """
    calc.mul was deleted from lines 10-15; surviving calc.other shifted into lines 10-15
    covered by tests/test_other.py|run. test_other.py must NOT be attributed to calc.mul;
    tests/test_mul.py importing calc.mul must be scheduled.
    """
    sym_deleted = _sym("calc.mul", "src/calc.py", line_range=(10, 15), body_start_line=11)
    test_mul = Path("tests/test_mul.py")
    test_other = Path("tests/test_other.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/calc.py"),),
        affected_symbols=(),
        deleted_symbols=(sym_deleted,),
        existing_test_files=(test_mul, test_other),
        test_imports=(
            TestFileImports(test_file=test_mul, imported_targets=("calc.mul",)),
            TestFileImports(test_file=test_other, imported_targets=("calc.other",)),
        ),
    )
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/calc.py"),
                line_contexts=((11, ("tests/test_other.py::test_other|run",)),),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (test_mul,)
    assert test_other not in plan.existing_tests_to_run


def test_pl09_contract_change_non_body_only_retains_caller_with_zero_run_lines(
    tmp_path: Path,
) -> None:
    """
    Signature change (is_body_only=False) causes caller test TypeError before body entry
    (0 |run lines). test_imports must retain caller test WITHOUT marking symbol covered.
    """
    sym = _sym("calc.add", "src/calc.py", line_range=(1, 5), body_start_line=2)
    test_caller = Path("tests/test_caller.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/calc.py"),),
        affected_symbols=(sym,),
        contract_changes=(
            ContractChange(
                qualified_name="calc.add",
                old_signature="def add(a, b)",
                new_signature="def add(a, b, c)",
                parameters_changed=True,
                is_body_only=False,
            ),
        ),
        test_imports=(TestFileImports(test_file=test_caller, imported_targets=("calc.add",)),),
        existing_test_files=(test_caller,),
    )
    cov = BaselineCoverageMap(files=(), exit_code=0)
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    # test_imports is NEVER coverage: sym remains in target_symbols
    assert plan.target_symbols == (sym,)
    # Caller test is retained for triage
    assert plan.existing_tests_to_run == (test_caller,)


def test_pl09_module_level_constant_edit_schedules_importing_tests(tmp_path: Path) -> None:
    """
    Editing a module-level constant (TAX_RATE = 0.20) in src/config.py produces
    affected_symbols=() and deleted_symbols=(). Importing tests must run.
    """
    test_cfg = Path("tests/test_config.py")
    test_other = Path("tests/test_other.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/config.py"),),
        affected_symbols=(),
        deleted_symbols=(),
        existing_test_files=(test_cfg, test_other),
        test_imports=(
            TestFileImports(test_file=test_cfg, imported_targets=("config", "config.TAX_RATE")),
            TestFileImports(test_file=test_other, imported_targets=("other_mod",)),
        ),
    )
    cov = BaselineCoverageMap(files=(), exit_code=0)
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (test_cfg,)


# ---------------------------------------------------------------------------
# Route matrix & precision checks
# ---------------------------------------------------------------------------


def test_pl02_deleted_method_matches_enclosing_class_and_rejects_bare_name(
    tmp_path: Path,
) -> None:
    sym_method = _sym(
        "pkg.svc.Service.old_op",
        "src/pkg/svc.py",
        symbol_type=SymbolType.METHOD,
        line_range=(10, 15),
        body_start_line=11,
    )
    test_cls = Path("tests/test_svc.py")
    test_bare = Path("tests/test_bare.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/pkg/svc.py"),),
        deleted_symbols=(sym_method,),
        existing_test_files=(test_cls, test_bare),
        test_imports=(
            TestFileImports(test_file=test_cls, imported_targets=("pkg.svc.Service",)),
            TestFileImports(test_file=test_bare, imported_targets=("old_op",)),
        ),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (test_cls,)


def test_pl02_deleted_module_file_matches_module_name(tmp_path: Path) -> None:
    sym_del = _sym("pkg.legacy.run", "src/pkg/legacy.py", line_range=(1, 4), body_start_line=2)
    test_leg = Path("tests/test_legacy.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/pkg/legacy.py", change_type=ChangeType.DELETED),),
        deleted_symbols=(sym_del,),
        existing_test_files=(test_leg,),
        test_imports=(TestFileImports(test_file=test_leg, imported_targets=("pkg.legacy",)),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (test_leg,)


def test_pl02_all_matching_deleted_tests_ignored_returns_noop(tmp_path: Path) -> None:
    sym_del = _sym("calc.mul", "src/calc.py", line_range=(10, 15), body_start_line=11)
    test_mul = Path("tests/test_mul.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/calc.py"),),
        deleted_symbols=(sym_del,),
        existing_test_files=(test_mul,),
        test_imports=(TestFileImports(test_file=test_mul, imported_targets=("calc.mul",)),),
    )
    cov = BaselineCoverageMap(files=(), exit_code=0, ignored_test_files=(test_mul,))
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.existing_tests_to_run == ()


def test_pl02_legacy_empty_test_imports_returns_noop_for_deleted_only(tmp_path: Path) -> None:
    sym_del = _sym("calc.mul", "src/calc.py", line_range=(10, 15), body_start_line=11)
    test_other = Path("tests/test_other.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/calc.py"),),
        deleted_symbols=(sym_del,),
        existing_test_files=(test_other,),
        test_imports=(),
    )
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/calc.py"),
                line_contexts=((11, ("tests/test_other.py::test_other|run",)),),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.existing_tests_to_run == ()


def test_pl02_mixed_deleted_and_surviving_uncovered_with_unusable_baseline(
    tmp_path: Path,
) -> None:
    sym_del = _sym("calc.mul", "src/calc.py", line_range=(10, 15), body_start_line=11)
    sym_new = _sym("calc.div", "src/calc.py", line_range=(20, 25), body_start_line=21)
    test_mul = Path("tests/test_mul.py")
    test_fallback = Path("tests/test_fallback.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/calc.py"),),
        affected_symbols=(sym_new,),
        deleted_symbols=(sym_del,),
        existing_test_files=(test_mul, test_fallback),
        test_imports=(TestFileImports(test_file=test_mul, imported_targets=("calc.mul",)),),
    )
    cov = BaselineCoverageMap(files=(), exit_code=2, collection_failed=True)
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (sym_new,)
    assert plan.existing_tests_to_run == (test_fallback, test_mul)


def test_pl02_ambiguous_import_test_path_rejected_without_guessing(tmp_path: Path) -> None:
    sym_del = _sym("calc.mul", "src/calc.py", line_range=(10, 15), body_start_line=11)
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/calc.py"),),
        deleted_symbols=(sym_del,),
        existing_test_files=(Path("pkg/test_x.py"), Path("src/pkg/test_x.py")),
        test_imports=(
            TestFileImports(test_file=Path("pkg/test_x.py"), imported_targets=("calc.mul",)),
        ),
        source_roots=(Path("src"),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.existing_tests_to_run == ()


def test_pl09_body_only_contract_change_adds_no_import_only_tests(tmp_path: Path) -> None:
    sym = _sym("calc.add", "src/calc.py", line_range=(1, 5), body_start_line=2)
    test_caller = Path("tests/test_caller.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/calc.py"),),
        affected_symbols=(sym,),
        contract_changes=(
            ContractChange(
                qualified_name="calc.add",
                old_signature="def add(a, b)",
                new_signature="def add(a, b)",
                is_body_only=True,
            ),
        ),
        test_imports=(TestFileImports(test_file=test_caller, imported_targets=("calc.add",)),),
        existing_test_files=(test_caller,),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (sym,)
    assert plan.existing_tests_to_run == ()


def test_pl02_p1_and_p2_keep_precedence_over_test_imports(tmp_path: Path) -> None:
    test_cfg = Path("tests/test_config.py")
    snap_p1 = _snapshot(
        tmp_path,
        diff_hunks=(),
        existing_test_files=(test_cfg,),
        test_imports=(TestFileImports(test_file=test_cfg, imported_targets=("config",)),),
    )
    plan_p1 = ExecutionPlanner().plan(snap_p1, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan_p1.route == WorkflowRoute.ROUTE_NO_OP
    assert plan_p1.existing_tests_to_run == ()

    snap_p2 = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("README.md"),),
        existing_test_files=(test_cfg,),
        test_imports=(TestFileImports(test_file=test_cfg, imported_targets=("config",)),),
    )
    plan_p2 = ExecutionPlanner().plan(snap_p2, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan_p2.route == WorkflowRoute.ROUTE_NO_OP
    assert plan_p2.existing_tests_to_run == ()


def test_pl02_deduplicated_deterministic_ordering(tmp_path: Path) -> None:
    sym_del = _sym("calc.mul", "src/calc.py", line_range=(10, 15), body_start_line=11)
    test_b = Path("tests/test_b.py")
    test_a = Path("tests/test_a.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/calc.py"),),
        deleted_symbols=(sym_del,),
        existing_test_files=(test_b, test_a),
        test_imports=(
            TestFileImports(test_file=test_b, imported_targets=("calc.mul",)),
            TestFileImports(test_file=test_a, imported_targets=("calc.mul",)),
            TestFileImports(test_file=Path("./tests/test_a.py"), imported_targets=("calc.mul",)),
        ),
    )
    p1 = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    p2 = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert p1.existing_tests_to_run == (test_a, test_b)
    assert p1.decision_hash == p2.decision_hash


def test_wp03_planning_purity_check() -> None:
    planning_dir = Path(__file__).parent.parent / "src" / "agentic_test" / "planning"
    for py_file in sorted(planning_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(
                    ("agentic_test.analysis", "agentic_test.execution", "agentic_test.workflow")
                )
