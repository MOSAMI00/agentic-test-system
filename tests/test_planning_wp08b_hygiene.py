"""
Planning WP-08b hygiene and gap-closure tests (CR-01, CR-02, CR-03, CR-04).

Covers:
- CR-01: absolute in-repo ignored test paths matching relative ignored entries in
  PL-03 fallback and PL-16 (OD-07 = A) rationale counts.
- CR-02: declarative stubs with both '|run' and missing_lines must not populate
  partial_coverage_regression_tests or upgrade ROUTE_NO_OP to Docker execution.
- CR-04: characterization of root config edit + uncovered Python symbol (OD-05 = A
  consequence, documented only — not a requirement).
- Test gaps: Diff-mode dependency ordering, signature-bearing dependency exact match
  vs bare-name non-match, deleted symbol also appearing in contract_changes, and
  planning purity.
"""

import ast
from pathlib import Path
from typing import Tuple

from agentic_test.core.models import (
    BaselineCoverageMap,
    ChangeType,
    ContractChange,
    DiffHunk,
    RepositorySnapshot,
    SymbolContract,
    SymbolCoverageContexts,
    SymbolType,
    TestFileImports,
    WorkflowRoute,
)
from agentic_test.planning.planner import ExecutionPlanner
from agentic_test.planning.rules import order_symbols_structurally


def _make_snapshot(
    *,
    repo_path: Path = Path("/repo"),
    source_tree_hash: str = "a" * 64,
    diff_hunks: Tuple[DiffHunk, ...] = (),
    affected_symbols: Tuple[SymbolContract, ...] = (),
    deleted_symbols: Tuple[SymbolContract, ...] = (),
    all_symbols: Tuple[SymbolContract, ...] = (),
    existing_test_files: Tuple[Path, ...] = (),
    modified_test_files: Tuple[Path, ...] = (),
    test_imports: Tuple[TestFileImports, ...] = (),
    contract_changes: Tuple[ContractChange, ...] = (),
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
        deleted_symbols=deleted_symbols,
        all_symbols=all_symbols,
        existing_test_files=existing_test_files,
        modified_test_files=modified_test_files,
        test_imports=test_imports,
        contract_changes=contract_changes,
    )


def _hunk(file_path: str, content: str, new_lines: int = 2) -> DiffHunk:
    return DiffHunk(
        file_path=Path(file_path),
        change_type=ChangeType.MODIFIED,
        old_start=1,
        old_lines=new_lines,
        new_start=1,
        new_lines=new_lines,
        content=content,
    )


def test_cr01_absolute_ignored_path_matches_relative_ignored_in_pl16_rationale() -> None:
    """Synthetic reproduction (CR-01): PL-16 rationale must not count ignored absolute path."""
    planner = ExecutionPlanner()
    snapshot = _make_snapshot(
        diff_hunks=(_hunk("src/pkg.py", "@@ -1,1 +1,1 @@\n+X = 1", new_lines=1),),
        existing_test_files=(Path("/repo/tests/test_ign.py"),),
    )
    baseline = BaselineCoverageMap(
        exit_code=1,
        ignored_test_files=(Path("tests/test_ign.py"),),
    )

    plan = planner.plan(snapshot, baseline_coverage=baseline)

    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.existing_tests_to_run == ()
    assert "no eligible non-ignored tests exist to schedule" in plan.rationale
    assert "scheduling 1 eligible" not in plan.rationale


def test_cr01_absolute_ignored_path_matches_relative_ignored_in_pl03_fallback_rationale() -> None:
    """CR-01: PL-03 unusable-baseline fallback must match absolute in-repo ignored paths."""
    planner = ExecutionPlanner()
    snapshot = _make_snapshot(
        diff_hunks=(_hunk("src/pkg.py", "@@ -1,1 +1,1 @@\n+X = 1", new_lines=1),),
        existing_test_files=(
            Path("/repo/tests/test_ign.py"),
            Path("/repo/tests/test_ok.py"),
        ),
    )
    baseline = BaselineCoverageMap(
        exit_code=2,
        collection_failed=True,
        ignored_test_files=(Path("tests/test_ign.py"),),
    )

    plan = planner.plan(snapshot, baseline_coverage=baseline)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (Path("/repo/tests/test_ok.py"),)
    assert "falling back to 1 existing test file(s)" in plan.rationale
    assert "falling back to 2 existing test file(s)" not in plan.rationale


def test_cr02_declarative_stub_with_run_and_missing_lines_returns_noop() -> None:
    """Synthetic reproduction (CR-02): stub with '|run' + missing_lines must stay ROUTE_NO_OP."""
    planner = ExecutionPlanner()
    stub = SymbolContract(
        qualified_name="pkg.Err",
        symbol_type=SymbolType.CLASS,
        file_path=Path("src/pkg.py"),
        line_range=(1, 2),
        body_start_line=2,
        signature="class Err(Exception)",
        is_declarative_stub=True,
    )
    snapshot = _make_snapshot(
        diff_hunks=(
            _hunk(
                "src/pkg.py",
                "@@ -1,2 +1,2 @@\n class Err(Exception):\n+    pass",
                new_lines=2,
            ),
        ),
        affected_symbols=(stub,),
        existing_test_files=(Path("tests/test_pkg.py"),),
    )
    baseline = BaselineCoverageMap(
        exit_code=0,
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/pkg.py"),
                line_contexts=((2, ("tests/test_pkg.py::test_err|run",)),),
                missing_lines=(2,),
            ),
        ),
    )

    plan = planner.plan(snapshot, baseline_coverage=baseline)

    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == ()
    assert "All affected symbols are non-executable declarative stubs" in plan.rationale
    assert "PL-01:" not in plan.rationale


def test_cr02_non_stub_with_run_and_missing_lines_retains_regression_test() -> None:
    """CR-02 guard: non-stub symbol with '|run' + missing_lines still schedules regression tests."""
    planner = ExecutionPlanner()
    fn = SymbolContract(
        qualified_name="pkg.calc",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg.py"),
        line_range=(1, 4),
        body_start_line=2,
        signature="def calc(x: int) -> int",
        is_declarative_stub=False,
    )
    snapshot = _make_snapshot(
        diff_hunks=(
            _hunk(
                "src/pkg.py",
                "@@ -1,4 +1,4 @@\n def calc(x: int) -> int:\n     return x\n+    if x < 0:\n+        return -x",
                new_lines=4,
            ),
        ),
        affected_symbols=(fn,),
        existing_test_files=(Path("tests/test_pkg.py"),),
    )
    baseline = BaselineCoverageMap(
        exit_code=0,
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/pkg.py"),
                line_contexts=((2, ("tests/test_pkg.py::test_calc|run",)),),
                missing_lines=(4,),
            ),
        ),
    )

    plan = planner.plan(snapshot, baseline_coverage=baseline)

    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (fn,)
    assert plan.existing_tests_to_run == (Path("tests/test_pkg.py"),)
    assert "PL-01: uncovered added executable line(s) detected" in plan.rationale


def test_cr02_stub_with_run_and_missing_lines_alongside_uncovered_symbol() -> None:
    """CR-02: stub with '|run' + missing_lines must not attach its test to another uncovered symbol."""
    planner = ExecutionPlanner()
    stub = SymbolContract(
        qualified_name="pkg.Err",
        symbol_type=SymbolType.CLASS,
        file_path=Path("src/pkg.py"),
        line_range=(1, 2),
        body_start_line=2,
        signature="class Err(Exception)",
        is_declarative_stub=True,
    )
    real_fn = SymbolContract(
        qualified_name="pkg.work",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg.py"),
        line_range=(4, 5),
        body_start_line=5,
        signature="def work() -> int",
        is_declarative_stub=False,
    )
    snapshot = _make_snapshot(
        diff_hunks=(
            _hunk(
                "src/pkg.py",
                "@@ -1,5 +1,5 @@\n class Err(Exception):\n+    pass\n \n def work() -> int:\n+    return 1",
                new_lines=5,
            ),
        ),
        affected_symbols=(stub, real_fn),
        existing_test_files=(Path("tests/test_pkg.py"),),
    )
    baseline = BaselineCoverageMap(
        exit_code=0,
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/pkg.py"),
                line_contexts=((2, ("tests/test_pkg.py::test_err|run",)),),
                missing_lines=(2,),
            ),
        ),
    )

    plan = planner.plan(snapshot, baseline_coverage=baseline)

    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (real_fn,)
    assert plan.existing_tests_to_run == ()
    assert "PL-01:" not in plan.rationale


def test_cr04_characterization_root_config_plus_uncovered_python_symbol() -> None:
    """
    CR-04 characterization test (NOT a requirement).

    Documents the current OD-05 = A consequence: when a root test-runner config edit
    (pytest.ini) accompanies an uncovered Python symbol, Planning routes to
    ROUTE_TO_TEST_GENERATION with existing_tests_to_run=() and defers the full config
    regression run.
    """
    planner = ExecutionPlanner()
    fn = SymbolContract(
        qualified_name="pkg.work",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg.py"),
        line_range=(1, 3),
        signature="def work()",
    )
    snapshot = _make_snapshot(
        diff_hunks=(
            _hunk("pytest.ini", "@@ -1,1 +1,1 @@\n+addopts = -q", new_lines=1),
            _hunk("src/pkg.py", "@@ -1,3 +1,3 @@\n+def work(): return 1", new_lines=3),
        ),
        affected_symbols=(fn,),
        existing_test_files=(Path("tests/test_other.py"),),
    )

    plan = planner.plan(snapshot)

    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (fn,)
    assert plan.existing_tests_to_run == ()


def test_wp08_gap_diff_mode_dependency_ordering_callee_before_caller() -> None:
    """Gap closure: Diff-mode routing orders target_symbols with callee before caller (PL-11)."""
    planner = ExecutionPlanner()
    caller = SymbolContract(
        qualified_name="pkg.mod.a_caller",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg/mod.py"),
        line_range=(1, 3),
        signature="def a_caller() -> int",
        dependencies=("pkg.mod.b_callee: def b_callee(x) -> int",),
    )
    callee = SymbolContract(
        qualified_name="pkg.mod.b_callee",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg/mod.py"),
        line_range=(5, 7),
        signature="def b_callee(x) -> int",
    )
    snapshot = _make_snapshot(
        diff_hunks=(
            _hunk("src/pkg/mod.py", "@@ -1,7 +1,7 @@\n+def a_caller(): pass", new_lines=7),
        ),
        affected_symbols=(caller, callee),
    )

    plan = planner.plan(snapshot)

    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert [s.qualified_name for s in plan.target_symbols] == [
        "pkg.mod.b_callee",
        "pkg.mod.a_caller",
    ]


def test_wp08_gap_signature_bearing_dependency_exact_match_and_bare_name_ignored() -> None:
    """Gap closure: signature-bearing qualified dep matches; bare name does not."""
    a_caller = SymbolContract(
        qualified_name="pkg.mod.a_caller",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg/mod.py"),
        line_range=(1, 3),
        signature="def a_caller()",
        dependencies=("pkg.mod.callee: def callee(x) -> int",),
    )
    bare_caller = SymbolContract(
        qualified_name="pkg.mod.a_bare",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg/mod.py"),
        line_range=(4, 6),
        signature="def a_bare()",
        dependencies=("callee: def callee(x) -> int",),
    )
    callee = SymbolContract(
        qualified_name="pkg.mod.callee",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg/mod.py"),
        line_range=(7, 9),
        signature="def callee(x) -> int",
    )

    ordered = order_symbols_structurally((a_caller, bare_caller, callee))
    # a_bare has no edge (bare name ignored) and line 4 < line 7, so it precedes callee.
    # a_caller has an exact qualified edge to callee, so it comes after callee.
    assert [s.qualified_name for s in ordered] == [
        "pkg.mod.a_bare",
        "pkg.mod.callee",
        "pkg.mod.a_caller",
    ]


def test_wp03_gap_deleted_symbol_also_in_contract_changes() -> None:
    """Gap closure: deleted symbol also present in contract_changes selects importing test cleanly."""
    planner = ExecutionPlanner()
    del_fn = SymbolContract(
        qualified_name="pkg.gone",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg.py"),
        line_range=(1, 3),
        signature="def gone()",
    )
    cc = ContractChange(
        qualified_name="pkg.gone",
        old_signature="def gone()",
        new_signature="def gone(x)",
        parameters_changed=True,
        is_body_only=False,
    )
    snapshot = _make_snapshot(
        diff_hunks=(
            _hunk("src/pkg.py", "@@ -1,3 +1,1 @@\n-def gone(): pass", new_lines=1),
        ),
        deleted_symbols=(del_fn,),
        contract_changes=(cc,),
        existing_test_files=(Path("tests/test_gone.py"),),
        test_imports=(
            TestFileImports(
                test_file=Path("tests/test_gone.py"),
                imported_targets=("pkg.gone",),
            ),
        ),
    )

    plan = planner.plan(snapshot)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (Path("tests/test_gone.py"),)


def test_wp08b_planning_purity_check() -> None:
    """Ensures planning modules remain pure and import no forbidden layers or libraries."""
    planning_dir = Path(__file__).parent.parent / "src" / "agentic_test" / "planning"
    forbidden_roots = {
        "subprocess",
        "shutil",
        "importlib",
        "os",
        "socket",
        "http",
        "urllib",
        "requests",
        "httpx",
        "openai",
        "anthropic",
        "litellm",
    }
    forbidden_prefixes = (
        "agentic_test.analysis",
        "agentic_test.execution",
        "agentic_test.workflow",
        "agentic_test.generation",
        "agentic_test.diagnosis",
        "agentic_test.validation",
    )
    for py_file in sorted(planning_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_roots
                    assert not alias.name.startswith(forbidden_prefixes)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_roots
                assert not node.module.startswith(forbidden_prefixes)
