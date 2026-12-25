"""
Planning WP-02 regression tests: PL-05, PL-14, PL-19 (OD-06 = A),
plus confirmatory tests for WP-01 traceability gaps.
"""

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
    SymbolCoverageContexts,
    SymbolType,
    WorkflowRoute,
)
from agentic_test.planning.planner import (
    ExecutionPlanner,
    _canonical_rel_posix,
    _extract_test_file_from_run_context,
)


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
    line_range: Tuple[int, int] = (1, 5),
    body_start_line: int | None = 2,
) -> SymbolContract:
    return SymbolContract(
        qualified_name=qualified_name,
        symbol_type=SymbolType.FUNCTION,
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
    indirect_affected_symbols: Tuple[SymbolContract, ...] = (),
    all_symbols: Tuple[SymbolContract, ...] = (),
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
        indirect_affected_symbols=indirect_affected_symbols,
        all_symbols=all_symbols,
        project_layout=ProjectLayout(layout_kind="src", source_roots=source_roots),
    )


# ---------------------------------------------------------------------------
# PL-05: Pure path normalization, root-escape rejection, cov_by_file merge
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("tests\\test_a.py", "tests/test_a.py"),
        ("././tests//sub/../test_a.py", "tests/test_a.py"),
        ("/workspace/src/tests//test_a.py", "tests/test_a.py"),
        ("a/../b/test_b.py", "b/test_b.py"),
        ("../outside/test_evil.py", None),
        ("tests/../../outside/test_evil.py", None),
        ("/etc/passwd", None),
        ("C:/Windows/System32/test_x.py", None),
        ("", None),
        ("./.", None),
    ],
)
def test_pl05_pure_canonical_rel_posix_and_root_escape_rejection(
    raw: str,
    expected: str | None,
) -> None:
    assert _canonical_rel_posix(raw) == expected


def test_pl05_parametrized_node_id_with_double_colon_in_brackets() -> None:
    assert (
        _extract_test_file_from_run_context("tests/test_x.py::test_fn[a::b]|run")
        == "tests/test_x.py"
    )
    assert (
        _extract_test_file_from_run_context("././tests\\test_x.py::test_fn[a::b]|run")
        == "tests/test_x.py"
    )
    assert _extract_test_file_from_run_context("tests/test_x.py::test_fn[a::b]|setup") is None
    assert _extract_test_file_from_run_context("") is None
    assert _extract_test_file_from_run_context("../evil/test_x.py::test_fn|run") is None


def test_pl05_colliding_cov_by_file_entries_merge_deterministically(tmp_path: Path) -> None:
    sym1 = _sym("app.fn1", "src/app.py", (1, 5), body_start_line=2)
    sym2 = _sym("app.fn2", "src/app.py", (6, 10), body_start_line=7)
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(sym1, sym2),
        existing_test_files=(Path("tests/test_1.py"), Path("tests/test_2.py")),
    )
    # Two raw keys normalizing to the same canonical path 'src/app.py' must merge, not overwrite.
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("./src/app.py"),
                line_contexts=((2, ("tests/test_1.py::test_fn1|run",)),),
            ),
            SymbolCoverageContexts(
                file_path=Path("src//sub/../app.py"),
                line_contexts=((7, ("tests/test_2.py::test_fn2|run",)),),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (Path("tests/test_1.py"), Path("tests/test_2.py"))


# ---------------------------------------------------------------------------
# PL-19 (OD-06 = A): Exact, zero, and ambiguous matching (no basename guessing)
# ---------------------------------------------------------------------------


def test_pl19_exact_match_via_source_roots_projection(tmp_path: Path) -> None:
    sym = _sym("pkg.mod.fn", "src/pkg/mod.py", (1, 5), body_start_line=2)
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/pkg/mod.py"),),
        affected_symbols=(sym,),
        existing_test_files=(Path("src/pkg/test_mod.py"),),
        source_roots=(Path("src"),),
    )
    # Stripped key uniquely matches src/pkg/test_mod.py via source_roots=('src',)
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("pkg/mod.py"),
                line_contexts=((2, ("pkg/test_mod.py::test_fn|run",)),),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (Path("src/pkg/test_mod.py"),)


def test_pl19_ambiguous_stripped_key_rejected_deterministically(tmp_path: Path) -> None:
    sym = _sym("pkg.mod.fn", "src/pkg/mod.py", (1, 5), body_start_line=2)
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/pkg/mod.py"),),
        affected_symbols=(sym,),
        existing_test_files=(Path("pkg/test_x.py"), Path("src/pkg/test_x.py")),
        source_roots=(Path("src"),),
    )
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("pkg/mod.py"),
                line_contexts=((2, ("pkg/test_x.py::test_fn|run",)),),
            ),
        ),
        exit_code=0,
    )
    p1 = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    p2 = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert p1.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert p1.target_symbols == (sym,)
    assert p1.existing_tests_to_run == ()
    assert "ambiguous coverage test path" in p1.rationale
    assert "pkg/test_x.py" in p1.rationale
    assert p1.decision_hash == p2.decision_hash
    assert p1.rationale == p2.rationale


def test_pl19_unmatched_key_rejected_without_basename_guessing(tmp_path: Path) -> None:
    sym = _sym("pkg.mod.fn", "src/pkg/mod.py", (1, 5), body_start_line=2)
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/pkg/mod.py"),),
        affected_symbols=(sym,),
        existing_test_files=(Path("other/test_x.py"),),
    )
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/pkg/mod.py"),
                line_contexts=((2, ("missing/test_x.py::test_fn|run",)),),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (sym,)
    assert plan.existing_tests_to_run == ()
    assert "unmatched coverage test path" in plan.rationale
    assert "missing/test_x.py" in plan.rationale


# ---------------------------------------------------------------------------
# PL-14: Unified ignored_test_files filtering across every source route
# ---------------------------------------------------------------------------


def test_pl14_ignored_test_excluded_from_run_modified_and_indirect_routes(tmp_path: Path) -> None:
    sym_direct = _sym("app.direct", "src/app.py", (1, 5), body_start_line=2)
    sym_indirect = _sym("app.indirect", "src/app.py", (6, 10), body_start_line=7)
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(sym_direct,),
        indirect_affected_symbols=(sym_indirect,),
        existing_test_files=(
            Path("tests/test_ok.py"),
            Path("tests/test_ignored.py"),
        ),
        modified_test_files=(Path("tests/test_ignored.py"),),
    )
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/app.py"),
                line_contexts=(
                    (2, ("tests/test_ok.py::test_d|run", "tests/test_ignored.py::test_d|run")),
                    (7, ("tests/test_ignored.py::test_i|run",)),
                ),
            ),
        ),
        exit_code=0,
        ignored_test_files=(Path("./tests\\test_ignored.py"),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (Path("tests/test_ok.py"),)


def test_pl14_all_ignored_candidates_with_no_targets_returns_noop(tmp_path: Path) -> None:
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("tests/test_ignored.py"),),
        affected_symbols=(),
        existing_test_files=(Path("tests/test_ignored.py"),),
        modified_test_files=(Path("tests/test_ignored.py"),),
    )
    cov = BaselineCoverageMap(
        files=(),
        exit_code=0,
        ignored_test_files=(Path("tests/test_ignored.py"),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.existing_tests_to_run == ()
    assert plan.target_symbols == ()


def test_pl14_all_ignored_candidates_with_targets_returns_generation_without_tests(
    tmp_path: Path,
) -> None:
    sym = _sym("app.fn", "src/app.py", (1, 5), body_start_line=2)
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(sym,),
        existing_test_files=(Path("tests/test_ignored.py"),),
        modified_test_files=(Path("tests/test_ignored.py"),),
    )
    cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/app.py"),
                line_contexts=((2, ("tests/test_ignored.py::test_fn|run",)),),
            ),
        ),
        exit_code=0,
        ignored_test_files=(Path("tests/test_ignored.py"),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (sym,)
    assert plan.existing_tests_to_run == ()


# ---------------------------------------------------------------------------
# Confirmatory tests for WP-01 traceability gaps
# ---------------------------------------------------------------------------


def test_wp01_gap_exit_code_5_with_no_affected_symbols_returns_noop(tmp_path: Path) -> None:
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/config.py"),),
        affected_symbols=(),
        existing_test_files=(Path("tests/test_config.py"),),
    )
    cov = BaselineCoverageMap(files=(), exit_code=5, collection_failed=False)
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.existing_tests_to_run == ()
    assert plan.target_symbols == ()


def test_wp01_gap_exit_code_0_with_no_affected_symbols_returns_noop(tmp_path: Path) -> None:
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/config.py"),),
        affected_symbols=(),
        existing_test_files=(Path("tests/test_config.py"),),
    )
    cov = BaselineCoverageMap(files=(), exit_code=0, collection_failed=False)
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.existing_tests_to_run == ()
    assert plan.target_symbols == ()


def test_wp01_gap_bootstrap_empty_symbols_with_unusable_baseline(tmp_path: Path) -> None:
    snap = _snapshot(
        tmp_path,
        diff_hunks=(),
        all_symbols=(),
        existing_test_files=(Path("tests/test_a.py"),),
    )
    cov = BaselineCoverageMap(files=(), exit_code=2, collection_failed=True)
    plan = ExecutionPlanner().plan(snap, bootstrap=True, max_targets=5, baseline_coverage=cov)
    # baseline_unusable schedules eligible fallback tests and upgrades NO_OP -> DOCKER_EXECUTION
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (Path("tests/test_a.py"),)
    assert plan.target_symbols == ()


def test_wp01_gap_pl16_ignored_file_inside_modified_test_files(tmp_path: Path) -> None:
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/config.py"),),
        affected_symbols=(),
        existing_test_files=(Path("tests/test_ok.py"),),
        modified_test_files=(Path("tests/test_ignored.py"),),
    )
    cov = BaselineCoverageMap(
        files=(),
        exit_code=1,
        collection_failed=False,
        ignored_test_files=(Path("tests/test_ignored.py"),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (Path("tests/test_ok.py"),)
