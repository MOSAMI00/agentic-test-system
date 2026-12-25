"""
Planning WP-08 regression tests: PL-11, PL-12, PL-13, PL-18 (OD-08 = A).

Note: Pre-implementation failures are synthetic reproductions only.
"""

import ast
from dataclasses import FrozenInstanceError
from pathlib import Path, PurePosixPath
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
from agentic_test.planning.rules import (
    RoutingDecision,
    compute_decision_hash,
    evaluate_bootstrap_rules,
    order_symbols_structurally,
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
    qualified_name: str,
    file_path: str = "src/app.py",
    symbol_type: SymbolType = SymbolType.FUNCTION,
    line_range: Tuple[int, int] = (1, 5),
    dependencies: Tuple[str, ...] = (),
    body_start_line: int | None = 2,
    is_declarative_stub: bool = False,
) -> SymbolContract:
    return SymbolContract(
        qualified_name=qualified_name,
        symbol_type=symbol_type,
        file_path=Path(file_path),
        line_range=line_range,
        signature=f"def {qualified_name.split('.')[-1]}()",
        dependencies=dependencies,
        is_affected=True,
        body_start_line=body_start_line,
        is_declarative_stub=is_declarative_stub,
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
# Three reproduction cases (run first against HEAD 09a4b7d)
# ---------------------------------------------------------------------------


def test_pl11_dependency_chain_places_callee_before_caller() -> None:
    caller = _sym(
        "app.caller",
        line_range=(1, 5),
        dependencies=("app.callee: def callee()",),
    )
    callee = _sym("app.callee", line_range=(10, 15))
    ordered = order_symbols_structurally([caller, callee])
    assert [s.qualified_name for s in ordered] == ["app.callee", "app.caller"]


def test_pl12_decision_hash_invariant_to_rationale_text() -> None:
    sym = _sym("calc.add", "src/calc.py", line_range=(1, 5))
    h1 = compute_decision_hash(
        source_tree_hash="0" * 64,
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="Rationale A",
        target_symbols=[sym],
        existing_tests_to_run=[Path("tests/test_a.py")],
    )
    h2 = compute_decision_hash(
        source_tree_hash="0" * 64,
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="Completely different wording B",
        target_symbols=[sym],
        existing_tests_to_run=[Path("tests/test_a.py")],
    )
    assert h1 == h2


def test_pl18_decision_hash_normalizes_backslashes_on_posix_paths() -> None:
    sym = _sym("calc.add", "src/calc.py", line_range=(1, 5))
    p_posix_slash = PurePosixPath("tests/test_a.py")
    p_posix_backslash = PurePosixPath("tests\\test_a.py")
    h1 = compute_decision_hash(
        source_tree_hash="0" * 64,
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="",
        target_symbols=[sym],
        existing_tests_to_run=[p_posix_slash],  # type: ignore[list-item]
    )
    h2 = compute_decision_hash(
        source_tree_hash="0" * 64,
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="",
        target_symbols=[sym],
        existing_tests_to_run=[p_posix_backslash],  # type: ignore[list-item]
    )
    assert h1 == h2


# ---------------------------------------------------------------------------
# PL-11 full matrix
# ---------------------------------------------------------------------------


def test_pl11_no_dependencies_matches_symbol_sort_key() -> None:
    f1 = _sym("app.a", line_range=(1, 5))
    f2 = _sym("app.b", line_range=(6, 10))
    m1 = _sym("app.Cls.m", symbol_type=SymbolType.METHOD, line_range=(20, 25))
    assert [s.qualified_name for s in order_symbols_structurally([m1, f2, f1])] == [
        "app.a",
        "app.b",
        "app.Cls.m",
    ]


def test_pl11_cycle_breaks_deterministically_and_order_independent() -> None:
    a = _sym("app.a", line_range=(1, 5), dependencies=("app.b",))
    b = _sym("app.b", line_range=(6, 10), dependencies=("app.a: def a()",))
    assert [s.qualified_name for s in order_symbols_structurally([b, a])] == ["app.a", "app.b"]
    assert [s.qualified_name for s in order_symbols_structurally([a, b])] == ["app.a", "app.b"]


def test_pl11_external_and_bare_name_dependencies_create_no_edge() -> None:
    caller = _sym(
        "app.caller",
        line_range=(1, 5),
        dependencies=("external.mod.fn", "callee"),
    )
    callee = _sym("app.callee", line_range=(10, 15))
    # Bare name 'callee' must NOT match 'app.callee'; keeps line-position order
    assert [s.qualified_name for s in order_symbols_structurally([caller, callee])] == [
        "app.caller",
        "app.callee",
    ]


def test_pl11_bootstrap_max_targets_reflects_dependency_order() -> None:
    caller = _sym("app.caller", line_range=(1, 5), dependencies=("app.callee: def callee()",))
    callee = _sym("app.callee", line_range=(10, 15))
    decision = evaluate_bootstrap_rules(
        all_symbols=[caller, callee],
        positively_associated_symbols=set(),
        symbol_to_test_files={},
        max_bootstrap_targets=1,
    )
    # Ordering runs BEFORE max_targets slicing -> independent callee survives the cap
    assert [s.qualified_name for s in decision.target_symbols] == ["app.callee"]


# ---------------------------------------------------------------------------
# PL-12 / PL-18 hash semantics (OD-08 = A)
# ---------------------------------------------------------------------------


def test_pl12_hash_deduplicates_reorders_and_stays_sensitive_to_order_route_tree() -> None:
    s1 = _sym("app.a", "src/a.py", line_range=(1, 5))
    s2 = _sym("app.b", "src/b.py", line_range=(1, 5))

    h_base = compute_decision_hash(
        source_tree_hash="0" * 64,
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="r1",
        target_symbols=[s1, s2],
        existing_tests_to_run=[Path("tests/test_b.py"), Path("tests/test_a.py")],
    )
    h_dedup = compute_decision_hash(
        source_tree_hash="0" * 64,
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="r2",
        target_symbols=[s1, s2],
        existing_tests_to_run=[
            Path("tests/test_a.py"),
            Path("tests/test_a.py"),
            Path("tests/test_b.py"),
        ],
    )
    assert h_base == h_dedup

    h_swapped = compute_decision_hash(
        source_tree_hash="0" * 64,
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="r1",
        target_symbols=[s2, s1],
        existing_tests_to_run=[Path("tests/test_a.py"), Path("tests/test_b.py")],
    )
    assert h_base != h_swapped

    h_diff_tree = compute_decision_hash(
        source_tree_hash="f" * 64,
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="r1",
        target_symbols=[s1, s2],
        existing_tests_to_run=[Path("tests/test_a.py"), Path("tests/test_b.py")],
    )
    assert h_base != h_diff_tree

    h_diff_route = compute_decision_hash(
        source_tree_hash="0" * 64,
        route=WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION,
        rationale="r1",
        target_symbols=[s1, s2],
        existing_tests_to_run=[Path("tests/test_a.py"), Path("tests/test_b.py")],
    )
    assert h_base != h_diff_route


# ---------------------------------------------------------------------------
# PL-13: Frozen RoutingDecision, evaluable count, baseline_coverage=None note
# ---------------------------------------------------------------------------


def test_pl13_routing_decision_is_frozen_dataclass() -> None:
    d = RoutingDecision(
        route=WorkflowRoute.ROUTE_NO_OP,
        rationale="clean",
        target_symbols=(),
        existing_tests_to_run=(),
    )
    with pytest.raises(FrozenInstanceError):
        d.route = WorkflowRoute.ROUTE_TO_TEST_GENERATION  # type: ignore[misc]
    assert hash(d) == hash(
        RoutingDecision(
            route=WorkflowRoute.ROUTE_NO_OP,
            rationale="clean",
            target_symbols=(),
            existing_tests_to_run=(),
        )
    )


def test_pl13_bootstrap_evaluable_count_excludes_skipped_classes_and_stubs() -> None:
    cls = _sym("app.Svc", symbol_type=SymbolType.CLASS, line_range=(1, 10))
    m = _sym("app.Svc.run", symbol_type=SymbolType.METHOD, line_range=(3, 6))
    stub = _sym("app.Err", symbol_type=SymbolType.CLASS, line_range=(12, 14), is_declarative_stub=True)
    decision = evaluate_bootstrap_rules(
        all_symbols=[cls, m, stub],
        positively_associated_symbols={"app.Svc.run"},
        symbol_to_test_files={"app.Svc.run": {Path("tests/test_svc.py")}},
        max_bootstrap_targets=5,
    )
    assert decision.route == WorkflowRoute.ROUTE_NO_OP
    assert "all 1 application symbols" in decision.rationale
    assert "excluded 1 declarative stub(s)" in decision.rationale


def test_pl13_baseline_none_note_when_existing_tests_present(tmp_path: Path) -> None:
    sym = _sym("app.fn", "src/app.py", line_range=(1, 5))
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(sym,),
        existing_test_files=(Path("tests/test_app.py"),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=None)
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert "baseline_coverage=None" in plan.rationale


def test_wp08_planning_purity_check() -> None:
    planning_dir = Path(__file__).parent.parent / "src" / "agentic_test" / "planning"
    for py_file in sorted(planning_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(
                    ("agentic_test.analysis", "agentic_test.execution", "agentic_test.workflow")
                )
