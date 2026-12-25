"""
Planning WP-01 regression tests: PL-03 (Planning-only), PL-08, PL-10, PL-16 (OD-07=A), PL-20.
"""

import ast
from pathlib import Path
from typing import Tuple

import pytest

from agentic_test.core.models import (
    BaselineCoverageMap,
    ChangeType,
    DiffHunk,
    RepositorySnapshot,
    SymbolContract,
    SymbolCoverageContexts,
    SymbolType,
    WorkflowRoute,
)
from agentic_test.planning.planner import ExecutionPlanner
from agentic_test.planning.rules import evaluate_bootstrap_rules


def _hunk(file_path: str = "src/app.py", content: str = "@@ -1,1 +1,1 @@\n+x = 1\n") -> DiffHunk:
    return DiffHunk(
        file_path=Path(file_path),
        old_start=1,
        old_lines=1,
        new_start=1,
        new_lines=1,
        change_type=ChangeType.MODIFIED,
        content=content,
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
    deleted_symbols: Tuple[SymbolContract, ...] = (),
    all_symbols: Tuple[SymbolContract, ...] = (),
    existing_test_files: Tuple[Path, ...] = (),
    modified_test_files: Tuple[Path, ...] = (),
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
        all_symbols=all_symbols,
    )


# ---------------------------------------------------------------------------
# PL-03: Unified baseline_unusable rule & route consistency (Planning-only)
# ---------------------------------------------------------------------------


def test_pl03_missing_baseline_evidence_is_not_treated_as_failed_run(tmp_path: Path) -> None:
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/config.py"),),
        affected_symbols=(),
        existing_test_files=(Path("tests/test_config.py"),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=None)
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.existing_tests_to_run == ()
    assert plan.target_symbols == ()
    assert "collection failed" not in plan.rationale


def test_pl03_collection_failed_overrides_partial_payload_and_upgrades_noop(tmp_path: Path) -> None:
    sym = _sym("app.fn", "src/app.py", (1, 5), body_start_line=2)
    partial_cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/app.py"),
                line_contexts=((2, ("tests/test_app.py::test_fn|run",)),),
            ),
        ),
        exit_code=0,
        collection_failed=True,
    )
    snap_zero_affected = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(),
        existing_test_files=(Path("tests/test_app.py"),),
    )
    plan = ExecutionPlanner().plan(snap_zero_affected, baseline_coverage=partial_cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (Path("tests/test_app.py"),)
    assert plan.target_symbols == ()

    # With an affected symbol present, collection_failed must not fabricate coverage from partial payload.
    snap_with_sym = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(sym,),
        existing_test_files=(Path("tests/test_app.py"),),
    )
    plan_gen = ExecutionPlanner().plan(snap_with_sym, baseline_coverage=partial_cov)
    assert plan_gen.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan_gen.target_symbols == (sym,)
    assert plan_gen.existing_tests_to_run == (Path("tests/test_app.py"),)


@pytest.mark.parametrize("exit_code", [2, 3, 4, 137])
@pytest.mark.parametrize("has_partial_payload", [False, True])
def test_pl03_unusable_exit_codes_trigger_fallback_without_fabricating_coverage(
    tmp_path: Path,
    exit_code: int,
    has_partial_payload: bool,
) -> None:
    files = (
        (
            SymbolCoverageContexts(
                file_path=Path("src/app.py"),
                line_contexts=((2, ("tests/test_app.py::test_fn|run",)),),
            ),
        )
        if has_partial_payload
        else ()
    )
    cov = BaselineCoverageMap(files=files, exit_code=exit_code, collection_failed=False)
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(),
        existing_test_files=(Path("tests/test_app.py"), Path("tests/test_broken.py")),
    )
    cov_with_ignored = cov.model_copy(update={"ignored_test_files": (Path("tests/test_broken.py"),)})

    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov_with_ignored)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (Path("tests/test_app.py"),)
    assert plan.target_symbols == ()


def test_pl03_fallback_unions_with_modified_test_and_excludes_ignored(tmp_path: Path) -> None:
    cov = BaselineCoverageMap(
        files=(),
        exit_code=3,
        collection_failed=False,
        ignored_test_files=(Path("tests/test_ignored.py"),),
    )
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(),
        existing_test_files=(Path("tests/test_a.py"), Path("tests/test_ignored.py")),
        modified_test_files=(Path("tests/test_mod.py"),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (Path("tests/test_mod.py"),)


def test_pl03_unusable_baseline_with_no_eligible_tests_returns_noop(tmp_path: Path) -> None:
    cov = BaselineCoverageMap(
        files=(),
        exit_code=2,
        collection_failed=True,
        ignored_test_files=(Path("tests/test_broken.py"),),
    )
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(),
        existing_test_files=(Path("tests/test_broken.py"),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.existing_tests_to_run == ()
    assert plan.target_symbols == ()
    assert "no eligible non-ignored tests remain" in plan.rationale


def test_pl03_rule_p1_and_p2_keep_precedence_over_unusable_baseline(tmp_path: Path) -> None:
    cov = BaselineCoverageMap(files=(), exit_code=2, collection_failed=True)
    snap_p1 = _snapshot(tmp_path, diff_hunks=(), existing_test_files=(Path("tests/test_a.py"),))
    plan_p1 = ExecutionPlanner().plan(snap_p1, baseline_coverage=cov)
    assert plan_p1.route == WorkflowRoute.ROUTE_NO_OP
    assert plan_p1.existing_tests_to_run == ()

    snap_p2 = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("README.md"),),
        existing_test_files=(Path("tests/test_a.py"),),
    )
    plan_p2 = ExecutionPlanner().plan(snap_p2, baseline_coverage=cov)
    assert plan_p2.route == WorkflowRoute.ROUTE_NO_OP
    assert plan_p2.existing_tests_to_run == ()


def test_pl03_bootstrap_with_unusable_baseline_keeps_generation_and_fallback(tmp_path: Path) -> None:
    sym = _sym("app.fn", "src/app.py", (1, 5), body_start_line=2)
    cov = BaselineCoverageMap(files=(), exit_code=4, collection_failed=False)
    snap = _snapshot(
        tmp_path,
        diff_hunks=(),
        all_symbols=(sym,),
        existing_test_files=(Path("tests/test_app.py"),),
    )
    plan = ExecutionPlanner().plan(snap, bootstrap=True, max_targets=5, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (sym,)
    assert plan.existing_tests_to_run == (Path("tests/test_app.py"),)


# ---------------------------------------------------------------------------
# PL-16 (OD-07 = A): exit_code == 1 with affected_symbols == ()
# ---------------------------------------------------------------------------


def test_pl16_rule_p1_and_p2_keep_precedence_over_exit_code_1(tmp_path: Path) -> None:
    cov = BaselineCoverageMap(files=(), exit_code=1, collection_failed=False)
    snap_p1 = _snapshot(tmp_path, diff_hunks=(), existing_test_files=(Path("tests/test_a.py"),))
    plan_p1 = ExecutionPlanner().plan(snap_p1, baseline_coverage=cov)
    assert plan_p1.route == WorkflowRoute.ROUTE_NO_OP
    assert plan_p1.existing_tests_to_run == ()

    snap_p2 = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("README.md"),),
        existing_test_files=(Path("tests/test_a.py"),),
    )
    plan_p2 = ExecutionPlanner().plan(snap_p2, baseline_coverage=cov)
    assert plan_p2.route == WorkflowRoute.ROUTE_NO_OP
    assert plan_p2.existing_tests_to_run == ()


def test_pl16_exit_code_1_schedules_eligible_existing_tests(tmp_path: Path) -> None:
    cov = BaselineCoverageMap(
        files=(),
        exit_code=1,
        collection_failed=False,
        ignored_test_files=(Path("tests/test_ignored.py"),),
    )
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/config.py"),),
        affected_symbols=(),
        existing_test_files=(
            Path("tests/test_config.py"),
            Path("tests/test_other.py"),
            Path("tests/test_ignored.py"),
        ),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (
        Path("tests/test_config.py"),
        Path("tests/test_other.py"),
    )
    assert plan.target_symbols == ()


def test_pl16_exit_code_1_unions_eligible_existing_and_modified_tests(tmp_path: Path) -> None:
    cov = BaselineCoverageMap(
        files=(),
        exit_code=1,
        collection_failed=False,
        ignored_test_files=(Path("tests/test_ignored.py"),),
    )
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/config.py"),),
        affected_symbols=(),
        existing_test_files=(Path("tests/test_config.py"), Path("tests/test_ignored.py")),
        modified_test_files=(Path("tests/test_mod.py"),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (
        Path("tests/test_config.py"),
        Path("tests/test_mod.py"),
    )


def test_pl16_exit_code_1_with_no_eligible_tests_returns_noop(tmp_path: Path) -> None:
    cov = BaselineCoverageMap(
        files=(),
        exit_code=1,
        collection_failed=False,
        ignored_test_files=(Path("tests/test_ignored.py"),),
    )
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/config.py"),),
        affected_symbols=(),
        existing_test_files=(Path("tests/test_ignored.py"),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.existing_tests_to_run == ()
    assert plan.target_symbols == ()
    assert "no eligible non-ignored tests exist" in plan.rationale
    assert "diagnos" not in plan.rationale.lower()


# ---------------------------------------------------------------------------
# PL-08: Legacy body_start_line=None falls back to line_range[0]
# ---------------------------------------------------------------------------


def test_pl08_body_start_line_none_uses_line_range_start_with_run_only(tmp_path: Path) -> None:
    sym = _sym("app.legacy", "src/app.py", (10, 14), body_start_line=None)
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(sym,),
        existing_test_files=(Path("tests/test_app.py"),),
    )

    cov_run = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/app.py"),
                line_contexts=((10, ("tests/test_app.py::test_legacy|run",)),),
            ),
        ),
        exit_code=0,
    )
    plan_run = ExecutionPlanner().plan(snap, baseline_coverage=cov_run)
    assert plan_run.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan_run.existing_tests_to_run == (Path("tests/test_app.py"),)
    assert plan_run.target_symbols == ()

    cov_non_run = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/app.py"),
                line_contexts=(
                    (10, ("", "tests/test_app.py::test_legacy|setup")),
                ),
            ),
        ),
        exit_code=0,
    )
    plan_non_run = ExecutionPlanner().plan(snap, baseline_coverage=cov_non_run)
    assert plan_non_run.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan_non_run.target_symbols == (sym,)
    assert plan_non_run.existing_tests_to_run == ()


# ---------------------------------------------------------------------------
# PL-10: max_targets bounds validation (non-bool int >= 1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_value", [0, -1, -10, True, False])
def test_pl10_invalid_max_targets_raises_value_error(tmp_path: Path, bad_value: int) -> None:
    snap = _snapshot(tmp_path, diff_hunks=(), all_symbols=(_sym(),))
    planner = ExecutionPlanner()
    with pytest.raises(ValueError, match="max_targets"):
        planner.plan(snap, bootstrap=True, max_targets=bad_value)
    with pytest.raises(ValueError, match="max_bootstrap_targets"):
        evaluate_bootstrap_rules(
            all_symbols=(_sym(),),
            positively_associated_symbols=set(),
            symbol_to_test_files={},
            max_bootstrap_targets=bad_value,
        )


# ---------------------------------------------------------------------------
# PL-20: Strict Planning purity AST check
# ---------------------------------------------------------------------------


def test_pl20_planning_module_purity_and_layer_boundaries() -> None:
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
        "google",
        "langchain",
        "langgraph",
        "docker",
    }
    forbidden_internal_prefixes = (
        "agentic_test.analysis",
        "agentic_test.execution",
        "agentic_test.workflow",
        "agentic_test.generation",
        "agentic_test.diagnosis",
        "agentic_test.validation",
    )
    forbidden_calls = {"open", "eval", "exec", "__import__"}

    py_files = sorted(planning_dir.glob("*.py"))
    assert py_files, "Expected Python files in src/agentic_test/planning"

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in forbidden_roots, f"Forbidden import '{alias.name}' in {py_file}"
                    assert not alias.name.startswith(forbidden_internal_prefixes), (
                        f"Forbidden internal import '{alias.name}' in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in forbidden_roots, f"Forbidden import from '{node.module}' in {py_file}"
                assert not node.module.startswith(forbidden_internal_prefixes), (
                    f"Forbidden internal import from '{node.module}' in {py_file}"
                )
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in forbidden_calls, (
                    f"Forbidden call '{node.func.id}()' in {py_file}"
                )
