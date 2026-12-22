"""
Unit and integration tests for AnalysisService facade.
Stage 3 Section 4.4.4.1 Listing 4.1 & Figures 4.4 / 4.8.
Verifies FR-01, FR-02, FR-03, FR-04, INV-01, INV-02.
"""

from pathlib import Path
import tempfile
import pytest
from git import Repo

from agentic_test.analysis.ast_analyzer import PythonASTAnalyzer
from agentic_test.analysis.discovery import TestDiscovery
from agentic_test.analysis.git_service import GitService
from agentic_test.analysis.service import AnalysisService
from agentic_test.core.models import (
    BaselineCoverageMap,
    ChangeType,
    ExecutionPlan,
    RepositorySnapshot,
    SymbolContract,
    SymbolCoverageContexts,
    SymbolType,
    WorkflowRoute,
)
from agentic_test.planning.planner import ExecutionPlanner
from agentic_test.planning.rules import compute_decision_hash


@pytest.fixture
def sample_git_repo(tmp_path: Path) -> Path:
    """Creates a valid git repository with valid Python files."""
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)

    src_dir = repo_dir / "src" / "pkg"
    src_dir.mkdir(parents=True)
    tests_dir = repo_dir / "tests"
    tests_dir.mkdir()

    calc_file = src_dir / "calc.py"
    calc_file.write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n"
        "def multiply(a: int, b: int) -> int:\n"
        "    return a * b\n",
        encoding="utf-8",
    )

    test_file = tests_dir / "test_calc.py"
    test_file.write_text(
        "from pkg.calc import add\n"
        "\n"
        "def test_add():\n"
        "    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )

    repo.index.add(["src/pkg/calc.py", "tests/test_calc.py"])
    repo.index.commit("Initial commit")
    return repo_dir


def test_analysis_service_coordinates_git_ast_and_discovery(sample_git_repo: Path) -> None:
    """
    Verifies that AnalysisService coordinates GitService, PythonASTAnalyzer,
    and TestDiscovery to assemble a fully populated RepositorySnapshot.
    """
    # Modify ONLY 'add' in src/pkg/calc.py
    calc_file = sample_git_repo / "src" / "pkg" / "calc.py"
    calc_file.write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b + 0\n"
        "\n"
        "def multiply(a: int, b: int) -> int:\n"
        "    return a * b\n",
        encoding="utf-8",
    )

    service = AnalysisService()
    snapshot = service.analyze(sample_git_repo)

    assert isinstance(snapshot, RepositorySnapshot)
    assert snapshot.is_valid is True
    assert len(snapshot.diff_hunks) == 1
    assert len(snapshot.syntax_errors) == 0

    # Only 'pkg.calc.add' is modified; 'pkg.calc.multiply' is in context only
    affected_names = [s.qualified_name for s in snapshot.affected_symbols]
    assert "pkg.calc.add" in affected_names
    assert "pkg.calc.multiply" not in affected_names

    # Test file discovery
    assert any(p.name == "test_calc.py" for p in snapshot.existing_test_files)


def test_analysis_service_resilience_to_malformed_python_files(tmp_path: Path) -> None:
    """
    Verifies that AnalysisService catches SyntaxParsingError per file, logs it into
    snapshot.syntax_errors, and continues processing other valid files.
    """
    repo_dir = tmp_path / "syntax_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)

    src_dir = repo_dir / "src"
    src_dir.mkdir()

    valid_file = src_dir / "valid.py"
    valid_file.write_text("def valid_func() -> int:\n    return 42\n", encoding="utf-8")

    malformed_file = src_dir / "malformed.py"
    malformed_file.write_text("def broken_syntax(:\n", encoding="utf-8")

    repo.index.add(["src/valid.py", "src/malformed.py"])
    repo.index.commit("Initial commit with malformed file")

    service = AnalysisService()
    snapshot = service.analyze(repo_dir)

    # Malformed file error recorded in syntax_errors
    assert len(snapshot.syntax_errors) == 1
    assert "malformed.py" in snapshot.syntax_errors[0]

    # Valid file was processed successfully without halting
    assert snapshot.is_valid is True


def test_analysis_service_zero_target_code_execution(tmp_path: Path) -> None:
    """
    Verifies INV-01 and INV-02: Target code containing top-level runtime exceptions
    is statically analyzed without code execution on the host.
    """
    repo_dir = tmp_path / "poison_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)

    src_dir = repo_dir / "src"
    src_dir.mkdir()
    poison_file = src_dir / "poison.py"
    poison_file.write_text(
        "import sys\n"
        "raise RuntimeError('Target application code executed during AnalysisService.analyze()!')\n"
        "def safe_func():\n"
        "    return 1\n",
        encoding="utf-8",
    )

    repo.index.add(["src/poison.py"])
    repo.index.commit("Initial commit with poison file")

    service = AnalysisService()
    # Must complete without triggering RuntimeError
    snapshot = service.analyze(repo_dir)
    assert snapshot.is_valid is True
    assert len(snapshot.syntax_errors) == 0


def test_analysis_service_dependency_injection(sample_git_repo: Path) -> None:
    """
    Verifies that AnalysisService accepts mock/custom adapters via constructor injection.
    """
    custom_git = GitService(sample_git_repo)
    custom_analyzer = PythonASTAnalyzer(root_path=sample_git_repo)
    custom_discovery = TestDiscovery()

    service = AnalysisService(
        git_service=custom_git,
        analyzer=custom_analyzer,
        test_discovery=custom_discovery,
    )
    snapshot = service.analyze(sample_git_repo)
    assert snapshot.is_valid is True


def test_analysis_service_diff_added_untracked_python_files_parsed_and_populates_affected_symbols(
    sample_git_repo: Path,
) -> None:
    """
    Verifies that Python files represented by ADDED diff hunks (untracked in Git)
    are included in AST analysis and populate affected_symbols, while preserving
    strict Git semantics for snapshot.tracked_files (FR-02, FR-03, FR-04).
    """
    new_file = sample_git_repo / "src" / "pkg" / "new_feature.py"
    new_file.write_text(
        "def calculate_tax(amount: float) -> float:\n"
        "    return amount * 0.2\n",
        encoding="utf-8",
    )
    # File is NOT staged (git add) -> untracked in Git index

    service = AnalysisService()
    snapshot = service.analyze(sample_git_repo)

    # 1. Tracked files preserves strict git ls-files semantics
    assert Path("src/pkg/new_feature.py") not in snapshot.tracked_files

    # 2. Diff hunks contains the ADDED hunk
    added_hunks = [
        h for h in snapshot.diff_hunks
        if h.file_path == Path("src/pkg/new_feature.py") and h.change_type == ChangeType.ADDED
    ]
    assert len(added_hunks) == 1

    # 3. Affected symbols contains the callable from the untracked file
    affected_names = [s.qualified_name for s in snapshot.affected_symbols]
    assert "pkg.new_feature.calculate_tax" in affected_names


def test_end_to_end_analysis_to_execution_plan(sample_git_repo: Path) -> None:
    """
    End-to-end integration test:
    Real Git working tree change -> AnalysisService.analyze() -> TestDiscovery -> ExecutionPlanner.plan().
    Verifies pipeline integrity across Layers 1, 2, and 3 without mock fixtures.
    """
    calc_file = sample_git_repo / "src" / "pkg" / "calc.py"
    calc_file.write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b + 0\n"
        "\n"
        "def multiply(a: int, b: int) -> int:\n"
        "    return a * b * 1\n",
        encoding="utf-8",
    )

    # Ingest and analyze working tree
    service = AnalysisService()
    snapshot = service.analyze(sample_git_repo)

    # Plan execution using dynamic BaselineCoverageMap (pkg.calc.add covered, pkg.calc.multiply uncovered)
    add_sym = next(s for s in snapshot.affected_symbols if s.qualified_name == "pkg.calc.add")
    assert add_sym.body_start_line is not None
    baseline_cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/pkg/calc.py"),
                line_contexts=((add_sym.body_start_line, ("tests/test_calc.py::test_add|run",)),),
            ),
        ),
        exit_code=0,
    )
    planner = ExecutionPlanner()
    plan = planner.plan(snapshot, baseline_coverage=baseline_cov)

    # 1. Route verification: uncovered symbol triggers test generation
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION

    # 2. Affected symbols in snapshot: both modified callables detected
    affected_names = {s.qualified_name for s in snapshot.affected_symbols}
    assert "pkg.calc.add" in affected_names
    assert "pkg.calc.multiply" in affected_names

    # 3. Target symbols in plan: only uncovered symbol requiring synthesis
    target_names = [s.qualified_name for s in plan.target_symbols]
    assert "pkg.calc.multiply" in target_names
    assert "pkg.calc.add" not in target_names

    # 4. Existing tests to run: regression baseline for covered symbol
    existing_tests = [p.as_posix() for p in plan.existing_tests_to_run]
    assert any("test_calc.py" in p for p in existing_tests)

    # 5. Cryptographic decision hash verification
    expected_hash = compute_decision_hash(
        source_tree_hash=snapshot.source_tree_hash,
        route=plan.route,
        rationale=plan.rationale,
        target_symbols=plan.target_symbols,
        existing_tests_to_run=plan.existing_tests_to_run,
    )
    assert plan.decision_hash == expected_hash
    assert len(plan.decision_hash) == 64


def test_characterization_deleted_callable_produces_empty_affected_symbols(sample_git_repo: Path) -> None:
    """
    Verifies that deleting an unreferenced callable leaves affected_symbols empty,
    populates deleted_symbols via baseline AST reconciliation, and routes to ROUTE_NO_OP
    with explicit dead-code deletion rationale (Decision B).
    """
    calc_file = sample_git_repo / "src" / "pkg" / "calc.py"
    calc_file.write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )

    service = AnalysisService()
    snapshot = service.analyze(sample_git_repo)

    # Diff hunk records deletion lines
    assert len(snapshot.diff_hunks) == 1
    # Surviving AST has no multiply, so affected_symbols is empty
    assert len(snapshot.affected_symbols) == 0
    # Baseline AST reconciliation captures the deleted callable
    assert len(snapshot.deleted_symbols) == 1
    assert snapshot.deleted_symbols[0].qualified_name == "pkg.calc.multiply"

    planner = ExecutionPlanner()
    plan = planner.plan(snapshot)
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.rationale == "Python modifications contain no surviving affected callable symbols; 1 deleted symbol(s) have no associated tests (dead-code deletion)"


def test_analysis_service_reconciles_covered_deleted_callable_routes_to_docker(sample_git_repo: Path) -> None:
    """
    Verifies that deleting a callable that has positive static test associations
    populates deleted_symbols and routes to ROUTE_TO_DOCKER_EXECUTION with the
    associated test included in existing_tests_to_run (Decision B).
    """
    repo = Repo(sample_git_repo)
    # Add a test covering multiply to baseline
    test_file = sample_git_repo / "tests" / "test_calc.py"
    test_file.write_text(
        "from pkg.calc import add, multiply\n"
        "\n"
        "def test_add():\n"
        "    assert add(1, 2) == 3\n"
        "\n"
        "def test_multiply():\n"
        "    assert multiply(2, 3) == 6\n",
        encoding="utf-8",
    )
    repo.index.add(["tests/test_calc.py"])
    repo.index.commit("Add test for multiply")

    # Delete multiply from src/pkg/calc.py in working tree
    calc_file = sample_git_repo / "src" / "pkg" / "calc.py"
    calc_file.write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )

    service = AnalysisService()
    snapshot = service.analyze(sample_git_repo, base_commit=repo.head.commit.hexsha)

    assert len(snapshot.affected_symbols) == 0
    assert len(snapshot.deleted_symbols) == 1
    assert snapshot.deleted_symbols[0].qualified_name == "pkg.calc.multiply"

    mul_del = next(s for s in snapshot.deleted_symbols if s.qualified_name == "pkg.calc.multiply")
    assert mul_del.body_start_line is not None
    cov_del = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/pkg/calc.py"),
                line_contexts=((mul_del.body_start_line, ("tests/test_calc.py::test_multiply|run",)),),
            ),
        ),
        exit_code=0,
    )
    planner = ExecutionPlanner()
    plan = planner.plan(snapshot, baseline_coverage=cov_del)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert Path("tests/test_calc.py") in plan.existing_tests_to_run
    assert "regression execution for 1 deleted symbol(s)" in plan.rationale


def test_analysis_service_mixed_deleted_covered_and_surviving_uncovered(sample_git_repo: Path) -> None:
    """
    Verifies mixed changes: a deleted covered callable plus a surviving uncovered
    callable routes to ROUTE_TO_TEST_GENERATION. Target symbols strictly contain only
    the surviving uncovered callable (deleted symbols never leak into target_symbols),
    while the test for the deleted callable is included in existing_tests_to_run (Decision B).
    """
    repo = Repo(sample_git_repo)
    # Baseline commit has test covering multiply
    test_file = sample_git_repo / "tests" / "test_calc.py"
    test_file.write_text(
        "from pkg.calc import multiply\n"
        "\n"
        "def test_multiply():\n"
        "    assert multiply(2, 3) == 6\n",
        encoding="utf-8",
    )
    repo.index.add(["tests/test_calc.py"])
    repo.index.commit("Baseline covering multiply")

    # Working tree: delete multiply, add a new uncovered function power
    calc_file = sample_git_repo / "src" / "pkg" / "calc.py"
    calc_file.write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        "\n\n\n\n\n"
        "def power(base: int, exp: int) -> int:\n"
        "    return base ** exp\n",
        encoding="utf-8",
    )

    service = AnalysisService()
    snapshot = service.analyze(sample_git_repo, base_commit=repo.head.commit.hexsha)

    # power is affected surviving; multiply is deleted
    affected_names = [s.qualified_name for s in snapshot.affected_symbols]
    deleted_names = [s.qualified_name for s in snapshot.deleted_symbols]
    assert "pkg.calc.power" in affected_names
    assert "pkg.calc.multiply" in deleted_names

    mul_del = next(s for s in snapshot.deleted_symbols if s.qualified_name == "pkg.calc.multiply")
    assert mul_del.body_start_line is not None
    cov_mix = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/pkg/calc.py"),
                line_contexts=((mul_del.body_start_line, ("tests/test_calc.py::test_multiply|run",)),),
            ),
        ),
        exit_code=0,
    )
    planner = ExecutionPlanner()
    plan = planner.plan(snapshot, baseline_coverage=cov_mix)

    # Mixed routing: test generation required for power
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    target_names = [s.qualified_name for s in plan.target_symbols]
    assert "pkg.calc.power" in target_names
    # Invariant: deleted symbol must NEVER enter target_symbols
    assert "pkg.calc.multiply" not in target_names
    # Associated test for deleted symbol is preserved in regression tests
    assert Path("tests/test_calc.py") in plan.existing_tests_to_run
    assert "1 deleted symbol(s) included in regression tests" in plan.rationale



def test_analysis_service_diff_syntax_error_sets_is_valid_false(sample_git_repo: Path) -> None:
    """
    Verifies that a syntax error in a Python file touched by the working-tree diff
    is recorded in snapshot.syntax_errors and marks snapshot.is_valid = False (Decision A).
    """
    calc_file = sample_git_repo / "src" / "pkg" / "calc.py"
    calc_file.write_text("def broken_syntax(:\n", encoding="utf-8")

    service = AnalysisService()
    snapshot = service.analyze(sample_git_repo)

    # Syntax error recorded in snapshot.syntax_errors
    assert len(snapshot.syntax_errors) == 1
    assert "calc.py" in snapshot.syntax_errors[0]
    # No symbols extracted from malformed file
    assert len(snapshot.affected_symbols) == 0
    # A-07a: Malformed current file must NOT fabricate deleted_symbols
    assert snapshot.deleted_symbols == ()
    # Decision A: snapshot is marked invalid
    assert snapshot.is_valid is False


def test_analysis_service_syntax_error_outside_diff_preserves_is_valid_true(tmp_path: Path) -> None:
    """
    Verifies that syntax errors in Python files outside the working-tree diff
    are treated as non-blocking warnings: recorded in snapshot.syntax_errors,
    while snapshot.is_valid remains True (Decision A).
    """
    repo_dir = tmp_path / "syntax_warn_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)

    src_dir = repo_dir / "src"
    src_dir.mkdir()

    valid_file = src_dir / "valid.py"
    valid_file.write_text("def valid_func() -> int:\n    return 42\n", encoding="utf-8")

    malformed_file = src_dir / "malformed.py"
    malformed_file.write_text("def broken_syntax(:\n", encoding="utf-8")

    repo.index.add(["src/valid.py", "src/malformed.py"])
    repo.index.commit("Initial commit with valid and malformed files")

    # Modify ONLY valid.py in working tree
    valid_file.write_text("def valid_func() -> int:\n    return 100\n", encoding="utf-8")

    service = AnalysisService()
    snapshot = service.analyze(repo_dir)

    # 1. Non-blocking warning recorded for malformed.py
    assert len(snapshot.syntax_errors) == 1
    assert "malformed.py" in snapshot.syntax_errors[0]

    # 2. Diff touches ONLY valid.py
    assert len(snapshot.diff_hunks) == 1
    assert snapshot.diff_hunks[0].file_path == Path("src/valid.py")

    # 3. Affected symbols extracted from modified valid file
    affected_names = [s.qualified_name for s in snapshot.affected_symbols]
    assert any("valid_func" in name for name in affected_names)

    # 4. Decision A: syntax error outside diff does NOT invalidate snapshot
    assert snapshot.is_valid is True


def test_analysis_service_excludes_test_files_and_agentic_test_from_affected_symbols(
    sample_git_repo: Path,
) -> None:
    """
    Verifies that modifications to existing test files do NOT populate affected_symbols,
    and files inside .agentic_test directory are strictly excluded from diffs and symbols.
    """
    # 1. Modify an existing test file
    test_file = sample_git_repo / "tests" / "test_calc.py"
    test_file.write_text(
        "from pkg.calc import add\n\n"
        "def test_add():\n"
        "    assert add(1, 2) == 3\n\n"
        "def test_add_extended():\n"
        "    assert add(5, 5) == 10\n",
        encoding="utf-8",
    )

    # 2. Add an untracked agentic_test candidate run directory
    agentic_dir = sample_git_repo / ".agentic_test" / "runs" / "run-test123" / "candidates"
    agentic_dir.mkdir(parents=True)
    candidate_file = agentic_dir / "test_calc_candidate.py"
    candidate_file.write_text(
        "def test_candidate_func():\n    assert True\n",
        encoding="utf-8",
    )

    service = AnalysisService()
    snapshot = service.analyze(sample_git_repo)

    # Affected symbols must NOT contain test functions from test_calc or .agentic_test
    affected_names = [s.qualified_name for s in snapshot.affected_symbols]
    assert "test_calc.test_add_extended" not in affected_names
    assert not any("test_candidate_func" in name for name in affected_names)
    assert not any(".agentic_test" in name for name in affected_names)

    # Diff hunks must not contain .agentic_test
    diff_file_paths = [h.file_path.as_posix() for h in snapshot.diff_hunks]
    assert not any(".agentic_test" in p for p in diff_file_paths)


def test_modifying_test_function_without_deletion_is_absent_from_affected_and_deleted_symbols(
    sample_git_repo: Path,
) -> None:
    """
    Verifies that modifying an existing test function without deleting it preserves diff hunks,
    while strictly excluding the test function from both affected_symbols and deleted_symbols.
    Simultaneously verifies that genuine application code deletions in the same commit diff
    are still accurately captured in deleted_symbols.
    """
    # 1. Baseline repo has tests/test_calc.py with def test_add(): assert add(1, 2) == 3
    # Modify test_add in-place (do not delete the function)
    test_file = sample_git_repo / "tests" / "test_calc.py"
    test_file.write_text(
        "from pkg.calc import add\n\n"
        "def test_add():\n"
        "    assert add(1, 2) == 3\n"
        "    assert add(10, 20) == 30\n",
        encoding="utf-8",
    )

    # 2. Concurrently delete an actual application callable 'multiply' from src/pkg/calc.py
    calc_file = sample_git_repo / "src" / "pkg" / "calc.py"
    calc_file.write_text(
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n",
        encoding="utf-8",
    )

    service = AnalysisService()
    snapshot = service.analyze(sample_git_repo)

    # 3. Diff hunks must capture both changes
    hunk_files = {h.file_path.as_posix() for h in snapshot.diff_hunks}
    assert any("test_calc.py" in f for f in hunk_files)
    assert any("calc.py" in f for f in hunk_files)

    # 4. affected_symbols must NOT contain any test symbols
    affected_names = [s.qualified_name for s in snapshot.affected_symbols]
    assert not any("test" in name.lower() for name in affected_names)
    assert "pkg.calc.add" not in affected_names

    # 5. deleted_symbols must strictly exclude test_add, but accurately include pkg.calc.multiply
    deleted_names = [s.qualified_name for s in snapshot.deleted_symbols]
    assert not any("test" in name.lower() for name in deleted_names)
    assert "pkg.calc.multiply" in deleted_names


def test_analysis_service_populates_all_symbols(sample_git_repo: Path) -> None:
    """Verifies that AnalysisService populates all_symbols on RepositorySnapshot."""
    service = AnalysisService()
    snapshot = service.analyze(sample_git_repo)

    # Clean repo: zero diff hunks, zero affected symbols
    assert len(snapshot.diff_hunks) == 0
    assert len(snapshot.affected_symbols) == 0

    # all_symbols contains discovered application symbols
    all_names = {s.qualified_name for s in snapshot.all_symbols}
    assert "pkg.calc.add" in all_names
    assert "pkg.calc.multiply" in all_names


def test_analysis_service_exact_path_matching_untouched_root_utils_syntax_error(tmp_path: Path) -> None:
    """
    A-06b: A pre-existing syntax error in untouched root utils.py must NOT invalidate
    the snapshot when src/pkg/utils.py is modified (no suffix cross-matching).
    """
    repo_dir = tmp_path / "same_basename_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)

    nested_dir = repo_dir / "src" / "pkg"
    nested_dir.mkdir(parents=True)

    root_utils = repo_dir / "utils.py"
    root_utils.write_text("def broken_root(:\n", encoding="utf-8")

    nested_utils = nested_dir / "utils.py"
    nested_utils.write_text("def helper(x: int) -> int:\n    return x + 1\n", encoding="utf-8")

    repo.index.add(["utils.py", "src/pkg/utils.py"])
    repo.index.commit("Initial commit")

    # Modify ONLY src/pkg/utils.py
    nested_utils.write_text("def helper(x: int) -> int:\n    return x + 2\n", encoding="utf-8")

    snapshot = AnalysisService().analyze(repo_dir)
    assert snapshot.is_valid is True
    assert any("utils.py" in e for e in snapshot.syntax_errors)
    assert [s.qualified_name for s in snapshot.affected_symbols] == ["pkg.utils.helper"]


def test_analysis_service_reference_read_failure_reported_without_fake_deletion(tmp_path: Path) -> None:
    """
    A-07a: Reference-version read failure must be reported separately, must NOT fabricate
    deleted_symbols for the failing file, must invalidate the snapshot, and must preserve
    confirmed deletions from other valid files.
    """
    from unittest.mock import MagicMock
    from agentic_test.core.models import RepositoryValidationError

    repo_dir = tmp_path / "ref_read_fail_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)
    src_dir = repo_dir / "src" / "pkg"
    src_dir.mkdir(parents=True)

    file_ok = src_dir / "valid.py"
    file_ok.write_text("def keep() -> int:\n    return 1\n\ndef gone() -> int:\n    return 2\n", encoding="utf-8")
    file_bad = src_dir / "unreadable_ref.py"
    file_bad.write_text("def orig() -> int:\n    return 3\n", encoding="utf-8")
    repo.index.add(["src/pkg/valid.py", "src/pkg/unreadable_ref.py"])
    repo.index.commit("Baseline")

    file_ok.write_text("def keep() -> int:\n    return 1\n", encoding="utf-8")
    file_bad.write_text("def renamed() -> int:\n    return 4\n", encoding="utf-8")

    real_git = GitService(repo_dir)
    orig_get = real_git.get_file_content_at_commit

    def patched_get(commit_sha: str, rel_path: Path) -> str:
        if rel_path.as_posix() == "src/pkg/unreadable_ref.py":
            raise RepositoryValidationError("git show failed for reference blob")
        return orig_get(commit_sha, rel_path)

    wrapped_git = MagicMock(wraps=real_git)
    wrapped_git.get_file_content_at_commit.side_effect = patched_get

    snapshot = AnalysisService(git_service=wrapped_git).analyze(repo_dir)
    assert snapshot.is_valid is False
    assert any("unreadable_ref.py" in e and "[base:" in e for e in snapshot.syntax_errors)
    deleted_names = {s.qualified_name for s in snapshot.deleted_symbols}
    assert "pkg.valid.gone" in deleted_names
    assert not any("unreadable_ref" in name for name in deleted_names)


def test_analysis_service_reference_parse_failure_reported_without_fake_deletion(tmp_path: Path) -> None:
    """
    A-07a: Reference-version parse failure must be reported separately, must NOT fabricate
    deleted_symbols for that file, must invalidate the snapshot, and must preserve confirmed
    deletions from other valid files.
    """
    repo_dir = tmp_path / "ref_parse_fail_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)
    src_dir = repo_dir / "src" / "pkg"
    src_dir.mkdir(parents=True)

    file_ok = src_dir / "valid.py"
    file_ok.write_text("def keep() -> int:\n    return 1\n\ndef gone() -> int:\n    return 2\n", encoding="utf-8")
    file_bad = src_dir / "broken_ref.py"
    file_bad.write_text("def broken_in_base(:\n", encoding="utf-8")
    repo.index.add(["src/pkg/valid.py", "src/pkg/broken_ref.py"])
    repo.index.commit("Baseline with broken reference file")

    file_ok.write_text("def keep() -> int:\n    return 1\n", encoding="utf-8")
    file_bad.write_text("def fixed_now() -> int:\n    return 5\n", encoding="utf-8")

    snapshot = AnalysisService().analyze(repo_dir)
    assert snapshot.is_valid is False
    assert any("broken_ref.py" in e and "[base:" in e for e in snapshot.syntax_errors)
    deleted_names = {s.qualified_name for s in snapshot.deleted_symbols}
    assert "pkg.valid.gone" in deleted_names
    assert not any("broken_ref" in name for name in deleted_names)


def test_analysis_service_changed_test_file_syntax_error_invalidates_snapshot(sample_git_repo: Path) -> None:
    """A-18a: A parse failure in a changed test file invalidates the snapshot."""
    test_file = sample_git_repo / "tests" / "test_calc.py"
    test_file.write_text("def test_add(:\n    assert True\n", encoding="utf-8")

    snapshot = AnalysisService().analyze(sample_git_repo)
    assert snapshot.is_valid is False
    assert any("test_calc.py" in e for e in snapshot.syntax_errors)
    assert snapshot.affected_symbols == ()


def test_analysis_service_changed_conftest_syntax_error_invalidates_snapshot(sample_git_repo: Path) -> None:
    """A-18a: A parse failure in a changed conftest.py invalidates the snapshot without duplicate error."""
    conftest_file = sample_git_repo / "tests" / "conftest.py"
    conftest_file.write_text("import pytest\n@pytest.fixture\ndef broken(:\n", encoding="utf-8")

    snapshot = AnalysisService().analyze(sample_git_repo)
    assert snapshot.is_valid is False
    conftest_errors = [e for e in snapshot.syntax_errors if "conftest.py" in e]
    assert len(conftest_errors) == 1


def test_analysis_service_unchanged_test_file_syntax_error_stays_warning(sample_git_repo: Path) -> None:
    """A-18a: A parse failure in an unchanged test file records a warning without invalidating."""
    repo = Repo(sample_git_repo)
    legacy_test = sample_git_repo / "tests" / "test_legacy.py"
    legacy_test.write_text("def test_broken(:\n", encoding="utf-8")
    repo.index.add(["tests/test_legacy.py"])
    repo.index.commit("Add pre-existing broken test")

    # Modify ONLY src/pkg/calc.py (valid)
    calc_file = sample_git_repo / "src" / "pkg" / "calc.py"
    calc_file.write_text(
        "def add(a: int, b: int) -> int:\n    return a + b + 0\n\n"
        "def multiply(a: int, b: int) -> int:\n    return a * b\n",
        encoding="utf-8",
    )

    # Compare explicitly against HEAD so tests/test_legacy.py is unchanged (HEAD~1 default is A-01a)
    snapshot = AnalysisService().analyze(sample_git_repo, base_commit=repo.head.commit.hexsha)
    assert snapshot.is_valid is True
    assert any("test_legacy.py" in e for e in snapshot.syntax_errors)
    assert [s.qualified_name for s in snapshot.affected_symbols] == ["pkg.calc.add"]


def test_analysis_service_a18a_blocks_out_of_repo_test_read_and_checks_normal_changed_test(
    tmp_path: Path,
) -> None:
    """
    A-18a boundary safeguard: Out-of-repository test paths (traversal or symlink) are never
    read, while an ordinary changed test file is still statically syntax-checked.
    An in-scope changed test path that fails the boundary check invalidates the snapshot.
    """
    from unittest.mock import MagicMock
    from agentic_test.core.models import ChangeType, DiffHunk

    outside_secret = tmp_path / "outside_secret_test.py"
    outside_secret.write_text("raise RuntimeError('should never be read')\nINVALID(:syntax", encoding="utf-8")

    repo_dir = tmp_path / "boundary_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)
    tests_dir = repo_dir / "tests"
    tests_dir.mkdir()
    normal_test = tests_dir / "test_ok.py"
    normal_test.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    repo.index.add(["tests/test_ok.py"])
    repo.index.commit("Initial")

    # Ordinary changed test file with syntax error -> still checked and invalidates snapshot
    normal_test.write_text("def test_ok(:\n    assert True\n", encoding="utf-8")
    snap_normal = AnalysisService().analyze(repo_dir)
    assert snap_normal.is_valid is False
    assert any("test_ok.py" in e and "Syntax error" in e for e in snap_normal.syntax_errors)

    # Restore normal_test and test out-of-repo traversal path (deterministic on all OSes)
    normal_test.write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    traversal_rel = Path("../outside_secret_test.py")

    real_git = GitService(repo_dir)
    wrapped_git = MagicMock(wraps=real_git)
    wrapped_git.list_existing_test_files.return_value = [Path("tests/test_ok.py"), traversal_rel]
    wrapped_git.compute_diff.return_value = [
        DiffHunk(
            file_path=traversal_rel,
            old_start=0,
            old_lines=0,
            new_start=1,
            new_lines=1,
            change_type=ChangeType.ADDED,
            content="@@ -0,0 +1,1 @@\n+x\n",
        )
    ]

    snap_traversal = AnalysisService(git_service=wrapped_git).analyze(repo_dir)
    assert snap_traversal.is_valid is False
    assert any("outside permitted repository boundary" in e for e in snap_traversal.syntax_errors)
    assert not any("Syntax error" in e for e in snap_traversal.syntax_errors)

    # Also test real symlink escape when OS permits symlink creation
    link_path = tests_dir / "test_link_escape.py"
    symlink_created = False
    try:
        link_path.symlink_to(outside_secret)
        symlink_created = True
    except OSError:
        symlink_created = False

    if symlink_created:
        link_rel = Path("tests/test_link_escape.py")
        wrapped_git_sym = MagicMock(wraps=real_git)
        wrapped_git_sym.list_existing_test_files.return_value = [Path("tests/test_ok.py"), link_rel]
        wrapped_git_sym.compute_diff.return_value = [
            DiffHunk(
                file_path=link_rel,
                old_start=0,
                old_lines=0,
                new_start=1,
                new_lines=1,
                change_type=ChangeType.ADDED,
                content="@@ -0,0 +1,1 @@\n+x\n",
            )
        ]
        snap_sym = AnalysisService(git_service=wrapped_git_sym).analyze(repo_dir)
        assert snap_sym.is_valid is False
        assert any("outside permitted repository boundary" in e for e in snap_sym.syntax_errors)
        assert not any("Syntax error" in e for e in snap_sym.syntax_errors)


def test_analysis_service_modified_file_with_surviving_affected_symbol_and_ref_read_failure(
    tmp_path: Path,
) -> None:
    """
    A-07a / A-07b: Even when a MODIFIED file has a known surviving affected symbol,
    a reference-version read failure must record the cause, infer no deletion for that
    file, invalidate the snapshot, and preserve confirmed deletions from valid files.
    """
    from unittest.mock import MagicMock
    from agentic_test.core.models import RepositoryValidationError

    repo_dir = tmp_path / "mod_surviving_ref_read_fail"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)
    src_dir = repo_dir / "src" / "pkg"
    src_dir.mkdir(parents=True)

    file_valid = src_dir / "valid.py"
    file_valid.write_text("def keep() -> int:\n    return 1\n\ndef gone() -> int:\n    return 2\n", encoding="utf-8")
    file_mod = src_dir / "calc.py"
    file_mod.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    repo.index.add(["src/pkg/valid.py", "src/pkg/calc.py"])
    repo.index.commit("Baseline")

    file_valid.write_text("def keep() -> int:\n    return 1\n", encoding="utf-8")
    file_mod.write_text("def add(a: int, b: int) -> int:\n    return a + b + 1\n", encoding="utf-8")

    real_git = GitService(repo_dir)
    orig_get = real_git.get_file_content_at_commit

    def patched_get(commit_sha: str, rel_path: Path) -> str:
        if rel_path.as_posix() == "src/pkg/calc.py":
            raise RepositoryValidationError("git show failed for modified calc.py")
        return orig_get(commit_sha, rel_path)

    wrapped_git = MagicMock(wraps=real_git)
    wrapped_git.get_file_content_at_commit.side_effect = patched_get

    snapshot = AnalysisService(git_service=wrapped_git).analyze(repo_dir)
    assert snapshot.is_valid is False
    assert [s.qualified_name for s in snapshot.affected_symbols] == ["pkg.calc.add"]
    assert any("calc.py" in e and "[base:" in e for e in snapshot.syntax_errors)
    deleted_names = {s.qualified_name for s in snapshot.deleted_symbols}
    assert "pkg.valid.gone" in deleted_names
    assert not any("calc" in name for name in deleted_names)


def test_analysis_service_modified_file_with_surviving_affected_symbol_and_ref_parse_failure(
    tmp_path: Path,
) -> None:
    """
    A-07a / A-07b: Even when a MODIFIED file has a known surviving affected symbol,
    a reference-version parse failure must record the cause, infer no deletion for that
    file, invalidate the snapshot, and preserve confirmed deletions from valid files.
    """
    repo_dir = tmp_path / "mod_surviving_ref_parse_fail"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)
    src_dir = repo_dir / "src" / "pkg"
    src_dir.mkdir(parents=True)

    file_valid = src_dir / "valid.py"
    file_valid.write_text("def keep() -> int:\n    return 1\n\ndef gone() -> int:\n    return 2\n", encoding="utf-8")
    file_mod = src_dir / "calc.py"
    file_mod.write_text("def broken_in_base(:\n", encoding="utf-8")
    repo.index.add(["src/pkg/valid.py", "src/pkg/calc.py"])
    repo.index.commit("Baseline with broken calc.py")

    file_valid.write_text("def keep() -> int:\n    return 1\n", encoding="utf-8")
    file_mod.write_text("def add(a: int, b: int) -> int:\n    return a + b + 1\n", encoding="utf-8")

    snapshot = AnalysisService().analyze(repo_dir)
    assert snapshot.is_valid is False
    assert [s.qualified_name for s in snapshot.affected_symbols] == ["pkg.calc.add"]
    assert any("calc.py" in e and "[base:" in e for e in snapshot.syntax_errors)
    deleted_names = {s.qualified_name for s in snapshot.deleted_symbols}
    assert "pkg.valid.gone" in deleted_names
    assert not any("calc" in name for name in deleted_names)


def test_analysis_service_a18a_blocks_traversal_conftest_read(tmp_path: Path) -> None:
    """
    A-18a conftest.py boundary safeguard: A changed conftest.py traversal path outside
    the repository boundary entering via analyzable_files must not be read, must record
    the refusal reason, must infer no deletion, and must invalidate the snapshot.
    """
    from unittest.mock import MagicMock
    from agentic_test.core.models import ChangeType, DiffHunk

    outside_conftest = tmp_path / "conftest.py"
    outside_conftest.write_text("INVALID(:syntax\n", encoding="utf-8")

    repo_dir = tmp_path / "conftest_traversal_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)
    tests_dir = repo_dir / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    repo.index.add(["tests/test_ok.py"])
    repo.index.commit("Initial")

    traversal_rel = Path("../conftest.py")
    real_git = GitService(repo_dir)
    wrapped_git = MagicMock(wraps=real_git)
    wrapped_git.compute_diff.return_value = [
        DiffHunk(
            file_path=traversal_rel,
            old_start=0,
            old_lines=0,
            new_start=1,
            new_lines=1,
            change_type=ChangeType.ADDED,
            content="@@ -0,0 +1,1 @@\n+x\n",
        )
    ]

    snap_traversal = AnalysisService(git_service=wrapped_git).analyze(repo_dir)
    assert snap_traversal.is_valid is False
    assert snap_traversal.deleted_symbols == ()
    assert any(
        "conftest.py" in e and "outside permitted repository boundary" in e
        for e in snap_traversal.syntax_errors
    )
    assert not any("Syntax error" in e for e in snap_traversal.syntax_errors)


def test_analysis_service_a18a_blocks_symlink_conftest_read(tmp_path: Path) -> None:
    """
    A-18a conftest.py boundary safeguard: A changed symlinked conftest.py pointing outside
    the repository boundary entering via analyzable_files must not be read, must record
    the refusal reason, must infer no deletion, and must invalidate the snapshot.
    """
    from unittest.mock import MagicMock
    from agentic_test.core.models import ChangeType, DiffHunk

    outside_conftest = tmp_path / "conftest.py"
    outside_conftest.write_text("INVALID(:syntax\n", encoding="utf-8")

    repo_dir = tmp_path / "conftest_symlink_repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)
    tests_dir = repo_dir / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    repo.index.add(["tests/test_ok.py"])
    repo.index.commit("Initial")

    link_path = tests_dir / "conftest.py"
    try:
        link_path.symlink_to(outside_conftest)
    except OSError:
        pytest.skip("OS does not permit creating symlinks in this environment")

    real_git = GitService(repo_dir)
    link_rel = Path("tests/conftest.py")
    wrapped_git_sym = MagicMock(wraps=real_git)
    wrapped_git_sym.compute_diff.return_value = [
        DiffHunk(
            file_path=link_rel,
            old_start=0,
            old_lines=0,
            new_start=1,
            new_lines=1,
            change_type=ChangeType.ADDED,
            content="@@ -0,0 +1,1 @@\n+x\n",
        )
    ]
    snap_sym = AnalysisService(git_service=wrapped_git_sym).analyze(repo_dir)
    assert snap_sym.is_valid is False
    assert snap_sym.deleted_symbols == ()
    assert any(
        "tests" in e and "conftest.py" in e and "outside permitted repository boundary" in e
        for e in snap_sym.syntax_errors
    )
    assert not any("Syntax error" in e for e in snap_sym.syntax_errors)



