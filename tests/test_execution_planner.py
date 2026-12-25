"""
Unit and integration tests for ExecutionPlanner and routing precedence rules.
Stage 1 Table 4.1, Stage 2 Section 4.3.1.2, Stage 3 Section 4.4.4.2.
Verifies FR-05, FR-06, NFR-02, NFR-06, INV-01, INV-02, and INV-03.
"""

import ast
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Sequence, Tuple
import pytest

from dataclasses import dataclass
from enum import Enum

from agentic_test.core.models import (
    BaselineCoverageMap,
    ChangeType,
    SymbolCoverageContexts,
    DiffHunk,
    ExecutionPlan,
    RepositorySnapshot,
    SymbolContract,
    SymbolType,
    TestFileImports,
    WorkflowRoute,
)
from agentic_test.planning.planner import ExecutionPlanner
from agentic_test.planning.rules import (
    compute_decision_hash,
    evaluate_bootstrap_rules,
    order_symbols_structurally,
)


class AssociationClassification(str, Enum):
    STATICALLY_ASSOCIATED = "STATICALLY_ASSOCIATED"
    UNKNOWN = "UNKNOWN"
    UNSUPPORTED = "UNSUPPORTED"


class EvidenceKind(str, Enum):
    DIRECT_CALL = "DIRECT_CALL"
    EXTERNAL_FIXTURE = "EXTERNAL_FIXTURE"
    EXPLICIT_MOCK_DISQUALIFIED = "EXPLICIT_MOCK_DISQUALIFIED"


@dataclass(frozen=True)
class StaticAssociation:
    target_symbol: str
    test_file_path: Path
    classification: AssociationClassification
    evidence_kind: EvidenceKind
    reason: str
    test_case_name: Optional[str] = None
    call_line_number: Optional[int] = None
    is_path_mirrored: bool = False
    is_name_correlated: bool = False




def _baseline_cov_from_associations(
    snapshot: RepositorySnapshot,
    associations: Sequence[StaticAssociation],
) -> BaselineCoverageMap:
    """Converts legacy StaticAssociation test fixtures into dynamic |run BaselineCoverageMap (A-11c)."""
    all_syms = {
        s.qualified_name: s
        for s in (*snapshot.all_symbols, *snapshot.affected_symbols, *snapshot.deleted_symbols)
    }
    by_file: dict[Path, dict[int, list[str]]] = {}
    for assoc in associations:
        if assoc.classification != AssociationClassification.STATICALLY_ASSOCIATED:
            continue
        sym = all_syms.get(assoc.target_symbol)
        if sym is None:
            continue
        body_line = sym.body_start_line if sym.body_start_line is not None else sym.line_range[0] + 1
        rel_test = assoc.test_file_path.as_posix()
        by_file.setdefault(sym.file_path, {}).setdefault(body_line, []).append(
            f"{rel_test}::test_{sym.qualified_name.split('.')[-1]}|run"
        )
    entries = tuple(
        SymbolCoverageContexts(
            file_path=fp,
            line_contexts=tuple((ln, tuple(sorted(set(ctxs)))) for ln, ctxs in sorted(lmap.items())),
        )
        for fp, lmap in sorted(by_file.items(), key=lambda kv: kv[0].as_posix())
    )
    return BaselineCoverageMap(files=entries, exit_code=0)


def _with_body_lines(syms: Tuple[SymbolContract, ...]) -> Tuple[SymbolContract, ...]:
    return tuple(
        s if s.body_start_line is not None else s.model_copy(update={"body_start_line": s.line_range[0] + 1})
        for s in syms
    )


def _make_diff_hunk(
    file_path: Path,
    old_start: int = 1,
    old_lines: int = 1,
    new_start: int = 1,
    new_lines: int = 1,
    change_type: ChangeType = ChangeType.MODIFIED,
    content: str = "@@ -1,1 +1,1 @@\n+sample change\n",
) -> DiffHunk:
    """Helper to create a validated DiffHunk."""
    return DiffHunk(
        file_path=file_path,
        old_start=old_start,
        old_lines=old_lines,
        new_start=new_start,
        new_lines=new_lines,
        content=content,
        change_type=change_type,
    )


def _make_snapshot(
    repo_path: Path,
    diff_hunks: Tuple[DiffHunk, ...] = (),
    affected_symbols: Tuple[SymbolContract, ...] = (),
    existing_test_files: Tuple[Path, ...] = (),
    source_tree_hash: str = "a" * 64,
    deleted_symbols: Tuple[SymbolContract, ...] = (),
    all_symbols: Tuple[SymbolContract, ...] = (),
    test_imports: Tuple[TestFileImports, ...] = (),
) -> RepositorySnapshot:
    """Helper to create a validated RepositorySnapshot."""
    for tf in existing_test_files:
        if not tf.is_absolute():
            candidate = repo_path / tf
            if not candidate.exists() and not candidate.is_symlink():
                candidate.parent.mkdir(parents=True, exist_ok=True)
                candidate.write_text("", encoding="utf-8")
    return RepositorySnapshot(
        repo_path=repo_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        tracked_files=(),
        existing_test_files=existing_test_files,
        source_tree_hash=source_tree_hash,
        is_valid=True,
        created_at=datetime.now(timezone.utc),
        diff_hunks=diff_hunks,
        affected_symbols=affected_symbols,
        deleted_symbols=deleted_symbols,
        syntax_errors=(),
        all_symbols=all_symbols,
        test_imports=test_imports,
    )


# ---------------------------------------------------------------------------
# Rule P1: Clean Working Tree
# ---------------------------------------------------------------------------


def test_rule_p1_clean_working_tree_selects_route_no_op(tmp_path: Path) -> None:
    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(),
        affected_symbols=(),
        existing_test_files=(Path("tests/test_foo.py"),),
    )
    planner = ExecutionPlanner()
    plan = planner.plan(snapshot)

    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert "Clean working tree" in plan.rationale
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == ()
    assert len(plan.decision_hash) == 64


# ---------------------------------------------------------------------------
# Rule P2: Non-Code Modifications Only
# ---------------------------------------------------------------------------


def test_rule_p2_non_code_modifications_selects_route_no_op(tmp_path: Path) -> None:
    diff_md = _make_diff_hunk(file_path=Path("README.md"))
    diff_yaml = _make_diff_hunk(file_path=Path("config.yaml"))

    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(diff_md, diff_yaml),
        affected_symbols=(),
        existing_test_files=(Path("tests/test_foo.py"),),
    )
    planner = ExecutionPlanner()
    plan = planner.plan(snapshot)

    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert "Non-code modifications only" in plan.rationale
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == ()


# ---------------------------------------------------------------------------
# Decision 1: Python Modifications with Zero Affected Callable Symbols
# ---------------------------------------------------------------------------


def test_decision_1_python_modifications_zero_affected_symbols_selects_route_no_op(
    tmp_path: Path,
) -> None:
    # A diff touching a Python file (e.g. comment/whitespace edit), but zero affected symbols
    diff_py = _make_diff_hunk(file_path=Path("src/calc.py"))
    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(diff_py,),
        affected_symbols=(),  # Zero callable symbols affected
        existing_test_files=(Path("tests/test_calc.py"),),
    )
    planner = ExecutionPlanner()
    plan = planner.plan(snapshot)

    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.rationale == "Python modifications contain no affected callable symbols"
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == ()


# ---------------------------------------------------------------------------
# Rule P3: All Affected Symbols Covered by Existing Tests
# ---------------------------------------------------------------------------


def test_rule_p3_all_affected_symbols_covered_selects_docker_execution(tmp_path: Path) -> None:
    sym1 = SymbolContract(
        qualified_name="calc.add",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(1, 5),
        body_start_line=2,
        signature="def add(a, b)",
        is_affected=True,
    )
    sym2 = SymbolContract(
        qualified_name="calc.sub",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(6, 10),
        body_start_line=7,
        signature="def sub(a, b)",
        is_affected=True,
    )
    diff = _make_diff_hunk(file_path=Path("src/calc.py"), old_lines=10, new_lines=10)

    test_file = Path("tests/test_calc.py")
    assoc1 = StaticAssociation(
        target_symbol="calc.add",
        test_file_path=test_file,
        classification=AssociationClassification.STATICALLY_ASSOCIATED,
        evidence_kind=EvidenceKind.DIRECT_CALL,
        reason="Direct call",
    )
    assoc2 = StaticAssociation(
        target_symbol="calc.sub",
        test_file_path=test_file,
        classification=AssociationClassification.STATICALLY_ASSOCIATED,
        evidence_kind=EvidenceKind.DIRECT_CALL,
        reason="Direct call",
    )

    _cov_assocs = [assoc1, assoc2]
    planner = ExecutionPlanner()

    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(diff,),
        affected_symbols=(sym1, sym2),
        existing_test_files=(test_file,),
    )
    plan = planner.plan(snapshot, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert "All 2 affected symbols possess positive static test associations" in plan.rationale
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (test_file,)


# ---------------------------------------------------------------------------
# Rule P4: Uncovered Affected Symbols Detected
# ---------------------------------------------------------------------------


def test_rule_p4_all_uncovered_symbols_selects_test_generation(tmp_path: Path) -> None:
    sym = SymbolContract(
        qualified_name="core.process",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/core.py"),
        line_range=(10, 20),
        body_start_line=11,
        signature="def process()",
        is_affected=True,
    )
    diff = _make_diff_hunk(file_path=Path("src/core.py"), old_start=10, new_start=10)

    # Empty mock discovery: no associations exist
    _cov_assocs: list[StaticAssociation] = []
    planner = ExecutionPlanner()

    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(diff,),
        affected_symbols=(sym,),
        existing_test_files=(Path("tests/test_other.py"),),
    )
    plan = planner.plan(snapshot, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))

    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert "Uncovered affected symbols detected" in plan.rationale
    assert plan.target_symbols == (sym,)
    assert plan.existing_tests_to_run == ()


def test_rule_p4_mixed_covered_and_uncovered_symbols_selects_test_generation(
    tmp_path: Path,
) -> None:
    sym_covered = SymbolContract(
        qualified_name="calc.add",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(1, 5),
        body_start_line=2,
        signature="def add(a, b)",
        is_affected=True,
    )
    sym_uncovered = SymbolContract(
        qualified_name="calc.mul",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(10, 15),
        body_start_line=11,
        signature="def mul(a, b)",
        is_affected=True,
    )
    diff = _make_diff_hunk(file_path=Path("src/calc.py"), old_lines=15, new_lines=15)

    test_file_add = Path("tests/test_add.py")
    assoc_add = StaticAssociation(
        target_symbol="calc.add",
        test_file_path=test_file_add,
        classification=AssociationClassification.STATICALLY_ASSOCIATED,
        evidence_kind=EvidenceKind.DIRECT_CALL,
        reason="Direct call",
    )

    _cov_assocs = [assoc_add]
    planner = ExecutionPlanner()

    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(diff,),
        affected_symbols=(sym_covered, sym_uncovered),
        existing_test_files=(test_file_add,),
    )
    plan = planner.plan(snapshot, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))

    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    # target_symbols must contain ONLY the uncovered symbol
    assert plan.target_symbols == (sym_uncovered,)
    # existing_tests_to_run must contain the covered symbol's test as a regression baseline
    assert plan.existing_tests_to_run == (test_file_add,)


# ---------------------------------------------------------------------------
# Safety Rules: UNKNOWN and UNSUPPORTED are NEVER Positive Evidence
# ---------------------------------------------------------------------------


def test_safety_unknown_association_treated_as_uncovered(tmp_path: Path) -> None:
    sym = SymbolContract(
        qualified_name="db.query",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/db.py"),
        line_range=(1, 10),
        body_start_line=2,
        signature="def query()",
        is_affected=True,
    )
    diff = _make_diff_hunk(file_path=Path("src/db.py"))

    test_file = Path("tests/test_db.py")
    assoc_unknown = StaticAssociation(
        target_symbol="db.query",
        test_file_path=test_file,
        classification=AssociationClassification.UNKNOWN,
        evidence_kind=EvidenceKind.EXTERNAL_FIXTURE,
        reason="Ambiguous fixture parameter",
    )

    _cov_assocs = [assoc_unknown]
    planner = ExecutionPlanner()

    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(diff,),
        affected_symbols=(sym,),
        existing_test_files=(test_file,),
    )
    plan = planner.plan(snapshot, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))

    # UNKNOWN must NOT satisfy Rule P3; must fall through to P4
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (sym,)
    assert plan.existing_tests_to_run == ()


def test_safety_unsupported_mock_treated_as_uncovered(tmp_path: Path) -> None:
    sym = SymbolContract(
        qualified_name="net.fetch",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/net.py"),
        line_range=(1, 10),
        body_start_line=2,
        signature="def fetch()",
        is_affected=True,
    )
    diff = _make_diff_hunk(file_path=Path("src/net.py"))

    test_file = Path("tests/test_net.py")
    assoc_unsupported = StaticAssociation(
        target_symbol="net.fetch",
        test_file_path=test_file,
        classification=AssociationClassification.UNSUPPORTED,
        evidence_kind=EvidenceKind.EXPLICIT_MOCK_DISQUALIFIED,
        reason="Mock detected via patch",
    )

    _cov_assocs = [assoc_unsupported]
    planner = ExecutionPlanner()

    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(diff,),
        affected_symbols=(sym,),
        existing_test_files=(test_file,),
    )
    plan = planner.plan(snapshot, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))

    # UNSUPPORTED must NOT satisfy Rule P3; must fall through to P4
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (sym,)
    assert plan.existing_tests_to_run == ()


# ---------------------------------------------------------------------------
# Decision 2 Option A: Targeted Regression Existing Tests
# ---------------------------------------------------------------------------


def test_decision_2_targeted_regression_excludes_unrelated_tests(tmp_path: Path) -> None:
    sym = SymbolContract(
        qualified_name="auth.login",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/auth.py"),
        line_range=(1, 10),
        body_start_line=2,
        signature="def login()",
        is_affected=True,
    )
    diff = _make_diff_hunk(file_path=Path("src/auth.py"))

    test_auth = Path("tests/test_auth.py")
    test_unrelated = Path("tests/test_unrelated.py")

    assoc = StaticAssociation(
        target_symbol="auth.login",
        test_file_path=test_auth,
        classification=AssociationClassification.STATICALLY_ASSOCIATED,
        evidence_kind=EvidenceKind.DIRECT_CALL,
        reason="Direct call",
    )

    _cov_assocs = [assoc]
    planner = ExecutionPlanner()

    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(diff,),
        affected_symbols=(sym,),
        existing_test_files=(test_auth, test_unrelated),
    )
    plan = planner.plan(snapshot, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    # Targeted regression: contains ONLY test_auth, NOT test_unrelated
    assert plan.existing_tests_to_run == (test_auth,)


# ---------------------------------------------------------------------------
# Deterministic Structural Fallback Symbol Ordering
# ---------------------------------------------------------------------------


def test_deterministic_structural_ordering() -> None:
    sym_method = SymbolContract(
        qualified_name="srv.Service.start",
        symbol_type=SymbolType.METHOD,
        file_path=Path("src/srv.py"),
        line_range=(20, 30),
        body_start_line=21,
        signature="def start(self)",
    )
    sym_class = SymbolContract(
        qualified_name="srv.Service",
        symbol_type=SymbolType.CLASS,
        file_path=Path("src/srv.py"),
        line_range=(10, 40),
        body_start_line=11,
        signature="class Service",
    )
    sym_func2 = SymbolContract(
        qualified_name="srv.zeta_func",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/srv.py"),
        line_range=(50, 60),
        body_start_line=51,
        signature="def zeta_func()",
    )
    sym_func1 = SymbolContract(
        qualified_name="srv.alpha_func",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/srv.py"),
        line_range=(5, 9),
        body_start_line=6,
        signature="def alpha_func()",
    )

    # Intentionally scrambled input order
    scrambled = [sym_method, sym_class, sym_func2, sym_func1]
    ordered = order_symbols_structurally(scrambled)

    # Functions (priority 0) first: sorted by line range / name
    assert ordered[0].qualified_name == "srv.alpha_func"
    assert ordered[1].qualified_name == "srv.zeta_func"
    # Classes (priority 1) next
    assert ordered[2].qualified_name == "srv.Service"
    # Methods (priority 2) last
    assert ordered[3].qualified_name == "srv.Service.start"


# ---------------------------------------------------------------------------
# Decision Hash Determinism, Path Normalization, and Variance
# ---------------------------------------------------------------------------


def test_decision_hash_determinism_and_posix_normalization() -> None:
    sym = SymbolContract(
        qualified_name="calc.add",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(1, 5),
        body_start_line=2,
        signature="def add(a, b)",
    )
    h1 = compute_decision_hash(
        source_tree_hash="abcdef" * 10 + "1234",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="Test generation required",
        target_symbols=[sym],
        existing_tests_to_run=[Path("tests/test_a.py"), Path("tests/test_b.py")],
    )

    # Calling again with identical logical inputs and Windows backslashes produces identical hash
    h2 = compute_decision_hash(
        source_tree_hash="ABCDEF" * 10 + "1234",  # Uppercase source tree hash normalized to lowercase
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="Test generation required",
        target_symbols=[sym],
        existing_tests_to_run=[Path("tests\\test_b.py"), Path("tests\\test_a.py")],  # Different order and separators
    )

    assert h1 == h2
    assert len(h1) == 64


def test_decision_hash_variance_on_input_changes() -> None:
    sym = SymbolContract(
        qualified_name="calc.add",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(1, 5),
        body_start_line=2,
        signature="def add(a, b)",
    )
    h_base = compute_decision_hash(
        source_tree_hash="0" * 64,
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="Rationale A",
        target_symbols=[sym],
        existing_tests_to_run=[Path("tests/test_a.py")],
    )

    # Different route
    h_diff_route = compute_decision_hash(
        source_tree_hash="0" * 64,
        route=WorkflowRoute.ROUTE_NO_OP,
        rationale="Rationale A",
        target_symbols=[sym],
        existing_tests_to_run=[Path("tests/test_a.py")],
    )
    assert h_base != h_diff_route

    # Different target symbols
    h_diff_sym = compute_decision_hash(
        source_tree_hash="0" * 64,
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        rationale="Rationale A",
        target_symbols=[],
        existing_tests_to_run=[Path("tests/test_a.py")],
    )
    assert h_base != h_diff_sym


# ---------------------------------------------------------------------------
# Invariant INV-03: Zero LLM or Network Imports
# ---------------------------------------------------------------------------


def test_zero_llm_imports_enforces_inv_03() -> None:
    """Verifies statically that agentic_test.planning imports zero LLM or network modules."""
    planning_dir = Path(__file__).parent.parent / "src" / "agentic_test" / "planning"
    disallowed_modules = {
        "openai",
        "anthropic",
        "litellm",
        "google",
        "requests",
        "urllib",
        "http",
        "socket",
        "langchain",
        "langgraph",
    }

    for py_file in planning_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod not in disallowed_modules, (
                        f"Disallowed import '{alias.name}' found in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    root_mod = node.module.split(".")[0]
                    assert root_mod not in disallowed_modules, (
                        f"Disallowed import from '{node.module}' found in {py_file}"
                    )


# ---------------------------------------------------------------------------
# Invariant INV-01, INV-02: Zero Target-Code Execution
# ---------------------------------------------------------------------------


def test_zero_target_code_execution_during_planning(tmp_path: Path) -> None:
    """
    Verifies that ExecutionPlanner.plan() operates purely statically on
    structural metadata and does NOT execute target code on the host.
    """
    # Create test file containing explosive code
    explosive_test = tmp_path / "test_explosive.py"
    explosive_test.write_text(
        "raise RuntimeError('Target application code executed on host during planning!')\n"
        "from safe_mod import safe_func\n"
        "def test_safe():\n"
        "    safe_func()\n",
        encoding="utf-8",
    )

    sym = SymbolContract(
        qualified_name="safe_mod.safe_func",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("safe_mod.py"),
        line_range=(1, 5),
        signature="def safe_func()",
        is_affected=True,
        body_start_line=2,
    )
    diff = _make_diff_hunk(
        file_path=Path("safe_mod.py"),
        old_start=1,
        old_lines=5,
        new_start=1,
        new_lines=5,
        change_type=ChangeType.MODIFIED,
    )

    planner = ExecutionPlanner()

    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(diff,),
        affected_symbols=(sym,),
        existing_test_files=(explosive_test,),
    )

    baseline_cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("safe_mod.py"),
                line_contexts=((2, (f"{explosive_test.as_posix()}::test_safe|run",)),),
            ),
        ),
        exit_code=0,
    )

    # Pure in-memory planning must NOT execute top-level raise RuntimeError
    plan = planner.plan(snapshot, baseline_coverage=baseline_cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (explosive_test,)


# ---------------------------------------------------------------------------
# Immutability and State Invariants (NFR-06)
# ---------------------------------------------------------------------------


def test_execution_plan_immutability(tmp_path: Path) -> None:
    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(),
        affected_symbols=(),
    )
    planner = ExecutionPlanner()
    plan = planner.plan(snapshot)

    # ExecutionPlan is frozen
    with pytest.raises(Exception):
        setattr(plan, "route", WorkflowRoute.ROUTE_TO_TEST_GENERATION)

    # Collections are immutable tuples
    assert isinstance(plan.target_symbols, tuple)
    assert isinstance(plan.existing_tests_to_run, tuple)


def test_rule_p2_dotfile_modifications_and_symbol_type_module(tmp_path: Path) -> None:
    from agentic_test.planning.rules import are_all_hunks_non_code, is_non_code_hunk

    assert are_all_hunks_non_code([]) is False

    hunk_dotfile = _make_diff_hunk(file_path=Path(".gitignore"))
    assert is_non_code_hunk(hunk_dotfile) is True

    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(hunk_dotfile,),
        affected_symbols=(),
    )
    planner = ExecutionPlanner()
    plan = planner.plan(snapshot)
    assert plan.route == WorkflowRoute.ROUTE_NO_OP

    # SymbolType.MODULE ordering
    sym_mod = SymbolContract(
        qualified_name="srv",
        symbol_type=SymbolType.MODULE,
        file_path=Path("src/srv.py"),
        line_range=(1, 100),
        body_start_line=2,
        signature="module srv",
    )
    sym_fn = SymbolContract(
        qualified_name="srv.func",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/srv.py"),
        line_range=(10, 20),
        body_start_line=11,
        signature="def func()",
    )
    ordered = order_symbols_structurally([sym_mod, sym_fn])
    assert ordered[0].qualified_name == "srv.func"
    assert ordered[1].qualified_name == "srv"


# ---------------------------------------------------------------------------
# Decision B: Deleted Callable Handling & Precedence Tests
# ---------------------------------------------------------------------------


def test_planner_routes_covered_deleted_callable_to_docker_execution(tmp_path: Path) -> None:
    """
    Verifies that a deleted callable with a positive static test association
    routes to ROUTE_TO_DOCKER_EXECUTION with empty target_symbols, test file in
    existing_tests_to_run, and explicit regression rationale (Decision B).
    """
    sym_deleted = SymbolContract(
        qualified_name="calc.mul",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(10, 15),
        body_start_line=11,
        signature="def mul(a, b)",
        is_affected=True,
    )
    diff = _make_diff_hunk(file_path=Path("src/calc.py"), old_lines=5, new_lines=0)
    test_file_mul = Path("tests/test_mul.py")

    assoc_mul = StaticAssociation(
        target_symbol="calc.mul",
        test_file_path=test_file_mul,
        classification=AssociationClassification.STATICALLY_ASSOCIATED,
        evidence_kind=EvidenceKind.DIRECT_CALL,
        reason="Direct call to deleted mul",
    )

    _cov_assocs = [assoc_mul]
    planner = ExecutionPlanner()

    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(diff,),
        affected_symbols=(),
        deleted_symbols=(sym_deleted,),
        existing_test_files=(test_file_mul,),
        test_imports=(TestFileImports(test_file=test_file_mul, imported_targets=("calc.mul",)),),
    )
    plan = planner.plan(snapshot, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (test_file_mul,)
    assert plan.rationale == "Deleted callables detected with positive static test associations: regression execution for 1 deleted symbol(s)"


def test_planner_mixed_deleted_covered_and_surviving_uncovered_symbols(tmp_path: Path) -> None:
    """
    Verifies mixed changes: surviving uncovered callable triggers ROUTE_TO_TEST_GENERATION.
    Target symbols contains ONLY the surviving uncovered callable (deleted symbols are strictly excluded),
    and the regression test for the covered deleted callable is retained in existing_tests_to_run (Decision B).
    """
    sym_uncovered = SymbolContract(
        qualified_name="calc.power",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(20, 25),
        body_start_line=21,
        signature="def power(b, e)",
        is_affected=True,
    )
    sym_deleted = SymbolContract(
        qualified_name="calc.mul",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(10, 15),
        body_start_line=11,
        signature="def mul(a, b)",
        is_affected=True,
    )
    diff = _make_diff_hunk(file_path=Path("src/calc.py"), old_lines=5, new_lines=5)
    test_file_mul = Path("tests/test_mul.py")

    assoc_mul = StaticAssociation(
        target_symbol="calc.mul",
        test_file_path=test_file_mul,
        classification=AssociationClassification.STATICALLY_ASSOCIATED,
        evidence_kind=EvidenceKind.DIRECT_CALL,
        reason="Direct call to mul",
    )

    _cov_assocs = [assoc_mul]
    planner = ExecutionPlanner()

    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(diff,),
        affected_symbols=(sym_uncovered,),
        deleted_symbols=(sym_deleted,),
        existing_test_files=(test_file_mul,),
        test_imports=(TestFileImports(test_file=test_file_mul, imported_targets=("calc.mul",)),),
    )
    plan = planner.plan(snapshot, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))

    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (sym_uncovered,)
    assert sym_deleted not in plan.target_symbols
    assert plan.existing_tests_to_run == (test_file_mul,)
    assert "Uncovered affected symbols detected: test generation required for 1 of 1 symbols; 1 deleted symbol(s) included in regression tests" in plan.rationale


def test_planner_mixed_deleted_covered_and_surviving_covered_symbols(tmp_path: Path) -> None:
    """
    Verifies that when all surviving affected symbols and deleted symbols are covered,
    ROUTE_TO_DOCKER_EXECUTION is selected and tests for both surviving and deleted
    symbols are combined in existing_tests_to_run.
    """
    sym_add = SymbolContract(
        qualified_name="calc.add",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(1, 5),
        body_start_line=2,
        signature="def add(a, b)",
        is_affected=True,
    )
    sym_deleted = SymbolContract(
        qualified_name="calc.mul",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(10, 15),
        body_start_line=11,
        signature="def mul(a, b)",
        is_affected=True,
    )
    diff = _make_diff_hunk(file_path=Path("src/calc.py"), old_lines=5, new_lines=5)
    test_add = Path("tests/test_add.py")
    test_mul = Path("tests/test_mul.py")

    assoc_add = StaticAssociation(
        target_symbol="calc.add",
        test_file_path=test_add,
        classification=AssociationClassification.STATICALLY_ASSOCIATED,
        evidence_kind=EvidenceKind.DIRECT_CALL,
        reason="Direct call to add",
    )
    assoc_mul = StaticAssociation(
        target_symbol="calc.mul",
        test_file_path=test_mul,
        classification=AssociationClassification.STATICALLY_ASSOCIATED,
        evidence_kind=EvidenceKind.DIRECT_CALL,
        reason="Direct call to mul",
    )

    _cov_assocs = [assoc_add, assoc_mul]
    planner = ExecutionPlanner()

    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(diff,),
        affected_symbols=(sym_add,),
        deleted_symbols=(sym_deleted,),
        existing_test_files=(test_add, test_mul),
        test_imports=(TestFileImports(test_file=test_mul, imported_targets=("calc.mul",)),),
    )
    plan = planner.plan(snapshot, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (test_add, test_mul)
    assert plan.rationale == (
        "All 1 surviving affected symbols possess positive static test associations, "
        "plus 1 deleted symbol(s) with regression tests: regression execution"
    )


def test_planner_uncovered_deleted_callable_routes_to_no_op_with_explicit_rationale(tmp_path: Path) -> None:
    """
    Verifies that deleted callables with zero positive test associations route to
    ROUTE_NO_OP with explicit dead-code deletion rationale (Decision B / Constraint 10).
    """
    sym_deleted = SymbolContract(
        qualified_name="calc.mul",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(10, 15),
        body_start_line=11,
        signature="def mul(a, b)",
        is_affected=True,
    )
    diff = _make_diff_hunk(file_path=Path("src/calc.py"), old_lines=5, new_lines=0)
    _cov_assocs: list[StaticAssociation] = []
    planner = ExecutionPlanner()

    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(diff,),
        affected_symbols=(),
        deleted_symbols=(sym_deleted,),
        existing_test_files=(Path("tests/test_other.py"),),
    )
    plan = planner.plan(snapshot, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))

    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == ()
    assert plan.rationale == "Python modifications contain no surviving affected callable symbols; 1 deleted symbol(s) have no associated tests (dead-code deletion)"


def test_deleted_symbols_never_leak_into_target_symbols(tmp_path: Path) -> None:
    """
    Invariant check (INV-03 / Constraint 7):
    Deleted symbols must never enter target_symbols, even when multiple covered
    and uncovered deleted symbols are present.
    """
    sym_surviving_uncovered = SymbolContract(
        qualified_name="calc.div",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(30, 35),
        body_start_line=31,
        signature="def div(a, b)",
        is_affected=True,
    )
    del_1 = SymbolContract(
        qualified_name="calc.sub",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(5, 10),
        body_start_line=6,
        signature="def sub(a, b)",
        is_affected=True,
    )
    del_2 = SymbolContract(
        qualified_name="calc.mul",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(10, 15),
        body_start_line=11,
        signature="def mul(a, b)",
        is_affected=True,
    )
    diff = _make_diff_hunk(file_path=Path("src/calc.py"), old_lines=15, new_lines=5)
    test_sub = Path("tests/test_sub.py")

    assoc_sub = StaticAssociation(
        target_symbol="calc.sub",
        test_file_path=test_sub,
        classification=AssociationClassification.STATICALLY_ASSOCIATED,
        evidence_kind=EvidenceKind.DIRECT_CALL,
        reason="Direct call to sub",
    )

    _cov_assocs = [assoc_sub]
    planner = ExecutionPlanner()

    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(diff,),
        affected_symbols=(sym_surviving_uncovered,),
        deleted_symbols=(del_1, del_2),
        existing_test_files=(test_sub,),
    )
    plan = planner.plan(snapshot, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))

    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (sym_surviving_uncovered,)
    assert del_1 not in plan.target_symbols
    assert del_2 not in plan.target_symbols


def test_bootstrap_clean_tree_uncovered_symbols_routes_to_generation(tmp_path: Path) -> None:
    """Verifies bootstrap mode targets uncovered symbols on a clean repository without diffs."""
    sym_add = SymbolContract(
        qualified_name="calc.add",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(1, 5),
        body_start_line=2,
        signature="def add(a, b)",
    )
    sym_sub = SymbolContract(
        qualified_name="calc.sub",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(6, 10),
        body_start_line=7,
        signature="def sub(a, b)",
    )
    sym_mul = SymbolContract(
        qualified_name="calc.mul",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(11, 15),
        body_start_line=12,
        signature="def mul(a, b)",
    )

    test_file = Path("tests/test_calc.py")
    assoc_add = StaticAssociation(
        target_symbol="calc.add",
        test_file_path=test_file,
        classification=AssociationClassification.STATICALLY_ASSOCIATED,
        evidence_kind=EvidenceKind.DIRECT_CALL,
        reason="Direct call to add",
    )

    _cov_assocs = [assoc_add]
    planner = ExecutionPlanner()

    # Clean working tree: zero diff hunks, zero affected_symbols
    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(),
        affected_symbols=(),
        deleted_symbols=(),
        all_symbols=(sym_add, sym_sub, sym_mul),
        existing_test_files=(test_file,),
    )

    # Standard mode routes to NO_OP because diff is empty (Rule P1)
    standard_plan = planner.plan(snapshot, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))
    assert standard_plan.route == WorkflowRoute.ROUTE_NO_OP
    assert standard_plan.target_symbols == ()

    # Bootstrap mode routes to TEST_GENERATION for the uncovered symbols
    bootstrap_plan = planner.plan(snapshot, bootstrap=True, max_targets=5, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))
    assert bootstrap_plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert set(s.qualified_name for s in bootstrap_plan.target_symbols) == {"calc.sub", "calc.mul"}
    assert bootstrap_plan.existing_tests_to_run == (test_file,)
    assert "Bootstrap mode" in bootstrap_plan.rationale


def test_bootstrap_respects_max_targets(tmp_path: Path) -> None:
    """Verifies bootstrap mode caps the selected target symbols to max_targets."""
    symbols = tuple(
        SymbolContract(
            qualified_name=f"module.func_{i}",
            symbol_type=SymbolType.FUNCTION,
            file_path=Path("src/mod.py"),
            line_range=(i * 5, i * 5 + 4),
            signature=f"def func_{i}()",
        )
        for i in range(10)
    )

    _cov_assocs: list[StaticAssociation] = []
    planner = ExecutionPlanner()
    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(),
        affected_symbols=(),
        all_symbols=symbols,
    )

    plan = planner.plan(snapshot, bootstrap=True, max_targets=3, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert len(plan.target_symbols) == 3


def test_bootstrap_all_symbols_covered_routes_to_noop(tmp_path: Path) -> None:
    """Verifies bootstrap mode routes to ROUTE_NO_OP when all symbols possess test associations."""
    sym = SymbolContract(
        qualified_name="calc.add",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(1, 5),
        body_start_line=2,
        signature="def add(a, b)",
    )
    test_file = Path("tests/test_calc.py")
    assoc = StaticAssociation(
        target_symbol="calc.add",
        test_file_path=test_file,
        classification=AssociationClassification.STATICALLY_ASSOCIATED,
        evidence_kind=EvidenceKind.DIRECT_CALL,
        reason="Direct call to add",
    )

    _cov_assocs = [assoc]
    planner = ExecutionPlanner()
    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(),
        affected_symbols=(),
        all_symbols=(sym,),
        existing_test_files=(test_file,),
    )

    plan = planner.plan(snapshot, bootstrap=True, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert "Bootstrap scan complete: all 1 application symbols possess positive test associations" in plan.rationale


def test_bootstrap_empty_repository_routes_to_noop(tmp_path: Path) -> None:
    """Verifies bootstrap mode routes to ROUTE_NO_OP when repository has no symbols."""
    _cov_assocs: list[StaticAssociation] = []
    planner = ExecutionPlanner()
    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(),
        affected_symbols=(),
        all_symbols=(),
    )

    plan = planner.plan(snapshot, bootstrap=True, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert "Bootstrap scan found no application symbols" in plan.rationale


def test_bootstrap_independent_of_non_code_diff_hunks(tmp_path: Path) -> None:
    """Verifies bootstrap mode is independent of non-code diff hunks (Rule P2) and dirty working trees."""
    sym = SymbolContract(
        qualified_name="calc.uncovered_func",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/calc.py"),
        line_range=(1, 5),
        body_start_line=2,
        signature="def uncovered_func()",
    )
    # Diff hunk modifying README.md (which would trigger Rule P2 ROUTE_NO_OP in diff mode)
    doc_diff = _make_diff_hunk(file_path=Path("README.md"), old_lines=1, new_lines=1)

    _cov_assocs: list[StaticAssociation] = []
    planner = ExecutionPlanner()
    snapshot = _make_snapshot(
        repo_path=tmp_path,
        diff_hunks=(doc_diff,),
        affected_symbols=(),
        all_symbols=(sym,),
    )

    # Standard diff mode routes to NO_OP via Rule P2 (non-code only)
    diff_plan = planner.plan(snapshot, bootstrap=False, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))
    assert diff_plan.route == WorkflowRoute.ROUTE_NO_OP
    assert "Non-code modifications only" in diff_plan.rationale

    # Bootstrap mode evaluates all_symbols independently and routes to TEST_GENERATION
    bootstrap_plan = planner.plan(snapshot, bootstrap=True, max_targets=5, baseline_coverage=_baseline_cov_from_associations(snapshot, _cov_assocs))
    assert bootstrap_plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert bootstrap_plan.target_symbols == (sym,)
    assert "Bootstrap mode" in bootstrap_plan.rationale


def test_evaluate_bootstrap_rules_direct() -> None:
    """Directly tests evaluate_bootstrap_rules routing decision logic."""
    sym1 = SymbolContract(
        qualified_name="app.covered",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("app.py"),
        line_range=(1, 5),
        body_start_line=2,
        signature="def covered()",
    )
    sym2 = SymbolContract(
        qualified_name="app.uncovered",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("app.py"),
        line_range=(6, 10),
        body_start_line=7,
        signature="def uncovered()",
    )

    test_file = Path("tests/test_app.py")
    decision = evaluate_bootstrap_rules(
        all_symbols=[sym1, sym2],
        positively_associated_symbols={"app.covered"},
        symbol_to_test_files={"app.covered": {test_file}},
        max_bootstrap_targets=5,
    )

    assert decision.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert decision.target_symbols == (sym2,)
    assert decision.existing_tests_to_run == (test_file,)


def test_planner_rejects_invalid_snapshot(tmp_path: Path) -> None:
    """A-07b: ExecutionPlanner.plan must refuse snapshots with is_valid=False."""
    invalid_snapshot = _make_snapshot(repo_path=tmp_path).model_copy(
        update={
            "is_valid": False,
            "syntax_errors": ("src/pkg/calc.py: Syntax error",),
        }
    )
    planner = ExecutionPlanner()

    with pytest.raises(ValueError, match="invalid RepositorySnapshot"):
        planner.plan(invalid_snapshot)


