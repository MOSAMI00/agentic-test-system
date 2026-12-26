"""
Planning WP-07 regression tests: PL-04 (runtime-non-executable declarative stubs)
with owner decision OD-04 = A (SymbolContract.is_declarative_stub: bool = False).

Note: These tests prove the AST rule and planner behavior on synthetic inputs;
they do NOT prove behavior on a real repository. DEF-01 stays deferred.
"""

import ast
from pathlib import Path
from typing import Tuple

from agentic_test.analysis.ast_analyzer import PythonASTAnalyzer
from agentic_test.core.models import (
    BaselineCoverageMap,
    ChangeType,
    DiffHunk,
    ProjectLayout,
    RepositorySnapshot,
    SymbolContract,
    SymbolCoverageContexts,
    SymbolType,
    TestFileImports,
    WorkflowRoute,
)
from agentic_test.core.state import WorkflowState
from agentic_test.planning.planner import ExecutionPlanner
from agentic_test.storage.database import init_database
from agentic_test.storage.repository import SQLiteRepository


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
    line_range: Tuple[int, int] = (1, 5),
    body_start_line: int | None = 2,
    is_declarative_stub: bool = False,
) -> SymbolContract:
    return SymbolContract(
        qualified_name=qualified_name,
        symbol_type=symbol_type,
        file_path=Path(file_path),
        line_range=line_range,
        signature=f"class {qualified_name.split('.')[-1]}"
        if symbol_type == SymbolType.CLASS
        else f"def {qualified_name.split('.')[-1]}(self)",
        is_affected=True,
        body_start_line=body_start_line,
        is_declarative_stub=is_declarative_stub,
    )


def _snapshot(
    tmp_path: Path,
    diff_hunks: Tuple[DiffHunk, ...] = (),
    affected_symbols: Tuple[SymbolContract, ...] = (),
    deleted_symbols: Tuple[SymbolContract, ...] = (),
    all_symbols: Tuple[SymbolContract, ...] = (),
    existing_test_files: Tuple[Path, ...] = (),
    modified_test_files: Tuple[Path, ...] = (),
    test_imports: Tuple[TestFileImports, ...] = (),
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
        test_imports=test_imports,
        project_layout=ProjectLayout(layout_kind="src", source_roots=(Path("src"),)),
    )


# ---------------------------------------------------------------------------
# Three approved-plan failure cases (run first against HEAD 9be458d)
# ---------------------------------------------------------------------------


def test_pl04_exception_pass_class_is_excluded_in_diff_mode(tmp_path: Path) -> None:
    exc = _sym("app.DomainError", SymbolType.CLASS, is_declarative_stub=True)
    snap = _snapshot(tmp_path, diff_hunks=(_hunk("src/app.py"),), affected_symbols=(exc,))
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.target_symbols == ()
    assert "excluded" in plan.rationale


def test_pl04_protocol_method_stubs_excluded_without_retargeting_protocol(tmp_path: Path) -> None:
    proto = _sym("app.Store", SymbolType.CLASS, line_range=(1, 10), body_start_line=2, is_declarative_stub=False)
    stub = _sym("app.Store.save", SymbolType.METHOD, line_range=(3, 5), body_start_line=4, is_declarative_stub=True)
    snap = _snapshot(tmp_path, diff_hunks=(_hunk("src/app.py"),), affected_symbols=(proto, stub))
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.target_symbols == ()


def test_pl04_bodyless_abstractmethod_excluded_in_bootstrap(tmp_path: Path) -> None:
    base_cls = _sym("app.Base", SymbolType.CLASS, line_range=(1, 10), body_start_line=2, is_declarative_stub=False)
    abs_m = _sym("app.Base.run", SymbolType.METHOD, line_range=(3, 5), body_start_line=4, is_declarative_stub=True)
    real_fn = _sym("app.compute", SymbolType.FUNCTION, line_range=(12, 16), body_start_line=13, is_declarative_stub=False)
    snap = _snapshot(tmp_path, all_symbols=(base_cls, abs_m, real_fn))
    plan = ExecutionPlanner().plan(
        snap,
        bootstrap=True,
        max_targets=2,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=0),
    )
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (real_fn,)


# ---------------------------------------------------------------------------
# AST Analyzer exact constrained rule tests
# ---------------------------------------------------------------------------


def test_pl04_ast_analyzer_constrained_rule_matrix() -> None:
    code = '''
import abc
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple, Optional, Protocol, TypedDict, overload

class DomainError(Exception):
    pass

class DocOnlyError(Exception):
    """Domain error."""

class EmptyProtocol(Protocol):
    pass

class RepoProtocol(Protocol):
    def save(self, x: int) -> None:
        ...
    async def fetch(self, key: str) -> str:
        """Fetch."""

class BaseService(ABC):
    @abstractmethod
    def abstract_ellipsis(self) -> None: ...

    @abc.abstractmethod
    def abstract_pass(self) -> None:
        pass

    @abstractmethod
    def abstract_doc(self) -> None:
        """Doc only."""

    @abstractmethod
    def abstract_concrete(self, x: int) -> int:
        if x < 0:
            raise ValueError("neg")
        return x

    @property
    @abstractmethod
    def abstract_prop(self) -> str: ...

def ordinary_pass() -> None:
    pass

def ordinary_doc() -> None:
    """Just a doc."""

@dataclass
class EmptyDataclass:
    pass

@dataclass
class Point:
    x: int
    y: int

class Color(Enum):
    RED = 1

class Pair(NamedTuple):
    a: int
    b: int

class Payload(TypedDict):
    id: str

class WithAssign:
    VERSION = 1

class Outer:
    class InnerEmpty:
        pass
    def concrete(self) -> int:
        return 42

@overload
def stub_only(x: int) -> int: ...

@overload
def with_impl(x: int) -> int: ...
def with_impl(x: object) -> object:
    return x
'''
    syms = {s.qualified_name: s for s in PythonASTAnalyzer().parse_symbols(Path("src/m.py"), code)}

    # True (declarative stubs)
    assert syms["m.DomainError"].is_declarative_stub is True
    assert syms["m.DocOnlyError"].is_declarative_stub is True
    assert syms["m.EmptyProtocol"].is_declarative_stub is True
    assert syms["m.RepoProtocol.save"].is_declarative_stub is True
    assert syms["m.RepoProtocol.fetch"].is_declarative_stub is True
    assert syms["m.BaseService.abstract_ellipsis"].is_declarative_stub is True
    assert syms["m.BaseService.abstract_pass"].is_declarative_stub is True
    assert syms["m.BaseService.abstract_doc"].is_declarative_stub is True
    assert syms["m.BaseService.abstract_prop"].is_declarative_stub is True
    assert syms["m.Outer.InnerEmpty"].is_declarative_stub is True
    assert syms["m.stub_only"].is_declarative_stub is True
    # WP-08h: annotation-only TypedDict is now treated as a declarative stub.
    assert syms["m.Payload"].is_declarative_stub is True

    # False (executable or outside constrained rule)
    assert syms["m.BaseService.abstract_concrete"].is_declarative_stub is False
    assert syms["m.ordinary_pass"].is_declarative_stub is False
    assert syms["m.ordinary_doc"].is_declarative_stub is False
    assert syms["m.EmptyDataclass"].is_declarative_stub is False
    assert syms["m.Point"].is_declarative_stub is False
    assert syms["m.Color"].is_declarative_stub is False
    assert syms["m.Pair"].is_declarative_stub is False
    assert syms["m.WithAssign"].is_declarative_stub is False
    assert syms["m.Outer"].is_declarative_stub is False
    assert syms["m.Outer.concrete"].is_declarative_stub is False
    assert syms["m.with_impl"].is_declarative_stub is False


def test_pl04_ast_merge_concrete_overrides_stub() -> None:
    code = '''
import sys
if sys.platform == "win32":
    class CondErr(Exception):
        pass
else:
    class CondErr(Exception):
        def detail(self) -> str:
            return "x"
'''
    syms = {s.qualified_name: s for s in PythonASTAnalyzer().parse_symbols(Path("src/m.py"), code)}
    assert syms["m.CondErr"].is_declarative_stub is False


# ---------------------------------------------------------------------------
# Planner interactions
# ---------------------------------------------------------------------------


def test_pl04_deleted_stub_still_drives_test_imports_regression(tmp_path: Path) -> None:
    exc = _sym("app.DomainError", SymbolType.CLASS, is_declarative_stub=True)
    test_err = Path("tests/test_err.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        deleted_symbols=(exc,),
        existing_test_files=(test_err,),
        test_imports=(TestFileImports(test_file=test_err, imported_targets=("app.DomainError",)),),
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (test_err,)


def test_pl04_stub_with_missing_lines_is_still_excluded(tmp_path: Path) -> None:
    exc = _sym("app.DomainError", SymbolType.CLASS, line_range=(1, 3), body_start_line=2, is_declarative_stub=True)
    hunk = DiffHunk(
        file_path=Path("src/app.py"),
        old_start=1,
        old_lines=2,
        new_start=1,
        new_lines=3,
        change_type=ChangeType.MODIFIED,
        content="@@ -1,2 +1,3 @@\n class DomainError(Exception):\n+    pass\n",
    )
    snap = _snapshot(tmp_path, diff_hunks=(hunk,), affected_symbols=(exc,))
    cov = BaselineCoverageMap(
        files=(SymbolCoverageContexts(file_path=Path("src/app.py"), missing_lines=(2,)),),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.target_symbols == ()


def test_pl04_only_stub_diff_unusable_baseline_and_modified_tests(tmp_path: Path) -> None:
    exc = _sym("app.DomainError", SymbolType.CLASS, is_declarative_stub=True)
    test_a = Path("tests/test_a.py")
    snap = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(exc,),
        existing_test_files=(test_a,),
    )
    plan_u = ExecutionPlanner().plan(
        snap,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=2, collection_failed=True),
    )
    assert plan_u.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan_u.target_symbols == ()
    assert plan_u.existing_tests_to_run == (test_a,)

    snap_mod = _snapshot(
        tmp_path,
        diff_hunks=(_hunk("src/app.py"),),
        affected_symbols=(exc,),
        existing_test_files=(test_a,),
        modified_test_files=(test_a,),
    )
    plan_mod = ExecutionPlanner().plan(snap_mod, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan_mod.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan_mod.existing_tests_to_run == (test_a,)


def test_pl04_stub_gaining_concrete_body_is_targeted_normally(tmp_path: Path) -> None:
    exc_concrete = _sym("app.DomainError", SymbolType.CLASS, is_declarative_stub=False)
    snap = _snapshot(tmp_path, diff_hunks=(_hunk("src/app.py"),), affected_symbols=(exc_concrete,))
    plan = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert plan.target_symbols == (exc_concrete,)


def test_pl04_legacy_symbol_contract_and_sqlite_round_trip(tmp_path: Path) -> None:
    legacy = SymbolContract.model_validate(
        {
            "qualified_name": "app.DomainError",
            "symbol_type": "CLASS",
            "file_path": "src/app.py",
            "line_range": [1, 2],
            "signature": "class DomainError(Exception)",
        }
    )
    assert legacy.is_declarative_stub is False

    conn = init_database(tmp_path / "cp_wp07.db")
    repo = SQLiteRepository(conn)
    repo.save_run(
        run_id="r-wp07",
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
    )
    s_true = _sym("app.E1", SymbolType.CLASS, is_declarative_stub=True)
    s_false = _sym("app.E2", SymbolType.CLASS, is_declarative_stub=False)
    state = WorkflowState(
        run_id="r-wp07",
        repo_path=tmp_path,
        snapshot=_snapshot(tmp_path, all_symbols=(s_true, s_false)),
    )
    repo.save_checkpoint(state=state, step_index=1, node_name="plan_execution_node")
    rec = repo.get_latest_checkpoint("r-wp07")
    assert rec is not None and rec.state.snapshot is not None
    assert [s.is_declarative_stub for s in rec.state.snapshot.all_symbols] == [True, False]


def test_pl04_plain_pass_class_excluded_vs_class_with_assignment_targeted(tmp_path: Path) -> None:
    """
    Documents the intentional OD-04 = A behavior change:
    - `class Plain: pass` has no executable lines outside import time -> excluded in Diff & Bootstrap.
    - A methodless class with a class-level assignment (`VALUE = 1`) stays targeted in Diff & Bootstrap.
    """
    code = (
        "class Plain:\n"
        "    pass\n\n"
        "class WithAssignment:\n"
        "    VALUE = 1\n"
    )
    syms = tuple(PythonASTAnalyzer().parse_symbols(Path("src/app.py"), code))
    by_name = {s.qualified_name: s for s in syms}
    assert by_name["app.Plain"].is_declarative_stub is True
    assert by_name["app.WithAssignment"].is_declarative_stub is False

    snap_diff = _snapshot(tmp_path, diff_hunks=(_hunk("src/app.py"),), affected_symbols=syms)
    plan_diff = ExecutionPlanner().plan(
        snap_diff,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=0),
    )
    assert plan_diff.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert [s.qualified_name for s in plan_diff.target_symbols] == ["app.WithAssignment"]

    snap_boot = _snapshot(tmp_path, all_symbols=syms)
    plan_boot = ExecutionPlanner().plan(
        snap_boot,
        bootstrap=True,
        max_targets=5,
        baseline_coverage=BaselineCoverageMap(files=(), exit_code=0),
    )
    assert plan_boot.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert [s.qualified_name for s in plan_boot.target_symbols] == ["app.WithAssignment"]


def test_pl04_determinism_and_purity_check(tmp_path: Path) -> None:
    exc = _sym("app.DomainError", SymbolType.CLASS, is_declarative_stub=True)
    fn = _sym("app.work", SymbolType.FUNCTION, line_range=(10, 15), body_start_line=11)
    snap = _snapshot(tmp_path, diff_hunks=(_hunk("src/app.py"),), affected_symbols=(exc, fn))
    p1 = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    p2 = ExecutionPlanner().plan(snap, baseline_coverage=BaselineCoverageMap(files=(), exit_code=0))
    assert p1.target_symbols == (fn,)
    assert p1.decision_hash == p2.decision_hash

    planning_dir = Path(__file__).parent.parent / "src" / "agentic_test" / "planning"
    for py_file in sorted(planning_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(
                    ("agentic_test.analysis", "agentic_test.execution", "agentic_test.workflow")
                )
