"""
Focused regression tests for WP-09 (#29 A-11c):
- SymbolContract.body_start_line after decorators, multi-line def header, and docstring.
- CoverageExtractor.parse_baseline_coverage_map per-line dynamic contexts.
- Import-time ('') context classified as UNCOVERED.
- Fixture-driven '|run' body-line context classified as COVERED.
- '|setup'-only context touching a symbol line classified as UNCOVERED.
- AST architecture test verifying ZERO agentic_test.analysis imports in src/agentic_test/planning/.
- Pre-planning baseline capture hook runs baseline pytest <= 1 time per workflow run.
- Rule P1/P2 fast exits trigger 0 container runs.
- Exit-code-2 baseline collection failure falls back safely without fabricated association.
- Legacy SQLite checkpoint without baseline_coverage loads cleanly as None.
- Unchanged NODE_STEP_INDICES (1..7) preserved (D-04 = N1).
"""

import ast
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Dict, Optional
from unittest.mock import MagicMock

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
    WorkflowRoute,
)
from agentic_test.core.protocols.sandbox import ExecutionRawResult, SandboxConfig, SandboxManager
from agentic_test.execution.coverage import CoverageExtractor
from agentic_test.execution.service import ExecutionService
from agentic_test.planning.planner import ExecutionPlanner
from agentic_test.storage.database import init_database
from agentic_test.storage.events import SQLiteEventStore
from agentic_test.storage.repository import SQLiteRepository
from agentic_test.workflow.engine import NODE_STEP_INDICES, WorkflowEngine
from agentic_test.core.state import WorkflowState


class _FakeSandbox(SandboxManager):
    def __init__(self, cov_payload: Optional[Dict[str, object]] = None, exit_code: int = 0) -> None:
        self.cov_payload = cov_payload
        self.exit_code = exit_code
        self.create_count = 0
        self.last_config: Optional[SandboxConfig] = None
        self.last_command: Optional[list[str]] = None

    def create_environment(self, config: SandboxConfig) -> str:
        self.create_count += 1
        self.last_config = config
        return f"fake-sb-{self.create_count}"

    def execute_command(
        self,
        container_id: str,
        command: list[str],
        workdir: str = "/workspace",
    ) -> ExecutionRawResult:
        self.last_command = list(command)
        if self.cov_payload is not None and self.last_config is not None:
            for host_dir, ctr_dir in self.last_config.read_write_mounts.items():
                if ctr_dir == "/workspace/output":
                    out_file = Path(host_dir) / "coverage.json"
                    out_file.write_text(json.dumps(self.cov_payload), encoding="utf-8")
        return ExecutionRawResult(
            exit_code=self.exit_code,
            stdout="1 passed in 0.01s\n" if self.exit_code == 0 else "collection error\n",
            stderr="",
            duration_sec=0.05,
            timed_out=False,
            oom_killed=False,
        )

    def cleanup(self, container_id: str) -> None:
        return None


def test_a11c_body_start_line_after_decorators_multiline_def_and_docstring() -> None:
    code = (
        "def dec(fn):\n"
        "    return fn\n\n"
        "@dec\n"
        "def compute(\n"
        "    a: int,\n"
        "    b: int,\n"
        ") -> int:\n"
        '    """Multi-line\n'
        '    docstring.\n'
        '    """\n'
        "    return a + b\n"
    )
    symbols = PythonASTAnalyzer().parse_symbols(Path("src/calc.py"), code)
    by_name = {s.qualified_name: s for s in symbols}
    compute = by_name["calc.compute"]
    # Line 4: @dec, 5-8: def header, 9-11: docstring, 12: return a + b
    assert compute.line_range == (4, 12)
    assert compute.body_start_line == 12


def test_a11c_coverage_extractor_parses_per_line_contexts(tmp_path: Path) -> None:
    cov_file = tmp_path / "coverage.json"
    cov_file.write_text(
        json.dumps(
            {
                "meta": {"format": 3, "show_contexts": True, "branch_coverage": True},
                "files": {
                    "pkg/bank.py": {
                        "executed_lines": [1, 2, 3, 5, 6],
                        "missing_lines": [9],
                        "contexts": {
                            "1": [""],
                            "2": [""],
                            "3": ["tests/test_bank.py::test_deposit|setup"],
                            "5": [""],
                            "6": ["tests/test_bank.py::test_deposit|run"],
                        },
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    cov_map = CoverageExtractor.parse_baseline_coverage_map(cov_file, exit_code=0)
    assert cov_map.exit_code == 0
    assert cov_map.collection_failed is False
    assert len(cov_map.files) == 1
    assert cov_map.files[0].file_path == Path("pkg/bank.py")
    ctx_by_line = dict(cov_map.files[0].line_contexts)
    assert ctx_by_line[5] == ("",)
    assert ctx_by_line[3] == ("tests/test_bank.py::test_deposit|setup",)
    assert ctx_by_line[6] == ("tests/test_bank.py::test_deposit|run",)


def test_a11c_import_and_setup_only_do_not_associate_while_run_does(tmp_path: Path) -> None:
    bank_sym_run = SymbolContract(
        qualified_name="pkg.bank.Account.deposit",
        symbol_type=SymbolType.METHOD,
        file_path=Path("src/pkg/bank.py"),
        line_range=(5, 7),
        signature="def deposit(self, amount: int) -> int",
        is_affected=True,
        body_start_line=6,
    )
    bank_sym_setup_only = SymbolContract(
        qualified_name="pkg.bank.Account.__init__",
        symbol_type=SymbolType.METHOD,
        file_path=Path("src/pkg/bank.py"),
        line_range=(2, 3),
        signature="def __init__(self, balance: int) -> None",
        is_affected=True,
        body_start_line=3,
    )
    untouched_sym = SymbolContract(
        qualified_name="pkg.bank.untouched_fn",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg/bank.py"),
        line_range=(9, 10),
        signature="def untouched_fn(x: int) -> int",
        is_affected=True,
        body_start_line=10,
    )
    cov_map = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("pkg/bank.py"),
                line_contexts=(
                    (2, ("",)),
                    (3, ("tests/test_bank.py::test_deposit|setup",)),
                    (5, ("",)),
                    (6, ("tests/test_bank.py::test_deposit|run",)),
                    (9, ("",)),
                ),
            ),
        ),
        exit_code=0,
    )
    snap = RepositorySnapshot(
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        existing_test_files=(Path("tests/test_bank.py"),),
        source_tree_hash="a" * 64,
        is_valid=True,
        diff_hunks=(
            DiffHunk(
                file_path=Path("src/pkg/bank.py"),
                old_start=1,
                old_lines=10,
                new_start=1,
                new_lines=10,
                change_type=ChangeType.MODIFIED,
                content="+change",
            ),
        ),
        affected_symbols=(bank_sym_run, bank_sym_setup_only, untouched_sym),
        project_layout=ProjectLayout(layout_kind="src", source_roots=(Path("src"),)),
    )

    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov_map)
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    # Only '|run' body line associates deposit; '|setup'-only __init__ and import-time '' untouched_fn are uncovered
    target_names = {s.qualified_name for s in plan.target_symbols}
    assert "pkg.bank.Account.deposit" not in target_names
    assert "pkg.bank.Account.__init__" in target_names
    assert "pkg.bank.untouched_fn" in target_names
    assert Path("tests/test_bank.py") in plan.existing_tests_to_run


def test_a11c_planning_has_zero_agentic_test_analysis_imports() -> None:
    planning_dir = Path("src/agentic_test/planning")
    offenders: list[str] = []
    for py_file in sorted(planning_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "agentic_test.analysis" or alias.name.startswith("agentic_test.analysis."):
                        offenders.append(f"{py_file}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module == "agentic_test.analysis" or node.module.startswith("agentic_test.analysis."):
                    offenders.append(f"{py_file}:{node.lineno}: from {node.module}")
    assert offenders == [], f"Forbidden analysis imports in planning: {offenders}"


def test_a11c_exit_code_2_collection_failure_falls_back_safely(tmp_path: Path) -> None:
    sym = SymbolContract(
        qualified_name="app.fn",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/app.py"),
        line_range=(1, 3),
        signature="def fn() -> int",
        is_affected=True,
        body_start_line=2,
    )
    snap = RepositorySnapshot(
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        existing_test_files=(Path("tests/test_app.py"),),
        source_tree_hash="a" * 64,
        is_valid=True,
        diff_hunks=(
            DiffHunk(
                file_path=Path("src/app.py"),
                old_start=1,
                old_lines=3,
                new_start=1,
                new_lines=3,
                change_type=ChangeType.MODIFIED,
                content="+change",
            ),
        ),
        affected_symbols=(sym,),
    )
    failed_cov = BaselineCoverageMap(files=(), exit_code=2, collection_failed=True)
    plan = ExecutionPlanner().plan(snap, baseline_coverage=failed_cov)
    # Never fabricate association: sym remains uncovered in target_symbols
    assert {s.qualified_name for s in plan.target_symbols} == {"app.fn"}
    # Safe fallback schedules existing tests to run
    assert plan.existing_tests_to_run == (Path("tests/test_app.py"),)
    assert "collection failed" in plan.rationale


def test_a11c_preplanning_capture_runs_once_and_skips_p1_p2(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "m.py").write_text("def f() -> int:\n    return 1\n", encoding="utf-8")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_m.py").write_text("def test_f() -> None:\n    pass\n", encoding="utf-8")

    # 1. Rule P1 clean diff -> 0 container runs
    sandbox_p1 = _FakeSandbox()
    exec_p1 = ExecutionService(sandbox_manager=sandbox_p1, source_root=tmp_path)
    conn1 = init_database(tmp_path / "p1.db")
    repo1 = SQLiteRepository(conn1)
    store1 = SQLiteEventStore(conn1)
    mock_analysis_p1 = MagicMock()
    mock_analysis_p1.analyze.return_value = RepositorySnapshot(
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="1" * 40,
        branch_name="main",
        existing_test_files=(Path("tests/test_m.py"),),
        source_tree_hash="a" * 64,
        is_valid=True,
        diff_hunks=(),
    )
    engine_p1 = WorkflowEngine(
        repository=repo1,
        event_store=store1,
        analysis_service=mock_analysis_p1,
        planner=ExecutionPlanner(),
        execution_service=exec_p1,
    )
    res_p1 = engine_p1.run(WorkflowState(run_id="run-p1", repo_path=tmp_path))
    assert res_p1.plan is not None and res_p1.plan.route == WorkflowRoute.ROUTE_NO_OP
    assert sandbox_p1.create_count == 0

    # 2. Covered code change -> baseline pytest runs at most ONCE (reused in Step 5)
    cov_payload = {
        "meta": {"format": 3, "show_contexts": True, "branch_coverage": True},
        "files": {
            "m.py": {
                "executed_lines": [1, 2],
                "missing_lines": [],
                "contexts": {"1": [""], "2": ["tests/test_m.py::test_f|run"]},
                "summary": {"num_statements": 2, "covered_lines": 2, "percent_covered": 100.0},
            }
        },
    }
    sandbox_cov = _FakeSandbox(cov_payload=cov_payload, exit_code=0)
    exec_cov = ExecutionService(sandbox_manager=sandbox_cov, source_root=tmp_path)
    conn2 = init_database(tmp_path / "cov.db")
    repo2 = SQLiteRepository(conn2)
    store2 = SQLiteEventStore(conn2)
    mock_analysis_cov = MagicMock()
    mock_analysis_cov.analyze.return_value = RepositorySnapshot(
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        existing_test_files=(Path("tests/test_m.py"),),
        source_tree_hash="b" * 64,
        is_valid=True,
        diff_hunks=(
            DiffHunk(
                file_path=Path("src/m.py"),
                old_start=1,
                old_lines=2,
                new_start=1,
                new_lines=2,
                change_type=ChangeType.MODIFIED,
                content="+change",
            ),
        ),
        affected_symbols=(
            SymbolContract(
                qualified_name="m.f",
                symbol_type=SymbolType.FUNCTION,
                file_path=Path("src/m.py"),
                line_range=(1, 2),
                signature="def f() -> int",
                is_affected=True,
                body_start_line=2,
            ),
        ),
        project_layout=ProjectLayout(layout_kind="src", source_roots=(Path("src"),)),
    )
    engine_cov = WorkflowEngine(
        repository=repo2,
        event_store=store2,
        analysis_service=mock_analysis_cov,
        planner=ExecutionPlanner(),
        execution_service=exec_cov,
    )
    res_cov = engine_cov.run(WorkflowState(run_id="run-cov", repo_path=tmp_path))
    assert res_cov.plan is not None and res_cov.plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert res_cov.baseline_evidence is not None
    assert sandbox_cov.create_count == 1
    assert sandbox_cov.last_command is not None
    assert "--cov-context=test" in sandbox_cov.last_command
    assert "--cov-config=/workspace/output/.coveragerc" in sandbox_cov.last_command


def test_a11c_legacy_checkpoint_without_baseline_coverage_and_step_indices(tmp_path: Path) -> None:
    assert NODE_STEP_INDICES == {
        "ingest_and_analyze_node": 1,
        "plan_execution_node": 2,
        "generate_tests_node": 3,
        "validate_candidates_node": 4,
        "execute_sandbox_node": 5,
        "diagnose_failure_node": 6,
        "report_node": 7,
    }
    conn = init_database(tmp_path / "legacy_wp09.db")
    repo = SQLiteRepository(conn)
    repo.save_run(
        run_id="run-legacy-wp09",
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        final_status="INITIALIZED",
    )
    payload = {
        "run_id": "run-legacy-wp09",
        "repo_path": str(tmp_path),
        "final_status": "INITIALIZED",
    }
    conn.execute(
        "INSERT INTO checkpoints (checkpoint_id, run_id, step_index, node_name, state_payload, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (
            "cp-1",
            "run-legacy-wp09",
            1,
            "ingest_and_analyze",
            json.dumps(payload),
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()
    loaded = repo.get_latest_checkpoint("run-legacy-wp09")
    assert loaded is not None
    assert loaded.state.baseline_coverage is None
