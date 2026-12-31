"""
Regression and acceptance tests for RC-WP-04 (CLI and Config: CLI-01..CLI-06,
plus CLI-side ST-03 connection cleanup and WF-04 CLI resume gate).
"""

import os
from pathlib import Path
from unittest.mock import MagicMock
import pytest
from typer.testing import CliRunner

from agentic_test.cli.app import app
from agentic_test.cli.console import print_workflow_summary
from agentic_test.cli.service_factory import (
    ConfigurationError,
    default_create_workflow_engine,
    set_engine_factory,
)
from agentic_test.core.models import (
    ExecutionEvidence,
    ExecutionPlan,
    ProjectLayout,
    RepositorySnapshot,
    SymbolContract,
    SymbolType,
    TestCandidate,
    ValidationStatus,
    WorkflowRoute,
)
from agentic_test.core.state import WorkflowState
from agentic_test.execution.service import ExecutionService
from agentic_test.storage.database import get_connection, init_db
from agentic_test.storage.events import SQLiteEventStore
from agentic_test.storage.repository import SQLiteRepository
from agentic_test.execution.mock_sandbox import MockSandboxManager

runner = CliRunner()


def _make_repo(tmp_path: Path) -> Path:
    import subprocess
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", str(repo)], check=True, capture_output=True)
    return repo


def _make_custom_lib_snapshot(repo: Path) -> RepositorySnapshot:
    return RepositorySnapshot(
        repo_path=repo,
        current_commit="c1",
        base_commit="b1",
        branch_name="main",
        source_tree_hash="h1",
        existing_test_files=(Path("tests/test_ok.py"),),
        project_layout=ProjectLayout(source_roots=(Path("lib"),), test_paths=(Path("tests"),)),
        is_valid=True,
    )


def test_cli01_model_does_not_mutate_os_environ(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _make_repo(tmp_path)
    db = tmp_path / "cli01.db"
    monkeypatch.delenv("AGENTIC_TEST_LLM_MODEL", raising=False)

    mock_engine = MagicMock()
    mock_engine.run.return_value = WorkflowState(run_id="r1", repo_path=repo, final_status="COMPLETED")
    captured_kwargs: dict[str, object] = {}

    def _fake_factory(db_path: object, repo_path: object, offline: bool = False, **kwargs: object) -> MagicMock:
        captured_kwargs.update(kwargs)
        return mock_engine

    set_engine_factory(_fake_factory)
    try:
        res = runner.invoke(app, ["run", "--repo", str(repo), "--db", str(db), "--offline", "--model", "gpt-4o-mini"])
    finally:
        set_engine_factory(None)

    assert res.exit_code == 0, res.output
    assert "AGENTIC_TEST_LLM_MODEL" not in os.environ
    assert captured_kwargs.get("model") == "gpt-4o-mini"


def test_cli02_forwards_resource_limits_to_execution_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _make_repo(tmp_path)
    db = tmp_path / "cli02.db"
    from agentic_test.core.config import settings

    monkeypatch.setattr(settings, "default_timeout_sec", 45.0)
    monkeypatch.setattr(settings, "memory_limit", "256m")
    monkeypatch.setattr(settings, "cpu_quota", 1.5)
    monkeypatch.setattr(settings, "pids_limit", 64)

    engine = default_create_workflow_engine(db_path=db, repo_path=repo, offline=True)
    try:
        assert engine.execution_service is not None
        assert engine.execution_service._timeout_sec == 45.0
        assert engine.execution_service._memory_limit == "256m"
        assert engine.execution_service._cpu_quota == 1.5
        assert engine.execution_service._pids_limit == 64
    finally:
        engine.repository.close()


def test_cli03_effective_cov_source_consistent_custom_lib(tmp_path: Path) -> None:
    import json
    from typing import Literal, Optional, Tuple
    from agentic_test.core.protocols.sandbox import ExecutionRawResult, SandboxConfig
    from agentic_test.core.topology import default_container_cov_source

    class _DeterministicCoverageSandbox:
        def __init__(self) -> None:
            self.commands: list[list[str]] = []
            self._configs: dict[str, SandboxConfig] = {}
            self._call = 0

        def create_environment(self, config: SandboxConfig) -> str:
            cid = f"fake-{len(self._configs) + 1}"
            self._configs[cid] = config
            return cid

        def cleanup(self, container_id: str) -> None:
            self._configs.pop(container_id, None)

        def execute_command(
            self,
            container_id: str,
            command: list[str],
            workdir: str = "/workspace/src",
        ) -> ExecutionRawResult:
            config = self._configs[container_id]
            self.commands.append(list(command))
            self._call += 1
            out_dir = next(host for host, ctr in config.read_write_mounts.items() if ctr == "/workspace/output")
            if self._call == 1:
                cov = {
                    "totals": {
                        "covered_lines": 50,
                        "num_statements": 100,
                        "covered_branches": 20,
                        "num_branches": 50,
                        "percent_covered": 50.0,
                    }
                }
                (out_dir / ".coverage").write_bytes(b"BASELINE_COV_BYTES")
            else:
                cov = {
                    "totals": {
                        "covered_lines": 75,
                        "num_statements": 100,
                        "covered_branches": 30,
                        "num_branches": 50,
                        "percent_covered": 75.0,
                    }
                }
            (out_dir / "coverage.json").write_text(json.dumps(cov), encoding="utf-8")
            return ExecutionRawResult(
                exit_code=0,
                stdout="1 passed",
                stderr="",
                duration_sec=0.1,
                timed_out=False,
                oom_killed=False,
            )

    cases: Tuple[Tuple[str, Tuple[str, ...], Literal["src", "flat", "custom"], Tuple[str, ...], Optional[str], str], ...] = (
        ("custom_lib_default", ("lib", "tests"), "custom", ("lib",), None, "/workspace/src/lib"),
        ("normal_src_default", ("src", "tests"), "src", ("src",), None, "/workspace/src"),
        ("custom_lib_explicit", ("lib", "tests"), "custom", ("lib",), "/workspace/src/custom_pkg", "/workspace/src/custom_pkg"),
    )
    for name, layout_dirs, layout_kind, source_roots, explicit_cov_source, expected_cov_source in cases:
        repo = tmp_path / name
        for d in layout_dirs:
            (repo / d).mkdir(parents=True, exist_ok=True)
        (repo / layout_dirs[0] / "mod.py").write_text("def f() -> int:\n    return 1\n", encoding="utf-8")
        (repo / "tests" / "test_ok.py").write_text("def test_f() -> None:\n    assert True\n", encoding="utf-8")

        layout = ProjectLayout(
            layout_kind=layout_kind,
            source_roots=tuple(Path(x) for x in source_roots),
            test_paths=(Path("tests"),),
        )
        if explicit_cov_source is None:
            assert default_container_cov_source(layout) == expected_cov_source

        sb = _DeterministicCoverageSandbox()
        if explicit_cov_source is not None:
            svc = ExecutionService(sandbox_manager=sb, source_root=repo, cov_branch=True, cov_source=explicit_cov_source)
        else:
            svc = ExecutionService(sandbox_manager=sb, source_root=repo, cov_branch=True)

        snap = RepositorySnapshot(
            repo_path=repo,
            current_commit="c1",
            base_commit="b1",
            branch_name="main",
            source_tree_hash="h1",
            existing_test_files=(Path("tests/test_ok.py"),),
            project_layout=layout,
            is_valid=True,
        )
        _, base_ev = svc.capture_baseline_coverage(snapshot=snap, run_id=f"r-{name}")
        base_settings = svc.get_evidence_settings(base_ev.evidence_id)
        assert base_settings is not None
        assert base_settings.cov_source == expected_cov_source
        assert svc._verify_settings_comparable(base_ev) is True

        sym = SymbolContract(
            symbol_type=SymbolType.FUNCTION,
            qualified_name="mod.f",
            file_path=Path(f"{layout_dirs[0]}/mod.py"),
            signature="f() -> int",
            docstring="d",
            line_range=(1, 2),
        )
        plan = ExecutionPlan(
            plan_id="p1",
            route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
            target_symbols=(sym,),
            rationale="r",
            decision_hash="h",
        )
        cand = TestCandidate(
            candidate_id="c1",
            run_id=f"r-{name}",
            target_symbol_name="mod.f",
            test_file_path=Path("tests/test_gen.py"),
            candidate_code="def test_gen() -> None:\n    assert True\n",
            imports=(),
            validation_status=ValidationStatus.PASSED,
        )
        cand_ev = svc.execute_candidate(plan, cand, baseline_evidence=base_ev, run_id=f"r-{name}")
        cand_cmd = " ".join(sb.commands[1])
        assert f"--cov={expected_cov_source}" in cand_cmd
        assert cand_ev.line_coverage_delta == 25.0
        assert cand_ev.branch_coverage_delta == 20.0


def test_cli04_api_key_discovery_google_and_agentic_without_leak(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _make_repo(tmp_path)
    db = tmp_path / "cli04.db"
    for k in (
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "AGENTIC_TEST_OPENROUTER_API_KEY",
        "AGENTIC_TEST_API_KEY",
    ):
        monkeypatch.delenv(k, raising=False)
    from agentic_test.core.config import settings

    monkeypatch.setattr(settings, "openai_api_key", None)
    monkeypatch.setattr(settings, "gemini_api_key", None)
    monkeypatch.setattr(settings, "anthropic_api_key", None)
    monkeypatch.setattr(settings, "openrouter_api_key", None)
    monkeypatch.setattr(settings, "llm_model", None)

    with pytest.raises(ConfigurationError) as exc_info:
        default_create_workflow_engine(db_path=db, repo_path=repo, offline=False)
    assert "GOOGLE_API_KEY" in str(exc_info.value) or "AGENTIC_TEST_API_KEY" in str(exc_info.value)


def test_cli05_specific_quarantine_branches_precede_fallback() -> None:
    from io import StringIO
    from rich.console import Console

    cand = TestCandidate(
        candidate_id="c-g1",
        run_id="r1",
        target_symbol_name="pkg.fn",
        test_file_path=Path("tests/test_a.py"),
        candidate_code="def test_a(: pass",
        imports=(),
        validation_status=ValidationStatus.REJECTED_COLLECTION,
        quarantine_reason="Collection failed: zero test items were collected",
    )
    st = WorkflowState(run_id="r1", repo_path=Path("/repo"), candidates=(cand,), final_status="COMPLETED")
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, width=160)
    print_workflow_summary(st, console=con)
    assert "Gate 3 (0 tests collected)" in buf.getvalue()


def test_cli06_rejects_conflicting_flags_and_bad_max_targets(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    db = tmp_path / "cli06.db"

    res1 = runner.invoke(app, ["run", "--repo", str(repo), "--resume", "run-123", "--db", str(db), "--offline"])
    assert res1.exit_code == 2

    res2 = runner.invoke(app, ["run", "--repo", str(repo), "--max-targets", "0", "--db", str(db), "--offline"])
    assert res2.exit_code == 2
    assert not db.exists()


def test_wf04_cli_resume_allows_early_invalid_snapshot_checkpoint(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    db = tmp_path / "wf04_cli.db"
    conn = get_connection(db)
    init_db(conn)
    sq_repo = SQLiteRepository(conn)
    sq_repo.save_run(
        run_id="run-inv",
        repo_path=repo,
        current_commit="c1",
        base_commit="b1",
        branch_name="main",
        final_status="RUNNING",
    )
    sq_repo.save_checkpoint(
        state=WorkflowState(
            run_id="run-inv",
            repo_path=repo,
            snapshot=RepositorySnapshot(
                repo_path=repo,
                current_commit="c1",
                base_commit="b1",
                branch_name="main",
                source_tree_hash="h1",
                is_valid=False,
            ),
            final_status="FAILED",
            error_message="Syntax error",
        ),
        step_index=1,
        node_name="ingest_and_analyze_node",
    )
    conn.close()

    res = runner.invoke(app, ["resume", "run-inv", "--db", str(db), "--offline"])
    assert "latest checkpoint" not in res.output.lower()
    assert res.exit_code in (0, 1)


def test_factory_forwards_layout_and_image_tag(tmp_path: Path) -> None:
    """DFR-WP-02 (DEF-EX-02 / row 25): forward project_layout and image_tag to ExecutionService."""
    from agentic_test.core.models import ProjectLayout
    from agentic_test.cli.service_factory import default_create_workflow_engine

    repo = _make_repo(tmp_path)
    layout = ProjectLayout(source_roots=(Path("lib"),), layout_kind="custom")
    db = tmp_path / "dfr_wp02.db"
    engine = default_create_workflow_engine(
        db_path=db,
        repo_path=repo,
        offline=True,
        project_layout=layout,
        image_tag="custom-runner:9.9.9",
    )
    assert engine.execution_service is not None
    assert engine.execution_service._project_layout == layout
    assert engine.execution_service._image_tag == "custom-runner:9.9.9"
