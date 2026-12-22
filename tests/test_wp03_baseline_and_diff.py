"""
Focused regression tests for WP-03:
- A-01b: Explicit --base CLI forwarding, CONFIG_MODE payload, invalid-ref exit code 2,
         and backward-compatible WorkflowState checkpoint loading without base_commit.
- A-01a: Default HEAD baseline on clean/dirty repos; explicit HEAD~1 for committed changes.
- A-19c: NUL-delimited ls-files -z, command-local core.quotepath=false, non-ASCII paths,
         spaces including literal ' b/', and C-style quoted Git headers.
- A-02b: Unconditional '+' prefix on leading-plus lines and 0,0 hunk for zero-byte untracked files.
- A-02a: Option 1 explicit ChangeType.RENAMED & DiffHunk.old_file_path for pure and edited renames,
         plus baseline-failure safety (no fabricated deletions, snapshot invalidated).
"""

import json
from pathlib import Path
from unittest.mock import MagicMock

from git import Repo
import pytest
from typer.testing import CliRunner

from agentic_test.analysis.discovery import TestDiscovery
from agentic_test.analysis.git_service import GitService, _unquote_git_path
from agentic_test.analysis.service import AnalysisService
from agentic_test.cli.app import app
from agentic_test.core.models import (
    BaselineCoverageMap,
    ChangeType,
    DiffHunk,
    RepositoryValidationError,
    SymbolCoverageContexts,
    WorkflowRoute,
)
from agentic_test.core.state import WorkflowState
from agentic_test.planning.planner import ExecutionPlanner
from agentic_test.storage.database import init_database
from agentic_test.storage.events import SQLiteEventStore
from agentic_test.workflow.nodes import ingest_and_analyze_node


runner = CliRunner()


# ---------------------------------------------------------------------------
# A-01b & A-01a: Explicit --base, invalid-ref exit 2, checkpoint compat, HEAD default
# ---------------------------------------------------------------------------

def test_a01b_checkpoint_without_base_commit_loads_cleanly(tmp_path: Path) -> None:
    legacy_payload = {
        "run_id": "run-legacy",
        "repo_path": str(tmp_path),
        "bootstrap": False,
        "max_targets": 5,
        "final_status": "INITIALIZED",
    }
    state = WorkflowState.model_validate_json(json.dumps(legacy_payload))
    assert state.base_commit is None


def test_a01b_cli_invalid_base_exits_2_without_falling_back(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "app.py").write_text("def a() -> int:\n    return 1\n", encoding="utf-8")
    repo = Repo.init(repo_dir)
    repo.index.add(["app.py"])
    repo.index.commit("Initial")

    db_path = tmp_path / "test.db"
    result = runner.invoke(
        app,
        ["run", "--repo", str(repo_dir), "--db", str(db_path), "--offline", "--base", "no-such-ref-xyz"],
    )
    assert result.exit_code == 2
    assert "no-such-ref-xyz" in result.output or "Invalid --base" in result.output


def test_a01b_and_a01a_cli_base_forwarding_and_head_default(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo_multi"
    repo_dir.mkdir()
    app_file = repo_dir / "app.py"
    app_file.write_text("def calc() -> int:\n    return 1\n", encoding="utf-8")
    repo = Repo.init(repo_dir)
    repo.index.add(["app.py"])
    c1 = repo.index.commit("Commit 1").hexsha

    app_file.write_text("def calc() -> int:\n    return 2\n", encoding="utf-8")
    repo.index.add(["app.py"])
    c2 = repo.index.commit("Commit 2").hexsha

    # 1. Default HEAD on clean multi-commit repo yields 0 hunks & ROUTE_NO_OP
    snap_default = AnalysisService().analyze(repo_dir)
    assert snap_default.base_commit == c2
    assert snap_default.diff_hunks == ()
    assert ExecutionPlanner().plan(snap_default).route == WorkflowRoute.ROUTE_NO_OP

    # 2. Explicit --base HEAD~1 forwarded via WorkflowState -> ingest_and_analyze_node
    state = WorkflowState(run_id="r1", repo_path=repo_dir, base_commit="HEAD~1")
    updated = ingest_and_analyze_node(state, AnalysisService())
    assert updated.snapshot is not None
    assert updated.snapshot.base_commit == c1
    assert [s.qualified_name for s in updated.snapshot.affected_symbols] == ["app.calc"]

    # 3. CLI run records requested base in CONFIG_MODE payload
    db_path = tmp_path / "cli_base.db"
    result = runner.invoke(
        app,
        ["run", "--repo", str(repo_dir), "--db", str(db_path), "--offline", "--base", "HEAD~1"],
    )
    assert result.exit_code == 0
    conn = init_database(db_path)
    events = SQLiteEventStore(conn).get_events(
        conn.execute("SELECT run_id FROM runs LIMIT 1").fetchone()[0]
    )
    config_ev = next(e for e in events if e.event_type == "CONFIG_MODE")
    assert config_ev.payload["base"] == "HEAD~1"

    # 4. Staged and unstaged local changes remain visible under default HEAD
    staged_file = repo_dir / "staged.py"
    staged_file.write_text("def s() -> int:\n    return 1\n", encoding="utf-8")
    repo.index.add(["staged.py"])
    app_file.write_text("def calc() -> int:\n    return 3\n", encoding="utf-8")
    local_hunks = GitService(repo_dir).compute_diff()
    changed_paths = {h.file_path for h in local_hunks}
    assert Path("staged.py") in changed_paths
    assert Path("app.py") in changed_paths


# ---------------------------------------------------------------------------
# A-19c: Non-ASCII paths, literal ' b/' segment, and C-quoted Git headers
# ---------------------------------------------------------------------------

def test_a19c_non_ascii_spaces_b_slash_and_quoted_headers(tmp_path: Path) -> None:
    repo_dir = tmp_path / "paths_repo"
    non_ascii_dir = repo_dir / "src" / "حسابات"
    tricky_dir = repo_dir / "src" / "rev b"
    non_ascii_dir.mkdir(parents=True)
    tricky_dir.mkdir(parents=True)

    f_ar = non_ascii_dir / "calc.py"
    f_b = tricky_dir / "calc.py"
    f_ar.write_text("def f() -> int:\n    return 1\n", encoding="utf-8")
    f_b.write_text("def g() -> int:\n    return 1\n", encoding="utf-8")

    repo = Repo.init(repo_dir)
    repo.index.add([str(f_ar.relative_to(repo_dir)), str(f_b.relative_to(repo_dir))])
    repo.index.commit("Initial")

    svc = GitService(repo_dir)
    tracked = set(svc.list_tracked_files())
    assert Path("src/حسابات/calc.py") in tracked
    assert Path("src/rev b/calc.py") in tracked

    f_ar.write_text("def f() -> int:\n    return 2\n", encoding="utf-8")
    f_b.write_text("def g() -> int:\n    return 2\n", encoding="utf-8")
    hunks = svc.compute_diff()
    hunk_paths = {h.file_path for h in hunks}
    assert Path("src/حسابات/calc.py") in hunk_paths
    assert Path("src/rev b/calc.py") in hunk_paths

    # C-style quoted Git header decoding
    quoted = '"src/\\330\\255\\330\\263/calc.py"'
    assert _unquote_git_path(quoted) == "src/حس/calc.py"

    raw_quoted_diff = (
        'diff --git "a/src/\\330\\255\\330\\263/calc.py" "b/src/\\330\\255\\330\\263/calc.py"\n'
        "index 1111111..2222222 100644\n"
        '--- "a/src/\\330\\255\\330\\263/calc.py"\n'
        '+++ "b/src/\\330\\255\\330\\263/calc.py"\n'
        "@@ -1,2 +1,2 @@\n"
        "-x = 1\n"
        "+x = 2\n"
    )
    parsed = svc._parse_unified_diff(raw_quoted_diff)
    assert len(parsed) == 1
    assert parsed[0].file_path == Path("src/حس/calc.py")
    assert parsed[0].change_type == ChangeType.MODIFIED


# ---------------------------------------------------------------------------
# A-02b: Leading-plus lines and zero-byte untracked files
# ---------------------------------------------------------------------------

def test_a02b_untracked_leading_plus_and_zero_byte_file(tmp_path: Path) -> None:
    repo_dir = tmp_path / "untracked_repo"
    repo_dir.mkdir()
    (repo_dir / "seed.py").write_text("SEED = 1\n", encoding="utf-8")
    repo = Repo.init(repo_dir)
    repo.index.add(["seed.py"])
    repo.index.commit("Seed")

    plus_file = repo_dir / "plus.py"
    plus_file.write_text("+1\n", encoding="utf-8")
    empty_file = repo_dir / "__init__.py"
    empty_file.write_bytes(b"")

    hunks = GitService(repo_dir).compute_diff()
    plus_hunk = next(h for h in hunks if h.file_path == Path("plus.py"))
    assert plus_hunk.change_type == ChangeType.ADDED
    assert "++1" in plus_hunk.content

    empty_hunk = next(h for h in hunks if h.file_path == Path("__init__.py"))
    assert empty_hunk.change_type == ChangeType.ADDED
    assert empty_hunk.new_start == 0
    assert empty_hunk.new_lines == 0
    assert empty_hunk.content == "@@ -0,0 +0,0 @@"


# ---------------------------------------------------------------------------
# A-02a Option 1: Pure rename, rename with edit, and baseline-failure safety
# ---------------------------------------------------------------------------

def test_a02a_pure_rename_and_edited_rename_through_planning(tmp_path: Path) -> None:
    repo_dir = tmp_path / "rename_repo"
    pkg = repo_dir / "src" / "pkg"
    tests_dir = repo_dir / "tests"
    pkg.mkdir(parents=True)
    tests_dir.mkdir(parents=True)

    old_file = pkg / "old_mod.py"
    old_file.write_text(
        "def alpha(x: int) -> int:\n"
        "    return x + 1\n\n"
        "def beta(x: int) -> int:\n"
        "    return x + 2\n",
        encoding="utf-8",
    )
    test_file = tests_dir / "test_old.py"
    test_file.write_text(
        "from pkg.old_mod import alpha, beta\n"
        "def test_alpha(): assert alpha(1) == 2\n"
        "def test_beta(): assert beta(1) == 3\n",
        encoding="utf-8",
    )
    repo = Repo.init(repo_dir)
    repo.index.add(["src/pkg/old_mod.py", "tests/test_old.py"])
    base_sha = repo.index.commit("Initial").hexsha

    # 1. Pure 100% rename (no text hunks)
    repo.git.mv("src/pkg/old_mod.py", "src/pkg/new_mod.py")
    snap_pure = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert snap_pure.is_valid is True
    assert any(
        h.change_type == ChangeType.RENAMED
        and h.file_path == Path("src/pkg/new_mod.py")
        and h.old_file_path == Path("src/pkg/old_mod.py")
        for h in snap_pure.diff_hunks
    )
    # Old-module identities recorded in deleted_symbols; unchanged moved functions NOT affected
    assert {s.qualified_name for s in snap_pure.deleted_symbols} == {
        "pkg.old_mod.alpha",
        "pkg.old_mod.beta",
    }
    assert snap_pure.affected_symbols == ()

    alpha_del = next(s for s in snap_pure.deleted_symbols if s.qualified_name == "pkg.old_mod.alpha")
    assert alpha_del.body_start_line is not None
    cov_pure = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/pkg/old_mod.py"),
                line_contexts=((alpha_del.body_start_line, ("tests/test_old_mod.py::test_alpha|run",)),),
            ),
        ),
        exit_code=0,
    )
    plan_pure = ExecutionPlanner().plan(snap_pure, baseline_coverage=cov_pure)
    assert plan_pure.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION

    # 2. Recognized rename with edit (<100% similarity)
    new_file = pkg / "new_mod.py"
    new_file.write_text(
        "def alpha(x: int) -> int:\n"
        "    return x + 100\n\n"
        "def beta(x: int) -> int:\n"
        "    return x + 2\n",
        encoding="utf-8",
    )
    snap_edit = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert snap_edit.is_valid is True
    assert any(
        h.change_type == ChangeType.RENAMED
        and h.file_path == Path("src/pkg/new_mod.py")
        and h.old_file_path == Path("src/pkg/old_mod.py")
        for h in snap_edit.diff_hunks
    )
    assert {s.qualified_name for s in snap_edit.deleted_symbols} == {
        "pkg.old_mod.alpha",
        "pkg.old_mod.beta",
    }
    assert [s.qualified_name for s in snap_edit.affected_symbols] == ["pkg.new_mod.alpha"]


def test_a02a_rename_baseline_failure_infers_no_deletion(tmp_path: Path) -> None:
    repo_dir = tmp_path / "rename_fail_repo"
    pkg = repo_dir / "src" / "pkg"
    pkg.mkdir(parents=True)
    old_file = pkg / "old_mod.py"
    old_file.write_text("def keep() -> int:\n    return 1\n", encoding="utf-8")
    repo = Repo.init(repo_dir)
    repo.index.add(["src/pkg/old_mod.py"])
    base_sha = repo.index.commit("Initial").hexsha

    repo.git.mv("src/pkg/old_mod.py", "src/pkg/new_mod.py")

    real_git = GitService(repo_dir)
    wrapped_git = MagicMock(wraps=real_git)
    wrapped_git.get_file_content_at_commit.side_effect = RepositoryValidationError(
        "simulated git blob read failure on old_mod.py"
    )

    snap = AnalysisService(git_service=wrapped_git).analyze(repo_dir, base_commit=base_sha)
    assert snap.is_valid is False
    assert snap.deleted_symbols == ()
    assert any("old_mod.py" in e and "[base:" in e for e in snap.syntax_errors)
