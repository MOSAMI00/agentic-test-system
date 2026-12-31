"""
Regression and acceptance tests for RC-WP-01 (Storage and Core: ST-01..ST-09, WF-08).
Note: CLI-side cleanup for ST-03 is owned by RC-WP-04 (ST-03 is PARTIAL after RC-WP-01 alone).
"""

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import sys
import pytest

from agentic_test.core.models import (
    ExecutionEvidence,
    FailureCategory,
    FailureDiagnosis,
    TestCandidate,
    TriageEngine,
    ValidationStatus,
)
from agentic_test.core.paths import is_excluded_path
from agentic_test.core.state import WorkflowState
from agentic_test.storage.database import get_connection, init_db
from agentic_test.storage.events import EventRecord, SQLiteEventStore
from agentic_test.storage.repository import SQLiteRepository


def _seed_run(repo: SQLiteRepository, run_id: str) -> None:
    repo.save_run(
        run_id=run_id,
        repo_path=Path("/repo"),
        current_commit="c1",
        base_commit="b1",
        branch_name="main",
    )


def _cand(cid: str, run_id: str, code: str = "def test_a(): pass") -> TestCandidate:
    return TestCandidate(
        candidate_id=cid,
        run_id=run_id,
        target_symbol_name="pkg.fn",
        test_file_path=Path("tests/test_a.py"),
        candidate_code=code,
        imports=(),
        validation_status=ValidationStatus.PASSED,
    )


def _ev(eid: str, run_id: str, cid: str | None = None, stderr: str = "") -> ExecutionEvidence:
    return ExecutionEvidence(
        evidence_id=eid,
        run_id=run_id,
        candidate_id=cid,
        exit_code=0,
        stdout="",
        stderr=stderr,
        duration_sec=0.1,
    )


def test_st01_excludes_db_sidecars_and_journal() -> None:
    for rel in (
        ".agentic_test.db",
        ".agentic_test.db-wal",
        ".agentic_test.db-shm",
        ".agentic_test.db-journal",
        "data.sqlite-wal",
        "data.sqlite-shm",
        "data.sqlite-journal",
    ):
        assert is_excluded_path(Path(rel)) is True, f"Expected excluded: {rel}"
    assert is_excluded_path(Path("src/app.py")) is False


def test_st02_initializes_schema_for_owned_connections(tmp_path: Path) -> None:
    db_file = tmp_path / "owned.db"
    repo_mem = SQLiteRepository(":memory:")
    repo_path = SQLiteRepository(db_file)
    es_mem = SQLiteEventStore(":memory:")
    es_path = SQLiteEventStore(tmp_path / "events.db")

    for r in (repo_mem, repo_path):
        assert r.get_run("missing") is None
    for es in (es_mem, es_path):
        assert es.get_events("missing") == []


def test_st03_ownership_and_cleanup_on_success_and_error(tmp_path: Path) -> None:
    db_file = tmp_path / "own_close.db"
    with SQLiteRepository(db_file) as repo:
        _seed_run(repo, "run-own")
    with pytest.raises(sqlite3.ProgrammingError):
        repo.connection.execute("SELECT 1")

    with pytest.raises(RuntimeError, match="boom"):
        with SQLiteRepository(tmp_path / "own_err.db") as repo_err:
            raise RuntimeError("boom")
    with pytest.raises(sqlite3.ProgrammingError):
        repo_err.connection.execute("SELECT 1")

    # Borrowed injected connection MUST stay open after exit
    ext_conn = get_connection(":memory:")
    init_db(ext_conn)
    with SQLiteRepository(ext_conn) as borrowed:
        assert borrowed.get_run("missing") is None
    assert ext_conn.execute("SELECT 1").fetchone()[0] == 1
    ext_conn.close()


def test_st04_creates_parent_dirs_preserving_memory_and_uri(tmp_path: Path) -> None:
    nested = tmp_path / "deep" / "dir" / "app.db"
    conn = get_connection(nested)
    try:
        assert nested.parent.is_dir()
        assert conn.execute("SELECT 1").fetchone()[0] == 1
    finally:
        conn.close()

    mem_conn = get_connection(":memory:")
    mem_conn.close()
    uri_conn = get_connection("file:rc_wp01_mem?mode=memory&cache=shared")
    uri_conn.close()


def test_st05_rejects_cross_run_and_allows_same_run_updates() -> None:
    conn = get_connection(":memory:")
    init_db(conn)
    repo = SQLiteRepository(conn)
    _seed_run(repo, "run-1")
    _seed_run(repo, "run-2")

    repo.save_candidate(_cand("c1", "run-1", "def test_v1(): pass"))
    repo.save_candidate(_cand("c1", "run-1", "def test_v2(): pass"))
    with pytest.raises(ValueError, match="ownership|run"):
        repo.save_candidate(_cand("c1", "run-2"))

    repo.save_evidence(_ev("e1", "run-1", "c1"))
    repo.save_evidence(_ev("e1", "run-1", "c1"))
    with pytest.raises(ValueError, match="ownership|run"):
        repo.save_evidence(_ev("e1", "run-2", None))

    d1 = FailureDiagnosis(
        diagnosis_id="d1",
        evidence_id="e1",
        canonical_category=FailureCategory.INVALID_GENERATED_TEST,
        confidence=0.8,
        triage_engine=TriageEngine.DETERMINISTIC_RULE,
        explanation="v1",
        is_application_bug=False,
    )
    repo.save_diagnosis(d1, run_id="run-1")
    repo.save_diagnosis(d1.model_copy(update={"explanation": "v2"}), run_id="run-1")
    # Cross-run diagnosis conflict where evidence belongs to run-1
    with pytest.raises(ValueError, match="Run consistency|ownership|run"):
        repo.save_diagnosis(d1, run_id="run-2")
    conn.close()


def test_st06_legacy_migration_persists_after_reopen(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE test_candidates (
            candidate_id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL,
            target_symbol TEXT NOT NULL,
            test_file_path TEXT NOT NULL,
            candidate_code TEXT NOT NULL,
            validation_status TEXT NOT NULL,
            quarantine_reason TEXT,
            retry_count INTEGER DEFAULT 0,
            created_at TIMESTAMP NOT NULL
        );
        """
    )
    conn.commit()
    init_db(conn)
    conn.close()

    reopened = sqlite3.connect(str(db_file))
    try:
        cols = [r[1] for r in reopened.execute("PRAGMA table_info(test_candidates);").fetchall()]
    finally:
        reopened.close()
    assert "imports" in cols


def test_st07_latest_inserted_checkpoint_with_lower_step_wins() -> None:
    conn = get_connection(":memory:")
    init_db(conn)
    repo = SQLiteRepository(conn)
    _seed_run(repo, "run-cp")
    state = WorkflowState(run_id="run-cp", repo_path=Path("/repo"))
    t = datetime(2026, 1, 1, tzinfo=timezone.utc)
    repo.save_checkpoint(state=state, step_index=3, node_name="generate_tests_node", checkpoint_id="cp-z", created_at=t)
    repo.save_checkpoint(state=state, step_index=1, node_name="ingest_and_analyze_node", checkpoint_id="cp-a", created_at=t)
    latest = repo.get_latest_checkpoint("run-cp")
    assert latest is not None
    assert latest.step_index == 1
    assert latest.checkpoint_id == "cp-a"
    conn.close()


def test_st08_event_payload_immutability_and_json() -> None:
    conn = get_connection(":memory:")
    init_db(conn)
    es = SQLiteEventStore(conn)
    repo = SQLiteRepository(conn)
    _seed_run(repo, "run-ev")

    nested = {"items": [1, 2], "meta": {"k": "v"}}
    rec = es.emit_event(run_id="run-ev", event_type="INFO", payload=nested)
    nested["items"].append(99)  # type: ignore[attr-defined]
    nested["meta"]["k"] = "mutated"  # type: ignore[index]

    assert rec.payload["items"] == (1, 2)
    assert rec.payload["meta"]["k"] == "v"
    with pytest.raises(TypeError):
        rec.payload["meta"]["k"] = "bad"
    with pytest.raises((TypeError, AttributeError)):
        rec.payload["items"].append(4)

    fetched = es.get_events("run-ev")
    assert fetched[0].payload == {"items": [1, 2], "meta": {"k": "v"}}
    conn.close()


def test_st09_posix_db_permissions_and_raw_evidence_preserved(tmp_path: Path) -> None:
    db_file = tmp_path / "perm.db"
    conn = get_connection(db_file)
    init_db(conn)
    repo = SQLiteRepository(conn)
    _seed_run(repo, "run-raw")
    fake_secret = "sk-proj-RAWEXECTESTKEY1234567890ABCDEF"
    repo.save_evidence(_ev("ev-raw", "run-raw", stderr=f"Bearer {fake_secret}"))
    got = repo.get_evidence("ev-raw")
    assert got is not None
    assert fake_secret in got.stderr
    conn.close()

    if sys.platform == "win32":
        pytest.skip("POSIX 0o600 mode bits are not enforced on Windows")
    mode = db_file.stat().st_mode & 0o777
    assert mode == 0o600


def test_wf08_legacy_evidence_preserves_caller_dict() -> None:
    ev = _ev("ev-leg", "run-leg")
    caller_data = {"run_id": "run-leg", "repo_path": Path("/repo"), "evidence": ev}
    st = WorkflowState.model_validate(caller_data)
    assert st.evidences == (ev,)
    assert "evidence" in caller_data
    assert "evidences" not in caller_data
