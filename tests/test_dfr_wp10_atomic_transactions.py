"""DFR-WP-10 tests: atomic per-step SQLite transaction across repository and event store."""

from pathlib import Path
import pytest

from agentic_test.core.models import TestCandidate
from agentic_test.core.state import WorkflowState
from agentic_test.storage.database import get_connection, init_db
from agentic_test.storage.events import SQLiteEventStore
from agentic_test.storage.repository import SQLiteRepository


def test_dfr_wp10_transaction_rolls_back_all_writes_on_error(tmp_path: Path) -> None:
    db = tmp_path / "tx.db"
    conn = get_connection(db)
    init_db(conn)
    repo = SQLiteRepository(conn)
    es = SQLiteEventStore(conn)
    repo.save_run(
        run_id="r-tx",
        repo_path=tmp_path,
        current_commit="c1",
        base_commit="b1",
        branch_name="main",
        final_status="RUNNING",
    )

    cand = TestCandidate(
        candidate_id="cand-tx-1",
        run_id="r-tx",
        target_symbol_name="m.f",
        test_file_path=Path("tests/test_m.py"),
        candidate_code="def test_f() -> None: assert True\n",
    )
    es.set_transaction_check(lambda: repo.in_transaction)
    with pytest.raises(RuntimeError, match="boom"):
        with repo.transaction():
            repo.save_candidate(cand)
            es.emit_event(run_id="r-tx", event_type="NODE_COMPLETED", node_name="generate_tests_node", payload={})
            raise RuntimeError("boom")

    assert repo.get_candidates("r-tx") == []
    assert es.get_events("r-tx") == []
    conn.close()


def test_dfr_wp10_transaction_commits_together_on_success(tmp_path: Path) -> None:
    db = tmp_path / "tx_ok.db"
    conn = get_connection(db)
    init_db(conn)
    repo = SQLiteRepository(conn)
    es = SQLiteEventStore(conn)
    repo.save_run(
        run_id="r-ok",
        repo_path=tmp_path,
        current_commit="c1",
        base_commit="b1",
        branch_name="main",
        final_status="RUNNING",
    )
    cand = TestCandidate(
        candidate_id="cand-ok-1",
        run_id="r-ok",
        target_symbol_name="m.f",
        test_file_path=Path("tests/test_m.py"),
        candidate_code="def test_f() -> None: assert True\n",
    )
    es.set_transaction_check(lambda: repo.in_transaction)
    with repo.transaction():
        repo.save_candidate(cand)
        es.emit_event(run_id="r-ok", event_type="NODE_COMPLETED", node_name="generate_tests_node", payload={})
        repo.save_checkpoint(
            state=WorkflowState(run_id="r-ok", repo_path=tmp_path, candidates=(cand,)),
            step_index=3,
            node_name="generate_tests_node",
        )

    assert len(repo.get_candidates("r-ok")) == 1
    assert len(es.get_events("r-ok")) == 1
    assert repo.get_latest_checkpoint("r-ok") is not None
    conn.close()
