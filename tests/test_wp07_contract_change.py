"""
Focused regression tests for WP-07 (#26 A-13):
- Parameter, default-value, return-annotation, and decorator drift flags.
- Body-only edit sets is_body_only=True without promotion.
- Pure @staticmethod deletion sets decorators_changed=True and promotes surviving symbol to affected_symbols.
- Zero extra git subprocess calls during AnalysisService.analyze().
- Baseline failure fabricates zero ContractChange entries and follows A-07a/A-07b.
- Renamed file uses historical baseline path without fabricated drift.
- Legacy SQLite checkpoint without contract_changes loads with ().
- CognitiveLLMClassifier prompt renders advisory, non-prescriptive evidence framing.
- SEC-03 / FR-20 invariant: accidental signature break can still be diagnosed APPLICATION_BUG.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Optional, Type, TypeVar
from unittest.mock import MagicMock

from git import Repo
from pydantic import BaseModel

from agentic_test.analysis.git_service import GitService
from agentic_test.analysis.service import AnalysisService
from agentic_test.core.models import (
    ContractChange,
    ExecutionEvidence,
    FailureCategory,
    RepositoryValidationError,
    TriageEngine,
)
from agentic_test.diagnosis.llm_classifier import DiagnosisResponseSchema
from agentic_test.diagnosis.service import DiagnosisService
from agentic_test.storage.database import init_database
from agentic_test.storage.repository import SQLiteRepository

T = TypeVar("T", bound=BaseModel)


class _RecordingLLM:
    def __init__(self, response: DiagnosisResponseSchema) -> None:
        self._response = response
        self.last_prompt: Optional[str] = None

    def generate_structured(
        self,
        prompt: str,
        system_instruction: str,
        response_schema: Type[T],
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> T:
        self.last_prompt = prompt
        return response_schema.model_validate(self._response.model_dump())

    def estimate_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)


def test_a13_contract_change_flags_and_pure_decorator_deletion(tmp_path: Path) -> None:
    repo_dir = tmp_path / "cc_repo"
    (repo_dir / "src").mkdir(parents=True)
    mod = repo_dir / "src" / "ops.py"
    mod.write_text(
        "def p_fn(a: int) -> int:\n"
        "    return a\n\n"
        "def d_fn(a: int = 1) -> int:\n"
        "    return a\n\n"
        "def r_fn(a: int) -> int:\n"
        "    return a\n\n"
        "def b_fn(a: int) -> int:\n"
        "    return a + 1\n\n"
        "class Helper:\n"
        "    @staticmethod\n"
        "    def util(x: int) -> int:\n"
        "        return x\n",
        encoding="utf-8",
    )
    repo = Repo.init(repo_dir)
    repo.index.add(["src/ops.py"])
    base_sha = repo.index.commit("Initial").hexsha

    # Modify param, default, return annotation, body-only, and delete @staticmethod purely
    mod.write_text(
        "def p_fn(a: int, b: str) -> int:\n"
        "    return a\n\n"
        "def d_fn(a: int = 99) -> int:\n"
        "    return a\n\n"
        "def r_fn(a: int) -> float:\n"
        "    return float(a)\n\n"
        "def b_fn(a: int) -> int:\n"
        "    return a + 2\n\n"
        "class Helper:\n"
        "    def util(x: int) -> int:\n"
        "        return x\n",
        encoding="utf-8",
    )

    real_git = GitService(repo_dir)
    wrapped_git = MagicMock(wraps=real_git)
    snap = AnalysisService(git_service=wrapped_git).analyze(repo_dir, base_commit=base_sha)
    assert snap.is_valid is True
    # Zero extra git blob fetches beyond the single reconciliation fetch for src/ops.py
    assert wrapped_git.get_file_content_at_commit.call_count == 1

    by_name = {c.qualified_name: c for c in snap.contract_changes}
    assert by_name["ops.p_fn"].parameters_changed is True
    assert by_name["ops.p_fn"].is_body_only is False

    assert by_name["ops.d_fn"].defaults_changed is True
    assert by_name["ops.d_fn"].is_body_only is False

    assert by_name["ops.r_fn"].return_annotation_changed is True
    assert by_name["ops.r_fn"].is_body_only is False

    assert by_name["ops.b_fn"].is_body_only is True

    util_cc = by_name["ops.Helper.util"]
    assert util_cc.decorators_changed is True
    assert util_cc.is_body_only is False
    # Pure @staticmethod deletion promoted surviving method into affected_symbols
    assert "ops.Helper.util" in {s.qualified_name for s in snap.affected_symbols}


def test_a13_baseline_failure_and_rename_do_not_fabricate_contract_changes(tmp_path: Path) -> None:
    repo_dir = tmp_path / "cc_fail_repo"
    (repo_dir / "src").mkdir(parents=True)
    old_file = repo_dir / "src" / "old.py"
    old_file.write_text("def keep() -> int:\n    return 1\n", encoding="utf-8")
    repo = Repo.init(repo_dir)
    repo.index.add(["src/old.py"])
    base_sha = repo.index.commit("Initial").hexsha

    # 1. Baseline failure fabricates zero contract changes and invalidates snapshot
    old_file.write_text("def keep() -> str:\n    return '1'\n", encoding="utf-8")
    wrapped_git = MagicMock(wraps=GitService(repo_dir))
    wrapped_git.get_file_content_at_commit.side_effect = RepositoryValidationError("git read boom")
    snap_fail = AnalysisService(git_service=wrapped_git).analyze(repo_dir, base_commit=base_sha)
    assert snap_fail.is_valid is False
    assert snap_fail.contract_changes == ()
    assert snap_fail.deleted_symbols == ()

    # 2. Pure rename produces no fabricated ContractChange
    repo.git.reset("--hard", base_sha)
    repo.git.mv("src/old.py", "src/new.py")
    snap_mv = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert snap_mv.is_valid is True
    assert snap_mv.contract_changes == ()
    assert {s.qualified_name for s in snap_mv.deleted_symbols} == {"old.keep"}


def test_a13_legacy_checkpoint_without_contract_changes_loads(tmp_path: Path) -> None:
    conn = init_database(tmp_path / "legacy_wp07.db")
    repo = SQLiteRepository(conn)
    repo.save_run(
        run_id="run-legacy-wp07",
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        final_status="INITIALIZED",
    )
    payload = {
        "run_id": "run-legacy-wp07",
        "repo_path": str(tmp_path),
        "snapshot": {
            "repo_path": str(tmp_path),
            "current_commit": "1" * 40,
            "base_commit": "0" * 40,
            "branch_name": "main",
            "source_tree_hash": "a" * 64,
            "is_valid": True,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        "final_status": "INITIALIZED",
    }
    conn.execute(
        "INSERT INTO checkpoints (checkpoint_id, run_id, step_index, node_name, state_payload, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        ("cp-1", "run-legacy-wp07", 1, "ingest_and_analyze", json.dumps(payload), datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    loaded = repo.get_latest_checkpoint("run-legacy-wp07")
    assert loaded is not None
    assert loaded.state.snapshot is not None
    assert loaded.state.snapshot.contract_changes == ()


def test_a13_advisory_prompt_framing_and_sec03_application_bug_preserved() -> None:
    cc = ContractChange(
        qualified_name="billing.charge",
        old_signature="def charge(amount: int) -> bool",
        new_signature="def charge(amount: int, currency: str) -> bool",
        parameters_changed=True,
        is_body_only=False,
    )
    ev = ExecutionEvidence(
        evidence_id="ev-1",
        run_id="run-1",
        exit_code=1,
        stdout="",
        stderr="",
        traceback="TypeError: charge() missing 1 required positional argument: 'currency'",
        duration_sec=0.1,
        timed_out=False,
    )
    fake_llm = _RecordingLLM(
        DiagnosisResponseSchema(
            category=FailureCategory.APPLICATION_BUG,
            confidence=0.92,
            explanation="Accidental breaking signature change removed backward compatibility.",
        )
    )
    diag_svc = DiagnosisService(llm_service=fake_llm)
    diag = diag_svc.diagnose(evidence=ev, target_symbol="billing.charge", contract_changes=(cc,))

    # SEC-03 / FR-20: signature drift never overrides APPLICATION_BUG
    assert diag.triage_engine == TriageEngine.COGNITIVE_LLM
    assert diag.canonical_category == FailureCategory.APPLICATION_BUG
    assert diag.is_application_bug is True

    # Prompt framing is strictly advisory and non-prescriptive
    assert fake_llm.last_prompt is not None
    assert "CONTRACT CHANGE EVIDENCE (ADVISORY)" in fake_llm.last_prompt
    assert "intentional API evolution or an accidental regression (APPLICATION_BUG)" in fake_llm.last_prompt
    assert "Do NOT treat contract drift as automatic proof of TEST_OUTDATED" in fake_llm.last_prompt
    assert "billing.charge" in fake_llm.last_prompt
    assert "parameters_changed" in fake_llm.last_prompt
