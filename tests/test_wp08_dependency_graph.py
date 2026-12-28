"""
Focused regression tests for WP-08 (#27 A-12a, #28 A-12b):
- Static forward resolution: relative imports, type annotations, class bases,
  intra-class self.__init__ visibility, stdlib filtering, dynamic getattr safety.
- Cycle safety on mutual imports (a.py <-> b.py).
- ContextAssembler renders Dependencies: and preserves Tier-1 pruning (<= 4,000 tokens).
- Private helper lifting (up to 2 hops) triggers covered public caller regression tests.
- git mv old-module importer triggers upstream regression test.
- 25-caller shared utility caps indirect_affected_symbols at 15 and keeps len(plan.target_symbols) <= 1.
- Legacy SQLite checkpoint without indirect_affected_symbols loads cleanly as ().
- Zero extra Git subprocess calls beyond existing baseline reconciliation.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import MagicMock

from git import Repo

from agentic_test.analysis.git_service import GitService
from agentic_test.analysis.service import AnalysisService
from agentic_test.core.models import (
    BaselineCoverageMap,
    ChangeType,
    DiffHunk,
    SymbolCoverageContexts,
    WorkflowRoute,
)
from agentic_test.generation.context import ContextAssembler
from agentic_test.planning.planner import ExecutionPlanner
from agentic_test.storage.database import init_database
from agentic_test.storage.repository import SQLiteRepository


def test_a12a_forward_resolution_relative_annotations_bases_init_stdlib_dynamic(
    tmp_path: Path,
) -> None:
    repo_dir = tmp_path / "dep_repo"
    (repo_dir / "src" / "pkg" / "sub").mkdir(parents=True)
    (repo_dir / "src" / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo_dir / "src" / "pkg" / "sub" / "__init__.py").write_text("", encoding="utf-8")

    (repo_dir / "src" / "pkg" / "models.py").write_text(
        "class BaseEntity:\n"
        "    pass\n\n"
        "class Cart(BaseEntity):\n"
        "    def __init__(self, total: int) -> None:\n"
        "        self.total = total\n\n"
        "    def amount(self) -> int:\n"
        "        return self.total\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "pkg" / "sub" / "pricing.py").write_text(
        "import os\n"
        "from typing import Optional\n"
        "from ..models import Cart\n\n"
        "def apply_discount(cart: Cart, name: str) -> Optional[int]:\n"
        "    _ = os.getcwd()\n"
        "    _ = getattr(cart, name, None)\n"
        "    return cart.amount()\n",
        encoding="utf-8",
    )

    repo = Repo.init(repo_dir)
    repo.index.add(
        [
            "src/pkg/__init__.py",
            "src/pkg/sub/__init__.py",
            "src/pkg/models.py",
            "src/pkg/sub/pricing.py",
        ]
    )
    repo.index.commit("Initial")

    snap = AnalysisService().analyze(repo_dir)
    assert snap.is_valid is True
    by_name = {s.qualified_name: s for s in snap.all_symbols}

    cart_deps = "\n".join(by_name["pkg.models.Cart"].dependencies)
    assert "pkg.models.BaseEntity" in cart_deps

    amount_deps = "\n".join(by_name["pkg.models.Cart.amount"].dependencies)
    assert "pkg.models.Cart.__init__" in amount_deps

    pricing_deps = "\n".join(by_name["pkg.sub.pricing.apply_discount"].dependencies)
    assert "pkg.models.Cart" in pricing_deps
    assert "os" not in pricing_deps
    assert "typing" not in pricing_deps


def test_a12a_mutual_import_cycle_safety(tmp_path: Path) -> None:
    repo_dir = tmp_path / "cycle_repo"
    (repo_dir / "src").mkdir(parents=True)
    (repo_dir / "src" / "a.py").write_text(
        "from b import helper_b\n\n"
        "def helper_a() -> int:\n"
        "    return helper_b()\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "b.py").write_text(
        "from a import helper_a\n\n"
        "def helper_b() -> int:\n"
        "    return helper_a()\n",
        encoding="utf-8",
    )

    repo = Repo.init(repo_dir)
    repo.index.add(["src/a.py", "src/b.py"])
    repo.index.commit("Initial")

    snap = AnalysisService().analyze(repo_dir)
    assert snap.is_valid is True
    by_name = {s.qualified_name: s for s in snap.all_symbols}
    assert any("b.helper_b" in d for d in by_name["a.helper_a"].dependencies)
    assert any("a.helper_a" in d for d in by_name["b.helper_b"].dependencies)


def test_a12a_context_assembler_renders_dependencies_and_prunes_tier1(tmp_path: Path) -> None:
    repo_dir = tmp_path / "ctx_repo"
    (repo_dir / "src").mkdir(parents=True)
    (repo_dir / "src" / "collab.py").write_text(
        "def compute_tax(amount: int) -> int:\n"
        "    return amount // 10\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "billing.py").write_text(
        "from collab import compute_tax\n\n"
        "def total(amount: int) -> int:\n"
        "    return amount + compute_tax(amount)\n",
        encoding="utf-8",
    )
    repo = Repo.init(repo_dir)
    repo.index.add(["src/collab.py", "src/billing.py"])
    repo.index.commit("Initial")

    snap = AnalysisService().analyze(repo_dir)
    by_name = {s.qualified_name: s for s in snap.all_symbols}
    target = by_name["billing.total"]
    assert any("collab.compute_tax" in d for d in target.dependencies)

    assembler = ContextAssembler()
    small_hunk = DiffHunk(
        file_path=Path("src/billing.py"),
        old_start=3,
        old_lines=1,
        new_start=3,
        new_lines=1,
        change_type=ChangeType.MODIFIED,
        content="+ return amount + compute_tax(amount)",
    )
    small_ctx = assembler.assemble(
        target_symbol=target,
        repo_root=repo_dir,
        diff_hunks=(small_hunk,),
    )
    prompt = assembler.format_prompt(small_ctx)
    assert "Dependencies:" in prompt
    assert "collab.compute_tax" in prompt

    # Force Tier-1 pruning by supplying large test samples so total exceeds 4,000 tokens
    large_sample = "# existing test sample padding line\n" * 500
    pruned_ctx = assembler.assemble(
        target_symbol=target,
        repo_root=repo_dir,
        diff_hunks=(small_hunk,),
        existing_test_samples=(large_sample,),
    )
    assert pruned_ctx.dependencies == target.dependencies
    assert pruned_ctx.existing_test_samples == ()
    assert pruned_ctx.token_count <= 4000


def test_a12b_private_helper_lifting_triggers_public_caller_regression(tmp_path: Path) -> None:
    repo_dir = tmp_path / "lift_repo"
    (repo_dir / "src").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    auth_file = repo_dir / "src" / "auth.py"
    auth_file.write_text(
        "def _inner(token: str) -> str:\n"
        "    return token.strip()\n\n"
        "def _parse_claims(token: str) -> str:\n"
        "    return _inner(token)\n\n"
        "def verify_session(token: str) -> bool:\n"
        "    return bool(_parse_claims(token))\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_auth.py").write_text(
        "from auth import verify_session\n\n"
        "def test_verify_session() -> None:\n"
        "    assert verify_session('ok') is True\n",
        encoding="utf-8",
    )

    repo = Repo.init(repo_dir)
    repo.index.add(["src/auth.py", "tests/test_auth.py"])
    base_sha = repo.index.commit("Initial").hexsha

    # Modify only the 2-hop nested private helper _inner
    auth_file.write_text(
        "def _inner(token: str) -> str:\n"
        "    return token.strip().lower()\n\n"
        "def _parse_claims(token: str) -> str:\n"
        "    return _inner(token)\n\n"
        "def verify_session(token: str) -> bool:\n"
        "    return bool(_parse_claims(token))\n",
        encoding="utf-8",
    )

    real_git = GitService(repo_dir)
    wrapped_git = MagicMock(wraps=real_git)
    snap = AnalysisService(git_service=wrapped_git).analyze(repo_dir, base_commit=base_sha)
    assert snap.is_valid is True
    # Only the single existing reconciliation blob fetch for src/auth.py
    assert wrapped_git.get_file_content_at_commit.call_count == 1

    indirect_names = {s.qualified_name for s in snap.indirect_affected_symbols}
    assert "auth.verify_session" in indirect_names

    verify_sym = next(s for s in snap.indirect_affected_symbols if s.qualified_name == "auth.verify_session")
    assert verify_sym.body_start_line is not None
    baseline_cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/auth.py"),
                line_contexts=((verify_sym.body_start_line, ("tests/test_auth.py::test_verify_session|run",)),),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=baseline_cov)
    assert Path("tests/test_auth.py") in plan.existing_tests_to_run
    # Indirect caller must not be added to generation target_symbols (INV-03)
    assert "auth.verify_session" not in {s.qualified_name for s in plan.target_symbols}


def test_a12b_git_mv_triggers_old_module_importer_regression(tmp_path: Path) -> None:
    repo_dir = tmp_path / "mv_repo"
    (repo_dir / "src").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    (repo_dir / "src" / "legacy.py").write_text(
        "def old_fn() -> int:\n    return 42\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "consumer.py").write_text(
        "from legacy import old_fn\n\n"
        "def run_consumer() -> int:\n"
        "    return old_fn()\n",
        encoding="utf-8",
    )
    (repo_dir / "tests" / "test_consumer.py").write_text(
        "from consumer import run_consumer\n\n"
        "def test_run_consumer() -> None:\n"
        "    assert run_consumer() == 42\n",
        encoding="utf-8",
    )

    repo = Repo.init(repo_dir)
    repo.index.add(["src/legacy.py", "src/consumer.py", "tests/test_consumer.py"])
    base_sha = repo.index.commit("Initial").hexsha

    repo.git.mv("src/legacy.py", "src/modern.py")
    snap = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert snap.is_valid is True
    assert "consumer.run_consumer" in {s.qualified_name for s in snap.indirect_affected_symbols}

    consumer_sym = next(s for s in snap.indirect_affected_symbols if s.qualified_name == "consumer.run_consumer")
    assert consumer_sym.body_start_line is not None
    baseline_cov = BaselineCoverageMap(
        files=(
            SymbolCoverageContexts(
                file_path=Path("src/consumer.py"),
                line_contexts=((consumer_sym.body_start_line, ("tests/test_consumer.py::test_run_consumer|run",)),),
            ),
        ),
        exit_code=0,
    )
    plan = ExecutionPlanner().plan(snap, baseline_coverage=baseline_cov)
    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert Path("tests/test_consumer.py") in plan.existing_tests_to_run
    assert plan.target_symbols == ()


def test_a12b_fanout_cap_prevents_target_symbol_explosion(tmp_path: Path) -> None:
    repo_dir = tmp_path / "fanout_repo"
    (repo_dir / "src").mkdir(parents=True)
    util_file = repo_dir / "src" / "shared_util.py"
    util_file.write_text("def log_msg(msg: str) -> str:\n    return msg\n", encoding="utf-8")

    files = ["src/shared_util.py"]
    for i in range(25):
        rel = f"src/caller_{i:02d}.py"
        (repo_dir / rel).write_text(
            "from shared_util import log_msg\n\n"
            f"def use_{i:02d}() -> str:\n"
            f"    return log_msg('{i}')\n",
            encoding="utf-8",
        )
        files.append(rel)

    repo = Repo.init(repo_dir)
    repo.index.add(files)
    base_sha = repo.index.commit("Initial").hexsha

    util_file.write_text(
        "def log_msg(msg: str) -> str:\n    return f'[info] {msg}'\n",
        encoding="utf-8",
    )

    snap = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert snap.is_valid is True
    # Fan-out capped at max_upstream_dependents = 15 (Option B1)
    assert len(snap.indirect_affected_symbols) == 15

    plan = ExecutionPlanner().plan(snap)
    # Zero transitive LLM target explosion (INV-03)
    assert len(plan.target_symbols) <= 1


def test_a12b_legacy_checkpoint_without_indirect_affected_symbols_loads(tmp_path: Path) -> None:
    conn = init_database(tmp_path / "legacy_wp08.db")
    repo = SQLiteRepository(conn)
    repo.save_run(
        run_id="run-legacy-wp08",
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        final_status="INITIALIZED",
    )
    payload = {
        "run_id": "run-legacy-wp08",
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
        (
            "cp-1",
            "run-legacy-wp08",
            1,
            "ingest_and_analyze",
            json.dumps(payload),
            datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()
    loaded = repo.get_latest_checkpoint("run-legacy-wp08")
    assert loaded is not None
    assert loaded.state.snapshot is not None
    assert loaded.state.snapshot.indirect_affected_symbols == ()
