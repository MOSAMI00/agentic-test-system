"""
Planning WP-08d tests: Protocol declarative-stub classification (PL-04, OD-04 = A).

Integration tests drive real AnalysisService.analyze() -> ExecutionPlanner.plan()
over temporary Git repositories under pytest tmp_path (no Docker, LLM, or network).
Extraction-level tests inspect PythonASTAnalyzer.parse_symbols() directly.

Cases:
(a) Protocol with declarative methods + @runtime_checkable added -> stub, ROUTE_NO_OP.
(b) Protocol header change only -> stub, ROUTE_NO_OP.
(c) Protocol with one concrete method body -> non-stub, remains targeted.
(d) Non-Protocol class whose methods are all stubs -> non-stub, remains targeted.
(e) Protocol decorated with @dataclass -> non-stub, remains targeted.
(f) Protocol with assignment/executable statement -> non-stub, remains targeted.
(g) Annotation-only Protocol (AnnProto, ast.AnnAssign) -> unchanged (non-stub).
(h) Qualified base form (typing.Protocol) -> stub; aliased import (Protocol as P) ->
    documented analyzer limit (non-stub).
(i) Existing stub behavior (class X: pass) unchanged.
"""

from pathlib import Path
import subprocess

from agentic_test.analysis.ast_analyzer import PythonASTAnalyzer
from agentic_test.analysis.service import AnalysisService
from agentic_test.core.models import WorkflowRoute
from agentic_test.planning.planner import ExecutionPlanner


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _init_repo(tmp_path: Path, filename: str, content: str) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    src = repo / "src"
    src.mkdir(parents=True, exist_ok=True)
    (src / filename).write_text(content, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def test_a_integration_protocol_runtime_checkable_decorator_is_noop(tmp_path: Path) -> None:
    """Integration (a): adding @runtime_checkable to declarative Protocol yields ROUTE_NO_OP."""
    base_src = (
        "from typing import Protocol\n\n"
        "class RepoProto(Protocol):\n"
        "    def save(self) -> None: ...\n"
    )
    repo, base_commit = _init_repo(tmp_path, "proto.py", base_src)
    (repo / "src" / "proto.py").write_text(
        "from typing import Protocol, runtime_checkable\n\n"
        "@runtime_checkable\n"
        "class RepoProto(Protocol):\n"
        "    def save(self) -> None: ...\n",
        encoding="utf-8",
        newline="\n",
    )

    snapshot = AnalysisService().analyze(repo, base_commit=base_commit)
    plan = ExecutionPlanner().plan(snapshot)

    by_name = {s.qualified_name: s for s in snapshot.affected_symbols}
    assert by_name["proto.RepoProto"].is_declarative_stub is True
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == ()


def test_b_integration_protocol_header_change_only_is_noop(tmp_path: Path) -> None:
    """Integration (b): changing only a Protocol header yields ROUTE_NO_OP."""
    base_src = (
        "from typing import Protocol\n\n"
        "class RepoProto(Protocol):\n"
        "    async def fetch(self) -> None:\n"
        "        pass\n"
    )
    repo, base_commit = _init_repo(tmp_path, "proto.py", base_src)
    (repo / "src" / "proto.py").write_text(
        "from typing import Protocol, TypeVar\n\n"
        "T = TypeVar('T')\n\n"
        "class RepoProto(Protocol[T]):\n"
        "    async def fetch(self) -> None:\n"
        "        pass\n",
        encoding="utf-8",
        newline="\n",
    )

    snapshot = AnalysisService().analyze(repo, base_commit=base_commit)
    plan = ExecutionPlanner().plan(snapshot)

    by_name = {s.qualified_name: s for s in snapshot.affected_symbols}
    assert by_name["proto.RepoProto"].is_declarative_stub is True
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == ()


def test_c_extraction_protocol_with_concrete_method_stays_non_stub() -> None:
    """Extraction (c): Protocol with one concrete method body stays non-stub."""
    src = (
        "from typing import Protocol\n\n"
        "class MixedProto(Protocol):\n"
        "    def save(self) -> None: ...\n"
        "    def helper(self) -> int:\n"
        "        return 1\n"
    )
    syms = PythonASTAnalyzer().parse_symbols(Path("src/proto.py"), src)
    by_name = {s.qualified_name: s for s in syms}
    assert by_name["proto.MixedProto"].is_declarative_stub is False


def test_d_extraction_non_protocol_class_with_stub_methods_stays_non_stub() -> None:
    """Extraction (d): non-Protocol class whose methods are stubs stays non-stub."""
    src = (
        "class PlainBase:\n"
        "    def save(self) -> None: ...\n"
    )
    syms = PythonASTAnalyzer().parse_symbols(Path("src/plain.py"), src)
    by_name = {s.qualified_name: s for s in syms}
    assert by_name["plain.PlainBase"].is_declarative_stub is False


def test_e_extraction_dataclass_protocol_stays_non_stub() -> None:
    """Extraction (e): Protocol decorated with @dataclass stays non-stub."""
    src = (
        "from dataclasses import dataclass\n"
        "from typing import Protocol\n\n"
        "@dataclass\n"
        "class DataProto(Protocol):\n"
        "    def save(self) -> None: ...\n"
    )
    syms = PythonASTAnalyzer().parse_symbols(Path("src/proto.py"), src)
    by_name = {s.qualified_name: s for s in syms}
    assert by_name["proto.DataProto"].is_declarative_stub is False


def test_f_extraction_protocol_with_assignment_stays_non_stub() -> None:
    """Extraction (f): Protocol with assignment/class attribute stays non-stub."""
    src = (
        "from typing import Protocol\n\n"
        "class AttrProto(Protocol):\n"
        "    KIND = 'x'\n"
        "    def save(self) -> None: ...\n"
    )
    syms = PythonASTAnalyzer().parse_symbols(Path("src/proto.py"), src)
    by_name = {s.qualified_name: s for s in syms}
    assert by_name["proto.AttrProto"].is_declarative_stub is False


def test_g_integration_annassign_protocol_remains_non_stub(tmp_path: Path) -> None:
    """Integration (g): AnnProto (ast.AnnAssign without value) remains non-stub (out of scope)."""
    base_src = (
        "from typing import Protocol\n\n"
        "class AnnProto(Protocol):\n"
        "    name: str\n"
    )
    repo, base_commit = _init_repo(tmp_path, "proto.py", base_src)
    (repo / "src" / "proto.py").write_text(
        "from typing import Protocol, runtime_checkable\n\n"
        "@runtime_checkable\n"
        "class AnnProto(Protocol):\n"
        "    name: str\n",
        encoding="utf-8",
        newline="\n",
    )

    snapshot = AnalysisService().analyze(repo, base_commit=base_commit)
    plan = ExecutionPlanner().plan(snapshot)

    by_name = {s.qualified_name: s for s in snapshot.affected_symbols}
    assert by_name["proto.AnnProto"].is_declarative_stub is False
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert [s.qualified_name for s in plan.target_symbols] == ["proto.AnnProto"]


def test_h_extraction_qualified_typing_protocol_and_aliased_import_limit() -> None:
    """Extraction (h): typing.Protocol supported; aliased import (Protocol as P) documented limit."""
    src = (
        "import typing\n"
        "from typing import Protocol as P\n\n"
        "class QualProto(typing.Protocol):\n"
        "    def run(self) -> None: ...\n\n"
        "class AliasProto(P):\n"
        "    def run(self) -> None: ...\n"
    )
    syms = PythonASTAnalyzer().parse_symbols(Path("src/proto.py"), src)
    by_name = {s.qualified_name: s for s in syms}
    assert by_name["proto.QualProto"].is_declarative_stub is True
    # Documented limit: _is_protocol_base does not resolve import aliases.
    assert by_name["proto.AliasProto"].is_declarative_stub is False


def test_i_integration_existing_pass_class_stub_unchanged(tmp_path: Path) -> None:
    """Integration (i): existing 'class X: pass' stub behavior remains unchanged."""
    base_src = "class X:\n    pass\n"
    repo, base_commit = _init_repo(tmp_path, "stub.py", base_src)
    (repo / "src" / "stub.py").write_text(
        'class X:\n    """Docstring."""\n',
        encoding="utf-8",
        newline="\n",
    )

    snapshot = AnalysisService().analyze(repo, base_commit=base_commit)
    plan = ExecutionPlanner().plan(snapshot)

    assert [s.qualified_name for s in snapshot.affected_symbols] == ["stub.X"]
    assert snapshot.affected_symbols[0].is_declarative_stub is True
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.target_symbols == ()
