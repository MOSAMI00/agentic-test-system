"""DFR-WP-14 P1 tests: snapshot exclusions (OD-DFR-EXCL, 2027-01-01)."""

import os
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from agentic_test.core.models import (
    ExecutionPlan,
    TestCandidate,
    ValidationStatus,
    WorkflowRoute,
)
from agentic_test.core.protocols.sandbox import ExecutionRawResult, SandboxConfig, SandboxManager
from agentic_test.execution.service import ExecutionService


class _SnapshotInspector(SandboxManager):
    def __init__(self, *, fail_exec: bool = False) -> None:
        self.fail_exec = fail_exec
        self.mounted_sources: List[Path] = []
        self.entries: List[List[str]] = []
        self.symlink_preserved: Optional[bool] = None

    def create_environment(self, config: SandboxConfig) -> str:
        src = next(k for k, v in config.read_only_mounts.items() if v == "/workspace/src")
        self.mounted_sources.append(src)
        found: List[str] = []
        for p in sorted(src.rglob("*")):
            rel = p.relative_to(src).as_posix()
            found.append(rel)
            if p.name == "app_link.py":
                self.symlink_preserved = p.is_symlink()
        self.entries.append(found)
        return "cid-excl"

    def execute_command(
        self, container_id: str, command: List[str], workdir: str = "/workspace"
    ) -> ExecutionRawResult:
        if self.fail_exec:
            raise RuntimeError("exec-boom")
        return ExecutionRawResult(
            exit_code=0,
            stdout="1 passed in 0.01s\n",
            stderr="",
            duration_sec=0.01,
            timed_out=False,
            oom_killed=False,
        )

    def cleanup(self, container_id: str) -> None:
        pass

    def copy_to_environment(self, container_id: str, host_path: Path, container_path: str) -> None:
        pass

    def copy_from_environment(self, container_id: str, container_path: str, host_path: Path) -> None:
        pass

    def get_environment_status(self, container_id: str) -> Dict[str, str]:
        return {"status": "running"}


def _build_fixture_repo(repo: Path) -> bool:
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "key_utils.py").write_text("def k(): return 1\n", encoding="utf-8")
    (repo / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (repo / ".env.local").write_text("SECRET=2\n", encoding="utf-8")
    (repo / ".env.example").write_text("SECRET=\n", encoding="utf-8")
    (repo / "server.pem").write_text("pem", encoding="utf-8")
    (repo / "private.key").write_text("key", encoding="utf-8")
    (repo / ".netrc").write_text("netrc", encoding="utf-8")
    (repo / ".agentic_test.db").write_text("db", encoding="utf-8")
    (repo / ".agentic_test" / "runs" / "r1").mkdir(parents=True)
    (repo / ".agentic_test" / "runs" / "r1" / "report.md").write_text("rep", encoding="utf-8")
    (repo / ".venv" / "lib").mkdir(parents=True)
    (repo / ".venv" / "lib" / "site.py").write_text("v", encoding="utf-8")
    (repo / "__pycache__").mkdir()
    (repo / "__pycache__" / "app.pyc").write_bytes(b"\x00")
    (repo / "pkg" / "__pycache__").mkdir(parents=True)
    (repo / "pkg" / "__pycache__" / "m.pyc").write_bytes(b"\x00")
    (repo / "pkg" / ".env.secret").write_text("nested", encoding="utf-8")
    (repo / "pkg" / "nested.key").write_text("nkey", encoding="utf-8")
    (repo / "pkg" / "nested.pem").write_text("npem", encoding="utf-8")
    (repo / "envs").mkdir()
    (repo / "envs" / "dev.py").write_text("ENV='dev'\n", encoding="utf-8")
    (repo / ".git").mkdir()
    (repo / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (repo / ".mypy_cache" / "3.12").mkdir(parents=True)
    (repo / ".mypy_cache" / "3.12" / "cache.0.db").write_bytes(b"\x01")
    (repo / ".pytest_cache" / "v").mkdir(parents=True)
    (repo / ".pytest_cache" / "v" / "nodeids").write_text("[]", encoding="utf-8")
    (repo / ".ruff_cache" / "0.1").mkdir(parents=True)
    (repo / ".ruff_cache" / "0.1" / "idx").write_bytes(b"\x02")
    (repo / ".coverage").write_bytes(b"cov")
    (repo / ".coverage.host1").write_bytes(b"cov1")
    (repo / "coverage_utils.py").write_text("def c(): return 1\n", encoding="utf-8")
    (repo / "cache_tools").mkdir()
    (repo / "cache_tools" / "mod.py").write_text("x = 1\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_a.py").write_text("def test_a(): assert True\n", encoding="utf-8")
    try:
        os.symlink(repo / "app.py", repo / "app_link.py")
        return True
    except OSError:
        return False


def _plan_and_cand() -> tuple[ExecutionPlan, List[TestCandidate]]:
    plan = ExecutionPlan(
        plan_id="p-excl",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        existing_tests_to_run=(Path("tests/test_a.py"),),
        rationale="excl",
        decision_hash="dh-excl",
    )
    cand = TestCandidate(
        candidate_id="c-excl",
        run_id="r-excl",
        target_symbol_name="x",
        test_file_path=Path("tests/test_cand.py"),
        candidate_code="def test_cand(): assert True\n",
        validation_status=ValidationStatus.PASSED,
    )
    return plan, [cand]


def test_dfr_wp14_exclusions_and_allowed_lookalikes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    has_sym = _build_fixture_repo(repo)
    sb = _SnapshotInspector()
    svc = ExecutionService(sandbox_manager=sb, source_root=repo)
    plan, cands = _plan_and_cand()
    svc.execute(plan, cands)

    assert len(sb.mounted_sources) == 1
    assert not sb.mounted_sources[0].exists()
    found = set(sb.entries[0])

    # Excluded entries
    for absent in (
        ".env",
        ".env.local",
        "pkg/.env.secret",
        "server.pem",
        "private.key",
        "pkg/nested.key",
        "pkg/nested.pem",
        ".netrc",
        ".agentic_test.db",
        ".agentic_test",
        ".agentic_test/runs/r1/report.md",
        ".venv",
        ".venv/lib/site.py",
        "__pycache__",
        "pkg/__pycache__",
        ".mypy_cache",
        ".mypy_cache/3.12/cache.0.db",
        ".pytest_cache",
        ".pytest_cache/v/nodeids",
        ".ruff_cache",
        ".ruff_cache/0.1/idx",
        ".coverage",
        ".coverage.host1",
    ):
        assert absent not in found, f"Should be excluded: {absent}"

    # Allowed look-alikes & .git/
    for present in ("app.py", ".env.example", "key_utils.py", "envs/dev.py", ".git/config", "coverage_utils.py", "cache_tools/mod.py"):
        assert present in found, f"Should be present: {present}"

    if has_sym:
        assert sb.symlink_preserved is True


def test_dfr_wp14_exclusions_cleanup_on_exception(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _build_fixture_repo(repo)
    sb = _SnapshotInspector(fail_exec=True)
    svc = ExecutionService(sandbox_manager=sb, source_root=repo)
    plan, cands = _plan_and_cand()
    with pytest.raises(RuntimeError, match="exec-boom"):
        svc.execute(plan, cands)
    assert len(sb.mounted_sources) == 1
    assert not sb.mounted_sources[0].exists()


def test_dfr_wp14_excludes_sensitive_directories(tmp_path: Path) -> None:
    """OD-DFR-EXCL3 (AUD-03): sensitive name rules also apply to directories."""
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
    (repo / ".env.example").write_text("SECRET=\n", encoding="utf-8")
    (repo / ".env").mkdir()
    (repo / ".env" / "secret.txt").write_text("top-secret\n", encoding="utf-8")
    (repo / "sub" / ".env").mkdir(parents=True)
    (repo / "sub" / ".env" / "nested.txt").write_text("nested-secret\n", encoding="utf-8")
    (repo / "certs.pem").mkdir()
    (repo / "certs.pem" / "chain.txt").write_text("pem-dir\n", encoding="utf-8")
    (repo / "keys.key").mkdir()
    (repo / "keys.key" / "id.txt").write_text("key-dir\n", encoding="utf-8")
    (repo / ".netrc").mkdir()
    (repo / ".netrc" / "cred.txt").write_text("netrc-dir\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_a.py").write_text("def test_a(): assert True\n", encoding="utf-8")

    sb = _SnapshotInspector()
    svc = ExecutionService(sandbox_manager=sb, source_root=repo)
    plan, cands = _plan_and_cand()
    svc.execute(plan, cands)

    found = set(sb.entries[0])
    for absent in (
        ".env",
        ".env/secret.txt",
        "sub/.env",
        "sub/.env/nested.txt",
        "certs.pem",
        "certs.pem/chain.txt",
        "keys.key",
        "keys.key/id.txt",
        ".netrc",
        ".netrc/cred.txt",
    ):
        assert absent not in found, f"Sensitive directory entry should be excluded: {absent}"
    assert "app.py" in found
    assert ".env.example" in found


def test_dfr_wp14_excludes_hard_linked_files(tmp_path: Path) -> None:
    """OD-DFR-EXCL3 (AUD-02): omit regular files with st_nlink > 1."""
    repo = tmp_path / "repo"
    repo.mkdir()
    env_file = repo / ".env"
    env_file.write_text("SECRET=1\n", encoding="utf-8")
    normal_a = repo / "normal_a.py"
    normal_a.write_text("a = 1\n", encoding="utf-8")
    ordinary = repo / "ordinary.py"
    ordinary.write_text("o = 1\n", encoding="utf-8")
    (repo / ".env.example").write_text("SECRET=\n", encoding="utf-8")
    (repo / "tests").mkdir()
    (repo / "tests" / "test_a.py").write_text("def test_a(): assert True\n", encoding="utf-8")

    try:
        os.link(env_file, repo / "hardlink_to_env.txt")
        os.link(normal_a, repo / "normal_b.py")
    except OSError as exc:
        pytest.skip(f"Platform cannot create hard links: {exc}")

    sb = _SnapshotInspector()
    svc = ExecutionService(sandbox_manager=sb, source_root=repo)
    plan, cands = _plan_and_cand()
    svc.execute(plan, cands)

    found = set(sb.entries[0])
    assert ".env" not in found
    assert "hardlink_to_env.txt" not in found
    # Documented trade-off: both ordinary hard-linked files have st_nlink > 1
    assert "normal_a.py" not in found
    assert "normal_b.py" not in found
    assert "ordinary.py" in found
    assert ".env.example" in found


def test_dfr_wp14_exempts_root_git_hard_links_not_nested_git(tmp_path: Path) -> None:
    """OD-DFR-EXCL3b: root .git/ is exempt from st_nlink > 1; nested .git/ is not."""
    repo = tmp_path / "repo"
    (repo / ".git" / "objects" / "ab").mkdir(parents=True)
    (repo / "pkg" / ".git" / "objects" / "cd").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "test_a.py").write_text("def test_a(): assert True\n", encoding="utf-8")

    root_obj = repo / ".git" / "objects" / "ab" / "cdef01"
    root_obj.write_bytes(b"git-obj-root")
    nested_obj = repo / "pkg" / ".git" / "objects" / "cd" / "ef02"
    nested_obj.write_bytes(b"git-obj-nested")
    outside = tmp_path / "outside_link_target"
    outside.write_bytes(b"outside")
    try:
        os.link(root_obj, repo / ".git" / "objects" / "ab" / "cdef01_link")
        os.link(nested_obj, repo / "pkg" / ".git" / "objects" / "cd" / "ef02_link")
    except OSError as exc:
        pytest.skip(f"Platform cannot create hard links: {exc}")

    sb = _SnapshotInspector()
    svc = ExecutionService(sandbox_manager=sb, source_root=repo)
    plan, cands = _plan_and_cand()
    svc.execute(plan, cands)

    found = set(sb.entries[0])
    assert ".git/objects/ab/cdef01" in found
    assert ".git/objects/ab/cdef01_link" in found
    assert "pkg/.git/objects/cd/ef02" not in found
    assert "pkg/.git/objects/cd/ef02_link" not in found


def test_dfr_wp14_snapshot_preserves_hard_linked_git_repo(tmp_path: Path) -> None:
    """OD-DFR-EXCL3b integration test: hard-linked git repo snapshot keeps HEAD usable."""
    import shutil
    import subprocess

    origin = tmp_path / "origin"
    origin.mkdir()
    subprocess.run(["git", "init", str(origin)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(origin), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(origin), "config", "user.name", "Test"], check=True)
    (origin / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(origin), "add", "app.py"], check=True)
    subprocess.run(["git", "-C", str(origin), "commit", "-m", "init"], check=True, capture_output=True)

    cloned = tmp_path / "cloned"
    r = subprocess.run(["git", "clone", "--local", str(origin), str(cloned)], capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip(f"git clone --local unavailable: {r.stderr.strip()}")

    svc = ExecutionService.__new__(ExecutionService)
    svc._source_root = cloned
    snap = svc._create_filtered_source_snapshot()
    try:
        chk = subprocess.run(["git", "-C", str(snap), "cat-file", "-e", "HEAD^{commit}"], capture_output=True, text=True)
        assert chk.returncode == 0, f"HEAD commit unreadable in snapshot: {chk.stderr}"
    finally:
        shutil.rmtree(snap, ignore_errors=True)
