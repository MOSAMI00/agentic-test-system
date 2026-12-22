"""
Focused regression tests for WP-02:
- A-03b: Shared core/paths.py utilities, compatibility re-export, zero execution -> analysis import.
- A-19a: Option A symlink & repo-root confinement across approved read boundaries.
- A-18b: Strict UTF-8 BOM & PEP 263 decoding for working tree and raw Git blobs; no false deletions.
- A-02c: Root-scoped exclusions, pyvenv.cfg nested venv detection, repo under host /build/ path.
- A-03a: Analysis source_tree_hash (tracked U non-ignored untracked) vs. Execution INV-02 scope.
"""

import ast
from pathlib import Path
from unittest.mock import MagicMock

from git import Repo
import pytest

from agentic_test.analysis.discovery import TestDiscovery
from agentic_test.analysis.git_service import (
    GitService,
    ReferenceFileNotFoundError,
    is_excluded_path as git_service_is_excluded_path,
)
from agentic_test.analysis.service import AnalysisService
from agentic_test.core.models import (
    ChangeType,
    DiffHunk,
    RepositoryValidationError,
    SymbolContract,
    SymbolType,
)
from agentic_test.core.paths import (
    decode_python_bytes,
    hash_relative_files,
    is_excluded_path,
    is_safe_repo_file,
    read_python_source,
)
from agentic_test.execution.service import compute_tree_hash
from agentic_test.generation.context import ContextAssembler
from agentic_test.planning.planner import ExecutionPlanner


# ---------------------------------------------------------------------------
# A-03b: Shared utilities, compatibility re-export, layer isolation
# ---------------------------------------------------------------------------

def test_a03b_reexport_compatibility_and_deterministic_hashing(tmp_path: Path) -> None:
    assert git_service_is_excluded_path is is_excluded_path

    (tmp_path / "a.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("y = 2\n", encoding="utf-8")

    h1 = hash_relative_files(tmp_path, [Path("b.py"), Path("a.py"), Path("a.py")])
    h2 = hash_relative_files(tmp_path, [Path("a.py"), Path("b.py")])
    assert h1 == h2
    assert len(h1) == 64


def test_a03b_execution_has_zero_analysis_imports() -> None:
    exec_dir = Path(__file__).resolve().parents[1] / "src" / "agentic_test" / "execution"
    offenders = []
    for py_file in sorted(exec_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("agentic_test.analysis"):
                        offenders.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("agentic_test.analysis"):
                    offenders.append(f"{py_file.name}: from {node.module} import ...")
    assert offenders == [], f"Unexpected execution -> analysis imports: {offenders}"


# ---------------------------------------------------------------------------
# A-19a (Option A): Repository-root & symlink confinement
# ---------------------------------------------------------------------------

def test_a19a_option_a_rejects_traversal_and_outside_paths(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "secret.py"
    outside.write_text("SECRET = 1\n", encoding="utf-8")
    inside = repo / "app.py"
    inside.write_text("OK = 1\n", encoding="utf-8")

    assert is_safe_repo_file(repo, Path("app.py")) is True
    assert is_safe_repo_file(repo, inside) is True
    assert is_safe_repo_file(repo, Path("../secret.py")) is False
    assert is_safe_repo_file(repo, outside) is False


def test_a19a_option_a_rejects_external_and_intra_repo_symlinks(tmp_path: Path) -> None:
    repo_dir = tmp_path / "symlink_repo"
    repo_dir.mkdir()
    (repo_dir / "src").mkdir()
    (repo_dir / "tests").mkdir()

    outside_secret = tmp_path / "outside_secret.py"
    outside_secret.write_text("def leak() -> str:\n    return 'SECRET'\n", encoding="utf-8")

    real_inside = repo_dir / "src" / "real.py"
    real_inside.write_text("def real() -> int:\n    return 1\n", encoding="utf-8")

    ext_link = repo_dir / "src" / "ext_link.py"
    intra_link = repo_dir / "src" / "intra_link.py"
    test_link = repo_dir / "tests" / "test_ext.py"
    try:
        ext_link.symlink_to(outside_secret)
        intra_link.symlink_to(real_inside)
        test_link.symlink_to(outside_secret)
    except OSError:
        pytest.skip("OS does not permit creating symlinks in this environment")

    # Option A rejects BOTH external AND intra-repo symlinks
    assert is_safe_repo_file(repo_dir, Path("src/ext_link.py")) is False
    assert is_safe_repo_file(repo_dir, Path("src/intra_link.py")) is False
    assert is_safe_repo_file(repo_dir, Path("tests/test_ext.py")) is False
    assert is_safe_repo_file(repo_dir, Path("src/real.py")) is True

    repo = Repo.init(repo_dir)
    repo.index.add(["src/real.py"])
    repo.index.commit("Initial")

    # GitService.compute_source_tree_hash excludes symlinked untracked file
    git_svc = GitService(repo_dir)
    hash_with_links = git_svc.compute_source_tree_hash()
    outside_secret.write_text("def leak() -> str:\n    return 'MODIFIED_SECRET'\n", encoding="utf-8")
    assert git_svc.compute_source_tree_hash() == hash_with_links

    # GitService.compute_diff skips symlinked untracked files without reading target
    hunks = git_svc.compute_diff()
    assert not any(h.file_path.name in {"ext_link.py", "intra_link.py"} for h in hunks)

    # AnalysisService refuses non-conftest symlinked file in analyzable_files, no deletion, invalidates snapshot
    wrapped_git = MagicMock(wraps=git_svc)
    wrapped_git.compute_diff.return_value = [
        DiffHunk(
            file_path=Path("src/ext_link.py"),
            old_start=0,
            old_lines=0,
            new_start=1,
            new_lines=1,
            change_type=ChangeType.ADDED,
            content="@@ -0,0 +1,1 @@\n+x\n",
        )
    ]
    snap = AnalysisService(git_service=wrapped_git).analyze(repo_dir)
    assert snap.is_valid is False
    assert snap.deleted_symbols == ()
    assert any("ext_link.py" in e and "outside permitted repository boundary" in e for e in snap.syntax_errors)
    assert not any("leak" in s.qualified_name for s in snap.all_symbols)

    # TestDiscovery.analyze_associations refuses leaf symlink with explicit repo_root
    sym = SymbolContract(
        qualified_name="real.real",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/real.py"),
        line_range=(1, 2),
        signature="def real() -> int",
    )
    assert TestDiscovery().analyze_associations(test_link, [sym], repo_root=repo_dir) == ()

    # ContextAssembler falls back to signature without reading external symlink
    ext_sym = SymbolContract(
        qualified_name="ext_link.leak",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/ext_link.py"),
        line_range=(1, 2),
        signature="def leak() -> str",
    )
    assembler = ContextAssembler(max_token_budget=4000)
    src_text = assembler._extract_symbol_source(ext_sym, repo_root=repo_dir)
    assert "MODIFIED_SECRET" not in src_text
    assert "def leak() -> str" in src_text


# ---------------------------------------------------------------------------
# A-18b: Strict UTF-8 BOM & PEP 263 decoding; ReferenceFileNotFoundError
# ---------------------------------------------------------------------------

def test_a18b_utf8_bom_and_pep263_in_working_tree_and_git_ref(tmp_path: Path) -> None:
    repo_dir = tmp_path / "encoding_repo"
    repo_dir.mkdir()
    src = repo_dir / "src"
    src.mkdir()

    bom_bytes = b"\xef\xbb\xbfdef bom_fn() -> int:\n    return 1\n"
    latin1_bytes = "# -*- coding: latin-1 -*-\ndef latin_fn() -> str:\n    return 'caf\xe9'\n".encode("latin-1")

    (src / "bom_mod.py").write_bytes(bom_bytes)
    (src / "latin_mod.py").write_bytes(latin1_bytes)

    assert decode_python_bytes(bom_bytes).startswith("def bom_fn")
    assert "\ufeff" not in read_python_source(src / "bom_mod.py")
    assert "café" in read_python_source(src / "latin_mod.py")

    repo = Repo.init(repo_dir)
    repo.index.add(["src/bom_mod.py", "src/latin_mod.py"])
    base_sha = repo.index.commit("Initial encoded sources").hexsha

    # Modify bom_mod.py keeping BOM
    (src / "bom_mod.py").write_bytes(b"\xef\xbb\xbfdef bom_fn() -> int:\n    return 2\n")

    git_svc = GitService(repo_dir)
    base_bom = git_svc.get_file_content_at_commit(base_sha, Path("src/bom_mod.py"))
    base_latin = git_svc.get_file_content_at_commit(base_sha, Path("src/latin_mod.py"))
    assert "\ufeff" not in base_bom
    assert "café" in base_latin

    # Confirmed absence raises ReferenceFileNotFoundError (distinct from decode/git failure)
    with pytest.raises(ReferenceFileNotFoundError):
        git_svc.get_file_content_at_commit(base_sha, Path("src/never_existed.py"))

    snap = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert snap.is_valid is True
    assert snap.syntax_errors == ()
    assert [s.qualified_name for s in snap.affected_symbols] == ["bom_mod.bom_fn"]


def test_a18b_decoding_failure_infers_no_deletion_and_invalidates_snapshot(tmp_path: Path) -> None:
    repo_dir = tmp_path / "bad_decode_repo"
    repo_dir.mkdir()
    src = repo_dir / "src"
    src.mkdir()

    # valid.py has a confirmed deletion; bad.py has invalid UTF-8 bytes in base
    (src / "valid.py").write_text("def keep() -> int:\n    return 1\n\ndef gone() -> int:\n    return 2\n", encoding="utf-8")
    (src / "bad.py").write_bytes(b"def ok() -> str:\n    return '\xff\xfe'\n")

    repo = Repo.init(repo_dir)
    repo.index.add(["src/valid.py", "src/bad.py"])
    base_sha = repo.index.commit("Baseline with undecodable bad.py").hexsha

    # Confirm get_file_content_at_commit raises RepositoryValidationError (not ReferenceFileNotFoundError)
    git_svc = GitService(repo_dir)
    with pytest.raises(RepositoryValidationError) as exc_info:
        git_svc.get_file_content_at_commit(base_sha, Path("src/bad.py"))
    assert not isinstance(exc_info.value, ReferenceFileNotFoundError)

    (src / "valid.py").write_text("def keep() -> int:\n    return 1\n", encoding="utf-8")
    (src / "bad.py").write_text("def ok() -> str:\n    return 'fixed'\n", encoding="utf-8")

    snap = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert snap.is_valid is False
    assert any("bad.py" in e and "[base:" in e for e in snap.syntax_errors)
    deleted_names = {s.qualified_name for s in snap.deleted_symbols}
    assert "valid.gone" in deleted_names
    assert not any("bad" in name for name in deleted_names)


# ---------------------------------------------------------------------------
# A-02c: Root-scoped exclusions, pyvenv.cfg, host /build/ parent directory
# ---------------------------------------------------------------------------

def test_a02c_root_scoped_exclusions_and_pyvenv_cfg(tmp_path: Path) -> None:
    repo_dir = tmp_path / "build" / "repo"
    (repo_dir / "src" / "pkg" / "env").mkdir(parents=True)
    (repo_dir / "src" / "pkg" / "build").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    (repo_dir / "build").mkdir(parents=True)
    (repo_dir / "custom_venv" / "lib").mkdir(parents=True)

    (repo_dir / "src" / "pkg" / "env" / "loader.py").write_text("x = 1\n", encoding="utf-8")
    (repo_dir / "src" / "pkg" / "build" / "task.py").write_text("y = 2\n", encoding="utf-8")
    (repo_dir / "tests" / "test_app.py").write_text("def test_app(): assert True\n", encoding="utf-8")
    (repo_dir / "build" / "test_generated.py").write_text("def test_gen(): assert True\n", encoding="utf-8")
    (repo_dir / "custom_venv" / "pyvenv.cfg").write_text("home = /usr/bin\n", encoding="utf-8")
    (repo_dir / "custom_venv" / "lib" / "test_vendor.py").write_text("def test_v(): assert True\n", encoding="utf-8")

    # Root-scoped excluded at root, NOT nested
    assert is_excluded_path(Path("build/test_generated.py"), repo_root=repo_dir) is True
    assert is_excluded_path(Path("dist/out.py"), repo_root=repo_dir) is True
    assert is_excluded_path(Path("env/site.py"), repo_root=repo_dir) is True
    assert is_excluded_path(Path("venv/site.py"), repo_root=repo_dir) is True
    assert is_excluded_path(Path("src/pkg/env/loader.py"), repo_root=repo_dir) is False
    assert is_excluded_path(Path("src/pkg/build/task.py"), repo_root=repo_dir) is False

    # Nested pyvenv.cfg detected
    assert is_excluded_path(Path("custom_venv/lib/test_vendor.py"), repo_root=repo_dir) is True

    # Anywhere exclusions remain excluded at any depth
    assert is_excluded_path(Path("src/pkg/__pycache__/a.py"), repo_root=repo_dir) is True

    # Repo beneath host /build/ directory discovers tests normally
    discovered = TestDiscovery().discover_test_suites(repo_dir)
    rel_discovered = [p.relative_to(repo_dir).as_posix() for p in discovered]
    assert rel_discovered == ["tests/test_app.py"]


# ---------------------------------------------------------------------------
# A-03a: Analysis source_tree_hash vs. Execution INV-02 scope separation
# ---------------------------------------------------------------------------

def test_a03a_untracked_and_gitignore_scope_separation(tmp_path: Path) -> None:
    repo_dir = tmp_path / "hash_scope_repo"
    repo_dir.mkdir()
    (repo_dir / "src").mkdir()
    (repo_dir / ".gitignore").write_text(".env\nignored_tracked.py\n", encoding="utf-8")
    (repo_dir / "src" / "main.py").write_text("def main() -> int:\n    return 1\n", encoding="utf-8")
    (repo_dir / "ignored_tracked.py").write_text("VALUE = 1\n", encoding="utf-8")

    repo = Repo.init(repo_dir)
    repo.index.add([".gitignore", "src/main.py"])
    repo.git.add("-f", "ignored_tracked.py")
    base_sha = repo.index.commit("Initial").hexsha

    git_svc = GitService(repo_dir)
    planner = ExecutionPlanner()

    # 1. Tracked file matching .gitignore must NOT be dropped from source_tree_hash
    h_before_tracked_ign = git_svc.compute_source_tree_hash()
    (repo_dir / "ignored_tracked.py").write_text("VALUE = 2\n", encoding="utf-8")
    h_after_tracked_ign = git_svc.compute_source_tree_hash()
    assert h_after_tracked_ign != h_before_tracked_ign

    # 2. Eligible untracked source file affects Analysis source_tree_hash & decision_hash
    tax_file = repo_dir / "src" / "tax.py"
    tax_file.write_text("def tax(x: int) -> int:\n    return x\n", encoding="utf-8")
    snap1 = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    plan1 = planner.plan(snap1)

    tax_file.write_text("def tax(x: int) -> int:\n    return x * 2\n", encoding="utf-8")
    snap2 = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    plan2 = planner.plan(snap2)

    assert snap2.source_tree_hash != snap1.source_tree_hash
    assert plan2.decision_hash != plan1.decision_hash

    # 3. Git-ignored untracked .env does NOT affect Analysis hash, DOES affect Execution INV-02
    env_file = repo_dir / ".env"
    env_file.write_text("TOKEN=one\n", encoding="utf-8")
    analysis_h1 = git_svc.compute_source_tree_hash()
    exec_h1 = compute_tree_hash(repo_dir)

    env_file.write_text("TOKEN=two\n", encoding="utf-8")
    analysis_h2 = git_svc.compute_source_tree_hash()
    exec_h2 = compute_tree_hash(repo_dir)

    assert analysis_h2 == analysis_h1
    assert exec_h2 != exec_h1


# ---------------------------------------------------------------------------
# A-19a Option (a) Follow-up: TestDiscovery direct & planner confinement
# ---------------------------------------------------------------------------

def test_a19a_test_discovery_direct_calls_fail_closed_without_repo_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    test_file = tmp_path / "test_calc.py"
    test_file.write_text("from calc import add\ndef test_add(): assert add(1, 2) == 3\n", encoding="utf-8")
    sym = SymbolContract(
        qualified_name="calc.add",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("calc.py"),
        line_range=(1, 2),
        signature="def add(a: int, b: int) -> int",
    )

    read_calls = 0

    def fail_if_read(path: Path) -> str:
        nonlocal read_calls
        read_calls += 1
        raise AssertionError(f"read_python_source must not be called without repo_root: {path}")

    monkeypatch.setattr("agentic_test.analysis.discovery.read_python_source", fail_if_read)

    discovery = TestDiscovery(target_symbols=[sym])
    with pytest.raises(ValueError, match="repo_root"):
        discovery.analyze_associations(test_file, [sym])

    with pytest.raises(ValueError, match="repo_root"):
        discovery.extract_tested_symbols(test_file)

    assert read_calls == 0


def test_a19a_test_discovery_enforces_root_and_parent_symlink_confinement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime, timezone
    from agentic_test.core.models import RepositorySnapshot

    repo_dir = tmp_path / "confined_repo"
    real_tests = repo_dir / "tests"
    real_tests.mkdir(parents=True)
    outside_dir = tmp_path / "outside_tests"
    outside_dir.mkdir()

    valid_test = real_tests / "test_valid.py"
    valid_test.write_text(
        "from calc import add\ndef test_add(): assert add(1, 2) == 3\n",
        encoding="utf-8",
    )
    outside_test = outside_dir / "test_secret.py"
    outside_test.write_text(
        "from calc import add\ndef test_secret(): assert add(1, 2) == 3\n",
        encoding="utf-8",
    )

    sym = SymbolContract(
        qualified_name="calc.add",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("calc.py"),
        line_range=(1, 2),
        signature="def add(a: int, b: int) -> int",
        is_affected=True,
    )

    # Valid root-bound reads succeed via both direct entry points
    discovery = TestDiscovery(target_symbols=[sym], repo_root=repo_dir)
    assert len(discovery.analyze_associations(valid_test, [sym])) == 1
    assert discovery.extract_tested_symbols(valid_test) == ["calc.add"]

    # Create parent-dir symlink and intra-repo file symlink when OS permits
    linked_parent = repo_dir / "linked_parent"
    intra_link = real_tests / "test_intra.py"
    symlinks_created = False
    try:
        linked_parent.symlink_to(outside_dir, target_is_directory=True)
        intra_link.symlink_to(valid_test)
        symlinks_created = True
    except OSError:
        symlinks_created = False

    # Spy on read_python_source to prove rejected paths never reach the content reader
    read_paths: list[Path] = []
    real_reader = read_python_source

    def spy_reader(path: Path) -> str:
        read_paths.append(path)
        return real_reader(path)

    monkeypatch.setattr("agentic_test.analysis.discovery.read_python_source", spy_reader)

    # Outside absolute path and traversal are rejected before reading
    assert discovery.analyze_associations(outside_test, [sym]) == ()
    assert discovery.extract_tested_symbols(outside_test) == []
    assert discovery.analyze_associations(Path("../outside_tests/test_secret.py"), [sym]) == ()
    assert discovery.extract_tested_symbols(Path("../outside_tests/test_secret.py")) == []
    assert read_paths == []

    if not symlinks_created:
        pytest.skip("OS does not permit creating symlinks in this environment")

    parent_symlink_test = linked_parent / "test_secret.py"
    assert discovery.analyze_associations(parent_symlink_test, [sym]) == ()
    assert discovery.extract_tested_symbols(parent_symlink_test) == []
    assert discovery.analyze_associations(intra_link, [sym]) == ()
    assert discovery.extract_tested_symbols(intra_link) == []
    assert read_paths == []

    # Planner-mediated flow passes snapshot.repo_path and rejects unsafe/missing paths without reading
    planner = ExecutionPlanner(test_discovery=TestDiscovery())
    snap_unsafe = RepositorySnapshot(
        repo_path=repo_dir,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        tracked_files=(),
        existing_test_files=(
            Path("linked_parent/test_secret.py"),
            Path("tests/test_intra.py"),
            Path("tests/test_missing.py"),
        ),
        source_tree_hash="a" * 64,
        is_valid=True,
        created_at=datetime.now(timezone.utc),
        diff_hunks=(
            DiffHunk(
                file_path=Path("calc.py"),
                old_start=1,
                old_lines=2,
                new_start=1,
                new_lines=2,
                change_type=ChangeType.MODIFIED,
                content="@@ -1,2 +1,2 @@\n+x\n",
            ),
        ),
        affected_symbols=(sym,),
    )
    plan_unsafe = planner.plan(snap_unsafe)
    assert plan_unsafe.existing_tests_to_run == ()
    assert read_paths == []

    snap_valid = snap_unsafe.model_copy(update={"existing_test_files": (Path("tests/test_valid.py"),)})
    plan_valid = planner.plan(snap_valid)
    assert plan_valid.existing_tests_to_run == (Path("tests/test_valid.py"),)
    assert len(read_paths) == 1
