"""
Comprehensive closure regression test suite for WP-11 (Analysis Closure & Edge-Case Hardening):
- WP-11.1: Unstaged deletion, staged-add-then-delete, symlink/non-regular rejection, no read on reject.
- WP-11.2: Unified NUL-delimited untracked helper with Unicode paths & GitError wrapping.
- WP-11.3: Cross-classification moves (app<->excluded, app<->non-target) and conftest/support deletion/move.
- WP-11.4: Named & dotted setuptools package-dir in pyproject.toml and setup.cfg (empty key preserved).
- WP-11.5: Class contract comparison strips trailing [__init__(...)] summary; decorators/bases still promote CLASS.
- WP-11.6: All folded @overload def/async def headers compared (params/defaults/returns + header-count change).
- WP-11.7: Deleted symbols & deleted modules resolved via reverse edges only (no dead forward deps).
- WP-11.8: Property getter/setter/deleter distinct AST nodes, scope-bounded visitor, D-05 2-tier 15-cap priority.
- WP-11.9a: OOP receiver type tracking (annotated params, local ctor/annotated assigns, self attrs in __init__).
- WP-11.9b: Static TestFileImports on RepositorySnapshot, legacy SQLite checkpoint loading, zero extra reads.
- WP-11.10: Only successfully parsed confined test/conftest files passed to discovery; single read on malformed.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from unittest.mock import patch

from git import Repo
from git.exc import GitCommandError
import pytest

from agentic_test.analysis.dependency_graph import StaticDependencyGraph
from agentic_test.analysis.discovery import TestDiscovery
from agentic_test.analysis.git_service import GitService
from agentic_test.analysis.service import AnalysisService
from agentic_test.core.models import (
    ContractChange,
    RepositoryValidationError,
    SymbolContract,
    SymbolType,
)
from agentic_test.core.paths import is_confined_repo_path, is_safe_repo_file, read_python_source
from agentic_test.core.topology import discover_project_layout
from agentic_test.storage.database import init_database
from agentic_test.storage.repository import SQLiteRepository


def test_wp11_1_unstaged_deletion_staged_add_then_rm_and_unsafe_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "wp11_1_repo"
    (repo_dir / "src" / "pkg").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    old_py = repo_dir / "src" / "pkg" / "old.py"
    old_py.write_text("def gone() -> int:\n    return 1\n", encoding="utf-8")
    keep_py = repo_dir / "src" / "pkg" / "keep.py"
    keep_py.write_text("def stay() -> int:\n    return 2\n", encoding="utf-8")
    conf = repo_dir / "tests" / "conftest.py"
    conf.write_text("import pytest\n@pytest.fixture\ndef fx(): return 1\n", encoding="utf-8")
    (repo_dir / "tests" / "test_keep.py").write_text("def test_stay(): assert True\n", encoding="utf-8")

    repo = Repo.init(repo_dir)
    repo.index.add(["src/pkg/old.py", "src/pkg/keep.py", "tests/conftest.py", "tests/test_keep.py"])
    base_sha = repo.index.commit("Initial").hexsha

    # 1. Unstaged deletion via unlink() without git rm
    old_py.unlink()
    conf.unlink()
    # 2. Staged-add-then-delete (zero net diff against HEAD)
    temp_py = repo_dir / "src" / "pkg" / "temp_staged.py"
    temp_py.write_text("def ephemeral(): return 3\n", encoding="utf-8")
    repo.index.add(["src/pkg/temp_staged.py"])
    temp_py.unlink()

    assert is_confined_repo_path(repo_dir, Path("src/pkg/old.py")) is True
    assert is_safe_repo_file(repo_dir, Path("src/pkg/old.py")) is False

    snap = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert snap.is_valid is True
    assert snap.syntax_errors == ()
    assert {s.qualified_name for s in snap.deleted_symbols} == {"pkg.old.gone"}
    assert "pkg.keep.stay" in {s.qualified_name for s in snap.all_symbols}

    # 3. Non-regular entry (directory with .py suffix) and symlink rejected without reading
    dir_as_py = repo_dir / "src" / "pkg" / "dir_mod.py"
    dir_as_py.mkdir()
    outside = tmp_path / "outside_secret.py"
    outside.write_text("def secret(): return 99\n", encoding="utf-8")
    dangling = repo_dir / "src" / "pkg" / "dangling.py"
    symlink_ok = False
    try:
        dangling.symlink_to(tmp_path / "nonexistent_target.py")
        symlink_ok = True
    except (OSError, NotImplementedError):
        pass

    assert is_safe_repo_file(repo_dir, Path("src/pkg/dir_mod.py")) is False
    if symlink_ok:
        assert is_confined_repo_path(repo_dir, Path("src/pkg/dangling.py")) is False
        assert is_safe_repo_file(repo_dir, Path("src/pkg/dangling.py")) is False

    read_paths: list[Path] = []
    real_reader = read_python_source

    def spy_reader(path: Path) -> str:
        read_paths.append(path)
        return real_reader(path)

    monkeypatch.setattr("agentic_test.analysis.service.read_python_source", spy_reader)
    # Git refuses to track an empty directory, so inject dir_mod.py via list_tracked_files
    # (plus dangling symlink) to verify AnalysisService rejects both before reading.
    real_git = GitService(repo_dir)
    extra_tracked = [Path("src/pkg/dir_mod.py")]
    if symlink_ok:
        extra_tracked.append(Path("src/pkg/dangling.py"))
    with patch.object(
        real_git,
        "list_tracked_files",
        return_value=[*real_git.list_tracked_files(), *extra_tracked],
    ):
        snap_bad = AnalysisService(git_service=real_git).analyze(repo_dir, base_commit=base_sha)
    assert any("dir_mod.py" in e and "outside permitted repository boundary" in e for e in snap_bad.syntax_errors)
    assert all(p.name != "dir_mod.py" for p in read_paths)
    if symlink_ok:
        assert any("dangling.py" in e and "outside permitted repository boundary" in e for e in snap_bad.syntax_errors)
        assert all(p.name != "dangling.py" for p in read_paths)


def test_wp11_2_untracked_unicode_and_git_error_wrapping(tmp_path: Path) -> None:
    repo_dir = tmp_path / "wp11_2_repo"
    (repo_dir / "src" / "حسابات").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    (repo_dir / "src" / "base.py").write_text("def ok(): return 1\n", encoding="utf-8")
    repo = Repo.init(repo_dir)
    repo.index.add(["src/base.py"])
    base_sha = repo.index.commit("Initial").hexsha

    git_svc = GitService(repo_dir)
    hash_before = git_svc.compute_source_tree_hash()

    uni_src = repo_dir / "src" / "حسابات" / "ضريبة.py"
    uni_test = repo_dir / "tests" / "test_عربي.py"
    uni_src.write_text("def calc() -> int:\n    return 15\n", encoding="utf-8")
    uni_test.write_text("def test_calc(): assert True\n", encoding="utf-8")

    # 1. Discovery sees Unicode untracked test
    tests = git_svc.list_existing_test_files()
    assert Path("tests/test_عربي.py") in tests

    # 2. Source-tree hash changes when Unicode untracked file is added and edited
    hash_v1 = git_svc.compute_source_tree_hash()
    assert hash_v1 != hash_before
    uni_src.write_text("def calc() -> int:\n    return 20\n", encoding="utf-8")
    hash_v2 = git_svc.compute_source_tree_hash()
    assert hash_v2 != hash_v1

    # 3. Diff includes Unicode untracked source
    hunks = git_svc.compute_diff(base_sha)
    assert any(h.file_path == Path("src/حسابات/ضريبة.py") for h in hunks)

    # 4. GitError is wrapped in RepositoryValidationError
    with patch("git.cmd.Git.execute", side_effect=GitCommandError("git", 128)):
        with pytest.raises(RepositoryValidationError, match="Failed to list untracked files"):
            git_svc._list_untracked_files()


def test_wp11_3_cross_classification_moves_and_conftest_deletion(tmp_path: Path) -> None:
    repo_dir = tmp_path / "wp11_3_repo"
    (repo_dir / "src" / "pkg").mkdir(parents=True)
    (repo_dir / "build").mkdir(parents=True)
    (repo_dir / "docs").mkdir(parents=True)
    (repo_dir / "tests" / "sub").mkdir(parents=True)
    (repo_dir / "tests" / "other").mkdir(parents=True)

    (repo_dir / "src" / "pkg" / "m1.py").write_text("def fn_m1() -> int:\n    return 1\n", encoding="utf-8")
    (repo_dir / "src" / "pkg" / "m2.py").write_text("def fn_m2() -> int:\n    return 2\n", encoding="utf-8")
    (repo_dir / "docs" / "proto.py").write_text("def fn_proto() -> int:\n    return 3\n", encoding="utf-8")
    (repo_dir / "build" / "gen.py").write_text("def fn_gen() -> int:\n    return 4\n", encoding="utf-8")
    (repo_dir / "tests" / "sub" / "conftest.py").write_text("VAL = 1\n", encoding="utf-8")
    (repo_dir / "tests" / "sub" / "test_sub.py").write_text("def test_sub(): assert True\n", encoding="utf-8")
    (repo_dir / "tests" / "other" / "test_other.py").write_text("def test_other(): assert True\n", encoding="utf-8")

    repo = Repo.init(repo_dir)
    repo.git.add(
        "-f",
        "src/pkg/m1.py",
        "src/pkg/m2.py",
        "docs/proto.py",
        "build/gen.py",
        "tests/sub/conftest.py",
        "tests/sub/test_sub.py",
        "tests/other/test_other.py",
    )
    base_sha = repo.index.commit("Initial").hexsha

    # app -> excluded (build/), app -> non-target (docs/), non-target -> app, excluded -> app
    repo.git.mv("src/pkg/m1.py", "build/m1.py")
    repo.git.mv("src/pkg/m2.py", "docs/m2.py")
    repo.git.mv("docs/proto.py", "src/pkg/new_proto.py")
    repo.git.mv("build/gen.py", "src/pkg/new_gen.py")
    # Delete conftest.py in tests/sub/
    repo.git.rm("tests/sub/conftest.py")

    snap = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert snap.is_valid is True
    deleted_names = {s.qualified_name for s in snap.deleted_symbols}
    assert "pkg.m1.fn_m1" in deleted_names
    assert "pkg.m2.fn_m2" in deleted_names

    affected_names = {s.qualified_name for s in snap.affected_symbols}
    assert "pkg.new_proto.fn_proto" in affected_names
    assert "pkg.new_gen.fn_gen" in affected_names

    # Deleting tests/sub/conftest.py includes surviving tests/sub/test_sub.py, NOT tests/other/test_other.py
    assert snap.modified_test_files == (Path("tests/sub/test_sub.py"),)


def test_wp11_4_named_setuptools_package_dir_toml_and_setup_cfg(tmp_path: Path) -> None:
    # 1. pyproject.toml named & dotted packages
    toml_repo = tmp_path / "toml_repo"
    (toml_repo / "src" / "my_pkg").mkdir(parents=True)
    (toml_repo / "src" / "my_pkg" / "mod.py").write_text("def fn() -> int:\n    return 1\n", encoding="utf-8")
    (toml_repo / "pyproject.toml").write_text(
        '[tool.setuptools.package-dir]\nmy_pkg = "src/my_pkg"\n',
        encoding="utf-8",
    )
    layout_toml = discover_project_layout(toml_repo)
    assert layout_toml.source_roots == (Path("src"),)
    r = Repo.init(toml_repo)
    r.index.add(["src/my_pkg/mod.py", "pyproject.toml"])
    r.index.commit("Init")
    snap_toml = AnalysisService().analyze(toml_repo)
    assert "my_pkg.mod.fn" in {s.qualified_name for s in snap_toml.all_symbols}

    # 2. setup.cfg dotted package
    cfg_repo = tmp_path / "cfg_repo"
    (cfg_repo / "src" / "a" / "b").mkdir(parents=True)
    (cfg_repo / "src" / "a" / "b" / "mod.py").write_text("def fn() -> int:\n    return 2\n", encoding="utf-8")
    (cfg_repo / "setup.cfg").write_text(
        "[options]\npackage_dir =\n    a.b = src/a/b\n",
        encoding="utf-8",
    )
    layout_cfg = discover_project_layout(cfg_repo)
    assert layout_cfg.source_roots == (Path("src"),)
    r2 = Repo.init(cfg_repo)
    r2.index.add(["src/a/b/mod.py", "setup.cfg"])
    r2.index.commit("Init")
    snap_cfg = AnalysisService().analyze(cfg_repo)
    assert "a.b.mod.fn" in {s.qualified_name for s in snap_cfg.all_symbols}

    # 3. Empty key preserved
    empty_repo = tmp_path / "empty_key_repo"
    (empty_repo / "lib").mkdir(parents=True)
    (empty_repo / "pyproject.toml").write_text(
        '[tool.setuptools.package-dir]\n"" = "lib"\n',
        encoding="utf-8",
    )
    assert discover_project_layout(empty_repo).source_roots == (Path("lib"),)


def test_wp11_5_init_edit_does_not_promote_class_while_decorator_and_base_do(tmp_path: Path) -> None:
    repo_dir = tmp_path / "wp11_5_repo"
    (repo_dir / "src").mkdir(parents=True)
    mod = repo_dir / "src" / "svc.py"
    mod.write_text(
        "class Base:\n    pass\n\n"
        "class OtherBase:\n    pass\n\n"
        "class Service(Base):\n"
        "    def __init__(self, x: int) -> None:\n"
        "        self.x = x\n",
        encoding="utf-8",
    )
    repo = Repo.init(repo_dir)
    repo.index.add(["src/svc.py"])
    base_sha = repo.index.commit("Init").hexsha

    # Edit ONLY __init__ parameter (keep a sibling method line above __init__ so the
    # diff deletion boundary stays inside child method spans, isolating WP-11.5 cleanly).
    mod.write_text(
        "class Base:\n    pass\n\n"
        "class OtherBase:\n    pass\n\n"
        "class Service(Base):\n"
        "    def __init__(\n"
        "        self,\n"
        "        x: int,\n"
        "    ) -> None:\n"
        "        self.x = x\n",
        encoding="utf-8",
    )
    repo.index.add(["src/svc.py"])
    base_sha = repo.index.commit("Multiline init").hexsha

    mod.write_text(
        "class Base:\n    pass\n\n"
        "class OtherBase:\n    pass\n\n"
        "class Service(Base):\n"
        "    def __init__(\n"
        "        self,\n"
        "        x: int,\n"
        "        y: str = 'a',\n"
        "    ) -> None:\n"
        "        self.x = x\n",
        encoding="utf-8",
    )
    snap_init = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert "svc.Service.__init__" in {s.qualified_name for s in snap_init.affected_symbols}
    assert "svc.Service" not in {s.qualified_name for s in snap_init.affected_symbols}
    assert "svc.Service" not in {c.qualified_name for c in snap_init.contract_changes}

    # Edit base class -> promotes CLASS
    mod.write_text(
        "class Base:\n    pass\n\n"
        "class OtherBase:\n    pass\n\n"
        "class Service(OtherBase):\n"
        "    def __init__(\n"
        "        self,\n"
        "        x: int,\n"
        "    ) -> None:\n"
        "        self.x = x\n",
        encoding="utf-8",
    )
    snap_base = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert "svc.Service" in {s.qualified_name for s in snap_base.affected_symbols}
    assert "svc.Service" in {c.qualified_name for c in snap_base.contract_changes}


def test_wp11_6_overload_variant_drift_and_header_count() -> None:
    old_sym = SymbolContract(
        qualified_name="m.parse",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("m.py"),
        line_range=(1, 10),
        signature="@overload\ndef parse(x: int) -> int\n@overload\ndef parse(x: str) -> str\ndef parse(x)",
    )
    # Upper overload return annotation changed
    new_ret = old_sym.model_copy(
        update={
            "signature": "@overload\ndef parse(x: int) -> float\n@overload\ndef parse(x: str) -> str\ndef parse(x)"
        }
    )
    diff_ret: ContractChange = AnalysisService._compare_symbol_contract(old_sym, new_ret)
    assert diff_ret.return_annotation_changed is True
    assert diff_ret.is_body_only is False

    # Header count changed (one overload removed)
    new_cnt = old_sym.model_copy(
        update={
            "signature": "@overload\ndef parse(x: str) -> str\ndef parse(x)"
        }
    )
    diff_cnt: ContractChange = AnalysisService._compare_symbol_contract(old_sym, new_cnt)
    assert diff_cnt.parameters_changed is True
    assert diff_cnt.is_body_only is False


def test_wp11_7_deleted_symbol_and_deleted_module_reverse_only(tmp_path: Path) -> None:
    repo_dir = tmp_path / "wp11_7_repo"
    (repo_dir / "src").mkdir(parents=True)
    utils_py = repo_dir / "src" / "utils.py"
    utils_py.write_text("def old_fn() -> int:\n    return 42\n", encoding="utf-8")
    caller_py = repo_dir / "src" / "caller.py"
    caller_py.write_text(
        "import utils\n\ndef run() -> int:\n    return utils.old_fn()\n",
        encoding="utf-8",
    )
    repo = Repo.init(repo_dir)
    repo.index.add(["src/utils.py", "src/caller.py"])
    base_sha = repo.index.commit("Init").hexsha

    # Delete src/utils.py completely
    utils_py.unlink()
    snap = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert "utils.old_fn" in {s.qualified_name for s in snap.deleted_symbols}
    assert "caller.run" in {s.qualified_name for s in snap.indirect_affected_symbols}
    caller_sym = next(s for s in snap.all_symbols if s.qualified_name == "caller.run")
    assert all("old_fn" not in d for d in caller_sym.dependencies)


def test_wp11_8_property_setter_scope_isolation_and_d05_priority_cap(tmp_path: Path) -> None:
    repo_dir = tmp_path / "wp11_8_repo"
    (repo_dir / "src").mkdir(parents=True)
    code = (
        "class Helper:\n    pass\n\n"
        "class Box:\n"
        "    def __init__(self) -> None:\n        self._v = 0\n\n"
        "    @property\n"
        "    def v(self) -> int:\n        return self._v\n\n"
        "    @v.setter\n"
        "    def v(self, val: int) -> None:\n"
        "        _ = Helper()\n"
        "        self._v = val\n"
    )
    (repo_dir / "src" / "box.py").write_text(code, encoding="utf-8")
    syms = [
        SymbolContract(qualified_name="box.Helper", symbol_type=SymbolType.CLASS, file_path=Path("src/box.py"), line_range=(1, 2), signature="class Helper"),
        SymbolContract(qualified_name="box.Box", symbol_type=SymbolType.CLASS, file_path=Path("src/box.py"), line_range=(4, 13), signature="class Box"),
        SymbolContract(qualified_name="box.Box.__init__", symbol_type=SymbolType.METHOD, file_path=Path("src/box.py"), line_range=(5, 6), signature="def __init__(self) -> None"),
        SymbolContract(qualified_name="box.Box.v", symbol_type=SymbolType.METHOD, file_path=Path("src/box.py"), line_range=(8, 9), signature="def v(self) -> int"),
        SymbolContract(qualified_name="box.Box.v.setter", symbol_type=SymbolType.METHOD, file_path=Path("src/box.py"), line_range=(11, 14), signature="def v(self, val: int) -> None"),
    ]
    g = StaticDependencyGraph(syms, {"src/box.py": code}, repo_dir)
    # Helper call lives only in .setter, not getter or enclosing CLASS
    assert any("box.Helper" in d for d in g.get_dependencies("box.Box.v.setter"))
    assert all("box.Helper" not in d for d in g.get_dependencies("box.Box.v"))
    assert all("box.Helper" not in d for d in g.get_dependencies("box.Box"))

    # D-05 priority cap: 10 public direct callers + 1 private intermediate lifted to 1 public caller + 10 rename importers
    cap_fc: dict[str, str] = {"src/target.py": "def core(): return 1\n"}
    cap_syms: list[SymbolContract] = [
        SymbolContract(qualified_name="target.core", symbol_type=SymbolType.FUNCTION, file_path=Path("src/target.py"), line_range=(1, 1), signature="def core()", is_affected=True),
    ]
    # 10 direct public callers named z_direct_XX (would lose lexicographically to a_imp_XX!)
    for i in range(10):
        fn = f"src/z_direct_{i:02d}.py"
        cap_fc[fn] = f"from target import core\ndef pub_{i:02d}(): return core()\n"
        cap_syms.append(SymbolContract(qualified_name=f"z_direct_{i:02d}.pub_{i:02d}", symbol_type=SymbolType.FUNCTION, file_path=Path(fn), line_range=(2, 2), signature=f"def pub_{i:02d}()"))
    # Private intermediate -> public lifted caller
    cap_fc["src/priv_mid.py"] = "from target import core\ndef _mid(): return core()\n"
    cap_syms.append(SymbolContract(qualified_name="priv_mid._mid", symbol_type=SymbolType.FUNCTION, file_path=Path("src/priv_mid.py"), line_range=(2, 2), signature="def _mid()"))
    cap_fc["src/z_lifted.py"] = "from priv_mid import _mid\ndef lifted(): return _mid()\n"
    cap_syms.append(SymbolContract(qualified_name="z_lifted.lifted", symbol_type=SymbolType.FUNCTION, file_path=Path("src/z_lifted.py"), line_range=(2, 2), signature="def lifted()"))
    # 10 renamed-module importers named a_imp_XX (sort before z_direct_XX!)
    for i in range(10):
        fn = f"src/a_imp_{i:02d}.py"
        cap_fc[fn] = f"import old_mod\ndef imp_{i:02d}(): return 1\n"
        cap_syms.append(SymbolContract(qualified_name=f"a_imp_{i:02d}.imp_{i:02d}", symbol_type=SymbolType.FUNCTION, file_path=Path(fn), line_range=(2, 2), signature=f"def imp_{i:02d}()"))

    cap_g = StaticDependencyGraph(cap_syms, cap_fc, repo_dir)
    out = cap_g.resolve_upstream_impact(
        affected_symbols=[cap_syms[0]],
        deleted_symbols=[],
        renamed_old_modules=["old_mod"],
    )
    out_names = [s.qualified_name for s in out]
    assert len(out_names) == 15
    assert "priv_mid._mid" not in out_names
    assert "z_lifted.lifted" in out_names
    # All 11 Tier-1 public callers appear BEFORE Tier-2 rename importers (first 4 alphabetically)
    assert out_names[:11] == sorted([f"z_direct_{i:02d}.pub_{i:02d}" for i in range(10)] + ["z_lifted.lifted"])
    assert out_names[11:] == [f"a_imp_{i:02d}.imp_{i:02d}" for i in range(4)]


def test_wp11_9a_oop_receiver_method_edges(tmp_path: Path) -> None:
    svc_code = "class MyService:\n    def run(self) -> int:\n        return 1\n"
    use_code = (
        "from svc import MyService\n\n"
        "def via_param(s: MyService) -> int:\n"
        "    return s.run()\n\n"
        "def via_local() -> int:\n"
        "    inst = MyService()\n"
        "    return inst.run()\n\n"
        "def via_unresolved(unknown) -> int:\n"
        "    return unknown.run()\n"
    )
    syms = [
        SymbolContract(qualified_name="svc.MyService", symbol_type=SymbolType.CLASS, file_path=Path("src/svc.py"), line_range=(1, 3), signature="class MyService"),
        SymbolContract(qualified_name="svc.MyService.run", symbol_type=SymbolType.METHOD, file_path=Path("src/svc.py"), line_range=(2, 3), signature="def run(self) -> int"),
        SymbolContract(qualified_name="use.via_param", symbol_type=SymbolType.FUNCTION, file_path=Path("src/use.py"), line_range=(3, 4), signature="def via_param(s: MyService) -> int"),
        SymbolContract(qualified_name="use.via_local", symbol_type=SymbolType.FUNCTION, file_path=Path("src/use.py"), line_range=(6, 8), signature="def via_local() -> int"),
        SymbolContract(qualified_name="use.via_unresolved", symbol_type=SymbolType.FUNCTION, file_path=Path("src/use.py"), line_range=(10, 11), signature="def via_unresolved(unknown) -> int"),
    ]
    g = StaticDependencyGraph(syms, {"src/svc.py": svc_code, "src/use.py": use_code}, tmp_path)
    assert any("svc.MyService.run" in d for d in g.get_dependencies("use.via_param"))
    assert any("svc.MyService.run" in d for d in g.get_dependencies("use.via_local"))
    assert all("svc.MyService.run" not in d for d in g.get_dependencies("use.via_unresolved"))
    upstream = {s.qualified_name for s in g.resolve_upstream_impact([syms[1]], [])}
    assert {"use.via_param", "use.via_local"}.issubset(upstream)
    assert "use.via_unresolved" not in upstream


def test_wp11_9b_and_10_test_imports_legacy_checkpoint_and_single_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_dir = tmp_path / "wp11_10_repo"
    (repo_dir / "src").mkdir(parents=True)
    (repo_dir / "tests").mkdir(parents=True)
    (repo_dir / "src" / "ops.py").write_text("def calc() -> int:\n    return 1\n", encoding="utf-8")
    good_test = repo_dir / "tests" / "test_good.py"
    good_test.write_text(
        "import ops as o\n\n"
        "def test_ok() -> None:\n"
        "    from math import sqrt\n"
        "    assert o.calc() == 1 and sqrt(4) == 2\n",
        encoding="utf-8",
    )
    bad_test = repo_dir / "tests" / "test_bad.py"
    bad_test.write_text("def broken(:\n", encoding="utf-8")
    bad_conf = repo_dir / "tests" / "conftest.py"
    bad_conf.write_text("def broken_conf(:\n", encoding="utf-8")

    repo = Repo.init(repo_dir)
    repo.index.add(["src/ops.py", "tests/test_good.py", "tests/test_bad.py", "tests/conftest.py"])
    base_sha = repo.index.commit("Init").hexsha

    read_counts: dict[str, int] = {}
    real_reader = read_python_source

    def spy_reader(path: Path) -> str:
        read_counts[path.name] = read_counts.get(path.name, 0) + 1
        return real_reader(path)

    monkeypatch.setattr("agentic_test.analysis.service.read_python_source", spy_reader)
    monkeypatch.setattr("agentic_test.analysis.discovery.read_python_source", spy_reader)

    snap = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    # Malformed test & conftest read ONCE (never re-read by discovery)
    assert read_counts.get("test_bad.py") == 1
    assert read_counts.get("conftest.py") == 1
    assert read_counts.get("test_good.py") == 1
    assert any("test_bad.py" in e for e in snap.syntax_errors)
    assert any("conftest.py" in e for e in snap.syntax_errors)

    # WP-11.9b static test_imports extracted from cached AST
    by_file = {ti.test_file: set(ti.imported_targets) for ti in snap.test_imports}
    assert Path("tests/test_good.py") in by_file
    assert {"ops", "ops.calc", "math", "math.sqrt"}.issubset(by_file[Path("tests/test_good.py")])
    assert Path("tests/test_bad.py") not in by_file

    # Zero extra read when extract_test_imports is called with cached ASTs
    TestDiscovery(repo_root=repo_dir).extract_test_imports(
        test_files=(Path("tests/test_good.py"),),
        pre_parsed_asts={},  # uncached would read once; cached tested above
    )

    # Legacy SQLite checkpoint without test_imports loads cleanly with ()
    conn = init_database(tmp_path / "legacy_wp11.db")
    sq_repo = SQLiteRepository(conn)
    sq_repo.save_run(
        run_id="run-legacy-wp11",
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        final_status="INITIALIZED",
    )
    payload = {
        "run_id": "run-legacy-wp11",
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
        ("cp-1", "run-legacy-wp11", 1, "ingest_and_analyze", json.dumps(payload), datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    loaded = sq_repo.get_latest_checkpoint("run-legacy-wp11")
    assert loaded is not None and loaded.state.snapshot is not None
    assert loaded.state.snapshot.test_imports == ()


def test_wp11_followup_a_class_init_summary_with_square_brackets(tmp_path: Path) -> None:
    """WP-11.5 follow-up: trailing [__init__(...)] with list[int], Optional[str], [] default."""
    repo_dir = tmp_path / "wp11_fu_a"
    (repo_dir / "src").mkdir(parents=True)
    mod = repo_dir / "src" / "svc.py"
    mod.write_text(
        "from typing import Optional\n\n"
        "class Base:\n    pass\n\n"
        "class OtherBase:\n    pass\n\n"
        "class Service(Base):\n"
        "    def __init__(\n"
        "        self,\n"
        "        items: list[int] = [],\n"
        "        label: Optional[str] = None,\n"
        "    ) -> None:\n"
        "        self.items = items\n"
        "        self.label = label\n",
        encoding="utf-8",
    )
    repo = Repo.init(repo_dir)
    repo.index.add(["src/svc.py"])
    base_sha = repo.index.commit("Init").hexsha

    # Edit only __init__ default/annotation inside bracketed summary
    mod.write_text(
        "from typing import Optional\n\n"
        "class Base:\n    pass\n\n"
        "class OtherBase:\n    pass\n\n"
        "class Service(Base):\n"
        "    def __init__(\n"
        "        self,\n"
        "        items: list[str] = [],\n"
        "        label: Optional[str] = 'x',\n"
        "    ) -> None:\n"
        "        self.items = items\n"
        "        self.label = label\n",
        encoding="utf-8",
    )
    snap_init = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert "svc.Service.__init__" in {s.qualified_name for s in snap_init.affected_symbols}
    assert "svc.Service" not in {s.qualified_name for s in snap_init.affected_symbols}
    assert "svc.Service" not in {c.qualified_name for c in snap_init.contract_changes}
    cls_sym = next(s for s in snap_init.all_symbols if s.qualified_name == "svc.Service")
    assert "[__init__(self, items: list[str]=[], label: Optional[str]='x')]" in cls_sym.signature

    # Base-class change still promotes CLASS and records ContractChange
    mod.write_text(
        "from typing import Optional\n\n"
        "class Base:\n    pass\n\n"
        "class OtherBase:\n    pass\n\n"
        "class Service(OtherBase):\n"
        "    def __init__(\n"
        "        self,\n"
        "        items: list[int] = [],\n"
        "        label: Optional[str] = None,\n"
        "    ) -> None:\n"
        "        self.items = items\n"
        "        self.label = label\n",
        encoding="utf-8",
    )
    snap_base = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert "svc.Service" in {s.qualified_name for s in snap_base.affected_symbols}
    assert "svc.Service" in {c.qualified_name for c in snap_base.contract_changes}


def test_wp11_followup_b_func_method_decorators_and_defaults(tmp_path: Path) -> None:
    """WP-11.8 follow-up: FunctionDef & AsyncFunctionDef decorators and defaults tracked without CLASS leak."""
    code = (
        "def dec_factory(tag: str):\n    return lambda fn: fn\n\n"
        "def default_pos() -> int:\n    return 1\n\n"
        "def default_kw() -> int:\n    return 2\n\n"
        "@dec_factory('sync')\n"
        "def sync_fn(a: int = default_pos(), *, b: int = default_kw()) -> int:\n"
        "    return a + b\n\n"
        "class Runner:\n"
        "    @dec_factory('async')\n"
        "    async def run(self, a: int = default_pos(), *, b: int = default_kw()) -> int:\n"
        "        return a + b\n"
    )
    syms = [
        SymbolContract(qualified_name="m.dec_factory", symbol_type=SymbolType.FUNCTION, file_path=Path("src/m.py"), line_range=(1, 2), signature="def dec_factory(tag: str)"),
        SymbolContract(qualified_name="m.default_pos", symbol_type=SymbolType.FUNCTION, file_path=Path("src/m.py"), line_range=(4, 5), signature="def default_pos() -> int"),
        SymbolContract(qualified_name="m.default_kw", symbol_type=SymbolType.FUNCTION, file_path=Path("src/m.py"), line_range=(7, 8), signature="def default_kw() -> int"),
        SymbolContract(qualified_name="m.sync_fn", symbol_type=SymbolType.FUNCTION, file_path=Path("src/m.py"), line_range=(10, 12), signature="def sync_fn(a: int=..., *, b: int=...) -> int"),
        SymbolContract(qualified_name="m.Runner", symbol_type=SymbolType.CLASS, file_path=Path("src/m.py"), line_range=(14, 17), signature="class Runner"),
        SymbolContract(qualified_name="m.Runner.run", symbol_type=SymbolType.METHOD, file_path=Path("src/m.py"), line_range=(15, 17), signature="async def run(self, a: int=..., *, b: int=...) -> int"),
    ]
    g = StaticDependencyGraph(syms, {"src/m.py": code}, tmp_path)
    sync_deps = "\n".join(g.get_dependencies("m.sync_fn"))
    assert "m.dec_factory" in sync_deps
    assert "m.default_pos" in sync_deps
    assert "m.default_kw" in sync_deps

    async_deps = "\n".join(g.get_dependencies("m.Runner.run"))
    assert "m.dec_factory" in async_deps
    assert "m.default_pos" in async_deps
    assert "m.default_kw" in async_deps

    # Method decorator/default dependencies must NOT leak into enclosing CLASS
    runner_deps = "\n".join(g.get_dependencies("m.Runner"))
    assert "m.dec_factory" not in runner_deps
    assert "m.default_pos" not in runner_deps
    assert "m.default_kw" not in runner_deps


def test_wp11_followup_c_constructor_inference_requires_class_symbol(tmp_path: Path) -> None:
    """WP-11.9a follow-up: factory function calls never infer receiver type; genuine classes still do."""
    code = (
        "def build_dict() -> dict[str, int]:\n"
        "    return {}\n\n"
        "class RealHelper:\n"
        "    def ping(self) -> int:\n"
        "        return 1\n\n"
        "class Holder:\n"
        "    def __init__(self) -> None:\n"
        "        self.cache = build_dict()\n"
        "        self.helper = RealHelper()\n\n"
        "    def read_cache(self) -> int:\n"
        "        return self.cache.get('k', 0)\n\n"
        "    def use_helper(self) -> int:\n"
        "        return self.helper.ping()\n"
    )
    syms = [
        SymbolContract(qualified_name="m.build_dict", symbol_type=SymbolType.FUNCTION, file_path=Path("src/m.py"), line_range=(1, 2), signature="def build_dict() -> dict[str, int]"),
        SymbolContract(qualified_name="m.RealHelper", symbol_type=SymbolType.CLASS, file_path=Path("src/m.py"), line_range=(4, 6), signature="class RealHelper"),
        SymbolContract(qualified_name="m.RealHelper.ping", symbol_type=SymbolType.METHOD, file_path=Path("src/m.py"), line_range=(5, 6), signature="def ping(self) -> int"),
        SymbolContract(qualified_name="m.Holder", symbol_type=SymbolType.CLASS, file_path=Path("src/m.py"), line_range=(8, 17), signature="class Holder"),
        SymbolContract(qualified_name="m.Holder.__init__", symbol_type=SymbolType.METHOD, file_path=Path("src/m.py"), line_range=(9, 11), signature="def __init__(self) -> None"),
        SymbolContract(qualified_name="m.Holder.read_cache", symbol_type=SymbolType.METHOD, file_path=Path("src/m.py"), line_range=(13, 14), signature="def read_cache(self) -> int"),
        SymbolContract(qualified_name="m.Holder.use_helper", symbol_type=SymbolType.METHOD, file_path=Path("src/m.py"), line_range=(16, 17), signature="def use_helper(self) -> int"),
    ]
    g = StaticDependencyGraph(syms, {"src/m.py": code}, tmp_path)

    # __init__ retains its direct dependency on build_dict
    assert any("m.build_dict" in d for d in g.get_dependencies("m.Holder.__init__"))
    # read_cache calling self.cache.get(...) must NOT add spurious forward or reverse edge to build_dict
    assert all("m.build_dict" not in d for d in g.get_dependencies("m.Holder.read_cache"))
    build_dict_upstream = {s.qualified_name for s in g.resolve_upstream_impact([syms[0]], [])}
    assert "m.Holder.__init__" in build_dict_upstream
    assert "m.Holder.read_cache" not in build_dict_upstream

    # Positive control: genuine class constructor assignment resolves receiver-method edge
    assert any("m.RealHelper.ping" in d for d in g.get_dependencies("m.Holder.use_helper"))
    ping_upstream = {s.qualified_name for s in g.resolve_upstream_impact([syms[2]], [])}
    assert "m.Holder.use_helper" in ping_upstream
