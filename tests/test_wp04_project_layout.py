"""
Focused regression tests for WP-04:
- A-15a: ProjectLayout (test_paths), static core/topology.py (Option T1, no GitPython),
         pyproject.toml / pytest.ini / setup.cfg discovery, symlinked config rejection,
         checkpoint backward compatibility, shared Validation/Execution container settings,
         and Layer-3 isolation.
- A-06a: CodeAnalyzer protocol layout context forwarding on current & baseline paths,
         zero isinstance(..., PythonASTAnalyzer) in AnalysisService.
- A-06c: Layout-aware _derive_module_name (src/, src/__init__.py, custom lib/, overlapping
         roots, component-boundary safety, namespace packages, and WP-03 rename regression).
"""

import ast
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import List, Optional, Tuple

from git import Repo
import pytest

from agentic_test.analysis.ast_analyzer import PythonASTAnalyzer, _derive_module_name
from agentic_test.analysis.service import AnalysisService
from agentic_test.core.models import (
    ChangeType,
    DiffHunk,
    ProjectLayout,
    RepositorySnapshot,
    SymbolContract,
    SymbolType,
)
from agentic_test.core.state import WorkflowState
from agentic_test.core.topology import (
    build_container_pythonpath,
    default_container_cov_source,
    discover_project_layout,
)
from agentic_test.execution.mock_sandbox import MockSandboxManager
from agentic_test.execution.service import ExecutionService
from agentic_test.storage.database import init_database
from agentic_test.storage.repository import SQLiteRepository
from agentic_test.validation.collection import CollectionValidator


# ---------------------------------------------------------------------------
# A-15a: ProjectLayout & static topology discovery (Option T1, D-02: test_paths)
# ---------------------------------------------------------------------------

def test_a15a_pyproject_toml_string_and_list_and_setuptools_where(tmp_path: Path) -> None:
    repo1 = tmp_path / "repo_list"
    (repo1 / "lib").mkdir(parents=True)
    (repo1 / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\n'
        'pythonpath = ["lib", "extra"]\n'
        'testpaths = ["unit_tests"]\n',
        encoding="utf-8",
    )
    layout1 = discover_project_layout(repo1)
    assert layout1.layout_kind == "custom"
    assert layout1.source_roots == (Path("lib"), Path("extra"))
    assert layout1.pythonpaths == (Path("lib"), Path("extra"))
    assert layout1.test_paths == (Path("unit_tests"),)

    repo2 = tmp_path / "repo_str"
    (repo2 / "app").mkdir(parents=True)
    (repo2 / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\n'
        'pythonpath = "app helpers"\n'
        'testpaths = "spec tests"\n'
        '[tool.setuptools.packages.find]\n'
        'where = ["app"]\n',
        encoding="utf-8",
    )
    layout2 = discover_project_layout(repo2)
    assert layout2.layout_kind == "custom"
    assert layout2.source_roots == (Path("app"),)
    assert layout2.pythonpaths == (Path("app"), Path("helpers"))
    assert layout2.test_paths == (Path("spec"), Path("tests"))


def test_a15a_pytest_ini_and_setup_cfg_and_symlink_rejection(tmp_path: Path) -> None:
    repo_ini = tmp_path / "repo_ini"
    repo_ini.mkdir()
    (repo_ini / "pytest.ini").write_text(
        "[pytest]\npythonpath = custom_src\ntestpaths = my_tests\n",
        encoding="utf-8",
    )
    layout_ini = discover_project_layout(repo_ini)
    assert layout_ini.layout_kind == "custom"
    assert layout_ini.source_roots == (Path("custom_src"),)
    assert layout_ini.test_paths == (Path("my_tests"),)

    repo_cfg = tmp_path / "repo_cfg"
    repo_cfg.mkdir()
    (repo_cfg / "setup.cfg").write_text(
        "[options.packages.find]\nwhere = pkg_root\n"
        "[tool:pytest]\ntestpaths = suite\n",
        encoding="utf-8",
    )
    layout_cfg = discover_project_layout(repo_cfg)
    assert layout_cfg.layout_kind == "custom"
    assert layout_cfg.source_roots == (Path("pkg_root"),)
    assert layout_cfg.test_paths == (Path("suite"),)

    # Symlinked pyproject.toml must be rejected without reading its contents
    outside = tmp_path / "outside.toml"
    outside.write_text('[tool.pytest.ini_options]\npythonpath = ["SECRET_ROOT"]\n', encoding="utf-8")
    repo_sym = tmp_path / "repo_sym"
    repo_sym.mkdir()
    try:
        (repo_sym / "pyproject.toml").symlink_to(outside)
    except OSError:
        pytest.skip("OS does not permit creating symlinks in this environment")
    layout_sym = discover_project_layout(repo_sym)
    assert Path("SECRET_ROOT") not in layout_sym.pythonpaths
    assert Path("SECRET_ROOT") not in layout_sym.source_roots


def test_a15a_legacy_checkpoint_without_project_layout_loads(tmp_path: Path) -> None:
    conn = init_database(tmp_path / "legacy.db")
    repo = SQLiteRepository(conn)
    repo.save_run(
        run_id="run-legacy-wp04",
        repo_path=tmp_path,
        current_commit="1" * 40,
        base_commit="0" * 40,
        branch_name="main",
        final_status="INITIALIZED",
    )
    legacy_state_payload = {
        "run_id": "run-legacy-wp04",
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
        ("cp-1", "run-legacy-wp04", 1, "ingest_and_analyze", json.dumps(legacy_state_payload), datetime.now(timezone.utc).isoformat()),
    )
    conn.commit()
    loaded = repo.get_latest_checkpoint("run-legacy-wp04")
    assert loaded is not None
    assert loaded.state.snapshot is not None
    assert loaded.state.snapshot.project_layout == ProjectLayout()


def test_a15a_validation_and_execution_share_layout_and_container_settings(tmp_path: Path) -> None:
    repo_dir = tmp_path / "custom_repo"
    (repo_dir / "lib").mkdir(parents=True)
    (repo_dir / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["lib"]\n',
        encoding="utf-8",
    )
    layout = discover_project_layout(repo_dir)
    assert layout.layout_kind == "custom"
    assert "/workspace/src/lib" in build_container_pythonpath(layout)
    assert default_container_cov_source(layout) == "/workspace/src/lib"

    sandbox = MockSandboxManager()
    # Supplied layout takes precedence in Validation & Execution
    supplied = ProjectLayout(
        layout_kind="custom",
        source_roots=(Path("custom_supplied"),),
        pythonpaths=(Path("custom_supplied"),),
    )
    cv = CollectionValidator(sandbox_manager=sandbox, source_root=repo_dir, project_layout=supplied)
    assert "/workspace/src/custom_supplied" in cv._build_container_env()["PYTHONPATH"]

    es_default_cov = ExecutionService(sandbox_manager=sandbox, source_root=repo_dir, project_layout=supplied)
    assert "/workspace/src/custom_supplied" in es_default_cov._build_container_env()["PYTHONPATH"]
    assert es_default_cov._cov_source == "/workspace/src/custom_supplied"

    # Explicit cov_source override is preserved
    es_override = ExecutionService(
        sandbox_manager=sandbox,
        source_root=repo_dir,
        project_layout=supplied,
        cov_source="/workspace/src/explicit",
    )
    assert es_override._cov_source == "/workspace/src/explicit"

    # Standalone fallback discovers layout from pyproject.toml
    es_standalone = ExecutionService(sandbox_manager=sandbox, source_root=repo_dir)
    assert "/workspace/src/lib" in es_standalone._build_container_env()["PYTHONPATH"]
    assert es_standalone._cov_source == "/workspace/src/lib"


def test_a15a_layer_isolation_and_no_gitpython_in_topology() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src" / "agentic_test"
    for pkg in ("validation", "execution"):
        for py_file in sorted((src_root / pkg).rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert not any(a.name.startswith("agentic_test.analysis") for a in node.names), py_file
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("agentic_test.analysis"), py_file

    topo_tree = ast.parse((src_root / "core" / "topology.py").read_text(encoding="utf-8"))
    for node in ast.walk(topo_tree):
        if isinstance(node, ast.Import):
            assert not any(a.name == "git" or a.name.startswith("git.") for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module != "git" and not node.module.startswith("git.")

    service_src = (src_root / "analysis" / "service.py").read_text(encoding="utf-8")
    assert "isinstance(analyzer, PythonASTAnalyzer)" not in service_src


# ---------------------------------------------------------------------------
# A-06a: Non-PythonASTAnalyzer fake receives layout context on both parse paths
# ---------------------------------------------------------------------------

class RecordingFakeAnalyzer:
    def __init__(self) -> None:
        self.calls: List[Tuple[Path, Optional[Path], Tuple[Path, ...]]] = []

    def parse_symbols(
        self,
        file_path: Path,
        content: str,
        root_path: Optional[Path] = None,
        source_roots: Tuple[Path, ...] = (),
    ) -> List[SymbolContract]:
        self.calls.append((file_path, root_path, source_roots))
        return []

    def extract_dependencies(self, file_path: Path, content: str) -> List[str]:
        return []

    def resolve_affected_symbols(
        self,
        symbols: List[SymbolContract],
        diff_hunks: List[DiffHunk],
    ) -> List[SymbolContract]:
        return []


def test_a06a_protocol_forwards_layout_context_on_current_and_baseline_paths(tmp_path: Path) -> None:
    repo_dir = tmp_path / "proto_repo"
    (repo_dir / "lib").mkdir(parents=True)
    (repo_dir / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["lib"]\n',
        encoding="utf-8",
    )
    mod = repo_dir / "lib" / "calc.py"
    mod.write_text("def add() -> int:\n    return 1\n", encoding="utf-8")
    repo = Repo.init(repo_dir)
    repo.index.add(["pyproject.toml", "lib/calc.py"])
    base_sha = repo.index.commit("Initial").hexsha

    mod.write_text("def add() -> int:\n    return 2\n", encoding="utf-8")

    fake = RecordingFakeAnalyzer()
    snap = AnalysisService(analyzer=fake).analyze(repo_dir, base_commit=base_sha)
    assert snap.project_layout.source_roots == (Path("lib"),)
    # Current + baseline parse calls both received root_path and source_roots
    lib_calls = [c for c in fake.calls if c[0].as_posix() == "lib/calc.py"]
    assert len(lib_calls) == 2
    assert all(c[1] == repo_dir and c[2] == (Path("lib"),) for c in lib_calls)


# ---------------------------------------------------------------------------
# A-06c: Layout-aware module naming & WP-03 rename regression under custom root
# ---------------------------------------------------------------------------

def test_a06c_layout_aware_module_names_and_edge_cases(tmp_path: Path) -> None:
    # 1. Standard src/ without src/__init__.py
    r_src = tmp_path / "r_src"
    (r_src / "src" / "pkg").mkdir(parents=True)
    assert _derive_module_name(Path("src/pkg/calc.py"), r_src, source_roots=(Path("src"),)) == "pkg.calc"

    # 2. Flat src/__init__.py preserves src.helpers
    r_flat = tmp_path / "r_flat"
    (r_flat / "src").mkdir(parents=True)
    (r_flat / "src" / "__init__.py").write_text("", encoding="utf-8")
    assert _derive_module_name(Path("src/helpers.py"), r_flat, source_roots=(Path("."),)) == "src.helpers"
    assert _derive_module_name(Path("src/helpers.py"), r_flat) == "src.helpers"

    # 3. Custom lib/ and PEP 420 namespace package without __init__.py
    assert _derive_module_name(Path("lib/billing/tax.py"), tmp_path, source_roots=(Path("lib"),)) == "billing.tax"
    assert _derive_module_name(Path("lib/ns/sub/mod.py"), tmp_path, source_roots=(Path("lib"),)) == "ns.sub.mod"

    # 4. Overlapping roots pick the most specific match
    assert _derive_module_name(
        Path("lib/sub/mod.py"),
        tmp_path,
        source_roots=(Path("lib"), Path("lib/sub")),
    ) == "mod"

    # 5. Complete component boundary check: 'lib2/mod.py' must NOT match 'lib'
    assert _derive_module_name(Path("lib2/mod.py"), tmp_path, source_roots=(Path("lib"),)) == "lib2.mod"

    # 6. Existing 2-argument call to PythonASTAnalyzer.parse_symbols remains valid
    syms = PythonASTAnalyzer().parse_symbols(Path("pkg/calc.py"), "def f() -> int:\n    return 1\n")
    assert [s.qualified_name for s in syms] == ["pkg.calc.f"]


def test_a06c_wp03_pure_rename_under_custom_source_root(tmp_path: Path) -> None:
    repo_dir = tmp_path / "custom_rename"
    (repo_dir / "lib").mkdir(parents=True)
    (repo_dir / "pyproject.toml").write_text(
        '[tool.pytest.ini_options]\npythonpath = ["lib"]\n',
        encoding="utf-8",
    )
    old_mod = repo_dir / "lib" / "old_mod.py"
    old_mod.write_text("def unchanged() -> int:\n    return 1\n", encoding="utf-8")

    repo = Repo.init(repo_dir)
    repo.index.add(["pyproject.toml", "lib/old_mod.py"])
    base_sha = repo.index.commit("Initial").hexsha

    repo.git.mv("lib/old_mod.py", "lib/new_mod.py")
    snap = AnalysisService().analyze(repo_dir, base_commit=base_sha)
    assert snap.is_valid is True
    assert any(h.change_type == ChangeType.RENAMED and h.old_file_path == Path("lib/old_mod.py") for h in snap.diff_hunks)
    assert {s.qualified_name for s in snap.deleted_symbols} == {"old_mod.unchanged"}
    assert snap.affected_symbols == ()
