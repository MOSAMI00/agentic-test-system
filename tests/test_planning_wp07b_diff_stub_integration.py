"""
Planning WP-07b integration tests: AnalysisService.analyze() -> ExecutionPlanner.plan()
in Diff mode for declarative stubs and full SymbolContract field preservation (OD-04 = A).

Covers:
(a) Editing only 'class Err(Exception): pass' to add a docstring yields ROUTE_NO_OP.
(b) Same stub edit together with a real uncovered function yields ROUTE_TO_TEST_GENERATION
    with only the function as target.
(c) A class with an assignment body stays targeted.
(d) Every SymbolContract field survives the Diff-mode affected_symbols rebuild
    (asserts on SymbolContract.model_fields so any newly added field fails if dropped).
"""

from pathlib import Path
import subprocess

from agentic_test.analysis.service import AnalysisService
from agentic_test.core.models import SymbolContract, SymbolType, WorkflowRoute
from agentic_test.planning.planner import ExecutionPlanner


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo(tmp_path: Path, pkg_source: str) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    src_dir = repo / "src"
    src_dir.mkdir()
    (src_dir / "pkg.py").write_text(pkg_source, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def test_wp07b_a_stub_only_docstring_edit_yields_noop(tmp_path: Path) -> None:
    """Integration reproduction (S6): stub-only edit in Diff mode must yield ROUTE_NO_OP."""
    base_src = (
        "class Err(Exception):\n"
        "    pass\n"
    )
    repo, base_commit = _init_repo(tmp_path, base_src)
    (repo / "src" / "pkg.py").write_text(
        "class Err(Exception):\n"
        "    \"\"\"Domain error.\"\"\"\n",
        encoding="utf-8",
        newline="\n",
    )

    snapshot = AnalysisService().analyze(repo, base_commit=base_commit)
    plan = ExecutionPlanner().plan(snapshot)

    assert [s.qualified_name for s in snapshot.affected_symbols] == ["pkg.Err"]
    assert snapshot.affected_symbols[0].is_declarative_stub is True
    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == ()


def test_wp07b_b_stub_edit_with_uncovered_function_targets_only_function(tmp_path: Path) -> None:
    """Diff mode: stub edit alongside a real uncovered function targets only the function."""
    base_src = (
        "class Err(Exception):\n"
        "    pass\n"
        "\n"
        "def work(x: int) -> int:\n"
        "    return x + 1\n"
    )
    repo, base_commit = _init_repo(tmp_path, base_src)
    (repo / "src" / "pkg.py").write_text(
        "class Err(Exception):\n"
        "    \"\"\"Domain error.\"\"\"\n"
        "\n"
        "def work(x: int) -> int:\n"
        "    return x + 2\n",
        encoding="utf-8",
        newline="\n",
    )

    snapshot = AnalysisService().analyze(repo, base_commit=base_commit)
    plan = ExecutionPlanner().plan(snapshot)

    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert [s.qualified_name for s in plan.target_symbols] == ["pkg.work"]


def test_wp07b_c_class_with_assignment_body_stays_targeted(tmp_path: Path) -> None:
    """Diff mode: a non-stub class with an assignment body remains targeted."""
    base_src = (
        "class Config:\n"
        "    VALUE = 1\n"
    )
    repo, base_commit = _init_repo(tmp_path, base_src)
    (repo / "src" / "pkg.py").write_text(
        "class Config:\n"
        "    VALUE = 2\n",
        encoding="utf-8",
        newline="\n",
    )

    snapshot = AnalysisService().analyze(repo, base_commit=base_commit)
    plan = ExecutionPlanner().plan(snapshot)

    assert [s.qualified_name for s in snapshot.affected_symbols] == ["pkg.Config"]
    assert snapshot.affected_symbols[0].is_declarative_stub is False
    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert [s.qualified_name for s in plan.target_symbols] == ["pkg.Config"]


def test_wp07b_d_all_symbol_contract_fields_preserved_in_diff_rebuild(tmp_path: Path) -> None:
    """Integration reproduction (d): every SymbolContract field must match all_symbols except is_affected."""
    base_src = (
        "class Err(Exception):\n"
        "    pass\n"
        "\n"
        "class Config:\n"
        "    VALUE = 1\n"
    )
    repo, base_commit = _init_repo(tmp_path, base_src)
    # Signature change (base class change) triggers the L343 contract-change rebuild path.
    (repo / "src" / "pkg.py").write_text(
        "class Err(ValueError):\n"
        "    \"\"\"Domain error.\"\"\"\n"
        "\n"
        "class Config:\n"
        "    VALUE = 2\n",
        encoding="utf-8",
        newline="\n",
    )

    snapshot = AnalysisService().analyze(repo, base_commit=base_commit)
    all_by_name = {s.qualified_name: s for s in snapshot.all_symbols}
    affected_by_name = {s.qualified_name: s for s in snapshot.affected_symbols}

    assert set(affected_by_name.keys()) == {"pkg.Err", "pkg.Config"}
    fields_to_check = set(SymbolContract.model_fields.keys()) - {"is_affected"}
    for qname, aff_sym in affected_by_name.items():
        orig_sym = all_by_name[qname]
        assert aff_sym.is_affected is True
        for field_name in sorted(fields_to_check):
            assert getattr(aff_sym, field_name) == getattr(orig_sym, field_name), (
                f"Field {field_name!r} dropped for {qname}: "
                f"{getattr(aff_sym, field_name)!r} != {getattr(orig_sym, field_name)!r}"
            )


def test_wp07b_e_populate_symbol_dependencies_preserves_declarative_stub() -> None:
    """populate_symbol_dependencies must preserve is_declarative_stub when deps change."""
    from agentic_test.analysis.dependency_graph import StaticDependencyGraph

    base_cls = SymbolContract(
        qualified_name="pkg.Base",
        symbol_type=SymbolType.CLASS,
        file_path=Path("src/pkg.py"),
        line_range=(1, 2),
        signature="class Base",
        is_declarative_stub=True,
    )
    stub_cls = SymbolContract(
        qualified_name="pkg.SubErr",
        symbol_type=SymbolType.CLASS,
        file_path=Path("src/pkg.py"),
        line_range=(4, 5),
        signature="class SubErr(Base)",
        dependencies=(),
        is_declarative_stub=True,
    )
    src = "class Base:\n    pass\n\nclass SubErr(Base):\n    pass\n"
    graph = StaticDependencyGraph(
        all_symbols=[base_cls, stub_cls],
        file_contents={"src/pkg.py": src},
        repo_path=Path("/repo"),
    )

    updated = graph.populate_symbol_dependencies([base_cls, stub_cls])
    by_name = {s.qualified_name: s for s in updated}
    assert by_name["pkg.SubErr"].dependencies, "Expected SubErr to gain Base dependency"
    assert by_name["pkg.SubErr"].is_declarative_stub is True


def test_wp07b_f_resolve_upstream_impact_preserves_declarative_stub() -> None:
    """resolve_upstream_impact must preserve is_declarative_stub on indirect symbols."""
    from agentic_test.analysis.dependency_graph import StaticDependencyGraph

    base_cls = SymbolContract(
        qualified_name="pkg.Base",
        symbol_type=SymbolType.CLASS,
        file_path=Path("src/pkg.py"),
        line_range=(1, 2),
        signature="class Base",
        is_declarative_stub=True,
    )
    sub_cls = SymbolContract(
        qualified_name="pkg.SubErr",
        symbol_type=SymbolType.CLASS,
        file_path=Path("src/pkg.py"),
        line_range=(4, 5),
        signature="class SubErr(Base)",
        is_declarative_stub=True,
    )
    src = "class Base:\n    pass\n\nclass SubErr(Base):\n    pass\n"
    graph = StaticDependencyGraph(
        all_symbols=[base_cls, sub_cls],
        file_contents={"src/pkg.py": src},
        repo_path=Path("/repo"),
    )

    indirect = graph.resolve_upstream_impact(
        affected_symbols=[base_cls],
        deleted_symbols=[],
    )
    indirect_by_name = {s.qualified_name: s for s in indirect}
    assert "pkg.SubErr" in indirect_by_name
    assert indirect_by_name["pkg.SubErr"].is_declarative_stub is True
    assert indirect_by_name["pkg.SubErr"].is_affected is False
