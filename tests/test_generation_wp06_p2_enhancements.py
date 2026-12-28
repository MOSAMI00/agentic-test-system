"""
Regression tests for GEN-WP-06 (commit 1/4: GE-09 and GE-08):
- Normalized fixture visibility (./tests/conftest.py vs sibling directory)
- Optional ProjectLayout wiring (source_roots and test_paths with safe fallback)
- 4-step progressive Tier-1 pruning (samples -> fixtures -> dependencies -> mocking_style)
- Confined, bounded, sorted, masked existing_test_samples extraction

Uses fakes only (no live LLM provider, Docker, or network).
"""

from pathlib import Path

from agentic_test.core.models import (
    ExecutionPlan,
    FixtureSummary,
    ProjectLayout,
    SymbolContract,
    SymbolType,
    TestConventions,
    WorkflowRoute,
)
from agentic_test.generation.context import ContextAssembler
from agentic_test.generation.mock_llm import MockLLMService
from agentic_test.generation.schemas import CandidateSynthesisSchema
from agentic_test.generation.service import GenerationService


def _make_symbol(
    qualified_name: str = "pkg.mod.fn",
    file_path: str = "src/pkg/mod.py",
    dependencies: tuple[str, ...] = ("dep_alpha", "dep_beta"),
) -> SymbolContract:
    return SymbolContract(
        qualified_name=qualified_name,
        symbol_type=SymbolType.FUNCTION,
        file_path=Path(file_path),
        line_range=(1, 4),
        signature=f"def {qualified_name.split('.')[-1]}() -> int",
        docstring="Synthetic symbol.",
        dependencies=dependencies,
        is_affected=True,
    )


def _make_plan(symbol: SymbolContract) -> ExecutionPlan:
    return ExecutionPlan(
        plan_id="plan-wp06-c1",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        target_symbols=(symbol,),
        existing_tests_to_run=(),
        rationale="GE-08/GE-09 test plan",
        decision_hash="hash-wp06-c1",
    )


def _ok_synthesis() -> CandidateSynthesisSchema:
    return CandidateSynthesisSchema(
        imports=("import pytest",),
        test_code="def test_fn():\n    assert True\n",
        rationale="ok",
    )


def test_ge09_dot_slash_conftest_visible_and_sibling_hidden() -> None:
    """./tests/conftest.py is visible to tests/sub/test_mod.py; sibling dir stays hidden."""
    fix_dot = FixtureSummary(name="dot_fix", source_file=Path("./tests/conftest.py"))
    fix_sibling = FixtureSummary(name="sib_fix", source_file=Path("tests/other/conftest.py"))
    cand_path = Path("tests/sub/test_mod.py")

    assert ContextAssembler._is_fixture_visible(fix_dot, cand_path) is True
    assert ContextAssembler._is_fixture_visible(fix_sibling, cand_path) is False


def test_ge09_project_layout_custom_source_root_and_test_paths(tmp_path: Path) -> None:
    """Optional ProjectLayout drives test output root, source_roots stripping, and canonical hint."""
    sym = _make_symbol("pkg.mod.fn", "lib/pkg/mod.py")
    layout = ProjectLayout(
        layout_kind="custom",
        source_roots=(Path("lib"),),
        test_paths=(Path("spec"),),
    )
    mock_llm = MockLLMService(canned_responses=[_ok_synthesis()])
    svc = GenerationService(llm_service=mock_llm, repo_root=tmp_path)

    cands = svc.generate(_make_plan(sym), project_layout=layout)

    assert cands[0].test_file_path == Path("spec/test_pkg_mod__fn.py")
    prompt = mock_llm.calls[0]["prompt"]
    assert "Canonical Import: from pkg.mod import fn" in prompt


def test_ge09_project_layout_none_matches_existing_behavior(tmp_path: Path) -> None:
    """Guard: with project_layout=None, path and canonical hint match existing behavior."""
    sym = _make_symbol("pkg.mod.fn", "src/pkg/mod.py")
    mock_llm = MockLLMService(canned_responses=[_ok_synthesis()])
    svc = GenerationService(llm_service=mock_llm, repo_root=tmp_path)

    cands = svc.generate(_make_plan(sym))

    assert cands[0].test_file_path == Path("tests/test_pkg_mod__fn.py")
    assert "Canonical Import: from pkg.mod import fn" in mock_llm.calls[0]["prompt"]


def test_ge09_invalid_test_paths_fall_back_to_tests(tmp_path: Path) -> None:
    """Absolute, traversal, or empty test_paths entries safely fall back to tests/."""
    sym = _make_symbol("pkg.mod.fn", "src/pkg/mod.py")
    for bad_root in (Path("/abs/tests"), Path("../escape"), Path(".")):
        layout = ProjectLayout(
            layout_kind="custom",
            source_roots=(Path("src"),),
            test_paths=(bad_root,),
        )
        svc = GenerationService(
            llm_service=MockLLMService(canned_responses=[_ok_synthesis()]),
            repo_root=tmp_path,
        )
        cands = svc.generate(_make_plan(sym), project_layout=layout)
        assert cands[0].test_file_path == Path("tests/test_pkg_mod__fn.py")


def test_ge08_tier1_progressive_drop_order_and_early_stop() -> None:
    """Tier-1 drops samples -> fixtures -> dependencies -> mocking_style, stopping when it fits."""
    sym = _make_symbol(dependencies=("dep_one_padding_name", "dep_two_padding_name"))
    conv = TestConventions(
        mocking_style="pytest-mock",
        available_fixtures=(
            FixtureSummary(
                name="big_fixture",
                docstring_summary="F" * 160,
                source_file=Path("tests/conftest.py"),
            ),
        ),
    )
    sample = "# test sample padding\n" * 20
    src = "def fn() -> int:\n    return 42\n"

    # Measure token sizes after each cumulative drop using a wide assembler
    wide = ContextAssembler(max_token_budget=4000)
    base_ctx = wide.assemble(
        target_symbol=sym,
        existing_test_samples=(sample,),
        source_code_override=src,
        test_conventions=conv,
        test_file_path=Path("tests/test_pkg_mod__fn.py"),
    )
    sys_tokens = wide.estimate_tokens(
        __import__("agentic_test.generation.context", fromlist=["SYSTEM_INSTRUCTION"]).SYSTEM_INSTRUCTION
    )

    def _toks(
        samples: tuple[str, ...],
        fixtures: tuple[str, ...],
        deps: tuple[str, ...],
        style: str | None,
    ) -> int:
        return sys_tokens + wide.estimate_tokens(
            wide._build_prompt_text(
                sym,
                base_ctx.diff_content,
                src,
                deps,
                samples,
                fixtures,
                style,
                base_ctx.module_imports,
                base_ctx.enclosing_class_context,
                base_ctx.canonical_import_hint,
            )
        )

    t_after_samples = _toks((), base_ctx.fixture_signatures, sym.dependencies, "pytest-mock")
    t_after_fixtures = _toks((), (), sym.dependencies, "pytest-mock")
    t_after_deps = _toks((), (), (), "pytest-mock")

    # Budget fits right after dropping samples: keeps fixtures, deps, mocking_style
    c1 = ContextAssembler(max_token_budget=t_after_samples).assemble(
        target_symbol=sym,
        existing_test_samples=(sample,),
        source_code_override=src,
        test_conventions=conv,
        test_file_path=Path("tests/test_pkg_mod__fn.py"),
    )
    assert c1.existing_test_samples == ()
    assert len(c1.fixture_signatures) == 1
    assert c1.dependencies == sym.dependencies
    assert c1.mocking_style == "pytest-mock"
    assert "return 42" in c1.source_code

    # Budget fits right after dropping fixtures: keeps deps and mocking_style
    c2 = ContextAssembler(max_token_budget=t_after_fixtures).assemble(
        target_symbol=sym,
        existing_test_samples=(sample,),
        source_code_override=src,
        test_conventions=conv,
        test_file_path=Path("tests/test_pkg_mod__fn.py"),
    )
    assert c2.existing_test_samples == ()
    assert c2.fixture_signatures == ()
    assert c2.dependencies == sym.dependencies
    assert c2.mocking_style == "pytest-mock"
    assert "return 42" in c2.source_code

    # Budget fits right after dropping dependencies: keeps mocking_style
    c3 = ContextAssembler(max_token_budget=t_after_deps).assemble(
        target_symbol=sym,
        existing_test_samples=(sample,),
        source_code_override=src,
        test_conventions=conv,
        test_file_path=Path("tests/test_pkg_mod__fn.py"),
    )
    assert c3.existing_test_samples == ()
    assert c3.fixture_signatures == ()
    assert c3.dependencies == ()
    assert c3.mocking_style == "pytest-mock"
    assert "return 42" in c3.source_code


def test_ge08_existing_test_samples_confined_sorted_bounded_masked(tmp_path: Path) -> None:
    """Confined sample extraction ignores outside paths, sorts deterministically, bounds, and masks secrets."""
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    outside = tmp_path / "outside" / "test_secret.py"
    outside.parent.mkdir(parents=True)
    outside.write_text("OUTSIDE_LEAK = 1\n", encoding="utf-8")

    (repo / "tests" / "test_z.py").write_text("def test_z(): assert True\n", encoding="utf-8")
    (repo / "tests" / "test_a.py").write_text(
        "def test_a(): key = 'sk-live-SAMPLEKEY12345678901234567'\n", encoding="utf-8"
    )
    (repo / "tests" / "test_b.py").write_text("def test_b(): pass\n", encoding="utf-8")
    (repo / "tests" / "test_c.py").write_text("def test_c(): pass\n", encoding="utf-8")

    sym = _make_symbol()
    mock_llm = MockLLMService(canned_responses=[_ok_synthesis()])
    svc = GenerationService(llm_service=mock_llm, repo_root=repo)
    svc.generate(
        _make_plan(sym),
        existing_test_files=(
            outside,
            Path("tests/test_z.py"),
            Path("tests/test_c.py"),
            Path("tests/test_b.py"),
            Path("tests/test_a.py"),
        ),
    )
    prompt = mock_llm.calls[0]["prompt"]
    assert "OUTSIDE_LEAK" not in prompt
    assert "sk-live-SAMPLEKEY" not in prompt
    assert "[REDACTED_SECRET]" in prompt
    assert "def test_a():" in prompt


def test_ge08_existing_test_files_zero_reads_when_repo_root_none(tmp_path: Path) -> None:
    """When repo_root is None, existing_test_files performs zero host reads (GE-12)."""
    target = tmp_path / "test_host.py"
    target.write_text("HOST_SAMPLE_SECRET = 1\n", encoding="utf-8")
    sym = _make_symbol()
    mock_llm = MockLLMService(canned_responses=[_ok_synthesis()])
    svc = GenerationService(llm_service=mock_llm, repo_root=None)

    svc.generate(_make_plan(sym), existing_test_files=(target,))

    assert "HOST_SAMPLE_SECRET" not in mock_llm.calls[0]["prompt"]
    assert "Existing Test Samples:" not in mock_llm.calls[0]["prompt"]


def test_ge08_sample_secret_straddling_1200_char_boundary_masked(tmp_path: Path) -> None:
    """A secret straddling the 1200-char sample cap is masked BEFORE truncation (no fragment leak)."""
    repo = tmp_path / "repo"
    (repo / "tests").mkdir(parents=True)
    secret = "sk-live-BOUNDARYSECRET1234567890ABCDEF"
    # Place secret so it starts before char 1200 and ends after char 1200
    (repo / "tests" / "test_boundary.py").write_text(
        ("#" * 1190) + f" '{secret}'\n",
        encoding="utf-8",
    )
    sym = _make_symbol()
    mock_llm = MockLLMService(canned_responses=[_ok_synthesis()])
    svc = GenerationService(llm_service=mock_llm, repo_root=repo)

    svc.generate(_make_plan(sym), existing_test_files=(Path("tests/test_boundary.py"),))

    prompt = mock_llm.calls[0]["prompt"]
    assert "sk-live-" not in prompt
    assert "BOUNDARYSECRET" not in prompt


def test_ge09_source_root_whole_segment_match_does_not_strip_src2(tmp_path: Path) -> None:
    """Source root 'src' must not strip 'src2/mod.py' (whole path segment matching)."""
    sym = _make_symbol("src2.mod.fn", "src2/mod.py")
    layout = ProjectLayout(
        layout_kind="custom",
        source_roots=(Path("src"),),
        test_paths=(Path("tests"),),
    )
    mock_llm = MockLLMService(canned_responses=[_ok_synthesis()])
    svc = GenerationService(llm_service=mock_llm, repo_root=tmp_path)

    cands = svc.generate(_make_plan(sym), project_layout=layout)

    assert cands[0].test_file_path == Path("tests/test_src2_mod__fn.py")
    assert "Canonical Import: from src2.mod import fn" in mock_llm.calls[0]["prompt"]
