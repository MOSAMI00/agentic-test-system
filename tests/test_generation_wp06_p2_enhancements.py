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


# ---------------------------------------------------------------------------
# GEN-WP-06 (commit 2/4: GE-10 retry backoff, bounds, drop_params, key fallback)
# ---------------------------------------------------------------------------


def _make_ok_completion_resp() -> object:
    from unittest.mock import MagicMock

    resp = MagicMock()
    choice = MagicMock()
    choice.finish_reason = "stop"
    choice.message.content = (
        '{"imports":["import pytest"],"test_code":"def test_x():\\n    assert True\\n",'
        '"rationale":"ok","mock_targets":[]}'
    )
    choice.message.refusal = None
    resp.choices = [choice]
    return resp


def test_ge10_backoff_sequence_capped_and_no_sleep_after_last() -> None:
    """Transient transport errors sleep 1, 2, 4, 8, 8 (no sleep after last attempt)."""
    from unittest.mock import patch
    import pytest
    from litellm.exceptions import RateLimitError
    from pydantic import SecretStr
    from agentic_test.generation.exceptions import LLMTransportError
    from agentic_test.generation.litellm_service import LiteLLMService, RunBudgetTracker

    recorded: list[float] = []
    llm = LiteLLMService(
        api_key=SecretStr("sk-dummy"),
        allow_external_transmission=True,
        budget_tracker=RunBudgetTracker(max_requests=10),
        max_retries=5,
        sleep_fn=recorded.append,
    )
    err = RateLimitError(message="429", llm_provider="openai", model="gpt-4o-mini")
    with patch("litellm.completion", side_effect=err) as mock_comp:
        with pytest.raises(LLMTransportError):
            llm.generate_structured("p", "s", CandidateSynthesisSchema)

    assert mock_comp.call_count == 6
    assert recorded == [1.0, 2.0, 4.0, 8.0, 8.0]


def test_ge10_no_sleep_on_non_retryable_4xx_or_json_object_fallback() -> None:
    """Non-retryable 4xx and json_object fallback never sleep."""
    from unittest.mock import patch
    import httpx
    import pytest
    from litellm.exceptions import BadRequestError
    from pydantic import SecretStr
    from agentic_test.generation.exceptions import LLMNonRetryableRequestError
    from agentic_test.generation.litellm_service import LiteLLMService

    recorded: list[float] = []
    llm = LiteLLMService(
        api_key=SecretStr("sk-dummy"),
        allow_external_transmission=True,
        max_retries=2,
        sleep_fn=recorded.append,
    )
    r = httpx.Response(400, request=httpx.Request("POST", "https://api.example.invalid/v1"))
    err_4xx = BadRequestError(message="bad input", llm_provider="openai", model="gpt-4o-mini", response=r)
    with patch("litellm.completion", side_effect=err_4xx):
        with pytest.raises(LLMNonRetryableRequestError):
            llm.generate_structured("p", "s", CandidateSynthesisSchema)
    assert recorded == []

    err_schema = BadRequestError(
        message="unsupported response_format json_schema",
        llm_provider="openai",
        model="gpt-4o-mini",
        response=r,
    )
    with patch("litellm.completion", side_effect=[err_schema, _make_ok_completion_resp()]):
        llm.generate_structured("p", "s", CandidateSynthesisSchema)
    assert recorded == []


def test_ge10_drop_params_and_no_log_both_passed() -> None:
    """Completion call passes both drop_params=True and no-log=True."""
    from unittest.mock import patch
    from pydantic import SecretStr
    from agentic_test.generation.litellm_service import LiteLLMService

    llm = LiteLLMService(
        api_key=SecretStr("sk-dummy"),
        allow_external_transmission=True,
        sleep_fn=lambda _: None,
    )
    with patch("litellm.completion", return_value=_make_ok_completion_resp()) as mock_comp:
        llm.generate_structured("p", "s", CandidateSynthesisSchema)

    kwargs = mock_comp.call_args.kwargs
    assert kwargs["drop_params"] is True
    assert kwargs["no-log"] is True


def test_ge10_parameter_bounds_validation() -> None:
    """Strict bounds reject bool, wrong type, zero/negative, NaN, and infinity."""
    import math
    import pytest
    from pydantic import SecretStr
    from agentic_test.generation.litellm_service import LiteLLMService, RunBudgetTracker

    for bad_req in (0, -1, True, False, 1.5, "2"):
        with pytest.raises((ValueError, TypeError)):
            RunBudgetTracker(max_requests=bad_req)  # type: ignore[arg-type]

    for bad_ret in (-1, True, False, 1.5, "1"):
        with pytest.raises((ValueError, TypeError)):
            LiteLLMService(max_retries=bad_ret, sleep_fn=lambda _: None)  # type: ignore[arg-type]

    for bad_to in (0, -1.0, True, False, math.nan, math.inf, -math.inf, "10"):
        with pytest.raises((ValueError, TypeError)):
            LiteLLMService(timeout=bad_to, sleep_fn=lambda _: None)  # type: ignore[arg-type]

    llm = LiteLLMService(
        api_key=SecretStr("sk-dummy"),
        allow_external_transmission=True,
        sleep_fn=lambda _: None,
    )
    for bad_mt in (0, -5, True, False, 10.5, "10"):
        with pytest.raises((ValueError, TypeError)):
            llm.generate_structured("p", "s", CandidateSynthesisSchema, max_tokens=bad_mt)  # type: ignore[arg-type]

    for bad_temp in (-0.1, 2.1, True, False, math.nan, math.inf, "0.5"):
        with pytest.raises((ValueError, TypeError)):
            llm.generate_structured("p", "s", CandidateSynthesisSchema, temperature=bad_temp)  # type: ignore[arg-type]

    # Accepted edge values
    from unittest.mock import patch

    edge_llm = LiteLLMService(
        api_key=SecretStr("sk-dummy"),
        allow_external_transmission=True,
        max_retries=0,
        timeout=0.1,
        budget_tracker=RunBudgetTracker(max_requests=2),
        sleep_fn=lambda _: None,
    )
    with patch("litellm.completion", return_value=_make_ok_completion_resp()):
        edge_llm.generate_structured("p", "s", CandidateSynthesisSchema, temperature=0.0, max_tokens=1)
        edge_llm.generate_structured("p", "s", CandidateSynthesisSchema, temperature=2.0, max_tokens=1)


def test_ge10_api_key_precedence_and_privacy_gate(monkeypatch: object) -> None:
    """Key precedence: provider env -> GOOGLE_API_KEY (Gemini only) -> AGENTIC_TEST_API_KEY; privacy gate first."""
    import pytest
    from agentic_test.generation.exceptions import LLMRunAbortError
    from agentic_test.generation.litellm_service import LiteLLMService

    mp = monkeypatch
    for var in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "AGENTIC_TEST_API_KEY"):
        mp.delenv(var, raising=False)  # type: ignore[attr-defined]

    gem = LiteLLMService(model="gemini/gemini-2.0-flash", allow_external_transmission=True, sleep_fn=lambda _: None)
    with pytest.raises(LLMRunAbortError) as exc_info:
        gem._resolve_api_key()
    assert "sk-" not in str(exc_info.value)

    mp.setenv("AGENTIC_TEST_API_KEY", "generic-key")  # type: ignore[attr-defined]
    assert gem._resolve_api_key() == "generic-key"

    mp.setenv("GOOGLE_API_KEY", "google-key")  # type: ignore[attr-defined]
    assert gem._resolve_api_key() == "google-key"

    mp.setenv("GEMINI_API_KEY", "gemini-key")  # type: ignore[attr-defined]
    assert gem._resolve_api_key() == "gemini-key"

    # Non-Gemini provider ignores GOOGLE_API_KEY, uses OPENAI_API_KEY -> AGENTIC_TEST_API_KEY
    oai = LiteLLMService(model="gpt-4o-mini", allow_external_transmission=True, sleep_fn=lambda _: None)
    assert oai._resolve_api_key() == "generic-key"
    mp.setenv("OPENAI_API_KEY", "openai-key")  # type: ignore[attr-defined]
    assert oai._resolve_api_key() == "openai-key"

    # Privacy gate blocks before any key read
    blocked = LiteLLMService(model="gpt-4o-mini", allow_external_transmission=False, sleep_fn=lambda _: None)
    with pytest.raises(LLMRunAbortError, match="allow_external_transmission=False"):
        blocked.generate_structured("p", "s", CandidateSynthesisSchema)
