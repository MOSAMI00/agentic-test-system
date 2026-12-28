"""
Regression tests for GEN-WP-05 (GE-05 commit 1/3):
SYSTEM_INSTRUCTION is mocking-library-neutral and defers to repository mocking guidance.

Uses fakes only (no live LLM provider, Docker, or network).
"""

import ast
from pathlib import Path
import time
import pytest

from agentic_test.core.models import (
    ExecutionPlan,
    SymbolContract,
    SymbolType,
    TestConventions,
    ValidationStatus,
    WorkflowRoute,
)
from agentic_test.generation.context import (
    ContextAssembler,
    SYSTEM_INSTRUCTION,
    mask_secrets,
)
from unittest.mock import MagicMock, patch
import httpx
from litellm.exceptions import (
    AuthenticationError,
    BadRequestError,
    ContentPolicyViolationError,
    ContextWindowExceededError,
    PermissionDeniedError,
    UnsupportedParamsError,
)
from pydantic import SecretStr

from agentic_test.generation.exceptions import (
    ContextBudgetExceededError,
    LLMNonRetryableRequestError,
    SchemaValidationError,
)
from agentic_test.generation.litellm_service import LiteLLMService, RunBudgetTracker
from agentic_test.generation.mock_llm import MockLLMService
from agentic_test.generation.schemas import CandidateSynthesisSchema
from agentic_test.generation.service import GenerationService


def _make_symbol() -> SymbolContract:
    return SymbolContract(
        qualified_name="pkg.mod.fn",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg/mod.py"),
        line_range=(1, 3),
        signature="def fn() -> int",
        docstring="Synthetic symbol.",
        dependencies=(),
        is_affected=True,
    )


def _assemble_prompt(test_conventions: TestConventions | None) -> str:
    assembler = ContextAssembler()
    ctx = assembler.assemble(
        target_symbol=_make_symbol(),
        source_code_override="def fn() -> int:\n    return 1\n",
        test_conventions=test_conventions,
    )
    return assembler.format_prompt(ctx)


@pytest.mark.parametrize(
    "forbidden",
    ["unittest.mock", "pytest-mock", "monkeypatch", "mocker", "MagicMock"],
)
def test_ge05_system_instruction_has_no_specific_mocking_library(forbidden: str) -> None:
    """SYSTEM_INSTRUCTION must remain neutral and name no specific mocking library."""
    assert forbidden not in SYSTEM_INSTRUCTION


def test_ge05_pytest_mock_style_no_unittest_mock_conflict() -> None:
    """With pytest-mock conventions, neither system instruction nor prompt instructs unittest.mock."""
    prompt = _assemble_prompt(TestConventions(mocking_style="pytest-mock"))

    assert "unittest.mock" not in SYSTEM_INSTRUCTION
    assert "unittest.mock" not in prompt
    assert "Repository mocking style: pytest-mock" in prompt


def test_ge05_monkeypatch_style_no_unittest_mock_conflict() -> None:
    """With monkeypatch conventions, neither system instruction nor prompt instructs unittest.mock."""
    prompt = _assemble_prompt(TestConventions(mocking_style="monkeypatch"))

    assert "unittest.mock" not in SYSTEM_INSTRUCTION
    assert "unittest.mock" not in prompt
    assert "Repository mocking style: pytest `monkeypatch` fixture." in prompt


def test_ge05_unittest_mock_style_still_instructed() -> None:
    """Guard: unittest.mock style continues to be explicitly instructed in the prompt."""
    prompt = _assemble_prompt(TestConventions(mocking_style="unittest.mock"))

    assert "Repository mocking style: unittest.mock" in prompt


def test_ge05_no_or_unknown_style_preserves_unittest_mock_default() -> None:
    """No conventions (None) or unknown style preserves unittest.mock default in guidance."""
    prompt_none = _assemble_prompt(None)
    guidance_unknown = ContextAssembler._format_mocking_guidance("unknown-style")

    assert "Repository mocking style: unittest.mock" in prompt_none
    assert ContextAssembler._format_mocking_guidance(None) is None  # Tier-1 pruning drops it
    assert guidance_unknown is not None
    assert "Repository mocking style: unittest.mock" in guidance_unknown


@pytest.mark.parametrize("style", ["unittest.mock", "pytest-mock", "monkeypatch", "mixed"])
def test_ge05_supported_styles_consistent_with_system_instruction(style: str) -> None:
    """Guard: every supported mocking style produces guidance without conflicting system instruction."""
    conv = TestConventions(mocking_style=style)  # type: ignore[arg-type]
    prompt = _assemble_prompt(conv)

    assert "Repository mocking style:" in prompt
    assert "Security Gate-2 constraint:" in prompt
    if style in ("pytest-mock", "monkeypatch"):
        assert "unittest.mock" not in SYSTEM_INSTRUCTION
        assert "unittest.mock" not in prompt


# ---------------------------------------------------------------------------
# GEN-WP-05 (GE-06 & GE-07 commit 2/3): secret masking, AST docstrings, budget
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "raw", "secret_fragment"),
    [
        ("aws", "key = 'AKIAIOSFODNN7EXAMPLE'", "AKIAIOSFODNN7EXAMPLE"),
        ("google", "key = 'AIzaSyA1234567890abcdefghijklmnopqrstuv'", "AIzaSyA1234567890abcdefghijklmnopqrstuv"),
        (
            "pem",
            "k = '''-----BEGIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEA\n-----END RSA PRIVATE KEY-----'''",
            "MIIEpAIBAAKCAQEA",
        ),
        ("url_cred", "dsn = 'https://alice:SuperSecretPass99@db.example.com/app'", "SuperSecretPass99"),
        ("gh_pat", "tok = 'github_pat_11ABCDEFG0123456789_abcdefghijklmnopqrstuvwxyz0123456789'", "github_pat_"),
        ("anthropic", "k = 'sk-ant-api03-abcdefghijklmnopqrstuvwxyz0123456789'", "sk-ant-api03-"),
        ("openrouter", "k = 'sk-or-v1-0123456789abcdef0123456789abcdef0123456789'", "sk-or-v1-"),
        ("slack", "t = 'xoxb-1234567890-1234567890-abcdefghijklmnopqrstuvwx'", "xoxb-"),
    ],
)
def test_ge06_new_secret_patterns_masked(label: str, raw: str, secret_fragment: str) -> None:
    """All required secret types are redacted by mask_secrets."""
    masked = mask_secrets(raw)
    assert secret_fragment not in masked, f"{label} secret leaked in: {masked}"
    assert "[REDACTED_SECRET]" in masked


def test_ge06_url_credentials_keep_scheme_user_and_host() -> None:
    """Credentialed URL masking redacts only the password/token portion."""
    raw = "https://alice:SuperSecretPass99@db.example.com/app"
    masked = mask_secrets(raw)
    assert "SuperSecretPass99" not in masked
    assert "https://alice:" in masked
    assert "@db.example.com/app" in masked
    assert "[REDACTED_SECRET]" in masked


def test_ge06_assignment_lhs_preserved_and_valid_python() -> None:
    """Assignment target name is preserved and masked Python remains parseable."""
    raw = (
        'api_key = "supersecretpassword123"\n'
        "config = {'password': 'anothersecretvalue456'}\n"
    )
    masked = mask_secrets(raw)
    assert "api_key =" in masked
    assert "'password':" in masked
    assert "supersecretpassword123" not in masked
    assert "anothersecretvalue456" not in masked
    ast.parse(masked)


def test_ge06_guard_benign_text_untouched_and_idempotent() -> None:
    """Ordinary code, UUIDs, SHA-256 hashes, and identifiers are untouched; masking is idempotent."""
    benign = (
        "def compute(user_id: str) -> str:\n"
        "    uid = '550e8400-e29b-41d4-a716-446655440000'\n"
        "    digest = 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855'\n"
        "    return f'{user_id}:{uid}:{digest}'\n"
    )
    assert mask_secrets(benign) == benign
    secret_sample = "api_key = 'supersecretpassword123'\nkey = 'AKIAIOSFODNN7EXAMPLE'\n"
    once = mask_secrets(secret_sample)
    twice = mask_secrets(once)
    assert once == twice


def test_ge06_adversarial_long_string_finishes_quickly() -> None:
    """No catastrophic backtracking on long unclosed assignment strings."""
    payload = 'api_key = "' + ("a" * 50000)
    t0 = time.monotonic()
    _ = mask_secrets(payload)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0


def test_ge06_repair_prompt_masks_secrets() -> None:
    """_build_repair_prompt masks secrets in both previous_code and error_message."""
    secret_code = "sk-live-CODEKEY123456789012345678"
    secret_err = "AKIAIOSFODNN7EXAMPLE"
    svc = GenerationService(llm_service=MockLLMService())
    prompt = svc._build_repair_prompt(
        initial_prompt="initial",
        previous_code=f"key = '{secret_code}'",
        error_message=f"failed with {secret_err}",
        attempt_number=1,
    )
    assert secret_code not in prompt
    assert secret_err not in prompt
    assert "[REDACTED_SECRET]" in prompt


def test_ge06_budget_exceeded_reason_masked_and_keeps_numbers() -> None:
    """CONTEXT_BUDGET_EXCEEDED quarantine_reason masks secrets and preserves token counts."""
    fake_secret = "sk-live-BUDGETSECRET12345678901234"
    sym = _make_symbol()
    plan = ExecutionPlan(
        plan_id="p-budget",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        target_symbols=(sym,),
        existing_tests_to_run=(),
        rationale="r",
        decision_hash="h",
    )

    class _LeakyBudgetAssembler(ContextAssembler):
        def assemble(self, *args: object, **kwargs: object) -> object:  # type: ignore[override]
            raise ContextBudgetExceededError(
                f"Context budget exceeded: minimal core requires 500 tokens, exceeding ceiling of 10 ({fake_secret})."
            )

    svc = GenerationService(llm_service=MockLLMService(), context_assembler=_LeakyBudgetAssembler(max_token_budget=10))
    cands = svc.generate(plan)

    assert len(cands) == 1
    assert cands[0].validation_status == ValidationStatus.QUARANTINED
    reason = cands[0].quarantine_reason or ""
    assert fake_secret not in reason
    assert "[REDACTED_SECRET]" in reason
    assert "500" in reason
    assert "10" in reason


def test_ge06_strip_docstrings_ast_preserves_string_literals_and_unparsable() -> None:
    """AST docstring stripper removes real docstrings only and keeps code literals and broken source."""
    assembler = ContextAssembler()
    code = (
        '"""Module docstring."""\n'
        "class Svc:\n"
        '    """Class docstring."""\n'
        "    def query(self) -> str:\n"
        '        """Method docstring."""\n'
        '        sql = """SELECT * FROM users WHERE id = 1"""\n'
        "        return sql\n"
    )
    stripped = assembler._strip_docstrings(code)
    assert "Module docstring." not in stripped
    assert "Class docstring." not in stripped
    assert "Method docstring." not in stripped
    assert "[Docstring pruned]" in stripped
    assert '"""SELECT * FROM users WHERE id = 1"""' in stripped
    ast.parse(stripped)

    broken = 'def broken(:\n    """Not parsable."""\n'
    assert assembler._strip_docstrings(broken) == broken


@pytest.mark.parametrize("bad_budget", [0, -10, True, False, 100.5])
def test_ge07_invalid_max_token_budget_rejected(bad_budget: object) -> None:
    """ContextAssembler rejects bool, non-int, and <= 0 max_token_budget values."""
    with pytest.raises((ValueError, TypeError)):
        ContextAssembler(max_token_budget=bad_budget)  # type: ignore[arg-type]


def test_ge07_system_instruction_counted_in_budget() -> None:
    """A budget that fits without SYSTEM_INSTRUCTION fails once SYSTEM_INSTRUCTION is counted."""
    sym = _make_symbol()
    src = "def fn() -> int:\n    return 1\n"
    no_sys_assembler = ContextAssembler(max_token_budget=4000)
    full_ctx = no_sys_assembler.assemble(target_symbol=sym, source_code_override=src)
    # Minimal prompt tokens WITHOUT SYSTEM_INSTRUCTION
    minimal_without_sys = no_sys_assembler.estimate_tokens(
        no_sys_assembler._build_prompt_text(
            target_symbol=sym,
            diff_content="No diff hunks recorded.",
            source_code=src,
            dependencies=(),
            test_samples=(),
            fixture_signatures=(),
            mocking_style=None,
            canonical_import_hint=full_ctx.canonical_import_hint,
        )
    )
    tight_assembler = ContextAssembler(max_token_budget=minimal_without_sys)
    with pytest.raises(ContextBudgetExceededError):
        tight_assembler.assemble(target_symbol=sym, source_code_override=src)


def test_ge07_repair_prompt_ceiling_masks_before_truncation() -> None:
    """Repair prompt masks secrets BEFORE truncating so no secret fragment leaks at the cut."""
    sys_tokens = ContextAssembler().estimate_tokens(SYSTEM_INSTRUCTION)
    budget = 79 + sys_tokens
    assembler = ContextAssembler(max_token_budget=budget)
    svc = GenerationService(llm_service=MockLLMService(), context_assembler=assembler)
    # Place a long secret right where naive truncation would slice it
    boundary_secret = "sk-live-STRADDLESECRET9876543210ABCDEF"
    huge_err = ("E" * 300) + boundary_secret + ("Z" * 1200)
    huge_code = "def f():\n" + ("    x = 1\n" * 400)

    prompt = svc._build_repair_prompt(
        initial_prompt="Target: pkg.mod.fn",
        previous_code=huge_code,
        error_message=huge_err,
        attempt_number=1,
    )
    assert "[TRUNCATED]" in prompt
    assert "STRADDLESECRET" not in prompt
    assert "sk-live-" not in prompt
    total_tokens = assembler.estimate_tokens(SYSTEM_INSTRUCTION) + assembler.estimate_tokens(prompt)
    assert total_tokens <= budget


def test_ge07_guard_tiny_budget_still_raises() -> None:
    """Guard: tiny max_token_budget=10 still raises ContextBudgetExceededError."""
    assembler = ContextAssembler(max_token_budget=10)
    with pytest.raises(ContextBudgetExceededError):
        assembler.assemble(target_symbol=_make_symbol(), source_code_override="def fn(): return 1\n")


def test_ge06_linear_pem_repeat_200k_under_1s() -> None:
    """Repeated unterminated PEM BEGIN markers (~200k chars) run linearly in < 1s."""
    payload = "-----BEGIN PRIVATE KEY-----" * (200_000 // 27 + 1)
    t0 = time.monotonic()
    masked = mask_secrets(payload)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0
    assert "-----BEGIN PRIVATE KEY-----" not in masked
    assert masked == "[REDACTED_SECRET]"


def test_ge06_linear_http_repeat_200k_under_1s() -> None:
    """Repeated http:// (~200k chars) runs linearly in < 1s."""
    payload = "http://" * (200_000 // 7 + 1)
    t0 = time.monotonic()
    masked = mask_secrets(payload)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.0
    assert masked == payload


def test_ge06_pem_complete_block_masks_header_body_footer_keeps_surrounding() -> None:
    """Complete PEM block is fully masked while surrounding text is preserved."""
    raw = (
        "before\n"
        "-----BEGIN RSA PRIVATE KEY-----\n"
        "MIIEpAIBAAKCAQEA\n"
        "-----END RSA PRIVATE KEY-----\n"
        "after"
    )
    masked = mask_secrets(raw)
    assert masked == "before\n[REDACTED_SECRET]\nafter"


def test_ge06_pem_two_blocks_both_masked_middle_kept() -> None:
    """Two PEM blocks in one string are both masked while text between them is kept."""
    raw = (
        "-----BEGIN PRIVATE KEY-----\nAAA\n-----END PRIVATE KEY-----\n"
        "MIDDLE_SAFE\n"
        "-----BEGIN EC PRIVATE KEY-----\nBBB\n-----END EC PRIVATE KEY-----"
    )
    masked = mask_secrets(raw)
    assert masked == "[REDACTED_SECRET]\nMIDDLE_SAFE\n[REDACTED_SECRET]"


def test_ge06_pem_unterminated_masks_to_end() -> None:
    """Unterminated PEM block is masked from BEGIN to end of input."""
    raw = "prefix\n-----BEGIN PRIVATE KEY-----\nUNTERMINATED_SECRET_BODY\nmore"
    masked = mask_secrets(raw)
    assert masked == "prefix\n[REDACTED_SECRET]"
    assert "UNTERMINATED_SECRET_BODY" not in masked


def test_ge06_url_credentials_edges() -> None:
    """Credentialed URL masks secret only; no-cred URL and path-@ URL stay unchanged."""
    cred = "https://user:pass123@host.example.com/path?x=1"
    no_cred = "https://host.example.com/path?x=1"
    path_at = "https://host.example.com/@alice/profile"

    assert mask_secrets(cred) == "https://user:[REDACTED_SECRET]@host.example.com/path?x=1"
    assert mask_secrets(no_cred) == no_cred
    assert mask_secrets(path_at) == path_at


def test_ge06_pem_and_url_rules_idempotent() -> None:
    """Both PEM and credentialed-URL rules are idempotent."""
    raw = (
        "https://user:pass123@host.example.com/path?x=1\n"
        "-----BEGIN PRIVATE KEY-----\nBODY\n-----END PRIVATE KEY-----\n"
        "-----BEGIN PRIVATE KEY-----\nTRAILING"
    )
    once = mask_secrets(raw)
    twice = mask_secrets(once)
    assert once == twice


# ---------------------------------------------------------------------------
# GEN-WP-05 (GE-04, OD-GE-03, remaining GE-05 commit 3/3)
# ---------------------------------------------------------------------------


def _make_plan(*symbols: SymbolContract) -> ExecutionPlan:
    return ExecutionPlan(
        plan_id="plan-wp05-c3",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        target_symbols=tuple(symbols),
        existing_tests_to_run=(),
        rationale="GE-04 test plan",
        decision_hash="hash-wp05-c3",
    )


def _httpx_resp(status: int, text: str = "error") -> httpx.Response:
    return httpx.Response(status, text=text, request=httpx.Request("POST", "https://api.example.invalid/v1"))


def _ok_json(name: str = "fn") -> str:
    return (
        '{"imports":["from pkg.mod import ' + name + '"],'
        '"test_code":"def test_' + name + '():\\n    assert True\\n",'
        '"rationale":"ok","mock_targets":[]}'
    )


def _make_completion_resp(content: str) -> MagicMock:
    resp = MagicMock()
    choice = MagicMock()
    choice.finish_reason = "stop"
    choice.message.content = content
    choice.message.refusal = None
    resp.choices = [choice]
    return resp


def test_ge04_bare_module_import_triggers_repair() -> None:
    """Bare module name in imports (e.g. 'pytest') fails structure check and triggers repair."""
    bad = CandidateSynthesisSchema(
        imports=("pytest",),
        test_code="def test_fn():\n    assert True\n",
        rationale="bad import",
    )
    good = CandidateSynthesisSchema(
        imports=("import pytest",),
        test_code="def test_fn():\n    assert True\n",
        rationale="ok",
    )
    mock_llm = MockLLMService(canned_responses=[bad, good])
    cands = GenerationService(llm_service=mock_llm).generate(_make_plan(_make_symbol()))

    assert mock_llm.call_count == 2
    assert cands[0].validation_status == ValidationStatus.PENDING
    assert cands[0].retry_count == 1


def test_ge04_non_import_statement_in_imports_triggers_repair() -> None:
    """Non-import statement in imports (e.g. 'x = 1') fails structure check and triggers repair."""
    bad = CandidateSynthesisSchema(
        imports=("x = 1",),
        test_code="def test_fn():\n    assert True\n",
        rationale="bad import",
    )
    good = CandidateSynthesisSchema(
        imports=("import pytest",),
        test_code="def test_fn():\n    assert True\n",
        rationale="ok",
    )
    mock_llm = MockLLMService(canned_responses=[bad, good])
    cands = GenerationService(llm_service=mock_llm).generate(_make_plan(_make_symbol()))

    assert mock_llm.call_count == 2
    assert cands[0].validation_status == ValidationStatus.PENDING


@pytest.mark.parametrize("code", ["", "   \n", "def helper():\n    return 1\n"])
def test_ge04_empty_or_helper_only_code_triggers_repair(code: str) -> None:
    """Empty or helper-only test_code with zero collectable test_* triggers repair."""
    bad = CandidateSynthesisSchema(imports=(), test_code=code, rationale="no tests")
    good = CandidateSynthesisSchema(
        imports=(),
        test_code="def test_ok():\n    assert True\n",
        rationale="ok",
    )
    mock_llm = MockLLMService(canned_responses=[bad, good])
    cands = GenerationService(llm_service=mock_llm).generate(_make_plan(_make_symbol()))

    assert mock_llm.call_count == 2
    assert cands[0].validation_status == ValidationStatus.PENDING


def test_ge04_test_class_and_async_test_accepted() -> None:
    """Guard: Test* class with test_* methods and top-level async def test_* are accepted."""
    cls_cand = CandidateSynthesisSchema(
        imports=(),
        test_code="class TestFn:\n    def test_case(self):\n        assert True\n",
        rationale="class test",
    )
    async_cand = CandidateSynthesisSchema(
        imports=(),
        test_code="async def test_async_case():\n    assert True\n",
        rationale="async test",
    )
    mock_llm = MockLLMService(canned_responses=[cls_cand, async_cand])
    s1 = _make_symbol()
    s2 = _make_symbol()
    cands = GenerationService(llm_service=mock_llm).generate(_make_plan(s1, s2))

    assert mock_llm.call_count == 2
    assert all(c.validation_status == ValidationStatus.PENDING for c in cands)
    assert all(c.retry_count == 0 for c in cands)


def test_ge04_outer_markdown_fence_stripped_from_test_code() -> None:
    """Outer Markdown code fence around test_code is stripped cleanly."""
    fenced = CandidateSynthesisSchema(
        imports=(),
        test_code="```python\ndef test_fenced():\n    assert True\n```",
        rationale="fenced",
    )
    mock_llm = MockLLMService(canned_responses=[fenced])
    cands = GenerationService(llm_service=mock_llm).generate(_make_plan(_make_symbol()))

    assert cands[0].validation_status == ValidationStatus.PENDING
    assert "```" not in cands[0].candidate_code
    assert "def test_fenced():" in cands[0].candidate_code


def test_ge04_syntax_error_still_exhausts_repairs() -> None:
    """Guard: SyntaxError still triggers R_MAX_REPAIRS and quarantines with EXHAUSTED_GENERATION_REPAIRS."""
    broken = CandidateSynthesisSchema(imports=(), test_code="def broken(:", rationale="bad")
    mock_llm = MockLLMService(canned_responses=[broken, broken, broken])
    cands = GenerationService(llm_service=mock_llm).generate(_make_plan(_make_symbol()))

    assert mock_llm.call_count == 3
    assert cands[0].validation_status == ValidationStatus.QUARANTINED
    assert cands[0].quarantine_reason is not None and cands[0].quarantine_reason.startswith("EXHAUSTED_GENERATION_REPAIRS")


@pytest.mark.parametrize(
    ("imp", "body"),
    [
        (("import os",), "def test_a():\n    assert True\n"),
        (("import os.path",), "def test_a():\n    assert True\n"),
        (("from os import path",), "def test_a():\n    assert True\n"),
        (("import sys",), "def test_a():\n    assert True\n"),
        (("import subprocess",), "def test_a():\n    assert True\n"),
        ((), "def test_a(tmp_path):\n    (tmp_path / 'f').write_text('x')\n"),
    ],
)
def test_od_ge03_advisory_screening_flags_denylist_and_repairs(
    imp: tuple[str, ...], body: str
) -> None:
    """Each Gate-2 denylist entry triggers an internal repair on the next attempt."""
    flagged = CandidateSynthesisSchema(imports=imp, test_code=body, rationale="bad")
    clean = CandidateSynthesisSchema(
        imports=("import pytest",),
        test_code="def test_a():\n    assert True\n",
        rationale="clean",
    )
    mock_llm = MockLLMService(canned_responses=[flagged, clean])
    cands = GenerationService(llm_service=mock_llm).generate(_make_plan(_make_symbol()))

    assert mock_llm.call_count == 2
    assert cands[0].validation_status == ValidationStatus.PENDING
    assert cands[0].retry_count == 1
    assert "=== REPAIR INSTRUCTION ===" in mock_llm.calls[1]["prompt"]


def test_od_ge03_allowed_imports_not_flagged() -> None:
    """Allowed imports (pytest, unittest.mock, typing, target module) are never flagged."""
    ok = CandidateSynthesisSchema(
        imports=(
            "import pytest",
            "from unittest.mock import MagicMock",
            "from typing import Optional",
            "from pkg.mod import fn",
        ),
        test_code="def test_ok():\n    assert True\n",
        rationale="ok",
    )
    mock_llm = MockLLMService(canned_responses=[ok])
    cands = GenerationService(llm_service=mock_llm).generate(_make_plan(_make_symbol()))

    assert mock_llm.call_count == 1
    assert cands[0].validation_status == ValidationStatus.PENDING
    assert cands[0].retry_count == 0


def test_od_ge03_screening_exhaustion_passes_through_without_quarantine() -> None:
    """When R_MAX_REPAIRS exhausts with only advisory Gate-2 findings, candidate is PENDING (not QUARANTINED)."""
    flagged = CandidateSynthesisSchema(
        imports=("import os",),
        test_code="def test_a():\n    assert True\n",
        rationale="flagged",
    )
    mock_llm = MockLLMService(canned_responses=[flagged, flagged, flagged])
    cands = GenerationService(llm_service=mock_llm).generate(_make_plan(_make_symbol()))

    assert mock_llm.call_count == 3  # Same R_MAX_REPAIRS=2 budget, zero extra LLM calls
    assert cands[0].validation_status == ValidationStatus.PENDING
    assert cands[0].quarantine_reason is None
    assert cands[0].retry_count == 2


def test_od_ge03_drift_guard_matches_validation_gate2_lists() -> None:
    """Drift guard: advisory denylist stays a subset of Validation Gate-2 constants."""
    from agentic_test.generation.service import (
        ADVISORY_GATE2_FORBIDDEN_MODULES,
        ADVISORY_GATE2_FORBIDDEN_WRITE_METHODS,
    )
    from agentic_test.validation.security import (
        FORBIDDEN_MODULES,
        FORBIDDEN_WRITE_METHODS,
    )

    assert ADVISORY_GATE2_FORBIDDEN_MODULES.issubset(FORBIDDEN_MODULES)
    assert ADVISORY_GATE2_FORBIDDEN_WRITE_METHODS.issubset(FORBIDDEN_WRITE_METHODS)


def test_ge04_litellm_strips_outer_json_code_fence() -> None:
    """LiteLLMService strips outer Markdown JSON code fence before model_validate_json."""
    llm = LiteLLMService(api_key=SecretStr("sk-dummy"), allow_external_transmission=True)
    fenced_resp = _make_completion_resp("```json\n" + _ok_json("fn") + "\n```")
    with patch("litellm.completion", return_value=fenced_resp):
        parsed = llm.generate_structured("prompt", "sys", CandidateSynthesisSchema)

    assert isinstance(parsed, CandidateSynthesisSchema)
    assert "def test_fn():" in parsed.test_code


def test_ge04_litellm_strict_schema_rejected_falls_back_once_and_remembers() -> None:
    """Strict json_schema rejection falls back once to json_object, counts budget, and remembers mode."""
    tracker = RunBudgetTracker(max_requests=5)
    llm = LiteLLMService(
        api_key=SecretStr("sk-dummy"),
        allow_external_transmission=True,
        budget_tracker=tracker,
        max_retries=2,
    )
    reject_err = BadRequestError(
        message="response_format json_schema is not supported",
        llm_provider="openai",
        model="gpt-4o-mini",
        response=_httpx_resp(400),
    )
    ok_resp = _make_completion_resp(_ok_json("fn"))

    with patch("litellm.completion", side_effect=[reject_err, ok_resp, ok_resp]) as mock_completion:
        r1 = llm.generate_structured("p1", "sys", CandidateSynthesisSchema)
        r2 = llm.generate_structured("p2", "sys", CandidateSynthesisSchema)

    assert isinstance(r1, CandidateSynthesisSchema)
    assert isinstance(r2, CandidateSynthesisSchema)
    # Call 1: strict rejected; Call 2: json_object ok; Call 3: remembered json_object directly!
    assert mock_completion.call_count == 3
    assert tracker.total_requests == 3
    assert mock_completion.call_args_list[0].kwargs["response_format"]["type"] == "json_schema"
    assert mock_completion.call_args_list[1].kwargs["response_format"]["type"] == "json_object"
    assert mock_completion.call_args_list[2].kwargs["response_format"]["type"] == "json_object"


def test_ge04_litellm_other_4xx_not_retried_and_no_fallback() -> None:
    """Non-schema 4xx error fails on attempt 1 with no retry and no json_object fallback."""
    llm = LiteLLMService(
        api_key=SecretStr("sk-dummy"),
        allow_external_transmission=True,
        max_retries=2,
    )
    other_err = BadRequestError(
        message="malformed request payload LEAK_SECRET_TEXT",
        llm_provider="openai",
        model="gpt-4o-mini",
        response=_httpx_resp(400),
    )
    with patch("litellm.completion", side_effect=other_err) as mock_completion:
        with pytest.raises(LLMNonRetryableRequestError) as exc_info:
            llm.generate_structured("prompt", "sys", CandidateSynthesisSchema)

    assert mock_completion.call_count == 1
    assert "LEAK_SECRET_TEXT" not in str(exc_info.value)


def test_ge05_remaining_system_instruction_explicit_gate2_prohibitions() -> None:
    """SYSTEM_INSTRUCTION explicitly prohibits os, sys, subprocess, file writes, network and names no mocking lib."""
    for term in ("os", "sys", "subprocess", "in-memory fakes"):
        assert term in SYSTEM_INSTRUCTION
    for forbidden in ("unittest.mock", "pytest-mock", "monkeypatch", "mocker", "MagicMock"):
        assert forbidden not in SYSTEM_INSTRUCTION


class _CustomBadRequestSubclass(BadRequestError):
    """Test-defined BadRequestError subclass that must never trigger fallback."""


@pytest.mark.parametrize("keyword", ["response_format", "json_schema", "strict"])
def test_ge04_context_window_exceeded_never_triggers_fallback(keyword: str) -> None:
    """ContextWindowExceededError (BadRequestError subclass) must fail closed on attempt 1."""
    llm = LiteLLMService(api_key=SecretStr("sk-dummy"), allow_external_transmission=True, max_retries=2)
    err = ContextWindowExceededError(
        message=f"context too long for {keyword}",
        llm_provider="openai",
        model="gpt-4o-mini",
        response=_httpx_resp(400),
    )
    with patch("litellm.completion", side_effect=err) as mock_completion:
        with pytest.raises(LLMNonRetryableRequestError):
            llm.generate_structured("prompt", "sys", CandidateSynthesisSchema)
    assert mock_completion.call_count == 1
    assert llm._response_format_mode == "json_schema"


@pytest.mark.parametrize("keyword", ["response_format", "json_schema", "strict"])
def test_ge04_content_policy_violation_never_triggers_fallback(keyword: str) -> None:
    """ContentPolicyViolationError (BadRequestError subclass) must fail closed on attempt 1."""
    llm = LiteLLMService(api_key=SecretStr("sk-dummy"), allow_external_transmission=True, max_retries=2)
    err = ContentPolicyViolationError(
        message=f"policy blocked {keyword}",
        llm_provider="openai",
        model="gpt-4o-mini",
        response=_httpx_resp(400),
    )
    with patch("litellm.completion", side_effect=err) as mock_completion:
        with pytest.raises(LLMNonRetryableRequestError):
            llm.generate_structured("prompt", "sys", CandidateSynthesisSchema)
    assert mock_completion.call_count == 1
    assert llm._response_format_mode == "json_schema"


def test_ge04_custom_bad_request_subclass_never_triggers_fallback() -> None:
    """Any test-defined subclass of BadRequestError must fail closed with no fallback."""
    llm = LiteLLMService(api_key=SecretStr("sk-dummy"), allow_external_transmission=True, max_retries=2)
    err = _CustomBadRequestSubclass(
        message="unsupported response_format json_schema strict",
        llm_provider="openai",
        model="gpt-4o-mini",
        response=_httpx_resp(400),
    )
    with patch("litellm.completion", side_effect=err) as mock_completion:
        with pytest.raises(LLMNonRetryableRequestError):
            llm.generate_structured("prompt", "sys", CandidateSynthesisSchema)
    assert mock_completion.call_count == 1
    assert llm._response_format_mode == "json_schema"


@pytest.mark.parametrize("mode", ["auth", "perm"])
def test_ge04_auth_and_permission_with_keywords_never_trigger_fallback(mode: str) -> None:
    """AuthenticationError and PermissionDeniedError abort run without fallback."""
    from agentic_test.generation.exceptions import LLMRunAbortError

    llm = LiteLLMService(api_key=SecretStr("sk-dummy"), allow_external_transmission=True, max_retries=2)
    if mode == "auth":
        err: Exception = AuthenticationError(
            message="response_format json_schema strict",
            llm_provider="openai",
            model="gpt-4o-mini",
        )
    else:
        err = PermissionDeniedError(
            message="response_format json_schema strict",
            llm_provider="openai",
            model="gpt-4o-mini",
            response=_httpx_resp(403),
        )
    with patch("litellm.completion", side_effect=err) as mock_completion:
        with pytest.raises(LLMRunAbortError):
            llm.generate_structured("prompt", "sys", CandidateSynthesisSchema)
    assert mock_completion.call_count == 1
    assert llm._response_format_mode == "json_schema"


def test_ge04_guard_unsupported_params_error_falls_back_once() -> None:
    """Guard: exact UnsupportedParamsError about response_format falls back once."""
    llm = LiteLLMService(api_key=SecretStr("sk-dummy"), allow_external_transmission=True, max_retries=2)
    err = UnsupportedParamsError(
        message="unsupported response_format parameter",
        llm_provider="openai",
        model="gpt-4o-mini",
        response=_httpx_resp(400),
    )
    with patch("litellm.completion", side_effect=[err, _make_completion_resp(_ok_json("fn"))]) as mock_completion:
        parsed = llm.generate_structured("prompt", "sys", CandidateSynthesisSchema)
    assert isinstance(parsed, CandidateSynthesisSchema)
    assert mock_completion.call_count == 2
    assert llm._response_format_mode == "json_object"
