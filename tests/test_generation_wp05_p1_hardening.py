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
from agentic_test.generation.exceptions import ContextBudgetExceededError
from agentic_test.generation.mock_llm import MockLLMService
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
    assembler = ContextAssembler(max_token_budget=200)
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
    assert total_tokens <= 200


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
