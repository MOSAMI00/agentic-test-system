"""
Regression tests for GEN-WP-05 (GE-05 commit 1/3):
SYSTEM_INSTRUCTION is mocking-library-neutral and defers to repository mocking guidance.

Uses fakes only (no live LLM provider, Docker, or network).
"""

from pathlib import Path
import pytest

from agentic_test.core.models import (
    SymbolContract,
    SymbolType,
    TestConventions,
)
from agentic_test.generation.context import ContextAssembler, SYSTEM_INSTRUCTION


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
