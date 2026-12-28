"""
Regression tests for GEN-WP-01A (GE-12): repository-confined reads in
ContextAssembler._extract_symbol_source.

Verifies fail-closed behavior when repo_root is None, preservation of
source_code_override without filesystem access, approval of safe in-repo
reads, and rejection of unsafe paths (traversal / symlink) without reads.
"""

from pathlib import Path
from unittest.mock import patch

from agentic_test.core.models import SymbolContract, SymbolType
from agentic_test.generation.context import ContextAssembler


def _make_symbol(
    file_path: Path,
    qualified_name: str = "pkg.mod.fn",
    signature: str = "def fn() -> int",
    docstring: str = "Sample docstring.",
    line_range: tuple[int, int] = (1, 2),
) -> SymbolContract:
    return SymbolContract(
        qualified_name=qualified_name,
        symbol_type=SymbolType.FUNCTION,
        file_path=file_path,
        line_range=line_range,
        signature=signature,
        docstring=docstring,
        dependencies=(),
        is_affected=True,
    )


def test_ge12_missing_repo_root_returns_fallback_without_probe_or_read(
    tmp_path: Path,
) -> None:
    """When repo_root is None, never probe or read the target source path."""
    secret_file = tmp_path / "outside.py"
    secret_file.write_text("def fn() -> int:\n    return 999  # OUTSIDE_MARKER\n", encoding="utf-8")
    symbol = _make_symbol(file_path=secret_file)
    assembler = ContextAssembler(max_token_budget=1000)

    with (
        patch.object(Path, "is_file", side_effect=AssertionError("is_file must not be probed when repo_root is None")),
        patch.object(Path, "is_symlink", side_effect=AssertionError("is_symlink must not be probed when repo_root is None")),
        patch("agentic_test.generation.context.read_python_source", side_effect=AssertionError("read_python_source must not be called")),
    ):
        ctx = assembler.assemble(target_symbol=symbol, repo_root=None)

    assert "OUTSIDE_MARKER" not in ctx.source_code
    assert ctx.source_code == 'def fn() -> int:\n    """Sample docstring."""\n    ...'


def test_ge12_explicit_repo_root_approved_file_reads_expected_source(
    tmp_path: Path,
) -> None:
    """Approved in-repository file with explicit repo_root is read normally."""
    repo = tmp_path / "repo"
    src_file = repo / "src" / "pkg" / "mod.py"
    src_file.parent.mkdir(parents=True)
    src_file.write_text(
        "def fn() -> int:\n    return 42  # IN_REPO_MARKER\n",
        encoding="utf-8",
    )
    symbol = _make_symbol(file_path=Path("src/pkg/mod.py"), line_range=(1, 2))
    assembler = ContextAssembler(max_token_budget=1000)

    ctx = assembler.assemble(target_symbol=symbol, repo_root=repo)

    assert ctx.source_code == "def fn() -> int:\n    return 42  # IN_REPO_MARKER"


def test_ge12_explicit_repo_root_rejected_traversal_returns_fallback_without_read(
    tmp_path: Path,
) -> None:
    """Path traversal escaping repo_root is rejected without reading content."""
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("def fn() -> int:\n    return 777  # ESCAPED_MARKER\n", encoding="utf-8")
    symbol = _make_symbol(file_path=Path("../outside.py"))
    assembler = ContextAssembler(max_token_budget=1000)

    with patch(
        "agentic_test.generation.context.read_python_source",
        side_effect=AssertionError("read_python_source must not be called for rejected path"),
    ):
        ctx = assembler.assemble(target_symbol=symbol, repo_root=repo)

    assert "ESCAPED_MARKER" not in ctx.source_code
    assert ctx.source_code == 'def fn() -> int:\n    """Sample docstring."""\n    ...'


def test_ge12_explicit_repo_root_rejected_absolute_outside_file_without_read(
    tmp_path: Path,
) -> None:
    """Absolute file path outside repo_root is rejected without reading content."""
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside_abs.py"
    outside.write_text("def fn() -> int:\n    return 888  # ABS_OUTSIDE_MARKER\n", encoding="utf-8")
    symbol = _make_symbol(file_path=outside)
    assembler = ContextAssembler(max_token_budget=1000)

    with patch(
        "agentic_test.generation.context.read_python_source",
        side_effect=AssertionError("read_python_source must not be called for rejected absolute path"),
    ):
        ctx = assembler.assemble(target_symbol=symbol, repo_root=repo)

    assert "ABS_OUTSIDE_MARKER" not in ctx.source_code
    assert ctx.source_code == 'def fn() -> int:\n    """Sample docstring."""\n    ...'


def test_ge12_source_code_override_preserved_without_filesystem_access(
    tmp_path: Path,
) -> None:
    """Explicit source_code_override bypasses all filesystem probes and reads."""
    symbol = _make_symbol(file_path=tmp_path / "nonexistent_or_outside.py")
    assembler = ContextAssembler(max_token_budget=1000)
    override = "def fn() -> int:\n    return 7  # OVERRIDE_MARKER\n"

    with (
        patch("agentic_test.generation.context.is_safe_repo_file", side_effect=AssertionError("is_safe_repo_file must not be called")),
        patch("agentic_test.generation.context.read_python_source", side_effect=AssertionError("read_python_source must not be called")),
        patch.object(Path, "is_file", side_effect=AssertionError("is_file must not be probed")),
        patch.object(Path, "is_symlink", side_effect=AssertionError("is_symlink must not be probed")),
    ):
        ctx = assembler.assemble(
            target_symbol=symbol,
            repo_root=None,
            source_code_override=override,
        )

    assert ctx.source_code == override
