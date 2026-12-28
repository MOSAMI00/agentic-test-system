"""
Regression tests for GEN-WP-04 part 1 (GE-03 diff isolation only):
diff hunks match target symbols strictly by normalized repository-relative POSIX path
(or old_file_path for ChangeType.RENAMED), never by basename alone.

Uses fakes only (no live LLM provider, Docker, or network).
"""

from pathlib import Path

from agentic_test.core.models import (
    ChangeType,
    DiffHunk,
    SymbolContract,
    SymbolType,
)
from agentic_test.generation.context import ContextAssembler


def _make_symbol(file_path: str, name: str = "pkg.mod.fn") -> SymbolContract:
    return SymbolContract(
        qualified_name=name,
        symbol_type=SymbolType.FUNCTION,
        file_path=Path(file_path),
        line_range=(1, 5),
        signature=f"def {name.split('.')[-1]}() -> int",
        docstring="Synthetic symbol.",
        dependencies=(),
        is_affected=True,
    )


def _make_hunk(
    file_path: str,
    content: str,
    *,
    change_type: ChangeType = ChangeType.MODIFIED,
    old_file_path: str | None = None,
) -> DiffHunk:
    return DiffHunk(
        file_path=Path(file_path),
        old_file_path=Path(old_file_path) if old_file_path is not None else None,
        change_type=change_type,
        old_start=1,
        old_lines=1,
        new_start=1,
        new_lines=1,
        content=content,
    )


def test_ge03_same_basename_different_dirs_isolated() -> None:
    """Only the target file's hunks are included; same-basename sibling dir is excluded."""
    target = _make_symbol("src/alpha/utils.py", "alpha.utils.parse")
    h_target = _make_hunk("src/alpha/utils.py", "@@ -1 +1 @@\n+TARGET_CHANGE")
    h_other = _make_hunk("src/beta/utils.py", "@@ -1 +1 @@\n+OTHER_CHANGE")
    assembler = ContextAssembler()

    ctx = assembler.assemble(
        target_symbol=target,
        diff_hunks=(h_target, h_other),
        source_code_override="def parse() -> int:\n    return 1\n",
    )

    assert "TARGET_CHANGE" in ctx.diff_content
    assert "OTHER_CHANGE" not in ctx.diff_content


def test_ge03_renamed_target_matches_old_file_path() -> None:
    """A RENAMED hunk matches when old_file_path equals the target symbol's normalized path."""
    target = _make_symbol("src/pkg/old_mod.py", "pkg.old_mod.fn")
    h_rename = _make_hunk(
        "src/pkg/new_mod.py",
        "@@ -1 +1 @@\n+RENAMED_CHANGE",
        change_type=ChangeType.RENAMED,
        old_file_path="src/pkg/old_mod.py",
    )
    h_unrelated = _make_hunk(
        "src/other/old_mod.py",
        "@@ -1 +1 @@\n+UNRELATED_CHANGE",
        change_type=ChangeType.MODIFIED,
    )
    assembler = ContextAssembler()

    ctx = assembler.assemble(
        target_symbol=target,
        diff_hunks=(h_rename, h_unrelated),
        source_code_override="def fn() -> int:\n    return 1\n",
    )

    assert "RENAMED_CHANGE" in ctx.diff_content
    assert "UNRELATED_CHANGE" not in ctx.diff_content


def test_ge03_dot_slash_and_backslash_forms_match() -> None:
    """./ prefix and backslash path forms normalize to the same repository-relative path."""
    target = _make_symbol("src/pkg/mod.py", "pkg.mod.fn")
    h_dotslash = _make_hunk("./src/pkg/mod.py", "@@ -1 +1 @@\n+DOTSLASH_HUNK")
    h_backslash = _make_hunk(r"src\pkg\mod.py", "@@ -2 +2 @@\n+BACKSLASH_HUNK")
    h_wrong_dir = _make_hunk(r"src\other\mod.py", "@@ -3 +3 @@\n+WRONG_DIR_HUNK")
    assembler = ContextAssembler()

    ctx = assembler.assemble(
        target_symbol=target,
        diff_hunks=(h_dotslash, h_backslash, h_wrong_dir),
        source_code_override="def fn() -> int:\n    return 1\n",
    )

    assert "DOTSLASH_HUNK" in ctx.diff_content
    assert "BACKSLASH_HUNK" in ctx.diff_content
    assert "WRONG_DIR_HUNK" not in ctx.diff_content


def test_ge03_absolute_hunk_path_matches_relative_with_repo_root(tmp_path: Path) -> None:
    """Absolute path under repo_root matches the relative symbol path; outside path does not."""
    repo_root = tmp_path / "repo"
    target = _make_symbol("src/pkg/mod.py", "pkg.mod.fn")
    h_inside_abs = _make_hunk(str(repo_root / "src" / "pkg" / "mod.py"), "@@ -1 +1 @@\n+INSIDE_ABS")
    h_outside_abs = _make_hunk(str(tmp_path / "outside" / "mod.py"), "@@ -2 +2 @@\n+OUTSIDE_ABS")
    assembler = ContextAssembler()

    ctx = assembler.assemble(
        target_symbol=target,
        repo_root=repo_root,
        diff_hunks=(h_inside_abs, h_outside_abs),
        source_code_override="def fn() -> int:\n    return 1\n",
    )

    assert "INSIDE_ABS" in ctx.diff_content
    assert "OUTSIDE_ABS" not in ctx.diff_content


def test_ge03_absolute_hunk_without_repo_root_does_not_match_relative() -> None:
    """Without repo_root, an absolute hunk path cannot match a relative target symbol."""
    target = _make_symbol("src/pkg/mod.py", "pkg.mod.fn")
    h_abs = _make_hunk("/some/other/repo/src/pkg/mod.py", "@@ -1 +1 @@\n+UNKNOWN_ABS")
    assembler = ContextAssembler()

    ctx = assembler.assemble(
        target_symbol=target,
        repo_root=None,
        diff_hunks=(h_abs,),
        source_code_override="def fn() -> int:\n    return 1\n",
    )

    assert ctx.diff_content == "No diff hunks recorded."


def test_ge03_guard_no_hunk_for_target_returns_empty_marker() -> None:
    """Guard: when no hunk matches target, diff_content remains 'No diff hunks recorded.'."""
    target = _make_symbol("src/pkg/target.py", "pkg.target.fn")
    h_other = _make_hunk("src/pkg/other.py", "@@ -1 +1 @@\n+OTHER")
    assembler = ContextAssembler()

    ctx = assembler.assemble(
        target_symbol=target,
        diff_hunks=(h_other,),
        source_code_override="def fn() -> int:\n    return 1\n",
    )

    assert ctx.diff_content == "No diff hunks recorded."


def test_ge03_guard_normal_single_file_diff_unchanged_formatting() -> None:
    """Guard: matching hunks preserve exact ordering and newline-joined formatting."""
    target = _make_symbol("src/pkg/mod.py", "pkg.mod.fn")
    h1 = _make_hunk("src/pkg/mod.py", "@@ -1 +1 @@\n+FIRST")
    h2 = _make_hunk("src/pkg/mod.py", "@@ -5 +5 @@\n+SECOND")
    assembler = ContextAssembler()

    ctx = assembler.assemble(
        target_symbol=target,
        diff_hunks=(h1, h2),
        source_code_override="def fn() -> int:\n    return 1\n",
    )

    assert ctx.diff_content == "@@ -1 +1 @@\n+FIRST\n@@ -5 +5 @@\n+SECOND"
