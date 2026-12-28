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
from agentic_test.generation.context import ContextAssembler, SYSTEM_INSTRUCTION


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


# ---------------------------------------------------------------------------
# GEN-WP-04 Part 2 (GE-03): module imports, enclosing class, canonical hint
# ---------------------------------------------------------------------------


def _write_module(repo_root: Path, rel_path: str, source: str) -> Path:
    full = repo_root / rel_path
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_text(source, encoding="utf-8")
    return full


def test_ge03_part2_module_imports_included_ordered_deduplicated(tmp_path: Path) -> None:
    """Top-level imports are extracted in source order and deduplicated."""
    src = (
        "import os\n"
        "from typing import Optional\n"
        "import os\n"
        "import json\n"
        "\n"
        "def compute(x: Optional[int]) -> str:\n"
        "    return json.dumps({'x': x})\n"
    )
    _write_module(tmp_path, "src/pkg/mod.py", src)
    sym = SymbolContract(
        qualified_name="pkg.mod.compute",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg/mod.py"),
        line_range=(6, 7),
        signature="def compute(x: Optional[int]) -> str",
        docstring="",
        dependencies=(),
        is_affected=True,
    )
    ctx = ContextAssembler().assemble(target_symbol=sym, repo_root=tmp_path)
    prompt = ContextAssembler().format_prompt(ctx)

    assert "import os" in prompt
    assert "from typing import Optional" in prompt
    assert "import json" in prompt
    assert prompt.index("import os") < prompt.index("from typing import Optional") < prompt.index("import json")
    assert prompt.count("import os") == 1


def test_ge03_part2_method_includes_class_header_and_init_signature_only(tmp_path: Path) -> None:
    """Methods include enclosing class header and __init__ signature, never __init__ body."""
    src = (
        "class Worker(BaseWorker):\n"
        "    def __init__(self, name: str, retries: int = 3) -> None:\n"
        "        self.secret_init_body_marker = name\n"
        "        self.retries = retries\n"
        "\n"
        "    def run(self, value: int) -> int:\n"
        "        return value + self.retries\n"
    )
    _write_module(tmp_path, "src/pkg/worker.py", src)
    sym = SymbolContract(
        qualified_name="pkg.worker.Worker.run",
        symbol_type=SymbolType.METHOD,
        file_path=Path("src/pkg/worker.py"),
        line_range=(6, 7),
        signature="def run(self, value: int) -> int",
        docstring="",
        dependencies=(),
        is_affected=True,
    )
    ctx = ContextAssembler().assemble(target_symbol=sym, repo_root=tmp_path)
    prompt = ContextAssembler().format_prompt(ctx)

    assert "class Worker(BaseWorker):" in prompt
    assert "def __init__(self, name: str, retries: int=3) -> None:" in prompt
    assert "secret_init_body_marker" not in prompt


def test_ge03_part2_free_function_has_no_class_section(tmp_path: Path) -> None:
    """Free functions never emit an Enclosing Class section."""
    src = (
        "class Helper:\n"
        "    def __init__(self) -> None:\n"
        "        pass\n"
        "\n"
        "def standalone() -> int:\n"
        "    return 42\n"
    )
    _write_module(tmp_path, "src/pkg/free.py", src)
    sym = SymbolContract(
        qualified_name="pkg.free.standalone",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg/free.py"),
        line_range=(5, 6),
        signature="def standalone() -> int",
        docstring="",
        dependencies=(),
        is_affected=True,
    )
    ctx = ContextAssembler().assemble(target_symbol=sym, repo_root=tmp_path)
    prompt = ContextAssembler().format_prompt(ctx)

    assert "Enclosing Class:" not in prompt
    assert "class Helper:" not in prompt


def test_ge03_part2_large_imports_and_class_truncated_preserving_target_source(tmp_path: Path) -> None:
    """Oversized import/class sections drop/truncate within budget while keeping target source."""
    imports = "\n".join(f"import synthetic_dependency_module_{i:03d}" for i in range(60))
    init_params = ", ".join(f"param_{i}: int = {i}" for i in range(30))
    src = (
        f"{imports}\n\n"
        "class BigService:\n"
        f"    def __init__(self, {init_params}) -> None:\n"
        "        pass\n\n"
        "    def execute(self) -> int:\n"
        "        return 99999\n"
    )
    _write_module(tmp_path, "src/pkg/big.py", src)
    sym = SymbolContract(
        qualified_name="pkg.big.BigService.execute",
        symbol_type=SymbolType.METHOD,
        file_path=Path("src/pkg/big.py"),
        line_range=(66, 67),
        signature="def execute(self) -> int",
        docstring="",
        dependencies=(),
        is_affected=True,
    )
    sys_tokens = ContextAssembler().estimate_tokens(SYSTEM_INSTRUCTION)
    budget = 59 + sys_tokens
    assembler = ContextAssembler(max_token_budget=budget)
    ctx = assembler.assemble(target_symbol=sym, repo_root=tmp_path)

    assert ctx.token_count <= budget
    assert "return 99999" in ctx.source_code
    assert len(ctx.module_imports) == 0


def test_ge03_part2_canonical_import_hint_normal_init_and_nested(tmp_path: Path) -> None:
    """Canonical import hint handles normal module, __init__.py, and nested package."""
    normal = _make_symbol("src/pkg/calc.py", "pkg.calc.multiply")
    init_sym = _make_symbol("src/pkg/__init__.py", "pkg.export_fn")
    nested = _make_symbol("src/pkg/sub/deep/item.py", "pkg.sub.deep.item.run")
    assembler = ContextAssembler()

    p_normal = assembler.format_prompt(
        assembler.assemble(target_symbol=normal, repo_root=tmp_path, source_code_override="def multiply(): pass")
    )
    p_init = assembler.format_prompt(
        assembler.assemble(target_symbol=init_sym, repo_root=tmp_path, source_code_override="def export_fn(): pass")
    )
    p_nested = assembler.format_prompt(
        assembler.assemble(target_symbol=nested, repo_root=tmp_path, source_code_override="def run(): pass")
    )

    assert "Canonical Import: from pkg.calc import multiply" in p_normal
    assert "Canonical Import: from pkg import export_fn" in p_init
    assert "Canonical Import: from pkg.sub.deep.item import run" in p_nested


def test_ge03_part2_no_absolute_or_out_of_repo_path_in_canonical_hint(tmp_path: Path) -> None:
    """Absolute or traversal paths never emit a Canonical Import hint or out-of-repo read."""
    outside = tmp_path / "outside" / "secret_mod.py"
    outside.parent.mkdir(parents=True, exist_ok=True)
    outside.write_text("import secret_outside_mod\ndef fn(): pass\n", encoding="utf-8")
    repo_root = tmp_path / "repo"
    repo_root.mkdir(parents=True, exist_ok=True)

    sym_abs = _make_symbol(str(outside), "secret_mod.fn")
    sym_trav = _make_symbol("../outside/secret_mod.py", "secret_mod.fn")
    assembler = ContextAssembler()

    for sym in (sym_abs, sym_trav):
        ctx = assembler.assemble(target_symbol=sym, repo_root=repo_root, source_code_override="def fn(): pass")
        prompt = assembler.format_prompt(ctx)
        assert "Canonical Import:" not in prompt
        assert "secret_outside_mod" not in prompt
        assert str(outside) not in prompt.split("Source File:", 1)[0]


def test_ge03_part2_secret_in_class_region_masked(tmp_path: Path) -> None:
    """Secret-looking defaults in __init__ signature are redacted by mask_secrets."""
    fake_key = "sk-live-FAKEKEY1234567890123456"
    src = (
        "class Client:\n"
        f'    def __init__(self, api_key: str = "{fake_key}") -> None:\n'
        "        pass\n"
        "\n"
        "    def ping(self) -> bool:\n"
        "        return True\n"
    )
    _write_module(tmp_path, "src/pkg/client.py", src)
    sym = SymbolContract(
        qualified_name="pkg.client.Client.ping",
        symbol_type=SymbolType.METHOD,
        file_path=Path("src/pkg/client.py"),
        line_range=(5, 6),
        signature="def ping(self) -> bool",
        docstring="",
        dependencies=(),
        is_affected=True,
    )
    ctx = ContextAssembler().assemble(target_symbol=sym, repo_root=tmp_path)
    prompt = ContextAssembler().format_prompt(ctx)

    assert fake_key not in prompt
    assert "[REDACTED_SECRET]" in prompt


def test_ge03_part2_repeated_runs_identical_output(tmp_path: Path) -> None:
    """Repeated assemble()+format_prompt() calls yield byte-identical output."""
    src = (
        "import os\n"
        "import sys\n"
        "class Box:\n"
        "    def __init__(self, x: int) -> None:\n"
        "        self.x = x\n"
        "    def get(self) -> int:\n"
        "        return self.x\n"
    )
    _write_module(tmp_path, "src/pkg/box.py", src)
    sym = SymbolContract(
        qualified_name="pkg.box.Box.get",
        symbol_type=SymbolType.METHOD,
        file_path=Path("src/pkg/box.py"),
        line_range=(6, 7),
        signature="def get(self) -> int",
        docstring="",
        dependencies=(),
        is_affected=True,
    )
    assembler = ContextAssembler()
    p1 = assembler.format_prompt(assembler.assemble(target_symbol=sym, repo_root=tmp_path))
    p2 = assembler.format_prompt(assembler.assemble(target_symbol=sym, repo_root=tmp_path))

    assert p1 == p2


def test_ge03_part2_syntax_error_module_degrades_safely(tmp_path: Path) -> None:
    """SyntaxError module yields no imports/class context while preserving target source."""
    src = "import os\ndef broken(:\n    return 1\n"
    _write_module(tmp_path, "src/pkg/broken.py", src)
    sym = SymbolContract(
        qualified_name="pkg.broken.broken",
        symbol_type=SymbolType.METHOD,
        file_path=Path("src/pkg/broken.py"),
        line_range=(2, 3),
        signature="def broken()",
        docstring="",
        dependencies=(),
        is_affected=True,
    )
    ctx = ContextAssembler().assemble(target_symbol=sym, repo_root=tmp_path)

    assert ctx.module_imports == ()
    assert ctx.enclosing_class_context is None
    assert "def broken(:" in ctx.source_code
    assert ctx.canonical_import_hint == "Canonical Import: from pkg.broken import broken"


def test_ge03_part2_encoding_error_module_falls_back_safely(tmp_path: Path) -> None:
    """Invalid byte sequence degrades safely to the signature + docstring fallback."""
    target = tmp_path / "src/pkg/bad_enc.py"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"\xff\xfe\x00\x80def fn(): pass\n")
    sym = SymbolContract(
        qualified_name="pkg.bad_enc.fn",
        symbol_type=SymbolType.FUNCTION,
        file_path=Path("src/pkg/bad_enc.py"),
        line_range=(1, 1),
        signature="def fn() -> int",
        docstring="Fallback doc.",
        dependencies=(),
        is_affected=True,
    )
    ctx = ContextAssembler().assemble(target_symbol=sym, repo_root=tmp_path)

    assert ctx.module_imports == ()
    assert ctx.enclosing_class_context is None
    assert ctx.source_code == 'def fn() -> int:\n    """Fallback doc."""\n    ...'


def test_ge03_part2_non_identifier_path_segments_omit_hint(tmp_path: Path) -> None:
    """Non-identifier segments (my-dir, 123pkg) omit Canonical Import completely."""
    s_hyphen = _make_symbol("src/my-dir/mod.py", "mod.fn")
    s_numeric = _make_symbol("src/123pkg/mod.py", "mod.fn")
    assembler = ContextAssembler()

    for sym in (s_hyphen, s_numeric):
        ctx = assembler.assemble(target_symbol=sym, repo_root=tmp_path, source_code_override="def fn(): pass")
        prompt = assembler.format_prompt(ctx)
        assert ctx.canonical_import_hint is None
        assert "Canonical Import:" not in prompt


def test_ge03_part2_keyword_path_segment_omits_hint(tmp_path: Path) -> None:
    """Python keyword path segments (class, lambda) omit Canonical Import completely."""
    s_class = _make_symbol("src/class/mod.py", "mod.fn")
    s_lambda = _make_symbol("src/pkg/lambda.py", "pkg.lambda.fn")
    assembler = ContextAssembler()

    for sym in (s_class, s_lambda):
        ctx = assembler.assemble(target_symbol=sym, repo_root=tmp_path, source_code_override="def fn(): pass")
        prompt = assembler.format_prompt(ctx)
        assert ctx.canonical_import_hint is None
        assert "Canonical Import:" not in prompt


def test_ge03_part2_non_identifier_or_keyword_import_name_omits_hint(tmp_path: Path) -> None:
    """Non-identifier or keyword imported names omit Canonical Import completely."""
    s_bad = _make_symbol("src/pkg/mod.py", "pkg.mod.bad-name")
    s_kw = _make_symbol("src/pkg/mod.py", "pkg.mod.def")
    assembler = ContextAssembler()

    for sym in (s_bad, s_kw):
        ctx = assembler.assemble(target_symbol=sym, repo_root=tmp_path, source_code_override="def fn(): pass")
        prompt = assembler.format_prompt(ctx)
        assert ctx.canonical_import_hint is None
        assert "Canonical Import:" not in prompt


def test_ge03_part2_valid_nested_and_init_still_emit_hint(tmp_path: Path) -> None:
    """Guard: valid nested package and __init__.py targets keep exact Canonical Import hints."""
    nested = _make_symbol("src/pkg/sub/mod.py", "pkg.sub.mod.helper")
    init_sym = _make_symbol("src/pkg/sub/__init__.py", "pkg.sub.api_fn")
    assembler = ContextAssembler()

    p_nested = assembler.format_prompt(
        assembler.assemble(target_symbol=nested, repo_root=tmp_path, source_code_override="def helper(): pass")
    )
    p_init = assembler.format_prompt(
        assembler.assemble(target_symbol=init_sym, repo_root=tmp_path, source_code_override="def api_fn(): pass")
    )

    assert "Canonical Import: from pkg.sub.mod import helper" in p_nested
    assert "Canonical Import: from pkg.sub import api_fn" in p_init
