"""
Tests for VE-WP-03 (Validation Gates 1 and 2): VA-03, VA-10, VA-09, VA-04, VA-02.
Covers false positives, false negatives, and AST/formatting edge cases.
"""

from pathlib import Path
import pytest

from agentic_test.core.models import TestCandidate, ValidationStatus
from agentic_test.validation.security import (
    FORBIDDEN_MODULES,
    FORBIDDEN_WRITE_METHODS,
    SecurityValidator,
)
from agentic_test.validation.syntax import SyntaxValidator


def _make_candidate(
    code: str,
    imports: tuple[str, ...] = ("import pytest",),
    candidate_id: str = "tc-ve-wp03-001",
) -> TestCandidate:
    return TestCandidate(
        candidate_id=candidate_id,
        run_id="run-ve-wp03",
        target_symbol_name="pkg.mod.fn",
        test_file_path=Path("tests/test_mod.py"),
        candidate_code=code,
        imports=imports,
        validation_status=ValidationStatus.PENDING,
    )


# ---------------------------------------------------------------------------
# VA-03: Shared format_candidate_artifact & empty/whitespace code rejection
# ---------------------------------------------------------------------------


def test_va03_future_import_with_candidate_imports_passes_gates_1_and_2() -> None:
    """False-positive fix: from __future__ in body + candidate.imports passes both gates."""
    cand = _make_candidate(
        code="from __future__ import annotations\n\ndef test_future() -> int:\n    assert 1 == 1\n    return 0\n",
        imports=("import pytest",),
    )
    r1 = SyntaxValidator().validate(cand)
    r2 = SecurityValidator().validate(cand)
    assert r1.passed is True, r1.error_message
    assert r1.status == ValidationStatus.PASSED
    assert r2.passed is True, r2.error_message
    assert r2.status == ValidationStatus.PASSED


def test_va03_duplicate_imports_deduplicated_and_pass() -> None:
    """Duplicate imports across candidate.imports and body parse cleanly in both gates."""
    cand = _make_candidate(
        code="import pytest\n\ndef test_dup():\n    assert pytest is not None\n",
        imports=("import pytest", "import pytest"),
    )
    r1 = SyntaxValidator().validate(cand)
    r2 = SecurityValidator().validate(cand)
    assert r1.passed is True, r1.error_message
    assert r2.passed is True, r2.error_message


@pytest.mark.parametrize("bad_code", ["", "   ", "\n\t  \r\n"])
def test_va03_empty_or_whitespace_code_rejected_gate1_and_gate2(bad_code: str) -> None:
    """False-negative fix: empty/whitespace candidate_code returns REJECTED_SYNTAX in both gates."""
    cand = _make_candidate(code=bad_code, imports=("import pytest",))
    r1 = SyntaxValidator().validate(cand)
    r2 = SecurityValidator().validate(cand)
    assert r1.passed is False
    assert r1.status == ValidationStatus.REJECTED_SYNTAX
    assert "Invalid candidate source" in (r1.error_message or "")
    assert r2.passed is False
    assert r2.status == ValidationStatus.REJECTED_SYNTAX
    assert "Invalid candidate source" in (r2.error_message or "")


def test_va03_crlf_form_feed_u2028_and_line_continuation() -> None:
    """Edge cases: CRLF, form feed, U+2028 in comments/strings, line continuation."""
    code = (
        "from __future__ import annotations\r\n"
        "# comment with \x0c and \u2028 separator\r\n"
        "def test_chars() -> None:\r\n"
        "    s = 'a\x0cb\u2028c'\r\n"
        "    total = 1 + \\\r\n"
        "        2\r\n"
        "    assert len(s) == 5 and total == 3\r\n"
    )
    cand = _make_candidate(code=code, imports=("import pytest",))
    assert SyntaxValidator().validate(cand).passed is True
    assert SecurityValidator().validate(cand).passed is True


def test_va03_no_private_build_source_helpers() -> None:
    """Both duplicate _build_source helpers must be removed."""
    assert not hasattr(SyntaxValidator, "_build_source")
    assert not hasattr(SecurityValidator, "_build_source")


def test_va03_very_long_valid_candidate_passes() -> None:
    """Very long valid candidate passes both gates cleanly."""
    lines = ["def test_long():"] + [f"    x{i} = {i}" for i in range(600)] + ["    assert x599 == 599"]
    cand = _make_candidate(code="\n".join(lines) + "\n")
    assert SyntaxValidator().validate(cand).passed is True
    assert SecurityValidator().validate(cand).passed is True


# ---------------------------------------------------------------------------
# VA-10: Standalone SecurityValidator returns REJECTED_SYNTAX on SyntaxError
# ---------------------------------------------------------------------------


def test_va10_standalone_security_returns_rejected_syntax_on_syntax_error() -> None:
    """Direct SecurityValidator.validate() classifies SyntaxError as REJECTED_SYNTAX."""
    cand = _make_candidate("def test_broken(:\n    assert True\n")
    result = SecurityValidator().validate(cand)
    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_SYNTAX
    assert result.gate == "GATE_2_SECURITY"


def test_va10_valid_syntax_with_security_violation_stays_rejected_security() -> None:
    """Guard: valid syntax containing a forbidden import still returns REJECTED_SECURITY."""
    cand = _make_candidate("def test_sec():\n    import os\n    assert os is not None\n")
    result = SecurityValidator().validate(cand)
    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_SECURITY


# ---------------------------------------------------------------------------
# VA-09: Fast pre-container collectable-test AST check in SyntaxValidator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code",
    [
        "def test_sync():\n    assert True\n",
        "async def test_async():\n    assert True\n",
        "@pytest.mark.parametrize('x', [1, 2])\ndef test_decorated(x):\n    assert x > 0\n",
        "class TestSuite:\n    def test_method(self):\n        assert True\n",
        "class TestAsyncSuite:\n    async def test_async_method(self):\n        assert True\n",
        "def helper():\n    return 1\n\ndef test_uses_helper():\n    assert helper() == 1\n",
        (
            "class TestDecorated:\n"
            "    @pytest.mark.parametrize('v', [1])\n"
            "    def test_dec(self, v):\n"
            "        assert v == 1\n"
        ),
    ],
)
def test_va09_accepts_collectable_tests(code: str) -> None:
    """False-positive guard: top-level test_* (sync/async/decorated) and valid Test* pass."""
    result = SyntaxValidator().validate(_make_candidate(code))
    assert result.passed is True, result.error_message
    assert result.status == ValidationStatus.PASSED


@pytest.mark.parametrize(
    "code",
    [
        "def helper():\n    return 1\n",
        "x = 1 + 2\n",
        "class TestWithInit:\n    def __init__(self):\n        pass\n    def test_m(self):\n        assert True\n",
        "class TestWithAsyncInit:\n    async def __init__(self):\n        pass\n    def test_m(self):\n        assert True\n",
        "class TestWithNew:\n    def __new__(cls):\n        return super().__new__(cls)\n    def test_m(self):\n        assert True\n",
        "class TestEmpty:\n    pass\n",
        "class TestNoTestMethod:\n    def helper(self):\n        assert True\n",
        "class Helper:\n    def test_not_in_test_class(self):\n        assert True\n",
        "def outer():\n    def test_nested():\n        assert True\n    return test_nested\n",
    ],
)
def test_va09_rejects_uncollectable_modules(code: str) -> None:
    """False-negative fix: test-less modules and Test* classes with __init__/__new__ fail Gate 1."""
    result = SyntaxValidator().validate(_make_candidate(code))
    assert result.passed is False
    assert result.status == ValidationStatus.REJECTED_SYNTAX
    assert result.error_message is not None


# ---------------------------------------------------------------------------
# VA-04: Path.open("w"), *args/**kwargs, aliasing, expanded FORBIDDEN_MODULES
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code",
    [
        "from pathlib import Path\ndef test_po():\n    Path('f.txt').open('w')\n",
        "from pathlib import Path\ndef test_pow():\n    Path('f.txt').open('w').write('x')\n",
        "from pathlib import Path\ndef test_poa():\n    Path('f.txt').open('a')\n",
        "from pathlib import Path\ndef test_pox():\n    Path('f.txt').open('x')\n",
        "from pathlib import Path\ndef test_pop():\n    Path('f.txt').open('r+')\n",
        "from pathlib import Path\ndef test_pokw():\n    Path('f.txt').open(mode='w')\n",
        "from pathlib import Path\ndef test_po2():\n    Path('f.txt').open('r', 'w')\n",
        "def test_open_star():\n    args = ('f.txt', 'w')\n    open(*args)\n",
        "def test_open_kwstar():\n    kw = {'mode': 'w'}\n    open('f.txt', **kw)\n",
        "def test_open_dyn_mode():\n    m = 'w'\n    open('f.txt', m)\n",
        "import io\ndef test_io_open_w():\n    io.open('f.txt', 'w')\n",
        "import io as my_io\ndef test_io_alias_open_w():\n    my_io.open('f.txt', 'w')\n",
        "import codecs\ndef test_codecs_open_w():\n    codecs.open('f.txt', 'w')\n",
        "import gzip\ndef test_gzip_open_w():\n    gzip.open('f.txt', 'wb')\n",
        "import bz2\ndef test_bz2_open_w():\n    bz2.open('f.txt', 'wb')\n",
        "import lzma\ndef test_lzma_open_w():\n    lzma.open('f.txt', 'wb')\n",
        "def test_alias_eval():\n    fn = eval\n    fn('1 + 1')\n",
        "def test_alias_open():\n    op = open\n    op('f.txt', 'w')\n",
        "def test_alias_exec_comp():\n    fns = [exec for _ in range(1)]\n    assert fns\n",
        "def test_alias_in_fstring():\n    s = f'{eval}'\n    assert s\n",
        "import builtins\ndef test_builtins_eval_ref():\n    fn = builtins.eval\n    fn('1')\n",
        "import builtins as bi\ndef test_builtins_alias_open_ref():\n    op = bi.open\n    op('f.txt', 'w')\n",
    ],
)
def test_va04_rejects_open_and_aliasing_bypasses(code: str) -> None:
    """False-negative fix: Path.open('w'), unpacking, dynamic mode, and aliasing are rejected."""
    result = SecurityValidator().validate(_make_candidate(code))
    assert result.passed is False, f"Expected REJECTED_SECURITY for:\n{code}"
    assert result.status == ValidationStatus.REJECTED_SECURITY


@pytest.mark.parametrize(
    "code",
    [
        "def test_read_default():\n    open('f.txt')\n",
        "def test_read_r():\n    open('f.txt', 'r')\n",
        "def test_read_rb():\n    open('f.txt', 'rb')\n",
        "def test_read_kw():\n    open('f.txt', mode='rt')\n",
        "from pathlib import Path\ndef test_path_read():\n    Path('f.txt').open('r')\n",
        "from pathlib import Path\ndef test_path_read_enc():\n    Path('f.txt').open(encoding='utf-8')\n",
        "import io\ndef test_io_open_r():\n    io.open('f.txt', 'r')\n",
        "def test_obj_open_non_mode_word():\n    class Client:\n        def open(self, name, kind):\n            return (name, kind)\n    assert Client().open('db', 'read') == ('db', 'read')\n",
        "def test_store_only():\n    eval = 1\n    assert True\n",
    ],
)
def test_va04_allows_safe_read_only_open_calls(code: str) -> None:
    """False-positive guard: read-only open() / Path.open() calls pass Gate 2."""
    result = SecurityValidator().validate(_make_candidate(code))
    assert result.passed is True, result.error_message


@pytest.mark.parametrize(
    "mod",
    [
        "runpy",
        "code",
        "codeop",
        "webbrowser",
        "tempfile",
        "sqlite3",
        "shelve",
        "dbm",
        "mmap",
        "fcntl",
        "resource",
        "signal",
        "httpx",
        "aiohttp",
        "urllib3",
        "websockets",
    ],
)
def test_va04_forbidden_modules_expanded(mod: str) -> None:
    """All 16 newly added modules are in FORBIDDEN_MODULES and rejected by import/from-import."""
    assert mod in FORBIDDEN_MODULES
    r1 = SecurityValidator().validate(_make_candidate(f"import {mod}\ndef test_m():\n    assert True\n"))
    r2 = SecurityValidator().validate(_make_candidate(f"import {mod} as alias_m\ndef test_m():\n    assert True\n"))
    r3 = SecurityValidator().validate(_make_candidate(f"from {mod} import something\ndef test_m():\n    assert True\n"))
    assert r1.status == ValidationStatus.REJECTED_SECURITY
    assert r2.status == ValidationStatus.REJECTED_SECURITY
    assert r3.status == ValidationStatus.REJECTED_SECURITY


# ---------------------------------------------------------------------------
# VA-02 (Option A): False-positive removal + path-like receiver scoping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code",
    [
        "def test_str_replace():\n    assert 'a-b'.replace('-', '_') == 'a_b'\n",
        "def test_list_remove():\n    items = [1, 2, 3]\n    items.remove(2)\n    assert items == [1, 3]\n",
        "def test_set_remove():\n    s = {1, 2}\n    s.remove(1)\n    assert s == {2}\n",
        "import re\ndef test_re_compile():\n    pat = re.compile(r'\\d+')\n    assert pat.match('123')\n",
        "import io\ndef test_stringio_truncate():\n    buf = io.StringIO('abc')\n    buf.truncate(0)\n    assert buf.getvalue() == ''\n",
        "def test_dict_move_rename():\n    class Box:\n        def move(self, x):\n            return x\n        def rename(self, x):\n            return x\n    b = Box()\n    assert b.move(1) == 1 and b.rename(2) == 2\n",
    ],
)
def test_va02_allows_everyday_python_idioms(code: str) -> None:
    """False-positive fix: str.replace, list/set.remove, re.compile, StringIO.truncate pass."""
    result = SecurityValidator().validate(_make_candidate(code))
    assert result.passed is True, result.error_message


@pytest.mark.parametrize(
    "code",
    [
        "import builtins\ndef test_bi_compile():\n    builtins.compile('x=1', '<str>', 'exec')\n",
        "import builtins as b\ndef test_bi_alias_compile():\n    b.compile('x=1', '<str>', 'exec')\n",
        "def test_db_compile():\n    __builtins__.compile('x=1', '<str>', 'exec')\n",
        "from pathlib import Path\ndef test_path_replace():\n    Path('a').replace('b')\n",
        "from pathlib import Path as P\ndef test_path_alias_rename():\n    P('a').rename('b')\n",
        "import pathlib\ndef test_pathlib_path_replace():\n    pathlib.Path('a').replace('b')\n",
        "def test_tmp_path_replace(tmp_path):\n    p = tmp_path / 'a.txt'\n    p.replace(tmp_path / 'b.txt')\n",
        "def test_tmp_path_factory_rename(tmp_path_factory):\n    d = tmp_path_factory.mktemp('sub')\n    q = d.joinpath('a').parent.resolve()\n    q.rename('b')\n",
        "from pathlib import Path\ndef test_annotated_param_replace(target: Path):\n    other = target.with_name('x').with_suffix('.txt').absolute().expanduser()\n    other.replace('y')\n",
        "def test_fixpoint_propagation(tmp_path):\n    a = tmp_path / 'x'\n    b = a\n    c = b.parent\n    c.replace('y')\n",
        "def test_tmp_path_write_text(tmp_path):\n    (tmp_path / 'a').write_text('x')\n",
        "def test_tmp_path_mkdir(tmp_path):\n    (tmp_path / 'a').mkdir()\n",
        "import os\ndef test_os_remove():\n    os.remove('a')\n",
        "import shutil\ndef test_shutil_move():\n    shutil.move('a', 'b')\n",
    ],
)
def test_va02_rejects_path_like_mutations_and_builtins_compile(code: str) -> None:
    """False-negative fix (Option A): path-like ambiguous mutations and builtins.compile rejected."""
    result = SecurityValidator().validate(_make_candidate(code))
    assert result.passed is False, f"Expected REJECTED_SECURITY for:\n{code}"
    assert result.status == ValidationStatus.REJECTED_SECURITY


def test_va02_drift_guard_keeps_write_text_and_write_bytes() -> None:
    """Drift guard compatibility: write_text and write_bytes stay in FORBIDDEN_WRITE_METHODS."""
    assert "write_text" in FORBIDDEN_WRITE_METHODS
    assert "write_bytes" in FORBIDDEN_WRITE_METHODS


# ---------------------------------------------------------------------------
# VA-02 amend: expanded path-like tracing rules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code",
    [
        "from pathlib import Path\ndef test_cwd_replace():\n    Path.cwd().replace('b')\n",
        "from pathlib import Path\ndef test_home_rename():\n    Path.home().rename('b')\n",
        "import pathlib as pl\ndef test_alias_cwd_move():\n    pl.Path.cwd().move('b')\n",
        "from pathlib import Path as P\ndef test_ctor_alias_home_replace():\n    P.home().replace('b')\n",
        "from pathlib import Path\ndef test_parents_subscript_replace():\n    Path('a/b/c').parents[0].replace('x')\n",
        "def test_tmp_parents_subscript_rename(tmp_path):\n    p = tmp_path.parents[1]\n    p.rename('y')\n",
        "from pathlib import Path\ndef test_for_iterdir_replace():\n    for p in Path('.').iterdir():\n        p.replace('x')\n",
        "from pathlib import Path\ndef test_for_glob_rename():\n    for p in Path('.').glob('*.py'):\n        p.rename('x')\n",
        "from pathlib import Path\ndef test_for_rglob_move():\n    for p in Path('.').rglob('*.txt'):\n        p.move('x')\n",
        "from pathlib import Path\ndef test_async_for_iterdir_replace():\n    async def run():\n        async for p in Path('.').iterdir():\n            p.replace('x')\n    assert run\n",
        "from pathlib import Path\ndef test_listcomp_glob_replace():\n    res = [p.replace('x') for p in Path('.').glob('*.py')]\n    assert res\n",
        "from pathlib import Path\ndef test_setcomp_rglob_rename():\n    res = {p.rename('x') for p in Path('.').rglob('*.py')}\n    assert res\n",
        "from pathlib import Path\ndef test_genexp_iterdir_move():\n    res = list(p.move('x') for p in Path('.').iterdir())\n    assert res\n",
        "from pathlib import Path\ndef test_dictcomp_glob_replace():\n    res = {i: p.replace('x') for i, p in enumerate(Path('.').glob('*'))}\n    assert res\n",
        "from pathlib import Path\ndef test_with_as_replace():\n    with Path('a') as p:\n        p.replace('b')\n",
        "from pathlib import Path\ndef test_async_with_as_rename():\n    async def run():\n        async with Path('a') as p:\n            p.rename('b')\n    assert run\n",
        "from pathlib import Path\ndef test_walrus_replace():\n    if (p := Path('a')):\n        p.replace('b')\n",
        "from pathlib import Path\ndef test_tuple_unpack_rename():\n    a, b = Path('x'), Path('y')\n    a.rename('z')\n",
        "from pathlib import Path\ndef test_list_unpack_move():\n    [a, b] = [Path('x'), Path('y')]\n    b.move('z')\n",
        "from pathlib import Path\ndef test_tuple_unpack_single_path_replace():\n    a, b = Path('x')\n    a.replace('z')\n",
    ],
)
def test_va02_amend_rejects_extended_path_like_shapes(code: str) -> None:
    """False-negative fix: cwd/home, parents[i], iterdir/glob/rglob, for/comp/with/walrus/unpack."""
    result = SecurityValidator().validate(_make_candidate(code))
    assert result.passed is False, f"Expected REJECTED_SECURITY for:\n{code}"
    assert result.status == ValidationStatus.REJECTED_SECURITY


@pytest.mark.parametrize(
    "code",
    [
        "def test_amend_str_replace():\n    assert 'a-b'.replace('-', '_') == 'a_b'\n",
        "def test_amend_list_remove():\n    xs = [1, 2]\n    xs.remove(1)\n    assert xs == [2]\n",
        "def test_amend_set_remove():\n    s = {1, 2}\n    s.remove(2)\n    assert s == {1}\n",
        "import io\ndef test_amend_stringio_truncate():\n    buf = io.StringIO('abc')\n    buf.truncate(0)\n    assert buf.getvalue() == ''\n",
        "import re\ndef test_amend_re_compile():\n    assert re.compile(r'\\d+').match('42')\n",
        "def test_amend_user_class_move_rename():\n    class Item:\n        def move(self, x):\n            return x\n        def rename(self, x):\n            return x\n    it = Item()\n    assert it.move(1) == 1 and it.rename(2) == 2\n",
        "def test_amend_for_strings_replace():\n    out = []\n    for s in ['a-b', 'c-d']:\n        out.append(s.replace('-', '_'))\n    assert out == ['a_b', 'c_d']\n",
    ],
)
def test_va02_amend_must_pass_guards(code: str) -> None:
    """False-positive guard: everyday Python calls and plain string loops still pass."""
    result = SecurityValidator().validate(_make_candidate(code))
    assert result.passed is True, result.error_message
