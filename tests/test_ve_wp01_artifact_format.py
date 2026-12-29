"""
Focused unit tests for VE-WP-01 (2/3) format_candidate_artifact (EX-02 / VA-03).
"""

import ast
from pathlib import Path
from typing import Tuple

import pytest

from agentic_test.core.models import TestCandidate, ValidationStatus
from agentic_test.core.staging import (
    StagingValidationError,
    _legacy_format_candidate_artifact,
    format_candidate_artifact,
)


def _cand(
    code: str,
    imports: Tuple[str, ...] = (),
) -> TestCandidate:
    return TestCandidate(
        candidate_id="cand_fmt",
        run_id="run_fmt",
        target_symbol_name="pkg.mod.fn",
        test_file_path=Path("tests/test_mod.py"),
        candidate_code=code,
        imports=imports,
        validation_status=ValidationStatus.PASSED,
    )


def test_future_import_hoisted_without_docstring() -> None:
    cand = _cand(
        imports=("import pytest",),
        code="from __future__ import annotations\n\ndef test_ok() -> None:\n    assert True\n",
    )
    out = format_candidate_artifact(cand)
    ast.parse(out)
    assert out.startswith("from __future__ import annotations\n\nimport pytest\n\ndef test_ok()")


def test_future_import_hoisted_after_docstring_and_generation_note() -> None:
    cand = _cand(
        imports=("from __future__ import annotations", "import pytest"),
        code=(
            "# GENERATION-NOTE: sample provenance\n"
            '"""Module docstring."""\n'
            "from __future__ import annotations\n"
            "def test_ok() -> None:\n"
            "    assert True\n"
        ),
    )
    out = format_candidate_artifact(cand)
    ast.parse(out)
    assert out.count("from __future__ import annotations") == 1
    assert out.index("# GENERATION-NOTE: sample provenance") < out.index('"""Module docstring."""')
    assert out.index('"""Module docstring."""') < out.index("from __future__ import annotations")
    assert out.index("from __future__ import annotations") < out.index("import pytest")


def test_duplicate_imports_removed_whole_statement_and_aliases_distinct() -> None:
    cand = _cand(
        imports=(
            "import pytest",
            "import pytest",
            "import json as j",
            "from pkg import a, b",
        ),
        code=(
            "import pytest\n"
            "import json\n"
            "from pkg import a\n"
            "def test_ok():\n"
            "    assert True\n"
        ),
    )
    out = format_candidate_artifact(cand)
    ast.parse(out)
    assert out.count("import pytest") == 1
    assert "import json as j" in out
    assert "import json\n" in out
    assert "from pkg import a, b" in out
    assert "from pkg import a\n" in out


def test_body_untouched_and_same_line_future_untouched() -> None:
    body = "from __future__ import annotations; x = 1\ndef test_ok():  # keep comment\n    assert x == 1\n"
    cand = _cand(imports=("import pytest",), code=body)
    out = format_candidate_artifact(cand)
    assert "from __future__ import annotations; x = 1" in out
    assert "def test_ok():  # keep comment" in out


@pytest.mark.parametrize("empty_code", ["", "   \n\t  "])
def test_empty_or_whitespace_code_raises(empty_code: str) -> None:
    cand = _cand(imports=("import pytest",), code=empty_code)
    with pytest.raises(StagingValidationError, match="candidate_code is empty or whitespace"):
        format_candidate_artifact(cand)


def test_format_candidate_artifact_is_idempotent() -> None:
    cand = _cand(
        imports=("import pytest", "from __future__ import annotations"),
        code="# GENERATION-NOTE: ok\nfrom __future__ import annotations\nimport pytest\ndef test_ok():\n    assert True\n",
    )
    first = format_candidate_artifact(cand)
    second = format_candidate_artifact(_cand(imports=(), code=first))
    assert second == first


def test_syntax_error_fallback_matches_legacy_byte_for_byte() -> None:
    cand = _cand(imports=("import pytest",), code="def test_broken(:\n    pass\n")
    assert format_candidate_artifact(cand) == _legacy_format_candidate_artifact(cand)


# ---------------------------------------------------------------------------
# VE-WP-01 (4/4): decorators, AST line splitting, late __future__, matrix
# ---------------------------------------------------------------------------


def test_decorated_body_keeps_imports_above_first_decorator() -> None:
    code = (
        "@pytest.mark.parametrize('x', [1, 2])\n"
        "@pytest.fixture\n"
        "def test_dec(x):\n"
        "    assert x > 0\n"
    )
    cand = _cand(imports=("from __future__ import annotations", "import pytest"), code=code)
    out = format_candidate_artifact(cand)
    compile(out, "<artifact>", "exec")
    assert out.index("from __future__ import annotations") < out.index("import pytest")
    assert out.index("import pytest") < out.index("@pytest.mark.parametrize")
    assert out.index("@pytest.mark.parametrize") < out.index("@pytest.fixture")
    assert out.index("@pytest.fixture") < out.index("def test_dec(x):")


def test_form_feed_and_u2028_do_not_shift_line_ranges() -> None:
    code = (
        "# comment with form feed \x0c and sep \u2028 inside\n"
        "from __future__ import annotations\n"
        'MSG = "a\x0cb\u2028c"\n'
        "def test_ok() -> None:\n"
        "    assert MSG\n"
    )
    cand = _cand(imports=("import pytest",), code=code)
    out = format_candidate_artifact(cand)
    compile(out, "<artifact>", "exec")
    assert out.count("from __future__ import annotations") == 1
    assert out.index("from __future__ import annotations") < out.index("import pytest")
    assert 'MSG = "a\x0cb\u2028c"' in out


def test_late_future_import_after_code_is_hoisted_python312() -> None:
    code = "x = 1\nfrom __future__ import annotations\ndef test_ok() -> None:\n    assert x == 1\n"
    cand = _cand(imports=("import pytest",), code=code)
    out = format_candidate_artifact(cand)
    compile(out, "<artifact>", "exec")
    assert out.startswith("from __future__ import annotations\n\nimport pytest\n\nx = 1\n")


@pytest.mark.parametrize("with_docstring", [False, True])
@pytest.mark.parametrize("with_note", [False, True])
@pytest.mark.parametrize("with_crlf", [False, True])
@pytest.mark.parametrize("with_body_preamble", [False, True])
@pytest.mark.parametrize(
    "ctrl_placement",
    ["after_future", "before_future_comment", "before_future_string"],
)
@pytest.mark.parametrize(
    "decorator_block",
    [
        "@pytest.mark.unit\ndef test_one() -> None:\n    assert True\n",
        "@pytest.mark.unit\n@pytest.mark.parametrize('n', [1])\ndef test_two(n: int) -> None:\n    assert n == 1\n",
        "@pytest.fixture\ndef helper() -> int:\n    return 1\n",
        "@pytest.mark.unit\nclass TestSuite:\n    def test_m(self) -> None:\n        assert True\n",
    ],
)
def test_format_candidate_artifact_safety_net_matrix(
    with_docstring: bool,
    with_note: bool,
    with_crlf: bool,
    with_body_preamble: bool,
    ctrl_placement: str,
    decorator_block: str,
) -> None:
    parts = []
    if with_note:
        parts.append("# GENERATION-NOTE: matrix provenance")
    if ctrl_placement == "before_future_comment":
        parts.append("# note \x0c \u2028")
    if ctrl_placement == "before_future_string":
        parts.append('"""doc \x0c \u2028"""')
    elif with_docstring:
        parts.append('"""Matrix module docstring."""')
    if with_body_preamble:
        parts.append("from __future__ import annotations")
        parts.append("import pytest")
    if ctrl_placement == "after_future":
        parts.append("# note \x0c \u2028")
    parts.append(decorator_block.rstrip())
    body = "\n".join(parts) + "\n"
    if with_crlf:
        body = body.replace("\n", "\r\n")

    cand = _cand(
        imports=("from __future__ import annotations", "import pytest"),
        code=body,
    )
    out = format_candidate_artifact(cand)
    compile(out, "<artifact>", "exec")
    assert "\r" not in out
    assert out.count("from __future__ import annotations") == 1
    assert out.count("import pytest") == 1
    # Idempotence
    assert format_candidate_artifact(_cand(imports=(), code=out)) == out
    # Imports/future precede first decorator
    first_dec = out.index("@pytest.")
    assert out.index("from __future__ import annotations") < first_dec
    assert out.index("import pytest") < first_dec
    if with_note:
        assert out.index("# GENERATION-NOTE: matrix provenance") < out.index("from __future__ import annotations")
    if ctrl_placement == "before_future_string":
        assert out.index('"""doc \x0c \u2028"""') < out.index("from __future__ import annotations")
    elif with_docstring:
        assert out.index('"""Matrix module docstring."""') < out.index("from __future__ import annotations")
    # Decorator stays directly before def/class
    assert decorator_block.replace("\r\n", "\n").rstrip() in out
