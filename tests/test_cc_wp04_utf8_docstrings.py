"""
CC-WP-04 regression tests (CC-GE-01: UTF-8 byte offsets in _strip_docstrings).
"""

import ast

from agentic_test.generation.context import ContextAssembler


def test_cc_ge01_strip_docstrings_arabic_and_emoji() -> None:
    code = (
        '"""وصف الوحدة العربية مع رمز 🚀 في السطر الأول."""\n'
        "\n"
        'LABEL = "مرحبا 🌍"\n'
        "\n"
        "def greet(name: str) -> str:\n"
        '    """تحية للمستخدم 🎉"""\n'
        '    x = "قبل"; """ليست docstring"""\n'
        '    return f"{LABEL} {name} {x}"\n'
    )
    assembler = ContextAssembler()
    stripped = assembler._strip_docstrings(code)
    ast.parse(stripped)
    assert "وصف الوحدة العربية" not in stripped
    assert "تحية للمستخدم" not in stripped
    assert stripped.count('"""[Docstring pruned]"""') == 2
    assert 'LABEL = "مرحبا 🌍"' in stripped
    assert 'x = "قبل"; """ليست docstring"""' in stripped
    assert 'return f"{LABEL} {name} {x}"' in stripped


def test_cc_ge01_strip_docstrings_same_line_after_utf8_prefix() -> None:
    code = 'def f(x="مرحبا 🚀"): """توثيق 🎉"""\n'
    assembler = ContextAssembler()
    stripped = assembler._strip_docstrings(code)
    ast.parse(stripped)
    assert '"""[Docstring pruned]"""' in stripped
    assert "توثيق" not in stripped
    assert 'x="مرحبا 🚀"' in stripped
