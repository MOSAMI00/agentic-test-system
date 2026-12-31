"""DFR-WP-13 S2 characterization tests: alias-attribute extraction in discovery.py (row 16d; owner decision B)."""

from pathlib import Path

from agentic_test.analysis.discovery import TestDiscovery


def _extract(tmp_path: Path, src: str) -> tuple[str, ...]:
    tfile = tmp_path / "tests" / "test_alias_case.py"
    tfile.parent.mkdir(parents=True, exist_ok=True)
    tfile.write_text(src, encoding="utf-8")
    disc = TestDiscovery(repo_root=tmp_path)
    entries = disc.extract_test_imports(repo_path=tmp_path, test_files=[tfile])
    return entries[0].imported_targets if entries else ()


def test_dfr_wp13_16d_char_import_module_alias_attribute(tmp_path: Path) -> None:
    """Characterization: `import pkg; pkg.fn()` yields ('pkg', 'pkg.fn')."""
    targets = _extract(tmp_path, "import pkg\ndef test_a():\n    pkg.fn()\n")
    assert targets == ("pkg", "pkg.fn")


def test_dfr_wp13_16d_char_from_import_attribute(tmp_path: Path) -> None:
    """Characterization: `from pkg import mod; mod.fn()` yields ('pkg', 'pkg.mod'); explicit `as` alias tracks dotted attr."""
    targets_plain = _extract(tmp_path, "from pkg import mod\ndef test_a():\n    mod.fn()\n")
    assert targets_plain == ("pkg", "pkg.mod")

    targets_aliased = _extract(tmp_path, "from pkg import mod as m\ndef test_a():\n    m.fn()\n")
    assert targets_aliased == ("pkg", "pkg.mod", "pkg.mod.fn")


def test_dfr_wp13_16d_char_non_alias_attribute_ignored(tmp_path: Path) -> None:
    """Characterization (negative): local variable or parameter attribute access yields no import targets."""
    targets = _extract(
        tmp_path,
        "def test_a(obj):\n    x = object()\n    return obj.attr, x.other\n",
    )
    assert targets == ()


def test_dfr_wp13_16d_char_shadowed_alias_current_behavior(tmp_path: Path) -> None:
    """Characterization: discovery.py uses ast.walk without scope tracking, so shadowed alias still emits pkg.shadowed."""
    targets = _extract(
        tmp_path,
        "import pkg\ndef test_a():\n    pkg = object()\n    return pkg.shadowed()\n",
    )
    assert targets == ("pkg", "pkg.shadowed")
