"""
Regression tests for GEN-WP-03 (GE-02 / OD-GE-02 Option A):
deterministic, unique, ASCII-safe, length-capped flat test_file_path derivation under tests/.

Uses fakes only (no live LLM provider, Docker, or network).
"""

import re
from pathlib import Path

from pydantic import BaseModel

from agentic_test.core.models import (
    ExecutionPlan,
    SymbolContract,
    SymbolType,
    WorkflowRoute,
)
from agentic_test.generation.mock_llm import MockLLMService
from agentic_test.generation.schemas import CandidateSynthesisSchema
from agentic_test.generation.service import GenerationService

_ASCII_SAFE_RE = re.compile(r"^test_[A-Za-z0-9_]+\.py$")


def _make_symbol(
    qualified_name: str,
    file_path: str,
    *,
    symbol_type: SymbolType = SymbolType.FUNCTION,
    line_range: tuple[int, int] = (1, 5),
) -> SymbolContract:
    return SymbolContract(
        qualified_name=qualified_name,
        symbol_type=symbol_type,
        file_path=Path(file_path),
        line_range=line_range,
        signature=f"def {qualified_name.split('.')[-1]}() -> int",
        docstring="Synthetic symbol.",
        dependencies=(),
        is_affected=True,
    )


def _make_plan(*symbols: SymbolContract) -> ExecutionPlan:
    return ExecutionPlan(
        plan_id="plan-wp03",
        route=WorkflowRoute.ROUTE_TO_TEST_GENERATION,
        target_symbols=tuple(symbols),
        existing_tests_to_run=(),
        rationale="GE-02 path collision test plan",
        decision_hash="hash-wp03",
    )


def _ok_synthesis(name: str = "fn") -> CandidateSynthesisSchema:
    return CandidateSynthesisSchema(
        imports=(),
        test_code=f"def test_{name}():\n    assert True\n",
        rationale="ok",
    )


def _generate_paths(*symbols: SymbolContract) -> list[Path]:
    responses: list[BaseModel] = [_ok_synthesis(f"case_{i}") for i in range(len(symbols))]
    service = GenerationService(llm_service=MockLLMService(canned_responses=responses))
    candidates = service.generate(_make_plan(*symbols))
    return [c.test_file_path for c in candidates]


def test_ge02_two_symbols_same_file_unique_paths() -> None:
    """Two symbols in the same module receive distinct flat test paths."""
    s1 = _make_symbol("pkg.calc.add", "src/pkg/calc.py", line_range=(1, 4))
    s2 = _make_symbol("pkg.calc.sub", "src/pkg/calc.py", line_range=(6, 9))

    paths = _generate_paths(s1, s2)

    assert len(set(paths)) == 2
    assert paths == [
        Path("tests/test_pkg_calc__add.py"),
        Path("tests/test_pkg_calc__sub.py"),
    ]


def test_ge02_same_named_modules_different_packages() -> None:
    """Same basename (utils.py) in different packages yields distinct paths."""
    s1 = _make_symbol("alpha.utils.parse", "src/alpha/utils.py")
    s2 = _make_symbol("beta.utils.parse", "src/beta/utils.py")

    paths = _generate_paths(s1, s2)

    assert len(set(paths)) == 2
    assert paths == [
        Path("tests/test_alpha_utils__parse.py"),
        Path("tests/test_beta_utils__parse.py"),
    ]


def test_ge02_init_py_mapped_to_package_name() -> None:
    """__init__.py targets map to their package name rather than __init__."""
    s1 = _make_symbol("pkg_a.export", "src/pkg_a/__init__.py")
    s2 = _make_symbol("pkg_b.export", "src/pkg_b/__init__.py")

    paths = _generate_paths(s1, s2)

    assert len(set(paths)) == 2
    assert "__init__" not in paths[0].name
    assert "__init__" not in paths[1].name
    assert paths == [
        Path("tests/test_pkg_a__export.py"),
        Path("tests/test_pkg_b__export.py"),
    ]


def test_ge02_od09b_duplicate_qualified_names_disambiguated() -> None:
    """OD-09 = B conflicting duplicates get _L{start_line} and then stable hash if needed."""
    s1 = _make_symbol("pkg.mod.fn", "src/pkg/mod.py", line_range=(10, 15))
    s2 = _make_symbol("pkg.mod.fn", "src/pkg/mod.py", line_range=(25, 30))
    s3 = _make_symbol("pkg.mod.fn", "src/pkg/mod.py", line_range=(10, 15))
    s4 = _make_symbol("pkg.mod.fn", "src/pkg/mod.py", line_range=(10, 15))

    paths = _generate_paths(s1, s2, s3, s4)

    assert len(set(paths)) == 4
    assert paths[0] == Path("tests/test_pkg_mod__fn.py")
    assert paths[1] == Path("tests/test_pkg_mod__fn_L25.py")
    assert paths[2] == Path("tests/test_pkg_mod__fn_L10.py")
    assert paths[3].name.startswith("test_pkg_mod__fn_L10_")
    assert paths[3].parent == Path("tests")


def test_ge02_sanitization_collision_resolved_deterministically() -> None:
    """Sanitization collisions (pkg_a.b vs pkg.a_b) are resolved uniquely."""
    s1 = _make_symbol("pkg_a.b.fn", "src/pkg_a/b.py", line_range=(3, 6))
    s2 = _make_symbol("pkg.a_b.fn", "src/pkg/a_b.py", line_range=(8, 12))

    paths = _generate_paths(s1, s2)

    assert len(set(paths)) == 2
    assert paths[0] == Path("tests/test_pkg_a_b__fn.py")
    assert paths[1] == Path("tests/test_pkg_a_b__fn_L8.py")


def test_ge02_method_vs_function_distinct_paths() -> None:
    """Methods and module-level functions with the same leaf name get distinct paths."""
    s1 = _make_symbol("pkg.mod.run", "src/pkg/mod.py", symbol_type=SymbolType.FUNCTION)
    s2 = _make_symbol("pkg.mod.Worker.run", "src/pkg/mod.py", symbol_type=SymbolType.METHOD)

    paths = _generate_paths(s1, s2)

    assert len(set(paths)) == 2
    assert paths == [
        Path("tests/test_pkg_mod__run.py"),
        Path("tests/test_pkg_mod__Worker_run.py"),
    ]


def test_ge02_windows_reserved_and_overlong_names_safe() -> None:
    """Windows-reserved stems and overlong names are ASCII-safe and deterministically capped."""
    reserved = _make_symbol("CON", "CON.py")
    long_sym = _make_symbol(
        "very_long_pkg.sub_package." + ("alpha_" * 20) + "target",
        "src/very_long_pkg/sub_package/" + ("module_" * 20) + "file.py",
    )
    non_ascii = _make_symbol("pkg.mod.café_λ", "src/pkg/mod-name.py")

    paths = _generate_paths(reserved, long_sym, non_ascii)

    assert len(set(paths)) == 3
    for p in paths:
        assert p.parent == Path("tests")
        assert not p.is_absolute()
        assert ".." not in p.parts
        assert _ASCII_SAFE_RE.match(p.name), f"Not ASCII-safe test filename: {p.name}"
        assert len(p.stem) <= 120
        assert len(p.as_posix()) <= 130
    assert paths[0].stem.upper() != "CON"


def test_ge02_repeated_runs_produce_identical_paths() -> None:
    """Repeated generate() calls on the same plan yield identical paths."""
    symbols = (
        _make_symbol("pkg.a.fn", "src/pkg/a.py", line_range=(1, 5)),
        _make_symbol("pkg.a.fn", "src/pkg/a.py", line_range=(10, 15)),
        _make_symbol("pkg.a.fn", "src/pkg/a.py", line_range=(10, 15)),
        _make_symbol("pkg.b.__init__", "src/pkg/b/__init__.py", line_range=(1, 3)),
    )

    run1 = _generate_paths(*symbols)
    run2 = _generate_paths(*symbols)

    assert run1 == run2
    assert len(set(run1)) == 4


def test_ge02_guard_no_result_outside_tests_dir() -> None:
    """Guard: traversal-like or absolute source file paths still land strictly under tests/."""
    s1 = _make_symbol("escape.fn", "../outside/escape.py")
    s2 = _make_symbol("abs.fn", "/abs/path/mod.py")

    paths = _generate_paths(s1, s2)

    for p in paths:
        assert p.parent == Path("tests")
        assert not p.is_absolute()
        assert ".." not in p.parts
