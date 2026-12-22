"""
Unit tests for TestDiscovery (WP-10: A-11a suite discovery & A-11b static convention scanner).
Legacy static association tests were retired alongside TestDiscovery.analyze_associations
after WP-09 moved association matching to dynamic BaselineCoverageMap.
"""

import ast
from pathlib import Path
import pytest

from agentic_test.analysis.discovery import TestDiscovery


def test_discover_test_suites(tmp_path: Path) -> None:
    (tmp_path / "test_a.py").write_text("def test_one(): pass\n", encoding="utf-8")
    (tmp_path / "b_test.py").write_text("def test_two(): pass\n", encoding="utf-8")
    (tmp_path / "normal_module.py").write_text("def helper(): pass\n", encoding="utf-8")

    venv_dir = tmp_path / ".venv"
    venv_dir.mkdir()
    (venv_dir / "test_in_venv.py").write_text("def test_venv(): pass\n", encoding="utf-8")

    discovery = TestDiscovery(repo_root=tmp_path)
    suites = discovery.discover_test_suites(tmp_path)

    suite_names = [p.name for p in suites]
    assert "test_a.py" in suite_names
    assert "b_test.py" in suite_names
    assert "normal_module.py" not in suite_names
    assert "test_in_venv.py" not in suite_names


def test_discover_test_suites_nonexistent_dir_returns_empty(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist"
    assert TestDiscovery(repo_root=tmp_path).discover_test_suites(missing) == []


def test_scan_test_conventions_reuses_pre_parsed_asts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = (
        "import pytest\n"
        "from unittest.mock import MagicMock\n\n"
        "@pytest.fixture(scope='module')\n"
        "def cached_fix(req) -> int:\n"
        '    """Cached fixture summary."""\n'
        "    return 1\n"
    )
    pre_parsed = {"tests/conftest.py": ast.parse(source)}

    def fail_if_read(path: Path) -> str:
        raise AssertionError(f"Must reuse pre_parsed_asts without reading disk: {path}")

    monkeypatch.setattr("agentic_test.analysis.discovery.read_python_source", fail_if_read)
    conv = TestDiscovery(repo_root=tmp_path).scan_test_conventions(
        conftest_files=(Path("tests/conftest.py"),),
        pre_parsed_asts=pre_parsed,
    )
    assert conv.mocking_style == "unittest.mock"
    assert len(conv.available_fixtures) == 1
    assert conv.available_fixtures[0].name == "cached_fix"
    assert conv.available_fixtures[0].scope == "module"
    assert conv.available_fixtures[0].return_annotation == "int"
    assert conv.available_fixtures[0].docstring_summary == "Cached fixture summary."


def test_scan_test_conventions_zero_execution_and_fail_closed(tmp_path: Path) -> None:
    (tmp_path / "tests").mkdir()
    conf = tmp_path / "tests" / "conftest.py"
    conf.write_text(
        "raise RuntimeError('never execute')\n"
        "import pytest\n"
        "@pytest.fixture\n"
        "def safe_fix(): return 42\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="repo_root"):
        TestDiscovery().scan_test_conventions(conftest_files=(conf,))

    conv = TestDiscovery(repo_root=tmp_path).scan_test_conventions(
        conftest_files=(Path("tests/conftest.py"),)
    )
    assert [f.name for f in conv.available_fixtures] == ["safe_fix"]
