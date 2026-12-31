"""DFR-WP-13 C6 tests: parse only top-level string-literal pytest_plugins lists (row 16j)."""

from pathlib import Path
import subprocess

from agentic_test.analysis.service import AnalysisService


def _init_repo(repo: Path, conftest_src: str) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "tests" / "conftest.py").write_text(conftest_src, encoding="utf-8")
    (repo / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def test_dfr_wp13_pytest_plugins_top_level_literals_only(tmp_path: Path) -> None:
    src = (
        'pytest_plugins = ["tests.my_plugin", "tests.other_plugin"]\n'
        "def helper():\n"
        '    pytest_plugins = ["tests.local_only"]\n'
        "    return pytest_plugins\n"
    )
    _init_repo(tmp_path, src)
    snap = AnalysisService().analyze(tmp_path)
    by_file = {e.test_file.as_posix(): set(e.imported_targets) for e in snap.test_imports}
    targets = by_file.get("tests/test_ok.py", set())
    assert "tests.my_plugin" in targets
    assert "tests.other_plugin" in targets
    assert "tests.local_only" not in targets


def test_dfr_wp13_pytest_plugins_ignores_dynamic_and_non_string(tmp_path: Path) -> None:
    src = (
        "def get_p(): return 'tests.dyn'\n"
        "pytest_plugins = [get_p(), 123]\n"
    )
    _init_repo(tmp_path, src)
    snap = AnalysisService().analyze(tmp_path)
    by_file = {e.test_file.as_posix(): set(e.imported_targets) for e in snap.test_imports}
    targets = by_file.get("tests/test_ok.py", set())
    assert not any("dyn" in t for t in targets)
    assert "123" not in targets
