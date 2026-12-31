"""DFR-WP-13 C5 tests: resolve relative imports in sibling conftest.py inside repo boundary (row 16i)."""

from pathlib import Path
import subprocess

from agentic_test.analysis.service import AnalysisService


def _init_repo(repo: Path) -> None:
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True, capture_output=True)
    (repo / "tests" / "sub").mkdir(parents=True)
    (repo / "tests" / "sub" / "helpers.py").write_text("def helper_fn():\n    return 1\n", encoding="utf-8")
    (repo / "tests" / "sub" / "conftest.py").write_text(
        "from .helpers import helper_fn\nfrom .....outside import secret\n",
        encoding="utf-8",
    )
    (repo / "tests" / "sub" / "test_item.py").write_text(
        "def test_ok():\n    assert True\n", encoding="utf-8"
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def test_dfr_wp13_conftest_relative_import_resolved_and_boundary_enforced(tmp_path: Path) -> None:
    _init_repo(tmp_path)
    snap = AnalysisService().analyze(tmp_path)
    by_file = {e.test_file.as_posix(): set(e.imported_targets) for e in snap.test_imports}
    targets = by_file["tests/sub/test_item.py"]
    assert "tests.sub.helpers" in targets
    assert "tests.sub.helpers.helper_fn" in targets
    # Escaping relative import (level=5 from tests/sub) must not resolve to any repo-prefixed module
    assert not any(t.endswith(".outside") or t.endswith(".outside.secret") for t in targets)
