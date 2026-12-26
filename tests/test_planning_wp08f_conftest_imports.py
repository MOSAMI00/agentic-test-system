"""
Planning WP-08f integration tests: conftest.py import-break scheduling (Option (a)).

Drives real AnalysisService.analyze() -> ExecutionPlanner.plan() over temporary Git
repositories under pytest tmp_path (no Docker, LLM, or network).

Cases:
- S1: tests/conftest.py imports deleted pkg.mod.helper -> schedules tests/test_x.py.
- S2: tests/conftest.py imports renamed helper -> schedules tests/test_x.py alongside target.
- S3: tests/conftest.py itself edited -> unchanged behavior (schedules tests/test_x.py).
- S4a: root conftest.py imports deleted helper -> schedules tests/test_x.py.
- S4b: nested tests/sub/conftest.py imports deleted helper -> schedules only tests/sub/test_x.py
       (unrelated tests/test_other.py must NOT be scheduled).
- S5: tests/conftest.py imports renamed constant-only module -> schedules tests/test_x.py.
- S6: control — tests/test_x.py directly imports deleted helper (matches S1 shape).
- S7: unchanged conftest.py; source module modified (body only, not deleted) -> unchanged.
- Ignored test under subtree stays excluded.
- conftest.py also modified while importing deleted symbol -> deduplicated.
- Empty subtree under conftest.py -> route unchanged (ROUTE_NO_OP).
- conftest.py itself never appears in scheduled tests.
"""

from pathlib import Path
import subprocess
from typing import Dict

from agentic_test.analysis.service import AnalysisService
from agentic_test.core.models import BaselineCoverageMap, WorkflowRoute
from agentic_test.planning.planner import ExecutionPlanner


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _write(repo: Path, rel: str, content: str) -> None:
    p = repo / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8", newline="\n")


def _make_repo(tmp_path: Path, name: str, files: Dict[str, str]) -> tuple[Path, str]:
    repo = tmp_path / name
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")
    for rel, content in files.items():
        _write(repo, rel, content)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-m", "base")
    return repo, _git(repo, "rev-parse", "HEAD")


def test_s1_conftest_imports_deleted_symbol_schedules_subtree_test(tmp_path: Path) -> None:
    repo, base = _make_repo(tmp_path, "s1", {
        "src/pkg/__init__.py": "",
        "src/pkg/mod.py": "def helper() -> int:\n    return 1\n\ndef keep() -> int:\n    return 2\n",
        "tests/conftest.py": "import pytest\nfrom pkg.mod import helper\n\n@pytest.fixture\ndef val():\n    return helper()\n",
        "tests/test_x.py": "def test_uses_val(val):\n    assert val == 1\n",
    })
    _write(repo, "src/pkg/mod.py", "def keep() -> int:\n    return 2\n")

    snap = AnalysisService().analyze(repo, base_commit=base)
    plan = ExecutionPlanner().plan(snap)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (Path("tests/test_x.py"),)
    assert all(p.name != "conftest.py" for p in plan.existing_tests_to_run)


def test_s2_conftest_imports_renamed_symbol_schedules_subtree_test(tmp_path: Path) -> None:
    repo, base = _make_repo(tmp_path, "s2", {
        "src/pkg/__init__.py": "",
        "src/pkg/mod.py": "def helper() -> int:\n    return 1\n",
        "tests/conftest.py": "import pytest\nfrom pkg.mod import helper\n\n@pytest.fixture\ndef val():\n    return helper()\n",
        "tests/test_x.py": "def test_uses_val(val):\n    assert val == 1\n",
    })
    _write(repo, "src/pkg/mod.py", "def helper_v2() -> int:\n    return 1\n")

    snap = AnalysisService().analyze(repo, base_commit=base)
    plan = ExecutionPlanner().plan(snap)

    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert [s.qualified_name for s in plan.target_symbols] == ["pkg.mod.helper_v2"]
    assert plan.existing_tests_to_run == (Path("tests/test_x.py"),)
    assert all(p.name != "conftest.py" for p in plan.existing_tests_to_run)


def test_s3_conftest_only_edited_unchanged(tmp_path: Path) -> None:
    repo, base = _make_repo(tmp_path, "s3", {
        "src/pkg/__init__.py": "",
        "src/pkg/mod.py": "def helper() -> int:\n    return 1\n",
        "tests/conftest.py": "import pytest\nfrom pkg.mod import helper\n\n@pytest.fixture\ndef val():\n    return helper()\n",
        "tests/test_x.py": "def test_uses_val(val):\n    assert val == 1\n",
    })
    _write(repo, "tests/conftest.py", "import pytest\nfrom pkg.mod import helper\n\n@pytest.fixture\ndef val():\n    return helper() + 99\n")

    snap = AnalysisService().analyze(repo, base_commit=base)
    plan = ExecutionPlanner().plan(snap)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (Path("tests/test_x.py"),)


def test_s4a_root_conftest_imports_deleted_symbol_schedules_eligible_tests(tmp_path: Path) -> None:
    repo, base = _make_repo(tmp_path, "s4a", {
        "src/pkg/__init__.py": "",
        "src/pkg/mod.py": "def helper() -> int:\n    return 1\n\ndef keep() -> int:\n    return 2\n",
        "conftest.py": "import pytest\nfrom pkg.mod import helper\n\n@pytest.fixture\ndef val():\n    return helper()\n",
        "tests/test_x.py": "def test_uses_val(val):\n    assert val == 1\n",
    })
    _write(repo, "src/pkg/mod.py", "def keep() -> int:\n    return 2\n")

    snap = AnalysisService().analyze(repo, base_commit=base)
    plan = ExecutionPlanner().plan(snap)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (Path("tests/test_x.py"),)
    assert all(p.name != "conftest.py" for p in plan.existing_tests_to_run)


def test_s4b_nested_conftest_expands_only_own_subtree(tmp_path: Path) -> None:
    repo, base = _make_repo(tmp_path, "s4b", {
        "src/pkg/__init__.py": "",
        "src/pkg/mod.py": "def helper() -> int:\n    return 1\n\ndef keep() -> int:\n    return 2\n",
        "tests/sub/conftest.py": "import pytest\nfrom pkg.mod import helper\n\n@pytest.fixture\ndef val():\n    return helper()\n",
        "tests/sub/test_x.py": "def test_uses_val(val):\n    assert val == 1\n",
        "tests/test_other.py": "def test_other():\n    assert True\n",
    })
    _write(repo, "src/pkg/mod.py", "def keep() -> int:\n    return 2\n")

    snap = AnalysisService().analyze(repo, base_commit=base)
    plan = ExecutionPlanner().plan(snap)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (Path("tests/sub/test_x.py"),)
    assert Path("tests/test_other.py") not in plan.existing_tests_to_run
    assert all(p.name != "conftest.py" for p in plan.existing_tests_to_run)


def test_s5_conftest_imports_renamed_constant_module(tmp_path: Path) -> None:
    repo, base = _make_repo(tmp_path, "s5", {
        "src/pkg/__init__.py": "",
        "src/pkg/old_const.py": "ANSWER = 42\n",
        "tests/conftest.py": "import pytest\nfrom pkg.old_const import ANSWER\n\n@pytest.fixture\ndef ans():\n    return ANSWER\n",
        "tests/test_x.py": "def test_ans(ans):\n    assert ans == 42\n",
    })
    _git(repo, "mv", "src/pkg/old_const.py", "src/pkg/new_const.py")

    snap = AnalysisService().analyze(repo, base_commit=base)
    plan = ExecutionPlanner().plan(snap)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (Path("tests/test_x.py"),)
    assert all(p.name != "conftest.py" for p in plan.existing_tests_to_run)


def test_s6_control_test_imports_deleted_symbol(tmp_path: Path) -> None:
    repo, base = _make_repo(tmp_path, "s6", {
        "src/pkg/__init__.py": "",
        "src/pkg/mod.py": "def helper() -> int:\n    return 1\n\ndef keep() -> int:\n    return 2\n",
        "tests/test_x.py": "from pkg.mod import helper\n\ndef test_uses_helper():\n    assert helper() == 1\n",
    })
    _write(repo, "src/pkg/mod.py", "def keep() -> int:\n    return 2\n")

    snap = AnalysisService().analyze(repo, base_commit=base)
    plan = ExecutionPlanner().plan(snap)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == (Path("tests/test_x.py"),)


def test_s7_unchanged_conftest_source_body_modified_unchanged(tmp_path: Path) -> None:
    repo, base = _make_repo(tmp_path, "s7", {
        "src/pkg/__init__.py": "",
        "src/pkg/mod.py": "def helper() -> int:\n    return 1\n",
        "tests/conftest.py": "import pytest\nfrom pkg.mod import helper\n\n@pytest.fixture\ndef val():\n    return helper()\n",
        "tests/test_x.py": "def test_uses_val(val):\n    assert val == 1\n",
    })
    _write(repo, "src/pkg/mod.py", "def helper() -> int:\n    return 999\n")

    snap = AnalysisService().analyze(repo, base_commit=base)
    plan = ExecutionPlanner().plan(snap)

    assert plan.route == WorkflowRoute.ROUTE_TO_TEST_GENERATION
    assert [s.qualified_name for s in plan.target_symbols] == ["pkg.mod.helper"]
    assert plan.existing_tests_to_run == ()


def test_conftest_ignored_test_under_subtree_excluded(tmp_path: Path) -> None:
    repo, base = _make_repo(tmp_path, "ign", {
        "src/pkg/__init__.py": "",
        "src/pkg/mod.py": "def helper() -> int:\n    return 1\n\ndef keep() -> int:\n    return 2\n",
        "tests/conftest.py": "import pytest\nfrom pkg.mod import helper\n\n@pytest.fixture\ndef val():\n    return helper()\n",
        "tests/test_ok.py": "def test_ok(val):\n    assert val == 1\n",
        "tests/test_ign.py": "def test_ign(val):\n    assert val == 1\n",
    })
    _write(repo, "src/pkg/mod.py", "def keep() -> int:\n    return 2\n")

    snap = AnalysisService().analyze(repo, base_commit=base)
    cov = BaselineCoverageMap(exit_code=0, ignored_test_files=(Path("tests/test_ign.py"),))
    plan = ExecutionPlanner().plan(snap, baseline_coverage=cov)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (Path("tests/test_ok.py"),)


def test_conftest_also_modified_deduplicates_scheduled_tests(tmp_path: Path) -> None:
    repo, base = _make_repo(tmp_path, "dedup", {
        "src/pkg/__init__.py": "",
        "src/pkg/mod.py": "def helper() -> int:\n    return 1\n\ndef keep() -> int:\n    return 2\n",
        "tests/conftest.py": "import pytest\nfrom pkg.mod import helper\n\n@pytest.fixture\ndef val():\n    return helper()\n",
        "tests/test_x.py": "def test_uses_val(val):\n    assert val == 1\n",
    })
    _write(repo, "src/pkg/mod.py", "def keep() -> int:\n    return 2\n")
    _write(repo, "tests/conftest.py", "import pytest\nfrom pkg.mod import helper\n\n@pytest.fixture\ndef val():\n    return helper() + 1\n")

    snap = AnalysisService().analyze(repo, base_commit=base)
    plan = ExecutionPlanner().plan(snap)

    assert plan.route == WorkflowRoute.ROUTE_TO_DOCKER_EXECUTION
    assert plan.existing_tests_to_run == (Path("tests/test_x.py"),)


def test_conftest_empty_subtree_leaves_route_noop(tmp_path: Path) -> None:
    repo, base = _make_repo(tmp_path, "empty", {
        "src/pkg/__init__.py": "",
        "src/pkg/mod.py": "def helper() -> int:\n    return 1\n\ndef keep() -> int:\n    return 2\n",
        "tests/empty/conftest.py": "import pytest\nfrom pkg.mod import helper\n\n@pytest.fixture\ndef val():\n    return helper()\n",
        "tests/test_other.py": "def test_other():\n    assert True\n",
    })
    _write(repo, "src/pkg/mod.py", "def keep() -> int:\n    return 2\n")

    snap = AnalysisService().analyze(repo, base_commit=base)
    plan = ExecutionPlanner().plan(snap)

    assert plan.route == WorkflowRoute.ROUTE_NO_OP
    assert plan.target_symbols == ()
    assert plan.existing_tests_to_run == ()
