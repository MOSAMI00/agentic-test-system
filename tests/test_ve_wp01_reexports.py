"""
Verification tests for VE-WP-01 (1/3) pure move and re-export shims (OD-VA-01 = A).
"""

import ast
from pathlib import Path

from agentic_test.core import pytest_runner as core_runner
from agentic_test.core import staging as core_staging
from agentic_test.execution import runner as exec_runner
from agentic_test.execution import staging as exec_staging


def test_runner_reexport_identities() -> None:
    assert exec_runner.PytestRunner is core_runner.PytestRunner
    assert exec_runner.TestRunSummary is core_runner.TestRunSummary
    assert set(exec_runner.__all__) == {"PytestRunner", "TestRunSummary"}


def test_staging_reexport_identities() -> None:
    expected_names = {
        "MARKER_FILENAME",
        "CandidateStagingArea",
        "CollectionStagingArea",
        "StagingError",
        "StagingPathError",
        "StagingValidationError",
        "format_candidate_artifact",
    }
    assert set(exec_staging.__all__) == expected_names
    for name in expected_names:
        assert getattr(exec_staging, name) is getattr(core_staging, name)


def test_core_moved_modules_do_not_import_execution_or_validation() -> None:
    core_dir = Path(__file__).resolve().parents[1] / "src" / "agentic_test" / "core"
    for filename in ("pytest_runner.py", "staging.py"):
        path = core_dir / filename
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        offenders: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(("agentic_test.execution", "agentic_test.validation")):
                        offenders.append(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                if node.module.startswith(("agentic_test.execution", "agentic_test.validation")):
                    offenders.append(node.module)
        assert offenders == [], f"Forbidden imports in core/{filename}: {offenders}"
