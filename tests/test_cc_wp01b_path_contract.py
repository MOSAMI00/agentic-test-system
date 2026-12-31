"""
CC-WP-01b regression tests (CC-EX-02 Option 2: per-field container-root contract).
"""

import pytest

from agentic_test.core.pytest_runner import PytestRunner


@pytest.mark.parametrize(
    "bad_target",
    [
        "/etc/passwd",
        "/tmp/evil.py",
        "/workspace/src2/x.py",
        "/workspace/output/report.json",
        "/workspace/output/test_bad.py",
    ],
)
def test_cc_ex02_rejects_disallowed_absolute_test_targets_and_cov_source(bad_target: str) -> None:
    runner = PytestRunner()
    with pytest.raises(ValueError):
        runner.construct_command(tests_path=bad_target, cov_source="/workspace/src")
    with pytest.raises(ValueError):
        runner.construct_command_for_paths(tests_paths=[bad_target], cov_source="/workspace/src")
    with pytest.raises(ValueError):
        runner.construct_command(tests_path="/workspace/tests", cov_source=bad_target)
    with pytest.raises(ValueError):
        runner.construct_command_for_paths(
            tests_paths=["/workspace/tests"],
            cov_source="/workspace/src",
            ignore_paths=[bad_target],
        )


def test_cc_ex02_accepts_workspace_src_and_tests_with_or_without_trailing_slash() -> None:
    runner = PytestRunner()
    cmd = runner.construct_command_for_paths(
        tests_paths=["/workspace/tests", "/workspace/tests/", "/workspace/src/tests/test_a.py"],
        cov_source="/workspace/src",
        ignore_paths=["/workspace/src/tests/test_broken.py", "/workspace/tests/skip"],
        cov_report_path="/tmp/coverage.json",
        cov_config_path="/tmp/.coveragerc",
    )
    assert "/workspace/tests" in cmd
    assert "/workspace/src/tests/test_a.py" in cmd
    assert "--cov=/workspace/src" in cmd
    assert "--cov-report=json:/tmp/coverage.json" in cmd
    assert "--cov-config=/tmp/.coveragerc" in cmd


def test_cc_ex02_accepts_workspace_src_with_trailing_slash_as_cov_source() -> None:
    runner = PytestRunner()
    cmd = runner.construct_command(tests_path="/workspace/tests/", cov_source="/workspace/src/")
    assert "--cov=/workspace/src/" in cmd
