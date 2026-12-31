"""
CC-EX-07 follow-up regression test: exit_code == 4 message covers usage error and conftest/plugin loading failure.
"""

from agentic_test.core.pytest_runner import PytestRunner


def test_cc_ex07_followup_exit_code_4_covers_usage_and_conftest_or_plugin_failure() -> None:
    runner = PytestRunner()
    summary = runner.parse_test_outcomes(
        stdout="",
        stderr="ImportError while loading conftest '/workspace/tests/conftest.py'.",
        exit_code=4,
    )
    msg = summary.status_message.lower()
    assert "usage error" in msg
    assert "conftest" in msg
    assert "plugin" in msg
    assert "interrupted" not in msg
