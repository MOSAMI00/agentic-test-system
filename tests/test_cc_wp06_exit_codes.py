"""
CC-WP-06 regression tests (CC-EX-07 only; CC-EX-06 coverage.py is BLOCKED on existing test_coverage_extractor.py:82-83).
"""

from agentic_test.core.pytest_runner import PytestRunner


def test_cc_ex07_exit_code_2_reports_interrupted_or_collection_not_usage_error() -> None:
    runner = PytestRunner()
    summary = runner.parse_test_outcomes(stdout="collected 0 items / 1 error\n", stderr="", exit_code=2)
    msg = summary.status_message.lower()
    assert "interrupted" in msg
    assert "collection" in msg
    assert "usage error" not in msg


def test_cc_ex07_exit_code_4_reports_usage_error() -> None:
    runner = PytestRunner()
    summary = runner.parse_test_outcomes(stdout="", stderr="ERROR: usage: pytest", exit_code=4)
    msg = summary.status_message.lower()
    assert "usage error" in msg
    assert "interrupted" not in msg
