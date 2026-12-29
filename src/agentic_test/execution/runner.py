"""
Backward-compatible re-export shim for PytestRunner and TestRunSummary.
Canonical definitions live in ``agentic_test.core.pytest_runner`` (VE-WP-01, OD-VA-01 = A).
"""

from agentic_test.core.pytest_runner import PytestRunner, TestRunSummary

__all__ = [
    "PytestRunner",
    "TestRunSummary",
]
