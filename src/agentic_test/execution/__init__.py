"""
Layer 3 Execution Subsystem.
Iteration 1.5 Architecture.
"""

from typing import Any

from agentic_test.execution.coverage import (
    CoverageExtractionError,
    CoverageExtractor,
    CoverageMetrics,
    FileCoverageMetrics,
)
from agentic_test.execution.mock_sandbox import MockSandboxManager
from agentic_test.execution.runner import PytestRunner, TestRunSummary
from agentic_test.execution.service import (
    CoverageSettings,
    ExecutionError,
    ExecutionService,
    ProductionSourceIntegrityViolation,
    SourceIntegrityError,
)

_LAZY_EXPORTS = {
    "DockerSandboxManager": ("agentic_test.execution.docker_sandbox", "DockerSandboxManager"),
    "is_docker_sdk_available": ("agentic_test.execution.docker_sandbox", "is_docker_sdk_available"),
    "CandidateStagingArea": ("agentic_test.execution.staging", "CandidateStagingArea"),
    "CollectionStagingArea": ("agentic_test.execution.staging", "CollectionStagingArea"),
    "format_candidate_artifact": ("agentic_test.execution.staging", "format_candidate_artifact"),
    "StagingError": ("agentic_test.execution.staging", "StagingError"),
    "StagingPathError": ("agentic_test.execution.staging", "StagingPathError"),
    "StagingValidationError": ("agentic_test.execution.staging", "StagingValidationError"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CandidateStagingArea",
    "CollectionStagingArea",
    "CoverageExtractionError",
    "CoverageExtractor",
    "CoverageMetrics",
    "CoverageSettings",
    "DockerSandboxManager",
    "ExecutionError",
    "ExecutionService",
    "FileCoverageMetrics",
    "MockSandboxManager",
    "ProductionSourceIntegrityViolation",
    "PytestRunner",
    "SourceIntegrityError",
    "StagingError",
    "StagingPathError",
    "StagingValidationError",
    "TestRunSummary",
    "format_candidate_artifact",
    "is_docker_sdk_available",
]
