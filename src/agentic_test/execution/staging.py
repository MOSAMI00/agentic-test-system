"""
Backward-compatible re-export shim for candidate staging helpers and exceptions.
Canonical definitions live in ``agentic_test.core.staging`` (VE-WP-01, OD-VA-01 = A).
"""

from agentic_test.core.staging import (
    MARKER_FILENAME,
    CandidateStagingArea,
    CollectionStagingArea,
    StagingError,
    StagingPathError,
    StagingValidationError,
    format_candidate_artifact,
)

__all__ = [
    "MARKER_FILENAME",
    "CandidateStagingArea",
    "CollectionStagingArea",
    "StagingError",
    "StagingPathError",
    "StagingValidationError",
    "format_candidate_artifact",
]
