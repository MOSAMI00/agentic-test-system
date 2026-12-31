"""
Core domain models and value objects for the Agentic Test Generation System.
Adheres strictly to Stage 2 Section 4.3.3 and the Human-Approved Option A decision.
"""

from datetime import datetime, timezone
from enum import Enum
import hashlib
import math
from pathlib import Path
from typing import List, Literal, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class RepositoryValidationError(Exception):
    """Raised when repository validation fails (e.g. non-existent or uninitialized directory)."""
    pass


class ChangeType(str, Enum):
    """Classification of code modification types from Git diff hunks."""
    ADDED = "ADDED"
    MODIFIED = "MODIFIED"
    DELETED = "DELETED"
    RENAMED = "RENAMED"


class SymbolType(str, Enum):
    """Structural classification of callable code entities extracted via AST."""
    FUNCTION = "FUNCTION"
    METHOD = "METHOD"
    CLASS = "CLASS"
    MODULE = "MODULE"


class DiffHunk(BaseModel):
    """
    Immutable value object representing a unified diff block.
    Stage 2 Section 4.3.3.
    """
    model_config = ConfigDict(frozen=True)

    file_path: Path
    old_start: int = Field(ge=0)
    old_lines: int = Field(ge=0)
    new_start: int = Field(ge=0)
    new_lines: int = Field(ge=0)
    change_type: ChangeType
    content: str
    old_file_path: Optional[Path] = None


class SymbolContract(BaseModel):
    """
    Structural specification and interface contract of a callable Python symbol.
    Stage 2 Section 4.3.3.
    """
    model_config = ConfigDict(frozen=True)

    qualified_name: str
    symbol_type: SymbolType
    file_path: Path
    line_range: Tuple[int, int]
    signature: str
    docstring: Optional[str] = None
    dependencies: Tuple[str, ...] = Field(default_factory=tuple)
    is_affected: bool = False
    body_start_line: Optional[int] = Field(
        default=None,
        description="1-indexed first executable body line after decorators, def/class header, and docstring (A-11c).",
    )
    is_declarative_stub: bool = Field(
        default=False,
        description="True for runtime-non-executable declarative stubs (PL-04, OD-04 = A).",
    )
    symbol_id: str = Field(
        default="",
        description="Optional deterministic line-independent symbol identifier (DFR-WP-11 / R-08a).",
    )


def compute_symbol_id(file_path: Path, qualified_name: str, symbol_type: SymbolType) -> str:
    """Computes a deterministic, line-number-independent identifier for a SymbolContract."""
    payload = f"{file_path.as_posix()}:{symbol_type.value}:{qualified_name}"
    return "sym-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class ProjectLayout(BaseModel):
    """
    Immutable static description of a target repository's layout and test configuration.
    Shared by Analysis, Validation, and Execution (A-15a, D-02 resolved to test_paths).
    """
    model_config = ConfigDict(frozen=True)

    layout_kind: Literal["src", "flat", "custom"] = "flat"
    source_roots: Tuple[Path, ...] = (Path("."),)
    pythonpaths: Tuple[Path, ...] = ()
    test_paths: Tuple[Path, ...] = ()


class FixtureSummary(BaseModel):
    """
    Immutable static summary of a @pytest.fixture discovered in conftest.py (A-11b, D-01=M1).
    """
    model_config = ConfigDict(frozen=True)

    name: str
    scope: str = "function"
    params: Tuple[str, ...] = Field(default_factory=tuple)
    return_annotation: Optional[str] = None
    docstring_summary: Optional[str] = None
    source_file: Path


class TestConventions(BaseModel):
    """
    Immutable repository-level static test conventions extracted without code execution (A-11b).
    """
    __test__ = False
    model_config = ConfigDict(frozen=True)

    mocking_style: Literal["unittest.mock", "pytest-mock", "monkeypatch", "mixed"] = "unittest.mock"
    available_fixtures: Tuple[FixtureSummary, ...] = Field(default_factory=tuple)


class TestFileImports(BaseModel):
    """
    Immutable static import targets extracted from an existing test file (WP-11.9b).
    """
    __test__ = False
    model_config = ConfigDict(frozen=True)

    test_file: Path
    imported_targets: Tuple[str, ...] = Field(default_factory=tuple)


class ContractChange(BaseModel):
    """
    Immutable baseline-to-current contract drift evidence for a surviving symbol (A-13).
    Strictly advisory diagnostic evidence; never deterministically overrides FR-20 / SEC-03
    APPLICATION_BUG protections.
    """
    model_config = ConfigDict(frozen=True)

    qualified_name: str
    old_signature: str
    new_signature: str
    parameters_changed: bool = False
    defaults_changed: bool = False
    return_annotation_changed: bool = False
    decorators_changed: bool = False
    is_body_only: bool = False


class RepositorySnapshot(BaseModel):
    """
    Immutable point-in-time capture of the target Git repository.
    Stage 2 Section 4.3.3 + Human-Approved Option A Clarification (2026-09-23)
    + Decision B immutable container clarification (Tuple[T, ...]).
    """
    model_config = ConfigDict(frozen=True)

    # Nine baseline fields from Stage 2 Section 4.3.3
    repo_path: Path
    current_commit: str
    base_commit: str
    branch_name: str
    tracked_files: Tuple[Path, ...] = Field(default_factory=tuple)
    existing_test_files: Tuple[Path, ...] = Field(default_factory=tuple)
    source_tree_hash: str
    is_valid: bool
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    # Approved Option A fields with independent immutable tuple defaults
    diff_hunks: Tuple[DiffHunk, ...] = Field(default_factory=tuple)
    affected_symbols: Tuple[SymbolContract, ...] = Field(default_factory=tuple)
    deleted_symbols: Tuple[SymbolContract, ...] = Field(default_factory=tuple)
    syntax_errors: Tuple[str, ...] = Field(default_factory=tuple)
    all_symbols: Tuple[SymbolContract, ...] = Field(
        default_factory=tuple,
        description="All parsed application symbols discovered in repository.",
    )
    project_layout: ProjectLayout = Field(
        default_factory=ProjectLayout,
        description="Static project layout discovered from repository configuration (A-15a).",
    )
    modified_test_files: Tuple[Path, ...] = Field(
        default_factory=tuple,
        description="Eligible current repository-relative test files directly modified or impacted by changed conftest/test helpers (A-16b).",
    )
    contract_changes: Tuple[ContractChange, ...] = Field(
        default_factory=tuple,
        description="Advisory baseline-to-current contract drift records for surviving symbols (A-13).",
    )
    indirect_affected_symbols: Tuple[SymbolContract, ...] = Field(
        default_factory=tuple,
        description="Bounded upstream callers impacted indirectly by affected, deleted, or renamed symbols (A-12b).",
    )
    test_conventions: TestConventions = Field(
        default_factory=TestConventions,
        description="Static repository test conventions (mocking style and conftest fixtures, A-11b).",
    )
    test_imports: Tuple[TestFileImports, ...] = Field(
        default_factory=tuple,
        description="Static module and symbol import targets per existing test file (WP-11.9b).",
    )


class SymbolCoverageContexts(BaseModel):
    """
    Per-file dynamic coverage line-context map captured from coverage.json (A-11c).
    Maps 1-indexed line number to executed pytest dynamic context strings (e.g. 'tests/test_x.py::test_fn|run').
    """
    model_config = ConfigDict(frozen=True)

    file_path: Path
    line_contexts: Tuple[Tuple[int, Tuple[str, ...]], ...] = Field(default_factory=tuple)
    missing_lines: Optional[Tuple[int, ...]] = Field(default=None)


class BaselineCoverageMap(BaseModel):
    """
    Immutable pre-planning dynamic baseline coverage snapshot captured inside the sandbox (A-11c).
    Measures line/branch execution only — not assertion quality.
    """
    model_config = ConfigDict(frozen=True)

    files: Tuple[SymbolCoverageContexts, ...] = Field(default_factory=tuple)
    exit_code: int = 0
    collection_failed: bool = False
    ignored_test_files: Tuple[Path, ...] = Field(default_factory=tuple)
    source_tree_hash: str = Field(
        default="",
        description="Optional source-tree revision hash for staleness checks (DFR-WP-13 / row 16f).",
    )


class WorkflowRoute(str, Enum):
    """Workflow execution routing decisions. Stage 2 §4.3.3."""
    ROUTE_NO_OP = "ROUTE_NO_OP"
    ROUTE_TO_DOCKER_EXECUTION = "ROUTE_TO_DOCKER_EXECUTION"
    ROUTE_TO_TEST_GENERATION = "ROUTE_TO_TEST_GENERATION"


class ValidationStatus(str, Enum):
    """Test candidate validation status. Stage 2 §4.3.3."""
    PENDING = "PENDING"
    PASSED = "PASSED"
    REJECTED_SYNTAX = "REJECTED_SYNTAX"
    REJECTED_SECURITY = "REJECTED_SECURITY"
    REJECTED_COLLECTION = "REJECTED_COLLECTION"
    QUARANTINED = "QUARANTINED"


class FailureCategory(str, Enum):
    """Seven-category failure taxonomy. Stage 2 §4.3.3."""
    TEST_OUTDATED = "TEST_OUTDATED"
    APPLICATION_BUG = "APPLICATION_BUG"
    INVALID_GENERATED_TEST = "INVALID_GENERATED_TEST"
    ENVIRONMENT_FAILURE = "ENVIRONMENT_FAILURE"
    CONFIGURATION_ERROR = "CONFIGURATION_ERROR"
    LLM_FAILURE = "LLM_FAILURE"
    UNKNOWN = "UNKNOWN"


class TriageEngine(str, Enum):
    """Classification engine tier. Stage 2 §4.3.3."""
    DETERMINISTIC_RULE = "DETERMINISTIC_RULE"
    COGNITIVE_LLM = "COGNITIVE_LLM"


class ExecutionPlan(BaseModel):
    """
    Deterministic output of the planning phase.
    Stage 2 Section 4.3.3.
    """
    model_config = ConfigDict(frozen=True)

    plan_id: str
    route: WorkflowRoute
    target_symbols: Tuple[SymbolContract, ...] = Field(default_factory=tuple)
    existing_tests_to_run: Tuple[Path, ...] = Field(default_factory=tuple)
    rationale: str
    decision_hash: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class TestCandidate(BaseModel):
    """
    Synthesized unit test candidate and validation state.
    Stage 2 Section 4.3.3.
    """
    model_config = ConfigDict(frozen=True)
    __test__ = False

    candidate_id: str
    run_id: str
    target_symbol_name: str
    test_file_path: Path
    candidate_code: str
    imports: Tuple[str, ...] = Field(default_factory=tuple)
    validation_status: ValidationStatus = ValidationStatus.PENDING
    quarantine_reason: Optional[str] = None
    retry_count: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ExecutionEvidence(BaseModel):
    """
    Container execution telemetry and coverage metrics.
    Stage 2 Section 4.3.3.
    """
    model_config = ConfigDict(frozen=True)

    evidence_id: str
    run_id: str
    candidate_id: Optional[str] = None
    exit_code: int
    stdout: str
    stderr: str
    duration_sec: float
    timed_out: bool = False
    line_coverage: Optional[float] = None
    branch_coverage: Optional[float] = None
    line_coverage_delta: Optional[float] = None
    branch_coverage_delta: Optional[float] = None
    traceback: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class FailureDiagnosis(BaseModel):
    """
    Diagnostic classification of a failed test candidate.
    Stage 2 Section 4.3.3.
    """
    model_config = ConfigDict(frozen=True)

    diagnosis_id: str
    evidence_id: str
    canonical_category: FailureCategory
    confidence: float
    triage_engine: TriageEngine
    explanation: str
    is_application_bug: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))

    @field_validator("diagnosis_id", "evidence_id")
    @classmethod
    def _reject_blank_ids(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Identifier must be a non-blank string.")
        return value

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_confidence(cls, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("confidence must be a finite float in [0.0, 1.0], not bool.")
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
            raise ValueError("confidence must be a finite float in [0.0, 1.0].")
        return numeric

    @model_validator(mode="after")
    def _validate_application_bug_flag(self) -> "FailureDiagnosis":
        expected = self.canonical_category == FailureCategory.APPLICATION_BUG
        if self.is_application_bug != expected:
            raise ValueError(
                f"is_application_bug ({self.is_application_bug}) disagrees with "
                f"canonical_category ({self.canonical_category.value})."
            )
        return self

